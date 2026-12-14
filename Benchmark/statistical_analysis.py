"""Reproduce the formal benchmark summaries and statistics from raw trials.

The original observations are not rounded before analysis. Equal repeated values
are preserved exactly to avoid creating spurious ranks from floating-point means.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import platform
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.stats import friedmanchisquare, rankdata, studentized_range, wilcoxon

METHODS = (
    "MDL-GBTRSC", "STSC-FK", "N-DSC", "FastSC", "SC-kNN",
    "SC-RBF", "GBCT", "MDMSC", "GBSC", "GMM-SC",
)
DETERMINISTIC = {"MDL-GBTRSC", "STSC-FK", "N-DSC"}
METRICS = ("ARI", "ACC", "NMI")
ALPHA = 0.05


def read_csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def save_csv(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def display(x, digits=2):
    if not np.isfinite(x):
        return ""
    return str(Decimal(str(float(x))).quantize(
        Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


def stable_statistics(values):
    a = np.asarray(values, dtype=np.float64)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return np.nan, np.nan, np.nan
    if np.all(a == a[0]):
        return float(a[0]), 0.0, float(a[0])
    mean = math.fsum(map(float, a)) / len(a)
    sd = math.sqrt(math.fsum((float(x) - mean)**2 for x in a) /
                   (len(a) - 1)) if len(a) > 1 else 0.0
    return mean, sd, float(np.median(a))


def rebuild_summary(trials, inventory, original=None):
    keys = ["suite", "dataset", "method"]
    required = set(keys + ["seed", "status", "ARI", "ACC", "NMI",
                           "runtime_sec", "n_samples", "n_features", "K"])
    if not required <= set(trials.columns):
        raise ValueError(f"Missing trial columns: {sorted(required-set(trials.columns))}")
    if inventory.duplicated(["suite", "dataset"]).any():
        raise ValueError("Duplicate dataset identities in inventory.")
    if original is not None and original.duplicated(keys).any():
        raise ValueError("Duplicate method/dataset identities in original summary.")
    original_map = {} if original is None else {
        tuple(row[k] for k in keys): row.to_dict() for _, row in original.iterrows()
    }
    registered = set(zip(inventory.suite, inventory.dataset))
    extra = set(zip(trials.suite, trials.dataset)) - registered
    if extra:
        raise ValueError(f"Trials outside the formal protocol: {sorted(extra)}")
    if set(trials.method) - set(METHODS):
        raise ValueError(f"Unknown methods: {sorted(set(trials.method)-set(METHODS))}")

    groups = {k: g for k, g in trials.groupby(keys, sort=False)}
    rows = []
    for suite, dataset in zip(inventory.suite, inventory.dataset):
        dataset_rows = trials[(trials.suite == suite) & (trials.dataset == dataset)]
        for method in METHODS:
            key = (suite, dataset, method)
            g = groups.get(key, trials.iloc[:0])
            good = g[g.status.astype(str).str.lower().eq("ok")]
            expected = 1 if method in DETERMINISTIC else 20
            seed = pd.to_numeric(good.seed, errors="raise").astype(int)
            if seed.duplicated().any():
                raise ValueError(f"Duplicate successful seeds for {key}")
            if not set(seed).issubset(set(range(expected))):
                raise ValueError(f"Unexpected successful seed(s) for {key}")
            complete = set(seed) == set(range(expected))
            if len(good) and not np.isfinite(
                good[list(METRICS) + ["runtime_sec"]].to_numpy(float)
            ).all():
                raise ValueError(f"Nonfinite successful observation(s): {key}")
            old = original_map.get(key, {})
            failure_type = g.get("failure_type", pd.Series("", index=g.index))
            status = g.status.astype(str).str.lower()
            me = int((status.eq("me") | failure_type.fillna("").astype(str).str.upper().eq("ME")).sum())
            errors = len(g) - len(good) - me
            error_text = "; ".join(dict.fromkeys(
                str(x) for x in g.get("error", pd.Series(dtype=object)).dropna()
            ))
            row = dict(suite=suite, dataset=dataset, method=method,
                       result_status=("OK" if complete else
                                      ("PARTIAL" if len(good) else
                                       ("ME" if me and not errors else
                                        ("ERROR" if len(g) else "MISSING")))),
                       runs_success=len(good), runs_ME=me, runs_error=errors,
                       runs_recorded=len(g), expected_runs=expected,
                       complete=complete, failure_summary=error_text,
                       runs=len(good))
            # Keep original categorical failure metadata when counts agree.
            if old and not complete and len(g) == old.get("runs_recorded"):
                if isinstance(old.get("result_status"), str):
                    row["result_status"] = old["result_status"]
                if isinstance(old.get("failure_summary"), str):
                    row["failure_summary"] = old["failure_summary"]
            for c in ("n_samples", "n_features", "K"):
                values = dataset_rows[c].dropna().unique()
                if len(values) > 1:
                    raise ValueError(f"Inconsistent {c} for {(suite, dataset)}")
                row[c] = int(values[0]) if len(values) else old.get(c, np.nan)
            for metric in (*METRICS, "runtime_sec"):
                mu, sd, med = stable_statistics(good[metric])
                row.update({f"{metric}_mean": mu,
                            f"{metric}_std": sd,
                            f"{metric}_median": med})
            rows.append(row)
    return pd.DataFrame(rows)


def complete_matrix(summary, suite, metric):
    sub = summary[(summary.suite == suite) & summary.complete]
    piv = sub.pivot(index="dataset", columns="method", values=metric+"_mean")
    return piv.reindex(columns=METHODS).dropna(how="any").sort_index()


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p, kind="stable")
    out = np.empty_like(p)
    running = 0.0
    for j, i in enumerate(order):
        running = max(running, min(1.0, (len(p)-j)*p[i]))
        out[i] = running
    return out


def compute_statistics(summary, out, *, alpha=ALPHA):
    out = Path(out)
    statdir = out/"statistics"
    rankrows, frrows, wilrows, pairrows, datarows, meanrows = [], [], [], [], [], []
    for suite in ("Real", "Synthetic"):
        for metric in METRICS:
            piv = complete_matrix(summary, suite, metric)
            n, k = piv.shape
            if n < 2:
                raise ValueError(f"Too few complete cases: {suite}/{metric}: {n}")
            vals = piv.to_numpy(float)
            ranks = np.vstack([rankdata(-row, method="average") for row in vals])
            avg = ranks.mean(axis=0)
            f = friedmanchisquare(*vals.T)
            q = float(studentized_range.ppf(1-alpha, k, np.inf)/math.sqrt(2))
            cd = q * math.sqrt(k*(k+1)/(6*n))
            frrows.append(dict(suite=suite, metric=metric, datasets_complete=n,
                               methods=k, friedman_statistic=float(f.statistic),
                               friedman_p=float(f.pvalue), nemenyi_alpha=alpha,
                               nemenyi_q_alpha=q, critical_difference=cd,
                               complete_datasets=";".join(map(str,piv.index))))
            for j,m in enumerate(METHODS):
                rankrows.append(dict(suite=suite,metric=metric,method=m,
                                     average_rank=float(avg[j]),display_rank=display(avg[j]),
                                     N=n,k=k))
                meanrows.append(dict(suite=suite,metric=metric,method=m,
                    mean_score=math.fsum(map(float,vals[:,j]))/n,
                    best_or_tied=int(np.sum(ranks[:,j] == np.min(ranks, axis=1))),
                    N=n))
                for i,ds in enumerate(piv.index):
                    datarows.append(dict(suite=suite,metric=metric,dataset=ds,
                                         method=m,score=float(vals[i,j]),rank=float(ranks[i,j])))
            ours = vals[:,0]
            rawps, comps = [], []
            for j, m in enumerate(METHODS[1:],1):
                other = vals[:,j]
                diff = ours - other
                # Match original two-sided Wilcoxon signed-rank protocol.
                if np.allclose(diff,0.0):
                    ws,pw=0.0,1.0
                else:
                    w=wilcoxon(ours,other,alternative="two-sided",
                               zero_method="wilcox",method="auto")
                    ws,pw=float(w.statistic),float(w.pvalue)
                rawps.append(pw)
                comps.append(dict(suite=suite,metric=metric,reference=METHODS[0],
                     competitor=m,N=n,wilcoxon_statistic=ws,p_raw=pw,
                     mean_score_difference=math.fsum(map(float,diff))/n,
                     wins=int(np.sum(diff>0)),losses=int(np.sum(diff<0)),
                     ties=int(np.sum(diff==0))))
            for row, adj in zip(comps, holm(rawps)):
                row["p_holm"]=float(adj)
                row["reject_holm_0.05"]=bool(adj<alpha)
                wilrows.append(row)
            for i,j in itertools.combinations(range(k),2):
                d=abs(avg[i]-avg[j])
                pairrows.append(dict(suite=suite,metric=metric,
                    method_1=METHODS[i],method_2=METHODS[j],
                    rank_difference=float(d),critical_difference=cd,
                    significant=bool(d>cd)))

    ranks=pd.DataFrame(rankrows)
    friedman=pd.DataFrame(frrows)
    scores=pd.DataFrame(datarows)
    for name, frame in (
        ("average_ranks",ranks),("friedman_nemenyi",friedman),
        ("wilcoxon_holm",pd.DataFrame(wilrows)),("nemenyi_pairs",pd.DataFrame(pairrows)),
        ("dataset_ranks",scores),("mean_performance",pd.DataFrame(meanrows))):
        save_csv(frame, statdir/(name+".csv"))
    table=pd.DataFrame({"Method":METHODS})
    for suite in ("Real","Synthetic"):
        for metric in ("ARI","NMI"):
            f=ranks[(ranks.suite==suite)&(ranks.metric==metric)].set_index("method")
            table[suite+" "+metric]=[f.loc[m,"display_rank"] for m in METHODS]
    save_csv(table, statdir/"average_ranks_table.csv")
    for suite in ("Real","Synthetic"):
        subset=summary[summary.suite==suite]
        for metric in METRICS:
            records=[]
            for ds in dict.fromkeys(subset.dataset):
                row={"Dataset":ds}
                q=subset[subset.dataset==ds].set_index("method")
                for m in METHODS:
                    r=q.loc[m]
                    if not r.complete:
                        row[m]="ME" if r.result_status=="ME" else ""
                    else:
                        mu,sd=r[metric+"_mean"],r[metric+"_std"]
                        row[m]=display(mu,4) if not np.isfinite(sd) or abs(sd)<5e-13 else (
                            display(mu,4)+" ± "+display(sd,4))
                records.append(row)
            save_csv(pd.DataFrame(records),out/"paper_tables"/f"{suite.lower()}_{metric.lower()}_mean_std.csv")
    real=summary[(summary.suite=="Real")&summary.complete]
    runtime=real.groupby("method",as_index=False).runtime_sec_mean.mean().sort_values("runtime_sec_mean")
    save_csv(runtime,out/"paper_tables"/"real_average_runtime.csv")
    metadata={"python":platform.python_version(),"numpy":np.__version__,
              "pandas":pd.__version__,"scipy":scipy.__version__,"alpha":alpha,
              "ranking":"descending high-precision scores; average ranks for exact ties",
              "aggregation":"math.fsum; identical repeated values preserved exactly",
              "wilcoxon":"two-sided; zero_method=wilcox; method=auto; Holm within suite/metric",
              "missing":"only protocol-complete method/dataset rows; complete cases across all ten methods",
              "display":"decimal half-up; no pre-ranking rounding"}
    (statdir/"metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    return ranks,friedman


def draw_cd(ranks, friedman, out):
    """Generate all four paper-facing CD diagrams using the corrected ranks."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    available={f.name for f in font_manager.fontManager.ttflist}
    family=next((x for x in ("Times New Roman","Liberation Serif","DejaVu Serif")
                 if x in available),"DejaVu Serif")
    plt.rcParams.update({"font.family":family,"font.size":10,"pdf.fonttype":42,
                         "ps.fonttype":42,"savefig.facecolor":"white"})
    out=Path(out)/"figures"/"cd"
    out.mkdir(parents=True,exist_ok=True)
    for suite in ("Real","Synthetic"):
        for metric in ("ARI","NMI"):
            a=ranks[(ranks.suite==suite)&(ranks.metric==metric)].sort_values(
                ["average_rank","method"],kind="stable")
            r=a.average_rank.to_numpy(float); names=a.method.tolist()
            cd=float(friedman[(friedman.suite==suite)&(friedman.metric==metric)].critical_difference.iloc[0])
            k=len(r)
            groups=[]
            for i in range(k):
                j=max(j for j in range(i,k) if r[j]-r[i]<=cd+1e-12)
                if j>i and not any(p<=i and q>=j for p,q in groups):
                    groups.append((i,j))
            fig,ax=plt.subplots(figsize=(9.0,3.5))
            ax.set_xlim(-1.7,k+2.7);ax.set_ylim(-0.06,2.15);ax.axis("off")
            y=1.48
            ax.plot([1,k],[y,y],c="black",lw=1)
            for rank in range(1,k+1):
                ax.plot([rank,rank],[y-.045,y+.045],c="black",lw=1)
                ax.text(rank,y+.12,str(rank),ha="center",va="bottom")
            x0=1.0; x1=x0+cd; cy=1.95
            ax.plot([x0,x1],[cy,cy],color="black",lw=1.4)
            ax.plot([x0,x0],[cy-.045,cy+.045],color="black",lw=1)
            ax.plot([x1,x1],[cy-.045,cy+.045],color="black",lw=1)
            ax.text((x0+x1)/2,cy+.055,f"CD = {cd:.4f}",ha="center",va="bottom")
            # Draw connectors first; non-significant group bars over them.
            nl=(k+1)//2
            for j in range(nl):
                ly=0.89-j*.19
                ax.plot([r[j],r[j],.7],[y,ly,ly],c="black",lw=.8)
                ax.text(.55,ly,f"{names[j]}  {display(r[j])}",ha="right",va="center")
            for pos,j in enumerate(range(k-1,nl-1,-1)):
                ly=.89-pos*.19
                ax.plot([r[j],r[j],k+.3],[y,ly,ly],c="black",lw=.8)
                ax.text(k+.45,ly,f"{display(r[j])}  {names[j]}",ha="left",va="center")
            for j,(i,l) in enumerate(groups):
                gy=y-.105-.065*j
                ax.plot([r[i],r[l]],[gy,gy],c="black",lw=3,solid_capstyle="butt")
            stem=out/f"fig_critical_difference_{suite.lower()}_{metric.lower()}"
            fig.savefig(stem.with_suffix(".pdf"),bbox_inches="tight",pad_inches=.08)
            fig.savefig(stem.with_suffix(".png"),dpi=600,bbox_inches="tight",pad_inches=.08)
            plt.close(fig)


def run(trial_path, inventory_path, out, original_path=None, plots=True):
    trials=read_csv(trial_path)
    inventory=read_csv(inventory_path)
    original=read_csv(original_path) if original_path and Path(original_path).is_file() else None
    summary=rebuild_summary(trials,inventory,original)
    out=Path(out)
    save_csv(summary,out/"benchmark"/"summary.csv")
    ranks,friedman=compute_statistics(summary,out)
    if plots:
        draw_cd(ranks,friedman,out)
    return summary,ranks,friedman


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials",type=Path,default=Path(__file__).resolve().parents[1]/"Results"/"benchmark_trials.csv")
    p.add_argument("--inventory",type=Path,default=Path(__file__).resolve().parents[1]/"Results"/"datasets.csv")
    p.add_argument("--original-summary",type=Path)
    p.add_argument("--out",type=Path,default=Path(__file__).resolve().parents[1]/"outputs"/"statistics")
    p.add_argument("--no-plots",action="store_true")
    a=p.parse_args()
    run(a.trials,a.inventory,a.out,a.original_summary,not a.no_plots)


if __name__=="__main__":
    main()
