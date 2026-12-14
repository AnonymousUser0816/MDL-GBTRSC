"""Rebuild revision summaries and figures from saved paired records."""
from __future__ import annotations
import argparse
from pathlib import Path
import shutil
import sys
import pandas as pd
import numpy as np

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path(__file__).resolve().parents[1]/"Results")
    p.add_argument("--out",type=Path,default=Path(__file__).resolve().parents[1]/"outputs"/"supplementary")
    p.add_argument("--plots",action="store_true")
    a=p.parse_args()
    if a.data.resolve()==a.out.resolve():
        raise ValueError("Use a separate output directory; do not overwrite archived records.")
    a.out.mkdir(parents=True,exist_ok=True)
    src=Path(__file__).resolve().parent/"supplementary"
    sys.path.insert(0,str(src))
    import experiments as runner
    details=pd.read_csv(a.data/"supplementary.csv",float_precision="round_trip")
    if details.duplicated(["dataset","experiment","variant"]).any():
        raise ValueError("Duplicate paired comparison rows.")
    shutil.copy2(a.data/"supplementary.csv",a.out/"benchmark_details.csv")
    runner.summarize_benchmark(details.to_dict("records"),a.out)
    # Reconstruct the controlled-graph tables per size from trial records.
    im=a.data/"imbalance.csv"
    if im.exists():
        d=pd.read_csv(im,float_precision="round_trip")
        d["min_true_cluster_size"]=np.minimum(d.n1//d.true_K1,d.n2//d.true_K2)
        groups=["n_total","scenario","ratio_requested","variant"]
        s=d.groupby(groups).agg(repeats=("seed","count"),ARI_mean=("ARI","mean"),
            ARI_std=("ARI","std"),NMI_mean=("NMI","mean"),NMI_std=("NMI","std"),
            allocation_error_mean=("allocation_error","mean"),K1=("K1","first"),
            K2=("K2","first"),ratio_actual=("ratio_actual","first"),
            n1=("n1","first"),n2=("n2","first"),min_true_cluster_size=("min_true_cluster_size","first")).reset_index()
        s=s[["scenario","ratio_requested","variant","repeats","ARI_mean","ARI_std","NMI_mean","NMI_std","allocation_error_mean","K1","K2","n_total","ratio_actual","n1","n2","min_true_cluster_size"]]
        dest=a.out/"imbalance";dest.mkdir(exist_ok=True)
        shutil.copy2(im,dest/"imbalance_multiscale_details.csv")
        s.to_csv(dest/"imbalance_multiscale_summary.csv",index=False)
        n=384 if 384 in set(d.n_total) else int(d.n_total.min())
        d[d.n_total==n].drop(columns=["min_true_cluster_size"]).to_csv(dest/"imbalance_details.csv",index=False)
        s[s.n_total==n].to_csv(dest/"imbalance_summary.csv",index=False)
        sm=s.groupby(["n_total","scenario","variant"],as_index=False)[
            ["ARI_mean","NMI_mean","allocation_error_mean"]].mean()
        sm.to_csv(dest/"imbalance_size_summary.csv",index=False)
    if a.plots:
        runner.plot_all(a.out)

if __name__=="__main__":
    main()
