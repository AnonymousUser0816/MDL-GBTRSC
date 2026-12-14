"""MDL-GBTRSC R2 Robust: all supplementary experiments with resumable variant stages.
Run beside the original mdl_gbtrsc.py. No data or source is modified.
"""
from __future__ import annotations
import argparse, concurrent.futures, hashlib, json, os, platform, subprocess, sys, time, traceback, types
from pathlib import Path
# Avoid nested BLAS parallelism, especially on Windows.
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = os.environ.get('MDL_THREADS','1')
import numpy as np
import pandas as pd
import scipy, sklearn
from scipy.io import loadmat, arff
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import adjusted_rand_score as ari, normalized_mutual_info_score as nmi
ROOT = Path(__file__).resolve().parent
DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "datasets"
DEFAULT_OUT = ROOT / 'Results_Revision'
DEFAULT_WORKERS = 8
DEFAULT_TIMEOUT = 31600
DEFAULT_HEARTBEAT = 30
DEFAULT_REPEATS = 5
DEFAULT_IMBALANCE_N = 384  # primary controlled-graph size
DEFAULT_IMBALANCE_SIZES = (384, 768, 1536)

# ---- Dataset loading ----
REAL = [
('BTissue','BreastTissue.mat',106,9,6),('Iris','Iris.mat',150,4,3),('Wine','Wine.mat',178,13,3),('Seeds','seeds.mat',210,7,3),('Glass','Glass Identification.mat',214,9,6),('Thyroid','new-thyroid.mat',215,5,3),('Libras','movement_libras.mat',360,90,15),('WDBC','Breast Cancer Wisconsin (Diagnostic).mat',569,30,2),('Banknote','Banknote Authentication.mat',1372,4,2),('Segment','Statlog (Image Segmentation).mat',2310,19,7),('Rice','Rice (Cammeo and Osmancik).mat',3810,7,2),('PageBlocks','Page Blocks Classification.mat',5473,10,5),('Digits','Optical Recognition of Handwritten Digits.mat',5620,64,10),('Landsat','Statlog (Landsat Satellite).mat',6435,36,6),('Isolet','Isolet.mat',7797,617,26),('PenDigits','Pen-Based Recognition of Handwritten Digits.mat',10992,16,10),('Bean','Dry Bean.mat',13611,16,7),('HTRU2','HTRU2.mat',17898,8,2)]
SYNTHETIC = [('zelnik6','zelnik6.arff',238,2,3),('zelnik1','zelnik1.arff',299,2,3),('blobs','blobs.arff',300,2,3),('zelnik2','zelnik2.arff',303,2,3),('3-spiral','3-spiral.arff',312,2,3),('db2','db2.txt',315,2,4),('jain','jain.arff',373,2,2),('zelnik4','zelnik4.arff',622,2,4),('target','target.arff',770,2,6),('aggregation','aggregation.arff',788,2,7),('chainlink','chainlink.arff',1000,3,2),('fourty','fourty.arff',1000,2,40),('wingnut','wingnut.arff',1016,2,2),('N','N.arff',1016,2,4),('A','A.arff',1735,2,6),('complex8','complex8.arff',2551,2,8),('diamond9','diamond9.arff',3000,2,9),('cure-t2-4k','cure-t2-4k.arff',4200,2,6),('banana','banana.csv',4811,2,2),('cluto-t8-8k','cluto-t8-8k.arff',8000,2,8)]
MANIFEST = [(group,*row) for group,rows in [('Real',REAL),('Synthetic1',SYNTHETIC)] for row in rows]

def load_dataset(root, entry):
    group,name,filename,n,d,k=entry
    folder=Path(root)/group
    path=folder/filename
    if not path.exists():
        matches=[p for p in folder.glob('*') if p.name.lower()==filename.lower()]
        if len(matches)==1: path=matches[0]
        else: raise FileNotFoundError(path)
    if path.suffix.lower()=='.mat':
        obj=loadmat(path)
        # Accept only explicit feature and label arrays; never guess/drop a feature column.
        keys={key.lower():key for key in obj if not key.startswith('__')}
        xkey=next((keys[z] for z in ('x','fea','feature','features','data') if z in keys),None)
        ykey=next((keys[z] for z in ('y','gnd','labels','label','target','class','classificationresult') if z in keys),None)
        if xkey is None or ykey is None: raise ValueError(f'{path}: explicit X/Y arrays required; keys={list(keys)}')
        X=np.asarray(obj[xkey],float); y=np.asarray(obj[ykey]).ravel()
        if X.shape==(d,n) and n!=d: X=X.T
    elif path.suffix.lower()=='.arff':
        records,meta=arff.loadarff(path); cols=records.dtype.names
        if len(cols)!=d+1: raise ValueError(f'{path}: expected {d+1} columns, got {cols}')
        label_cols=[c for c in cols if c.lower() in ('class','label','cluster','target','y')]
        label=label_cols[0] if len(label_cols)==1 else cols[-1]
        X=np.column_stack([records[c].astype(float) for c in cols if c!=label]); y=records[label]
    else:
        import pandas as pd
        # Repository text datasets use a final label column. A single header is permitted.
        df=pd.read_csv(path,sep=r'[,;\s]+',engine='python',header=None,comment='#')
        if len(df)==n+1 and pd.to_numeric(df.iloc[0,:d],errors='coerce').isna().any(): df=df.iloc[1:]
        if df.shape!=(n,d+1): raise ValueError(f'{path}: expected {(n,d+1)}, got {df.shape}')
        X=df.iloc[:,:d].to_numpy(float); y=df.iloc[:,d].to_numpy()
    if X.shape!=(n,d) or y.size!=n or not np.isfinite(X).all():
        raise ValueError(f'{path}: expected X={(n,d)}, y={n}; got {X.shape}, {y.shape}. Do not silently drop columns.')
    if any(v is None or str(v).lower() in ('nan','none','?') for v in y): raise ValueError('Missing labels')
    noise=np.array([(v.decode() if isinstance(v,bytes) else str(v)).lower()=='noise' for v in y])
    labels=np.full(n,-1,dtype=int)
    _,labels[~noise]=np.unique(y[~noise],return_inverse=True)
    y=labels
    if len(np.unique(y[y>=0]))!=k: raise ValueError(f'{path}: expected {k} classes, got {len(np.unique(y))}')
    return X,y,path

# ---- Experimental model hooks ----
SOURCE = Path(__file__).with_name('mdl_gbtrsc.py')

def load_variant():
    name = '_mdl_gbtrsc_revision_variant'
    if name in sys.modules:
        return sys.modules[name]
    src = SOURCE.read_text(encoding='utf-8')
    def replace(old, new):
        nonlocal src
        if src.count(old) != 1:
            raise RuntimeError(f'Original source changed; cannot uniquely patch {old!r}')
        src = src.replace(old, new, 1)
    replace("split_search: str='screened') -> None:", "split_search: str='screened', score_mode='original', scale_mode='additive', continuity=True) -> None:")
    replace('        self.n_clusters = int(n_clusters)', '''        if score_mode not in {'original', 'exact'} or scale_mode not in {'additive','radius','dispersion','none'}:
            raise ValueError('Invalid experimental mode')
        self.score_mode = score_mode
        self.scale_mode = scale_mode
        self.continuity = bool(continuity)
        self.floor_counts = {}
        self.n_clusters = int(n_clusters)''')
    replace('        self.diagnostics_ = {}\n        self.reciprocal_graph_', '        self.diagnostics_ = {}\n        self.floor_counts = {}\n        self.reciprocal_graph_')
    replace('    def _iso_code(self, X: np.ndarray) -> float:', '''    def _residual_term(self, v, group):
        # Count each evaluated residual block, including candidate q and repeated evaluations.
        count = self.floor_counts.setdefault(group, [0, 0])
        if np.isscalar(v):
            a = max(float(v), 0.0)
            count[0] += 1
            count[1] += int(a < self.sigma2_floor_)
            return 1.0 if self.score_mode == 'original' else a / max(a, self.sigma2_floor_)
        a = np.maximum(np.asarray(v, dtype=float), 0.0)
        count[0] += int(a.size)
        count[1] += int(np.count_nonzero(a < self.sigma2_floor_))
        return 1.0 if self.score_mode == 'original' else a / np.maximum(a, self.sigma2_floor_)

    def _iso_code(self, X: np.ndarray) -> float:''')
    replace('        sigma2 = max(sse / max(float(n * d), 1.0), self.sigma2_floor_)\n        return float(0.5 * n * d * (LOG_2PI + 1.0 + math.log(sigma2))', '        v = sse / max(float(n * d), 1.0)\n        sigma2 = max(v, self.sigma2_floor_)\n        return float(0.5 * n * d * (LOG_2PI + self._residual_term(v, "iso") + math.log(sigma2))')
    replace('        sigma2 = np.maximum(sse / np.maximum(ns * float(d), 1.0), self.sigma2_floor_)\n        return 0.5 * ns * float(d) * (LOG_2PI + 1.0 + np.log(sigma2))', '        v = sse / np.maximum(ns * float(d), 1.0)\n        sigma2 = np.maximum(v, self.sigma2_floor_)\n        return 0.5 * ns * float(d) * (LOG_2PI + self._residual_term(v, "screening") + np.log(sigma2))')
    replace('                var_par = max(float(csum[q]) / max(float(n * q), 1.0), self.sigma2_floor_)\n                code += 0.5 * n * q * (LOG_2PI + 1.0 + math.log(var_par))', '                v_par = float(csum[q]) / max(float(n * q), 1.0)\n                var_par = max(v_par, self.sigma2_floor_)\n                code += 0.5 * n * q * (LOG_2PI + self._residual_term(v_par, "parallel") + math.log(var_par))')
    replace('                var_perp = max(float(total - csum[q]) / max(float(n * (d - q)), 1.0), self.sigma2_floor_)\n                code += 0.5 * n * (d - q) * (LOG_2PI + 1.0 + math.log(var_perp))', '                v_perp = float(total - csum[q]) / max(float(n * (d - q)), 1.0)\n                var_perp = max(v_perp, self.sigma2_floor_)\n                code += 0.5 * n * (d - q) * (LOG_2PI + self._residual_term(v_perp, "perpendicular") + math.log(var_perp))')
    replace('        ball_scale = ball_radius + np.sqrt(np.maximum(ball_sigma, EPS)) + EPS', '''        dispersion = np.sqrt(np.maximum(ball_sigma, EPS))
        if self.scale_mode == 'additive':
            ball_scale = ball_radius + dispersion + EPS
        elif self.scale_mode == 'radius':
            ball_scale = ball_radius + EPS
        elif self.scale_mode == 'dispersion':
            ball_scale = dispersion + EPS
        else:
            ball_scale = np.ones_like(ball_radius)''')
    replace('        if self.base_graph_ is None:\n            return np.zeros(valid.size, dtype=float)', '        if not self.continuity or self.base_graph_ is None:\n            return np.zeros(valid.size, dtype=float)')
    replace('        if self.base_graph_ is None:\n            return 0.0', '        if not self.continuity or self.base_graph_ is None:\n            return 0.0')
    # Instrument the two spectral dense paths only; the original numerical operations remain identical.
    for indent in ('            ', '        '):
        old=indent+'dense = L.toarray() if issparse(L) else np.asarray(L, dtype=np.float64)\n'+indent+'vals, vecs = np.linalg.eigh(dense)'
        new=indent+'_robust_dense_start(n, solver)\n'+indent+'dense = L.toarray() if issparse(L) else np.asarray(L, dtype=np.float64)\n'+indent+'vals, vecs = _robust_dense_eigh(dense)'
        replace(old,new)
    mod = types.ModuleType(name)
    mod._robust_dense_start = lambda n, solver: None
    mod._robust_dense_eigh = np.linalg.eigh
    mod.__file__ = str(SOURCE)
    sys.modules[name] = mod
    try:
        exec(compile(src, str(SOURCE), 'exec'), mod.__dict__)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return mod

mdl = load_variant()
Model = mdl.MDLGBTRSC

# ---- Experiment kernels ----
def save(rows,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp'); pd.DataFrame(rows).to_csv(tmp,index=False); tmp.replace(path)

def support(A,B):
    a=A.copy(); b=B.copy(); a.data[:]=1; b.data[:]=1
    return (a!=b).nnz==0

def scores(y,p):
    valid=y>=0
    return {'ARI':ari(y[valid],p[valid]),'NMI':nmi(y[valid],p[valid]),'ACC':mdl.clustering_accuracy(y[valid],p[valid]),'ARI_all':ari(y,p),'NMI_all':nmi(y,p),'returned_K':len(np.unique(p))}

def diagnostics(m):
    g=m.diagnostics_['sample_graph']; d=m.diagnostics_
    r={'regime':d['partition_mode'],'graph_mode':g['mode'],'c_rec':g['reciprocal_components'],'c_com':g['completed_components'],'c_selected':g['components'],'leaves':d['n_leaf_balls'],'depth':d['tree_depth'],'runtime_sec':d['runtime_sec'],'variance_floor':m.sigma2_floor_,'candidate_cuts':d['admissible_cut_count'],'full_split_evals':d['full_split_evals']}
    for group in ('iso','screening','parallel','perpendicular'):
        total,active=m.floor_counts.get(group,[0,0]); r.update({f'{group}_evaluated':total,f'{group}_floor_active':active,f'{group}_floor_rate':active/total if total else np.nan})
    return r

def repartition(m,scale,graph_mode='selected',global_only=False):
    m.scale_mode=scale; t=time.perf_counter()
    g=m._build_tree_regularized_graph(m._knn_order_)
    if graph_mode=='completed': g=m.completed_graph_
    p=mdl._deterministic_spectral_partition(g,m.n_clusters)[0] if global_only else m._partition_graph(g,m.n_clusters)
    return p,g.copy(),time.perf_counter()-t

def benchmark_case(name,X,y,experiment,include_direct_scales=False):
    k=len(np.unique(y[y>=0])); out=[]; predictions={}
    full=Model(k); p=full.fit_predict(X); base=full.graph_.copy(); rec=full.reciprocal_graph_.copy(); com=full.completed_graph_.copy(); d=diagnostics(full); regime=d['regime']; predictions['full']=p.copy()
    cache={}
    def cached(scale,graph_mode='selected',global_only=False):
        key=(scale,graph_mode,global_only)
        if key not in cache:
            q,g,elapsed=repartition(full,scale,graph_mode,global_only)
            details={'regime':'global_spectral' if global_only else full.diagnostics_['partition_mode'],
                     'same_selected_edges':support(base,g),
                     'same_reciprocal_edges':support(rec,full.reciprocal_graph_),
                     'same_completed_edges':support(com,full.completed_graph_),
                     'leaves':d['leaves'],'depth':d['depth'],'repartition_sec':elapsed,
                     'c_selected':int(connected_components(g,directed=False,return_labels=False))}
            cache[key]=(q,details)
        return cache[key]
    common={'dataset':name,'n':len(y),'d':X.shape[1],'K':k,'full_regime':regime}
    def row(exp,variant,pred,extra):
        predictions[variant]=pred.copy(); out.append({**common,'experiment':exp,'variant':variant,**scores(y,pred),'delta_ARI':scores(y,pred)['ARI']-scores(y,p)['ARI'],'delta_NMI':scores(y,pred)['NMI']-scores(y,p)['NMI'],'delta_ARI_all':ari(y,pred)-ari(y,p),'mutual_ARI':ari(p,pred),**extra})
    if experiment in ('all','variance'):
        row('variance','full',p,d)
        exact=Model(k,score_mode='exact'); q=exact.fit_predict(X)
        row('variance','exact',q,{**diagnostics(exact),'same_selected_edges':support(base,exact.graph_),'same_reciprocal_edges':support(rec,exact.reciprocal_graph_),'same_completed_edges':support(com,exact.completed_graph_),'leaf_mutual_ARI':ari(full.sample_to_ball_,exact.sample_to_ball_)})
    if experiment in ('all','scale'):
        row('scale','full',p,{**d,'same_selected_edges':True,'same_reciprocal_edges':True,'same_completed_edges':True})
        for variant in ('none','radius','dispersion'):
            if regime=='connected_components' and variant!='none' and not include_direct_scales: continue
            q,details=cached(variant)
            row('scale',variant,q,details)
    if experiment in ('all','ablation'):
        row('ablation','full',p,d)
        no_cont=Model(k,continuity=False); q=no_cont.fit_predict(X)
        row('ablation','without_continuity',q,{**diagnostics(no_cont),'same_selected_edges':support(base,no_cont.graph_), 'same_reciprocal_edges':support(rec,no_cont.reciprocal_graph_), 'same_completed_edges':support(com,no_cont.completed_graph_), 'leaf_mutual_ARI':ari(full.sample_to_ball_,no_cont.sample_to_ball_)})
        for variant,scale,gm,glob in [('without_leaf_scale','none','selected',False),('completed_only','additive','completed',False),('global_only','additive','selected',True),('completed_global','additive','completed',True)]:
            q,details=cached(scale,gm,glob)
            row('ablation',variant,q,details)
    return out,predictions

def summarize_benchmark(rows,out):
    if not rows: return
    df=pd.DataFrame(rows)
    fields=['ARI','NMI','ACC','ARI_all','NMI_all','delta_ARI_all','delta_ARI','delta_NMI','mutual_ARI','leaves','depth','runtime_sec','repartition_sec','iso_floor_rate','screening_floor_rate','parallel_floor_rate','perpendicular_floor_rate']
    metrics=[f for f in fields if f in df]; summaries=[]
    # Only common cases within each experimental comparison enter pooled means.
    for exp,sub in df.groupby('experiment'):
        variants=set(EXPECTED[exp])
        for regime,s in [('all',sub),('spectral_only',sub[sub.full_regime!='connected_components'])]+list(sub.groupby('full_regime')):
            required=variants
            common=s.groupby('dataset').variant.agg(set); names=common[common.apply(lambda v:required<=v)].index
            for variant,t in s[s.dataset.isin(names)].groupby('variant'):
                summaries.append({'experiment':exp,'variant':variant,'regime':regime,'n_datasets':t.dataset.nunique(),**{f:t[f].mean() for f in metrics}})
    save(summaries,out/'benchmark_summary.csv')
    summary=pd.DataFrame(summaries)
    for exp in EXPECTED:
        selected=summary[summary.experiment==exp] if not summary.empty else summary
        if not selected.empty: save(selected.to_dict('records'),out/f'{exp}_summary.csv')
        else: (out/f'{exp}_summary.csv').unlink(missing_ok=True)
    checks=[]
    for exp,sub in df.groupby('experiment'):
        for variant,t in sub[sub.variant!='full'].groupby('variant'):
            for field in ('same_selected_edges','same_reciprocal_edges','same_completed_edges'):
                if field not in t: continue
                values=t[field].dropna()
                if len(values):
                    yes=values.map(lambda x: str(x).strip().lower() in ('true','1','1.0'))
                    checks.append(dict(experiment=exp,variant=variant,check=field,tested=len(values),passed=int(yes.sum())))
            if variant in ('exact','none','radius','dispersion','without_continuity','without_leaf_scale'):
                values=t.loc[t.full_regime=='connected_components','mutual_ARI'].dropna()
                if len(values): checks.append(dict(experiment=exp,variant=variant,check='direct_labels_identical',tested=len(values),passed=int(np.isclose(values,1,rtol=0,atol=1e-12).sum())))
    save(checks,out/'topology_checks.csv')

def allocate(sizes,k,method):
    sizes=np.asarray(sizes,int)
    if method=='harmonic': return Model._allocate_component_budget(sizes,k)
    a=np.ones(len(sizes),int); ideal=k*sizes/sizes.sum()
    for _ in range(k-len(sizes)):
        score=-a.astype(float) if method=='uniform' else ideal-a
        score[a>=sizes]=-np.inf; a[np.argmax(score)]+=1
    return a

def controlled_graph(sizes,true_budget,seed):
    """Two prescribed components with planted weakly linked class blocks."""
    rng=np.random.default_rng(seed); rr=[]; cc=[]; ww=[]; labels=[]; comp=[]; offset=0; lab=0
    def edge(i,j,w): rr.extend([i,j]); cc.extend([j,i]); ww.extend([w,w])
    for t,(n,q) in enumerate(zip(sizes,true_budget)):
        blocks=np.array_split(np.arange(offset,offset+n),q); previous=None
        for block in blocks:
            labels.extend([lab]*len(block)); comp.extend([t]*len(block)); lab+=1
            # Ring plus random shortcuts avoids an artificial long-path bottleneck.
            pairs=set()
            for i,u in enumerate(block):
                for v in list(block[i+1:i+5])+list(rng.choice(block,size=min(4,len(block)),replace=False)):
                    if u!=v: pairs.add(tuple(sorted((int(u),int(v)))))
            for u,v in sorted(pairs): edge(u,v,float(rng.uniform(.8,1.0)))
            if previous is not None: edge(int(previous[-1]),int(block[0]),.025)
            previous=block
        offset+=n
    graph=coo_matrix((ww,(rr,cc)),shape=(offset,offset)).tocsr()
    c,cl=connected_components(graph,directed=False)
    assert c==2 and np.array_equal(cl,np.asarray(comp))
    return graph,np.asarray(labels),cl

def partition_fixed(graph,cl,a):
    pred=np.full(len(cl),-1,int); offset=0
    for t,q in enumerate(a):
        idx=np.flatnonzero(cl==t); p=mdl._deterministic_spectral_partition(graph[idx][:,idx],int(q))[0]
        pred[idx]=p+offset; offset+=int(q)
    return pred

def run_imbalance(out,repeats,n_total):
    rows=[]; errors=[]
    for scenario,true_budget in [('aligned',(3,1)),('equal',(2,2)),('reversed',(1,3))]:
        for ratio in [1,2,4,8,16,32]:
            small=round(n_total/(ratio+1)); sizes=[n_total-small,small]
            if min(sizes)<3: raise ValueError('Increase --imbalance-n')
            for seed in range(repeats):
                graph,y,cl=controlled_graph(sizes,true_budget,seed)
                for variant in ('harmonic','uniform','proportional','global','oracle'):
                    try:
                        t=time.perf_counter()
                        if variant=='global': a=None; p=mdl._deterministic_spectral_partition(graph,4)[0]
                        else:
                            a=np.asarray(true_budget) if variant=='oracle' else allocate(sizes,4,variant)
                            p=partition_fixed(graph,cl,a)
                        rows.append({'scenario':scenario,'ratio_requested':ratio,'ratio_actual':sizes[0]/sizes[1],'seed':seed,'n1':sizes[0],'n2':sizes[1],'true_K1':true_budget[0],'true_K2':true_budget[1],'variant':variant,'K1':a[0] if a is not None else np.nan,'K2':a[1] if a is not None else np.nan,'allocation_error':np.abs(a-true_budget).sum()/2 if a is not None else np.nan,**scores(y,p),'runtime_sec':time.perf_counter()-t})
                    except Exception as e: errors.append({'scenario':scenario,'ratio':ratio,'seed':seed,'variant':variant,'error':repr(e)})
            save(rows,out/'imbalance_details.csv'); save(errors,out/'imbalance_errors.csv')
    df=pd.DataFrame(rows)
    if len(df):
        summary=df.groupby(['scenario','ratio_requested','variant']).agg(repeats=('seed','count'),ARI_mean=('ARI','mean'),ARI_std=('ARI','std'),NMI_mean=('NMI','mean'),NMI_std=('NMI','std'),allocation_error_mean=('allocation_error','mean'),K1=('K1','first'),K2=('K2','first')).reset_index(); save(summary.to_dict('records'),out/'imbalance_summary.csv')
    print(f'Imbalance completed: {len(rows)} runs; {len(errors)} failures',flush=True)
    return not errors


# ---- Publication-style visualization ----
EXPECTED = {'variance': ('full','exact'), 'scale': ('full','none','radius','dispersion'),
            'ablation': ('full','without_continuity','without_leaf_scale','completed_only','global_only','completed_global')}
REGIMES = {'connected_components':'Direct', 'componentwise_spectral':'Component-wise','global_spectral':'Global'}
# Shared macaron system: pastel fills with printable outlines.
PALETTE = {'primary':'#9ECABB','primary_edge':'#3E7164',
           'blue':'#ABC4E3','blue_edge':'#506F99',
           'secondary':'#E9B4AC','secondary_edge':'#A35C54',
           'purple':'#C9BCE0','purple_edge':'#74608F',
           'neutral':'#CDD2DC','neutral_edge':'#687382',
           'ink':'#25282D','muted':'#41464D','grid':'#E8EBEF',
           'line':'#A5ADB7','paper':'#FFFFFF','gain':'#9ECABB','loss':'#E9B4AC'}

def paired(df, exp):
    sub = df[df.experiment == exp].copy()
    if sub.empty: return sub
    groups = sub.groupby('dataset').variant.agg(set)
    names = groups[groups.apply(lambda x: set(EXPECTED[exp]) <= x)].index
    return sub[sub.dataset.isin(names)]

def plot_all(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from matplotlib.ticker import MaxNLocator, FuncFormatter, LogLocator, NullFormatter
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    P=PALETTE
    from matplotlib import font_manager
    available = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ('Times New Roman','Liberation Serif','STIXGeneral','DejaVu Serif') if f in available), 'DejaVu Serif')
    plt.rcParams.update({'font.family':family,'font.size':9.5,
        'axes.labelsize':10,'axes.titlesize':10,'axes.titleweight':'normal',
        'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':9,
        'axes.linewidth':.65,'xtick.major.width':.6,'ytick.major.width':.6,
        'xtick.major.size':3,'ytick.major.size':3,'mathtext.fontset':'stix',
        'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
        'axes.edgecolor':P['muted'],'axes.labelcolor':P['ink'],'xtick.color':P['ink'],
        'ytick.color':P['ink'],'text.color':P['ink'],'legend.frameon':False,
        'figure.facecolor':'white','axes.facecolor':'white','pdf.fonttype':42,'ps.fonttype':42,
        'savefig.facecolor':'white','axes.unicode_minus':True})
    figdir=out/'Figures'; figdir.mkdir(parents=True,exist_ok=True)
    def savefig(fig,name):
        # Save new files first; don't remove previous valid figures if rendering fails.
        for ext in ('png','pdf'):
            temp=figdir/(name+'.tmp.'+ext)
            fig.savefig(temp,format=ext,dpi=600,bbox_inches='tight',pad_inches=.075)
            temp.replace(figdir/(name+'.'+ext))
        (figdir/(name+'.svg')).unlink(missing_ok=True)
        plt.close(fig)
    def grid(ax,axis='x'):
        ax.set_axisbelow(True); ax.grid(axis=axis,color=P['grid'],linewidth=.5)
    captions = {}
    def add_caption(name, text):
        captions[name] = text
    def legend(fig,handles,cols=2,y=.015):
        fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,y),ncol=cols,
                   fontsize=9,handlelength=1.9,columnspacing=1.35,labelspacing=.35)
    def outline(color):
        return next((P[key+'_edge'] for key in ('primary','blue','secondary','purple','neutral') if P[key]==color), P['muted'])
    def handle(color,label,marker='o',style='-',filled=True):
        return Line2D([0],[0],color=outline(color),marker=marker,ls=style,lw=1.25,ms=5.3,
                      mfc=color if filled else 'white',mec=outline(color),mew=.7,label=label)
    def metric_range(values,minimum_span=.025):
        z=np.asarray(values,float); lo=float(np.nanmin(z)); hi=float(np.nanmax(z)); span=max(hi-lo,minimum_span)
        mid=(hi+lo)/2
        return mid-.80*span,mid+.80*span
    def stripes(ax,n):
        ax.tick_params(axis='y',length=0)
    detail=out/'benchmark_details.csv'
    if detail.exists():
        df=pd.read_csv(detail)
        v=paired(df,'variance')
        if not v.empty:
            # 01: point positions use a labeled, nonzero-based axis, never truncated bars.
            panels=[('All datasets',v),('Spectral cases',v[v.full_regime!='connected_components'])]
            panels=[(label,t) for label,t in panels if not t.empty]
            fig,axes=plt.subplots(1,2,figsize=(6.7,2.40),sharey=True)
            y=np.arange(len(panels)); labels=[a for a,t in panels]
            for ax,metric in zip(axes,['ARI','NMI']):
                values=np.array([[t[t.variant==variant][metric].mean() for variant in ('full','exact')] for _,t in panels])
                stripes(ax,len(y)); grid(ax)
                for i,(a,b) in enumerate(values):
                    ax.plot([a,b],[i-.12,i+.12],color=P['line'],lw=1.5,zorder=2)
                    ax.scatter(a,i-.12,color=P['primary'],s=41,zorder=4,edgecolors=P['primary_edge'],linewidths=.75)
                    ax.scatter(b,i+.12,marker='D',color=P['blue'],s=36,zorder=4,edgecolors=P['blue_edge'],linewidths=.75)
                ax.set_xlim(*metric_range(values));ax.xaxis.set_major_locator(MaxNLocator(4)); ax.xaxis.set_major_formatter(FuncFormatter(lambda z,_:f'{z:.3f}'))
                ax.set_yticks(y,labels);ax.set_ylim(len(y)-.5,-.5);ax.set_xlabel(f'Mean {metric}')
                ax.tick_params(axis='y',pad=9)
            legend(fig,[handle(P['primary'],'Stabilized',style='None'),handle(P['blue'],'Constrained','D','None')],y=.005)
            fig.subplots_adjust(left=.19,right=.98,top=.96,bottom=.32,wspace=.23)
            add_caption('01_variance_scores', 'Mean ARI and NMI for the variance-stabilized score and the constrained Gaussian likelihood, evaluated on '+'; '.join(f'{a.lower()} (n = {t.dataset.nunique()})' for a,t in panels)+'. The points represent paired macro-averages, with a small vertical offset for visibility.')
            savefig(fig,'01_variance_scores')
            # 02: show meaningful paired changes, explicitly report exact ties.
            exact=v[v.variant=='exact'].copy(); exact=exact[np.isfinite(exact.delta_ARI)]
            change=exact[exact.delta_ARI.abs()>1e-12].sort_values('delta_ARI',ascending=False)
            tied=len(exact)-len(change); positive=int((change.delta_ARI>0).sum()); negative=int((change.delta_ARI<0).sum())
            if change.empty: change=exact.sort_values('dataset')
            fig,ax=plt.subplots(figsize=(5.45,max(2.15,.225*len(change)+.85)))
            if not change.empty:
                y=np.arange(len(change)); val=change.delta_ARI.to_numpy(); lo=min(0,val.min()); hi=max(0,val.max()); span=max(hi-lo,.005)
                stripes(ax,len(y));grid(ax);ax.axvline(0,color=P['neutral'],lw=.9,zorder=1)
                for i,x in enumerate(val):
                    col=P['gain'] if x>0 else P['loss']; ax.hlines(i,0,x,color=outline(col),lw=1.25,zorder=2); ax.scatter(x,i,color=col,s=28,zorder=3,edgecolors=outline(col),linewidths=.65)
                ax.set_yticks(y,change.dataset);ax.set_ylim(len(y)-.5,-.5);ax.set_xlim(lo-.28*span,hi+.28*span)
                ax.xaxis.set_major_locator(MaxNLocator(6));ax.tick_params(axis='y',pad=7)
            else:
                ax.set_xlim(-.01,.01);ax.set_yticks([])
            ax.set_xlabel(r'$\Delta$ARI')
            add_caption('02_variance_paired_changes',f'Paired ARI differences (constrained minus stabilized) across {len(exact)} datasets. {positive} improve, {negative} decrease, and {tied} remain unchanged. Zero differences are omitted when nonzero differences exist.')
            fig.subplots_adjust(left=.22,right=.96,top=.96,bottom=.48/fig.get_figheight())
            savefig(fig,'02_variance_paired_changes')
            # 03: horizontal bars retain a true zero baseline.
            full=v[v.variant=='full']; fields=['iso_floor_rate','screening_floor_rate','parallel_floor_rate','perpendicular_floor_rate']
            if all(f in full for f in fields):
                values=full[fields].mean().to_numpy()*100
                if np.isfinite(values).any():
                    fig,ax=plt.subplots(figsize=(4.65,2.25));y=np.arange(4);grid(ax)
                    ax.barh(y,values,height=.48,color=P['blue'],edgecolor=P['blue_edge'],linewidth=.65,zorder=2)
                    upper=max(1,np.nanmax(values));ax.set_xlim(0,upper*1.12);ax.set_yticks(y,['Isotropic','Screening','Parallel','Orthogonal']);ax.invert_yaxis();ax.set_xlabel('Variance-floor activation (%)');ax.tick_params(axis='y',pad=9)
                    add_caption('03_floor_activation',f'Macro-average frequency of variance-floor activation across {full.dataset.nunique()} datasets for the isotropic, screening, parallel, and orthogonal residual blocks. Counts include all evaluated residual blocks, including repeated candidate evaluations.')
                    ax.xaxis.set_major_locator(MaxNLocator(5));fig.subplots_adjust(left=.25,bottom=.23,right=.98,top=.96);savefig(fig,'03_floor_activation')
        s=paired(df,'scale');s=s[s.full_regime!='connected_components']
        if not s.empty:
            # 04: aligned metric panels with a common absolute score scale.
            order=['full','dispersion','radius','none']; labels=['Additive','Dispersion only','Radius only','No leaf scale']; colors=[P['primary'],P['blue'],P['secondary'],P['neutral']];markers=['o','D','s','^']
            means=s.groupby('variant')[['ARI','NMI']].mean().reindex(order); lo,hi=metric_range(means.to_numpy(),.08)
            fig,axes=plt.subplots(1,2,figsize=(6.7,2.65),sharey=True);y=np.arange(4)
            for ax,metric in zip(axes,['ARI','NMI']):
                vals=means[metric].to_numpy();stripes(ax,4);grid(ax);ax.axvline(vals[0],color=P['primary_edge'],lw=.8,ls=(0,(3,3)),alpha=.8)
                for i,(x,c,m) in enumerate(zip(vals,colors,markers)):
                    if not np.isfinite(x):continue
                    ax.scatter(x,i,marker=m,s=45 if i==0 else 36,color=c,edgecolors=outline(c),linewidths=.75,zorder=3)
                ax.set_xlim(lo,hi);ax.set_yticks(y,labels);ax.set_ylim(3.5,-.5);ax.set_xlabel(f'Mean {metric}');ax.xaxis.set_major_locator(MaxNLocator(5));ax.tick_params(axis='y',pad=7)
            add_caption('04_regional_scale',f'Mean ARI and NMI under four regional-scale constructions on {s.dataset.nunique()} datasets requiring spectral partitioning. All variants use the same leaf tree and neighborhood topology; dashed lines denote the additive-scale reference.')
            fig.subplots_adjust(left=.23,right=.98,top=.96,bottom=.18,wspace=.18);savefig(fig,'04_regional_scale')
        a=paired(df,'ablation')
        if not a.empty:
            # 05: annotated matrix; zero has a neutral background, sign is never hidden.
            order=list(EXPECTED['ablation'][1:]); names=['No continuity','No leaf scale','Completed only','Global only','Completed + global']
            mat=a.pivot_table(index='variant',columns='full_regime',values='delta_ARI',aggfunc='mean').reindex(index=order,columns=list(REGIMES));counts=a[a.variant=='full'].groupby('full_regime').dataset.nunique();vals=mat.to_numpy();finite=vals[np.isfinite(vals)];lim=max(np.max(np.abs(finite)) if finite.size else 0,.001)
            cmap=LinearSegmentedColormap.from_list('quiet_diverging',[P['loss'],'#F7E3DF','#FFFFFF','#E1F0EB',P['gain']]);cmap.set_bad('#EEF1F1');norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim)
            fig,ax=plt.subplots(figsize=(6.25,3.05));im=ax.pcolormesh(np.arange(4)-.5,np.arange(6)-.5,np.ma.masked_invalid(vals),cmap=cmap,norm=norm,edgecolors='white',linewidth=1.0,shading='flat');ax.set_ylim(4.5,-.5);ax.set_xlim(-.5,2.5)
            ax.set_xticks(range(3),list(REGIMES.values()));ax.xaxis.tick_top();ax.set_yticks(range(5),names);ax.tick_params(length=0,pad=9);[sp.set_visible(False) for sp in ax.spines.values()]
            for i in range(5):
                for j in range(3):
                    x=vals[i,j]; ax.text(j,i,'NA' if not np.isfinite(x) else ('0.0000' if abs(x)<.00005 else f'{x:+.4f}'),ha='center',va='center',fontsize=9.5,color=P['ink'])
            fig.subplots_adjust(left=.31,right=.98,top=.90,bottom=.25)
            cax=fig.add_axes([.46,.12,.38,.032]); cb=fig.colorbar(im,cax=cax,orientation='horizontal',ticks=[-lim,0,lim]);cb.ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:.2f}' if lim>=.05 else f'{x:.3f}'));cb.outline.set_visible(False);cb.solids.set_rasterized(False);cb.ax.tick_params(labelsize=9);cb.set_label(r'Mean $\Delta$ARI',fontsize=10,labelpad=3);add_caption('05_grouped_ablation','Mean ARI differences relative to the full model, grouped by its partition regime ('+', '.join(f'{label}: {counts.get(key,0)} datasets' for key,label in REGIMES.items())+'). Negative values indicate a decrease after ablation. NA denotes an unavailable group.');savefig(fig,'05_grouped_ablation')
            # 06: paired terminal-ball counts, grouped by dataset type.
            b=a[a.variant.isin(['full','without_continuity'])]
            pivot=b.pivot(index='dataset',columns='variant',values='leaves').dropna()
            pivot=pivot[(pivot>0).all(axis=1)]
            if not pivot.empty:
                from matplotlib.ticker import FixedLocator, NullLocator
                group_by_name={name:group for group,name,*_ in MANIFEST}
                groups=pivot.index.to_series().map(group_by_name)
                if groups.isna().any():
                    raise ValueError(f'Unrecognized datasets: {list(groups[groups.isna()].index)}')
                coordinates=pd.DataFrame({'dataset':pivot.index,'dataset_type':groups.map({'Real':'Real-world','Synthetic1':'Synthetic'}).to_numpy(),'full':pivot['full'].to_numpy(int),'without_continuity':pivot['without_continuity'].to_numpy(int)})
                coordinates['ratio']=coordinates.without_continuity/coordinates.full
                coordinates.to_csv(out/'tree_complexity_points.csv',index=False)
                counts=coordinates[['full','without_continuity']].to_numpy(float)
                xlo=max(.75,counts.min()/1.35); xhi=counts.max()*1.28
                log_lo,log_hi=np.log10([xlo,xhi])
                decades=[10.**e for e in range(int(np.floor(log_lo)),int(np.ceil(log_hi))+1) if xlo<=10.**e<=xhi]
                if len(decades)<3:
                    decades=sorted(set(decades+[m*10.**e for e in range(int(np.floor(log_lo))-1,int(np.ceil(log_hi))+1) for m in (2,5) if xlo<=m*10.**e<=xhi]))
                panels=[(label,coordinates[coordinates.dataset_type==label].sort_values(['ratio','dataset'],ascending=[False,True])) for label in ('Real-world','Synthetic')]
                panels=[(label,rows) for label,rows in panels if not rows.empty]
                max_n=max(len(rows) for _,rows in panels)
                width=7.15 if len(panels)==2 else 4.2
                height=max(2.85,1.25+.205*max_n)
                fig,axes=plt.subplots(1,len(panels),figsize=(width,height),squeeze=False,sharex=True)
                axes=axes.ravel()
                for ax,(label,rows) in zip(axes,panels):
                    n=len(rows); pos=np.arange(n,dtype=float)
                    v0=rows.full.to_numpy(); v1=rows.without_continuity.to_numpy()
                    ax.set_xscale('log');ax.set_xlim(xlo,xhi)
                    ax.set_ylim(n-.5,-.5);ax.set_axisbelow(True)
                    ax.xaxis.set_major_locator(FixedLocator(decades));ax.xaxis.set_minor_locator(NullLocator())
                    ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:,.0f}' if v>=1 else f'{v:g}'))
                    ax.grid(axis='x',color=P['grid'],lw=.55)
                    ax.hlines(pos,np.minimum(v0,v1),np.maximum(v0,v1),color='#B5BFC3',lw=1.15,zorder=2)
                    ax.scatter(v0,pos,s=28,marker='o',facecolor=P['primary'],edgecolor=P['primary_edge'],linewidth=.75,zorder=3)
                    ax.scatter(v1,pos,s=28,marker='D',facecolor=P['purple'],edgecolor=P['purple_edge'],linewidth=.75,zorder=4)
                    equal=v0==v1
                    if np.any(equal):
                        ax.scatter(v0[equal],pos[equal],s=45,marker='o',facecolor='none',edgecolor=P['primary_edge'],linewidth=.75,zorder=5)
                    ax.set_yticks(pos,rows.dataset.tolist());ax.tick_params(axis='y',length=0,pad=5)
                    ax.tick_params(axis='x',pad=4);ax.spines['left'].set_visible(False)
                    ax.set_title(label,loc='center',pad=8,fontsize=10)
                    ax.text(1.08,1.026,'Ratio',transform=ax.transAxes,ha='left',va='bottom',fontsize=9,clip_on=False)
                    for yi,r in zip(pos,rows.ratio):
                        ax.text(1.08,yi,f'{r:.1f}'+r'$\times$',transform=ax.get_yaxis_transform(),ha='left',va='center',fontsize=8.5,color=P['ink'],clip_on=False)
                if len(panels)==2:
                    fig.subplots_adjust(left=.135,right=.895,bottom=.58/height,top=1-.66/height,wspace=.67)
                else:
                    fig.subplots_adjust(left=.23,right=.82,bottom=.58/height,top=1-.66/height)
                fig.supxlabel('Terminal-ball count',fontsize=10,y=.045)
                legend_handles=[handle(P['primary'],'Full model','o','None'),handle(P['purple'],'No continuity','D','None')]
                fig.legend(handles=legend_handles,loc='upper center',bbox_to_anchor=(.5,1-.065/height),ncol=2,handlelength=1.1,columnspacing=2.2,handletextpad=.5,frameon=False,borderaxespad=0.)
                ratio=coordinates.ratio.to_numpy(); type_counts=', '.join(f'{len(rows)} {label.lower()}' for label,rows in panels)
                add_caption('06_tree_complexity',f'Paired terminal-ball counts with and without graph continuity regularization on {len(ratio)} datasets ({type_counts}). Each row corresponds to one dataset. Circles and diamonds denote the full model and the version without continuity, respectively. Both panels use a common logarithmic count scale. The ratio is the count without continuity divided by that of the full model; rows in each panel are ordered by decreasing ratio. The median paired ratio is {np.median(ratio):.2f}, and {int((ratio>1).sum())} datasets have more terminal balls without continuity.')
                savefig(fig,'06_tree_complexity')
            # 07: rank by disagreement, not a long empty [0, 1] axis.
            top=a[a.variant.isin(['without_continuity','without_leaf_scale'])];spec=top.pivot(index='dataset',columns='variant',values='mutual_ARI').reindex(columns=['without_continuity','without_leaf_scale']).dropna()
            if not spec.empty:
                loss=1-spec; changed=loss[loss.abs().max(axis=1)>1e-12].copy(); changed=changed.loc[changed.max(axis=1).sort_values(ascending=False).index];tie=len(loss)-len(changed)
                if changed.empty: changed=loss.sort_index()
                fig,ax=plt.subplots(figsize=(5.45,max(2.5,.225*len(changed)+1.15)))
                if not changed.empty:
                    y=np.arange(len(changed));stripes(ax,len(y));grid(ax);maxv=max(.01,float(changed.max().max()));minv=min(0,float(changed.min().min()))
                    for i,col in enumerate(changed.columns):
                        v=changed[col].to_numpy();ax.scatter(v,y+(-.12 if i==0 else .12),marker='s' if i==0 else 'D',color=P['purple'] if i==0 else P['neutral'],s=30,edgecolor=P['purple_edge'] if i==0 else P['neutral_edge'],linewidth=.7,zorder=3)
                    ax.set_yticks(y,changed.index);ax.set_ylim(len(y)-.5,-.5);ax.set_xlim(minv-.025*maxv,maxv*1.12);ax.xaxis.set_major_locator(MaxNLocator(6));ax.tick_params(axis='y',pad=7)
                else:
                    ax.set_yticks([]);ax.set_xlim(0,.01)
                ax.set_xlabel(r'Partition disagreement ($1-\mathrm{ARI}_{\mathrm{mutual}}$)')
                legend(fig,[handle(P['purple'],'No continuity','s','None'),handle(P['neutral'],'No leaf scale','D','None')],y=.01)
                add_caption('07_label_agreement',f'Partition disagreement, defined as one minus the mutual ARI between the full and ablated predictions, on {len(loss)} paired datasets. {tie} datasets are identical under both removals and are omitted when nonzero disagreements exist.')
                fig.subplots_adjust(left=.23,right=.97,top=.97,bottom=.76/fig.get_figheight());savefig(fig,'07_label_agreement')
    imb=out/'imbalance'/'imbalance_summary.csv'
    if imb.exists():
        df=pd.read_csv(imb); primary_n=int(df.n_total.iloc[0]) if 'n_total' in df and len(df) else None; order=['harmonic','uniform','proportional','global','oracle'];names={'harmonic':'Harmonic','uniform':'Uniform','proportional':'Proportional','global':'Global','oracle':'Oracle'}
        styles={'harmonic':(P['primary'],'o','-',True),'uniform':(P['secondary'],'s','--',False),'proportional':(P['blue'],'D',':',False),'global':(P['purple'],'^','-.',False),'oracle':(P['neutral'],'x','--',False)}
        scen=[('aligned','Aligned','(3, 1)'),('equal','Equal','(2, 2)'),('reversed','Reversed','(1, 3)')]
        for metric,label,filename in [('ARI_mean','ARI','08_imbalance_ari'),('allocation_error_mean','Allocation error','09_imbalance_budget')]:
            # Group only curves that agree in every plotted scenario and at every ratio.
            # For ARI also require identical standard deviations when available.
            columns=[metric]+(['ARI_std'] if metric=='ARI_mean' and 'ARI_std' in df else [])
            curves={v:df[df.variant==v].set_index(['scenario','ratio_requested'])[columns].sort_index().dropna(subset=[metric]) for v in order}
            groups=[]
            for variant in order:
                t=curves[variant]
                if t.empty:continue
                for g in groups:
                    ref=curves[g[0]]
                    if t.index.equals(ref.index) and np.allclose(t.to_numpy(),ref.to_numpy(),rtol=0,atol=1e-12,equal_nan=True):g.append(variant);break
                else:groups.append([variant])
            if not groups:continue
            fig,axes=plt.subplots(1,3,figsize=(7.05,3.05),sharey=True);handles=[]
            for g in groups:
                col,m,ls,filled=styles[g[0]];handles.append(handle(col,' / '.join(names[z] for z in g),m,ls,filled))
            for ax,(key,title,budget) in zip(axes,scen):
                grid(ax,'y');ax.spines['left'].set_visible(True)
                for g in reversed(groups):
                    variant=g[0];col,m,ls,filled=styles[variant];t=df[(df.scenario==key)&(df.variant==variant)].sort_values('ratio_requested').dropna(subset=[metric])
                    if t.empty:continue
                    x=t.ratio_requested.to_numpy(float);y=t[metric].to_numpy(float)
                    ax.plot(x,y,color=outline(col),marker=m,linestyle=ls,lw=1.45 if variant=='harmonic' else 1.1,ms=4.7,mfc=col if filled else 'white',mec=outline(col),mew=.75,zorder=5 if variant=='harmonic' else 3)
                    if metric=='ARI_mean' and 'ARI_std' in t:
                        sd=t.ARI_std.fillna(0).to_numpy(float)
                        if np.any(sd>0):ax.fill_between(x,np.maximum(-1,y-sd),np.minimum(1,y+sd),color=col,alpha=.24,lw=0,zorder=1)
                ax.set_xscale('log',base=2);ax.set_xticks([1,2,4,8,16,32],['1','2','4','8','16','32']);ax.set_xlim(.88,36.5);ax.set_title(f'({chr(97+list(axes).index(ax))}) {title}',pad=6);ax.tick_params(axis='y',length=3)
                if metric=='ARI_mean':ax.set_ylim(min(0,df[metric].min()-.04),1.055);ax.set_yticks(np.linspace(0,1,6)) if df[metric].min()>=0 else ax.yaxis.set_major_locator(MaxNLocator(5))
                else:ax.set_ylim(-.10,max(2,df[metric].max())+.16);ax.yaxis.set_major_locator(MaxNLocator(integer=True))
            axes[0].set_ylabel(label);fig.supxlabel('Component size ratio',y=.175,fontsize=10)
            legend(fig,handles,cols=min(len(handles),4),y=.008)
            fig.subplots_adjust(left=.095,right=.985,top=.89,bottom=.31,wspace=.18)
            desc = 'Mean ARI (shading indicates one standard deviation, where nonzero)' if metric=='ARI_mean' else 'Mean cluster-budget allocation error (half the L1 distance to the true component-wise budget)'
            add_caption(filename,desc+' on controlled fixed weighted graphs with two connected components and four clusters. Aligned, equal, and reversed scenarios have true budgets (3, 1), (2, 2), and (1, 3), respectively. Identical plotted curves are grouped in the legend. '+('The global strategy has no explicit budget and is excluded from this figure.' if metric!='ARI_mean' else 'The oracle uses the true budget as a diagnostic reference.'))
            savefig(fig,filename)

        # Paper figure: a single 2 x 3 panel links ARI to the budget error.
        # Merge strategies only if all available plotted values coincide in BOTH rows.
        metrics = ['ARI_mean', 'allocation_error_mean']
        needed = set(metrics + ['scenario','ratio_requested','variant'])
        if needed <= set(df.columns) and not df.empty:
            cols = metrics + (['ARI_std'] if 'ARI_std' in df else [])
            curves = {v: df[df.variant==v].set_index(['scenario','ratio_requested'])[cols].sort_index() for v in order}
            combined_groups = []
            for variant in order:
                t = curves[variant]
                if t.empty or not t[metrics].notna().any().any(): continue
                for group in combined_groups:
                    ref = curves[group[0]]
                    if t.index.equals(ref.index) and np.allclose(t.to_numpy(float),ref.to_numpy(float),rtol=0,atol=1e-12,equal_nan=True):
                        group.append(variant); break
                else: combined_groups.append([variant])
            if combined_groups:
                fig,axes=plt.subplots(2,3,figsize=(7.05,4.65),sharex=True,sharey='row')
                handles=[]
                for group in combined_groups:
                    col,m,ls,filled=styles[group[0]]
                    handles.append(handle(col,' / '.join(names[z] for z in group),m,ls,filled))
                for i,(metric,label) in enumerate(zip(metrics,['ARI','Allocation error'])):
                    for j,(key,title,budget) in enumerate(scen):
                        ax=axes[i,j]; grid(ax,'y'); ax.spines['left'].set_visible(True)
                        for group in reversed(combined_groups):
                            variant=group[0]; col,m,ls,filled=styles[variant]
                            t=df[(df.scenario==key)&(df.variant==variant)].sort_values('ratio_requested').dropna(subset=[metric])
                            if t.empty: continue
                            x=t.ratio_requested.to_numpy(float); y=t[metric].to_numpy(float)
                            ax.plot(x,y,color=outline(col),marker=m,linestyle=ls,lw=1.45 if variant=='harmonic' else 1.1,ms=4.4,mfc=col if filled else 'white',mec=outline(col),mew=.75,zorder=5 if variant=='harmonic' else 3)
                            if i==0 and 'ARI_std' in t:
                                sd=t.ARI_std.fillna(0).to_numpy(float)
                                if np.any(sd>0): ax.fill_between(x,np.maximum(-1,y-sd),np.minimum(1,y+sd),color=col,alpha=.20,lw=0,zorder=1)
                        ax.set_xscale('log',base=2); ax.set_xticks([1,2,4,8,16,32],['1','2','4','8','16','32']); ax.set_xlim(.88,36.5)
                        ax.set_title(f'({chr(97+i*3+j)})'+(' '+title if i==0 else ''),loc='left',pad=5)
                        if i==0:
                            lower=min(0,float(df[metric].min())-.04); ax.set_ylim(lower,1.055)
                            if lower==0: ax.set_yticks(np.linspace(0,1,6))
                            else: ax.yaxis.set_major_locator(MaxNLocator(5))
                        else:
                            ax.set_ylim(-.10,max(2,float(df[metric].max()))+.16); ax.yaxis.set_major_locator(MaxNLocator(integer=True))
                        ax.tick_params(axis='y',length=3)
                    axes[i,0].set_ylabel(label)
                fig.supxlabel('Component size ratio',y=.139,fontsize=10)
                legend(fig,handles,cols=len(handles) if len(handles)<=4 else 3,y=.012)
                fig.subplots_adjust(left=.10,right=.987,top=.93,bottom=.225,wspace=.21,hspace=.39)
                add_caption('10_imbalance_combined', 'Component allocation under imbalance on controlled fixed weighted graphs with two connected components and four clusters. Columns correspond to aligned, equal, and reversed true budgets (3, 1), (2, 2), and (1, 3), respectively. (a)--(c) Mean ARI; shading denotes one standard deviation where nonzero. (d)--(f) Mean allocation error, measured as half the L1 distance between the assigned and true budgets. The global strategy has no explicit budget and is omitted from the bottom row. The oracle uses the true budget as a diagnostic reference. Strategies with identical values across both rows are grouped in the legend.')
                savefig(fig,'10_imbalance_combined')
    if imb.exists() and primary_n is not None:
        for name in ('08_imbalance_ari','09_imbalance_budget','10_imbalance_combined'):
            if name in captions:
                counts=sorted(set(df.repeats.astype(int)))
                captions[name]+=f' Each graph contains {primary_n} vertices.'+(f' Each condition uses {counts[0]} graph realizations.' if len(counts)==1 else '')
    multi=out/'imbalance'/'imbalance_multiscale_summary.csv'
    if multi.exists():
        md=pd.read_csv(multi); sizes=sorted(md.n_total.unique())
        if len(sizes)>1:
            fig,axes=plt.subplots(2,3,figsize=(7.05,4.65),sharex=True,sharey='row')
            styles_n=[('o','-'),('s','--'),('D',':'),('^','-.')];handles=[]
            for i,n in enumerate(sizes):
                m,ls=styles_n[i%len(styles_n)];handles.append(handle(P['primary'],f'$N={int(n)}$',m,ls,i==0))
            for j,(scenario,title) in enumerate([('aligned','Aligned'),('equal','Equal'),('reversed','Reversed')]):
                for i,(metric,label) in enumerate([('ARI_mean','ARI'),('allocation_error_mean','Allocation error')]):
                    ax=axes[i,j];grid(ax,'y');ax.spines['left'].set_visible(True)
                    for ii,n in enumerate(sizes):
                        t=md[(md.n_total==n)&(md.scenario==scenario)&(md.variant=='harmonic')].sort_values('ratio_requested')
                        m,ls=styles_n[ii%len(styles_n)]
                        ax.plot(t.ratio_requested,t[metric],color=P['primary_edge'],marker=m,ls=ls,lw=1.2,ms=4.4,mfc=P['primary'] if ii==0 else 'white',mec=P['primary_edge'],mew=.75)
                    ax.set_xscale('log',base=2);ax.set_xticks([1,2,4,8,16,32],['1','2','4','8','16','32']);ax.set_xlim(.88,36.5)
                    ax.set_title(f'({chr(97+i*3+j)})'+(' '+title if i==0 else ''),loc='left',pad=5)
                    if i==0:
                        lo=min(0,float(md.loc[md.variant=='harmonic',metric].min())-.04);ax.set_ylim(lo,1.055);ax.yaxis.set_major_locator(MaxNLocator(5))
                    else:ax.set_ylim(-.10,2.16);ax.set_yticks([0,1,2])
                axes[0,0].set_ylabel('ARI');axes[1,0].set_ylabel('Allocation error')
            fig.supxlabel('Component size ratio',y=.139,fontsize=10);legend(fig,handles,cols=min(len(handles),4),y=.012)
            fig.subplots_adjust(left=.10,right=.987,top=.93,bottom=.225,wspace=.21,hspace=.39)
            add_caption('11_imbalance_multiscale','Sample-size robustness of harmonic cluster-budget allocation on controlled weighted graphs with '+', '.join(str(int(n)) for n in sizes)+' vertices. Columns show aligned, equal, and reversed true budgets. (a)--(c) Mean ARI; (d)--(f) mean budget allocation error. Overlapping curves indicate coincident results. Exact values and standard deviations are supplied in the CSV. The horizontal axis uses requested ratios; actual ratios may differ due to integer rounding.'+ (f' Each condition uses {int(md.repeats.iloc[0])} graph realizations.' if md.repeats.nunique()==1 else ' The number of graph realizations varies across conditions.'))
            savefig(fig,'11_imbalance_multiscale')
    if '11_imbalance_multiscale' not in captions:
        for ext in ('png','pdf'):(figdir/('11_imbalance_multiscale.'+ext)).unlink(missing_ok=True)
    # Keep explanatory prose outside the plots; captions reflect the actual plotted subset.
    (figdir/'captions.tex').write_text(''.join('% '+name+'\n\\caption{'+text+'}\n\n' for name,text in sorted(captions.items())),encoding='utf-8')
    export_paper(out,captions)
    print(f'Figures: {figdir}',flush=True)


# ---- Curated manuscript output (three figures, two tables, two appendix figures) ----
def export_paper(out,captions):
    import shutil
    paper=out/'Paper'; main_fig=paper/'Main'/'Figures'; appendix_fig=paper/'Appendix'/'Figures'; tables=paper/'Main'/'Tables'
    for folder in (main_fig,appendix_fig,tables): folder.mkdir(parents=True,exist_ok=True)
    selected={main_fig:['05_grouped_ablation','06_tree_complexity','10_imbalance_combined'],
              appendix_fig:['02_variance_paired_changes','07_label_agreement','11_imbalance_multiscale']}
    for folder,keys in selected.items():
        text=[]
        for name in keys:
            if name not in captions:
                # Remove only known generated assets, not other user files.
                for ext in ('png','pdf'): (folder/(name+'.'+ext)).unlink(missing_ok=True)
                continue
            for ext in ('png','pdf'): shutil.copy2(out/'Figures'/(name+'.'+ext),folder/(name+'.'+ext))
            text.append('% '+name+'\n\\caption{'+captions[name]+'}\n')
        (folder/'captions.tex').write_text('\n'.join(text),encoding='utf-8')
    for name in ('table_description_scores','table_regional_scales'):
        for ext in ('tex','csv'): (tables/(name+'.'+ext)).unlink(missing_ok=True)
    detail=out/'benchmark_details.csv'
    if not detail.exists(): return
    df=pd.read_csv(detail)
    # Require complete paired variants and finite primary metrics in every comparison.
    def valid(exp):
        t=paired(df,exp)
        if t.empty: return t
        good=t.groupby('dataset')[['ARI','NMI']].apply(lambda z: len(z)==len(EXPECTED[exp]) and np.isfinite(z.to_numpy(float)).all())
        return t[t.dataset.isin(good[good].index)]
    def write_table(name,caption,label,columns,header,body,records):
        tex='\n'.join([r'\begin{table}[t]',r'\centering',r'\small',r'\setlength{\tabcolsep}{4pt}',r'\caption{'+caption+'}',r'\label{'+label+'}',r'\begin{tabular}{'+columns+'}',r'\toprule',*header,r'\midrule',*body,r'\bottomrule',r'\end{tabular}',r'\end{table}',''])
        (tables/(name+'.tex')).write_text(tex,encoding='utf-8')
        save(records,tables/(name+'.csv'))
    def fmt(x,digits=4,bold=False):
        if not np.isfinite(x): return '--'
        s=f'{x:.{digits}f}'; return r'\textbf{'+s+'}' if bold else s
    def mean(t,field): return float(t[field].mean()) if field in t and not t.empty else np.nan
    # Table 1: comparison of data-fit scores and structural diagnostics.
    v=valid('variance')
    if not v.empty:
        spec=v[v.full_regime!='connected_components']; groups=[('all',v),('spectral',spec)]
        n=v.dataset.nunique(); ns=spec.dataset.nunique()
        measures=[('ARI','ARI',4,1),('NMI','NMI',4,1),('Terminal balls','leaves',2,1),('Tree depth','depth',2,1),('Isotropic activation (\\%)','iso_floor_rate',2,100),('Screening activation (\\%)','screening_floor_rate',2,100),('Parallel activation (\\%)','parallel_floor_rate',2,100),('Orthogonal activation (\\%)','perpendicular_floor_rate',2,100)]
        body=[]; records=[]
        for label,field,digits,scale in measures:
            if field=='iso_floor_rate': body.append(r'\midrule')
            cells=[]
            for scope,t in groups:
                vals=[mean(t[t.variant==x],field)*scale for x in ('full','exact')]
                for variant,value in zip(('full','exact'),vals):
                    records.append({'scope':scope,'n_datasets':t.dataset.nunique(),'variant':variant,'measure':field,'value':value,'unit':'percent' if scale==100 else 'native'})
                    cells.append(fmt(value,digits,field in ('ARI','NMI') and np.isfinite(vals).all() and f'{value:.{digits}f}'==f'{max(vals):.{digits}f}'))
            body.append(label+' & '+' & '.join(cells)+r' \\')
        header=[r'Measure & \multicolumn{2}{c}{All ('+str(n)+r')} & \multicolumn{2}{c}{Spectral ('+str(ns)+r')} \\',r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}',r' & Stabilized & Constrained & Stabilized & Constrained \\']
        write_table('table_description_scores',f'Comparison of the variance-stabilized score and constrained Gaussian likelihood on {n} paired datasets, including {ns} spectral cases. All values are dataset-level macro-averages. Activation percentages count evaluated residual blocks, including repeated candidate evaluations; undefined rates are excluded from their respective means. Bold indicates the higher mean ARI or NMI at the displayed precision.','tab:variance_score_comparison','lrrrr',header,body,records)
    # Table 2: spectral-only regional-scale comparison, split by graph regime.
    s=valid('scale');s=s[s.full_regime!='connected_components']
    if not s.empty:
        groups=[('componentwise',s[s.full_regime=='componentwise_spectral']),('global',s[s.full_regime=='global_spectral']),('spectral',s)]
        sizes=[t.dataset.nunique() for _,t in groups]
        variants=[('full','Additive'),('dispersion','Dispersion only'),('radius','Radius only'),('none','No leaf scale')]
        body=[];records=[]
        for variant,label in variants:
            cells=[]
            for scope,t in groups:
                for metric in ('ARI','NMI'):
                    value=mean(t[t.variant==variant],metric); values=[mean(t[t.variant==x],metric) for x,_ in variants]
                    records.append({'scope':scope,'n_datasets':t.dataset.nunique(),'variant':variant,'metric':metric,'value':value})
                    cells.append(fmt(value,4,np.isfinite(values).all() and f'{value:.4f}'==f'{max(values):.4f}'))
            body.append(label+' & '+' & '.join(cells)+r' \\')
        header=[r'Regional scale & \multicolumn{2}{c}{Component-wise ('+str(sizes[0])+r')} & \multicolumn{2}{c}{Global ('+str(sizes[1])+r')} & \multicolumn{2}{c}{Spectral ('+str(sizes[2])+r')} \\',r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}',r' & ARI & NMI & ARI & NMI & ARI & NMI \\']
        write_table('table_regional_scales',f'Comparison of regional-scale formulations on {sizes[2]} paired datasets requiring spectral partitioning. The same granular-ball tree and neighborhood topology are used for all variants. Direct connected-component assignments are excluded. Bold indicates the highest mean at the displayed precision.','tab:regional_scale_comparison','lrrrrrr',header,body,records)
    (paper/'README.txt').write_text('Main/Figures: three manuscript figures (only available comparisons).\nMain/Tables: two booktabs LaTeX tables and machine-readable CSVs.\nAppendix/Figures: supplementary diagnostics and sample-size robustness (when available).\nAll diagnostics remain in ../Figures and the raw CSVs.\nCaptions report the actual number of paired datasets; do not describe partial results as the full 38-dataset benchmark.\n',encoding='utf-8')
    print(f'Manuscript assets: {paper}',flush=True)

# ---- Run management: isolated dataset subprocesses, safe resume, paired outputs ----
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def write_json(path,data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2,default=str),encoding='utf-8');temp.replace(path)

LEGACY_JOURNAL_RUNNER = '05e2c1de68b60a0322b6e08986dd7122c664321d75170a83f81b9407730b0b20'

LEGACY_PAPER_RUNNER = 'bc6e3f4f768a618c65d8878c80061a341c56ed6aee1c018912ecbbf1e8e1d816'
LEGACY_FINAL_RUNNER = '1c9789b936382e53bd9b90f4592229f2db016d57ca3feee1d535a566e3dd5e75'
LEGACY_GROUPED_RUNNER = 'f275faf52cab04b39d7cd25a8d5069307658f060e8484ef1ff9c47a8d0c3e815'
LEGACY_COMPACT_RUNNER = 'fabb4c25c26b660a579fd2a750599d2d4a6074dea5d4798b7ab8d38cbe8dfbc8'
LEGACY_PAIRED_RUNNER = 'acbb5070773096fe8949d0b442a6163664add9e7054ce7675d8ca6476c736f46'
# Both exact Multiscale hashes verified against distributed source and the user's metadata.
LEGACY_MULTISCALE_RUNNER = '3d69d7b5af5ae4156039dca8175b22dd2fb03c4074fe0772be57261003d2dce1'
LEGACY_MULTISCALE_WORKERS8 = 'e4fc70cf601d875b22173782feb81ff34860263edb060cc4a5e06c0ece122c1f'
LEGACY_RUNNERS = (LEGACY_MULTISCALE_RUNNER, LEGACY_MULTISCALE_WORKERS8, LEGACY_PAIRED_RUNNER, LEGACY_COMPACT_RUNNER, LEGACY_GROUPED_RUNNER, LEGACY_FINAL_RUNNER, LEGACY_PAPER_RUNNER, LEGACY_JOURNAL_RUNNER)

def legacy_compatible():
    # The two Multiscale hashes are exact originals; their numerical kernels are preserved.
    # Do not accept undocumented runner hashes or ignore dependency/data mismatches.
    return sha(SOURCE)=='ccd511dd6b98eecd2fe1c31281e227af1874d31500fdcc44cd7b2b82d38f8be0'


def complete_case(dest, expected, signature):
    try:
        marker=json.loads((dest/'complete.json').read_text())
        if marker['signature']!=signature: return False
        d=pd.read_csv(dest/'benchmark_details.csv'); seen=d.groupby('experiment').variant.agg(set).to_dict()
        if not (all(seen.get(e)==set(EXPECTED[e]) for e in expected) and len(d)==sum(len(EXPECTED[e]) for e in expected)==marker['rows']): return False
        if d.duplicated(['experiment','variant']).any() or d.dataset.nunique()!=1 or d.dataset.iloc[0]!=dest.name or not np.isfinite(d[['ARI','NMI','ACC']].to_numpy()).all() or not (d.returned_K==d.K).all(): return False
        with np.load(dest/'predictions.npz',allow_pickle=False) as z:
            n=int(d.n.iloc[0]); truth=z['truth']
            if truth.shape!=(n,): return False
            for v in set(d.variant):
                q=z[v]
                if q.shape!=(n,) or not np.issubdtype(q.dtype,np.integer) or len(np.unique(q))!=int(d.K.iloc[0]): return False
        return True
    except (OSError,ValueError,KeyError,TypeError,EOFError): return False


def signature_for(code_sig,**extra):
    return hashlib.sha256(json.dumps({**code_sig,**extra},sort_keys=True).encode()).hexdigest()


def legacy_case_signature(dest,expected,code_sig,digest,experiment):
    if legacy_compatible():
        for runner in LEGACY_RUNNERS:
            sig=signature_for({**code_sig,'runner':runner},data=digest,experiment=experiment)
            if complete_case(dest,expected,sig):return sig
    return None


def case_run(args):
    import robust_runtime as rt
    return rt.stage_run(sys.modules[__name__],args)


def cache_audit(args,code_sig):
    # Audit using recorded original versions without importing an incompatible cache into a new run.
    meta=args.out/'imported_run_metadata.json'
    if not meta.exists():meta=args.out/'run_metadata.json'
    recorded=json.loads(meta.read_text())['versions'] if meta.exists() else code_sig
    latest_path=args.out/'run_metadata.json'
    latest=json.loads(latest_path.read_text())['versions'] if latest_path.exists() else recorded
    signatures=[recorded,latest]
    print('Recorded environment:',recorded,flush=True)
    print('Current environment:',code_sig,flush=True)
    differences=[key for key in ('source','numpy','scipy','sklearn','python','threads') if recorded.get(key)!=code_sig.get(key)]
    print('Environment mismatch:',differences or 'none',flush=True)
    rows=[]
    for entry in MANIFEST:
        name=entry[1];dest=args.out/'cases'/'all'/name
        try:
            X,y,path=load_dataset(args.data_root,entry);digest=sha(path)
            valid=any(complete_case(dest,list(EXPECTED),signature_for(v,data=digest,experiment='all')) or bool(legacy_case_signature(dest,list(EXPECTED),v,digest,'all')) for v in signatures)
            if valid:
                with np.load(dest/'predictions.npz',allow_pickle=False) as z:valid=np.array_equal(z['truth'],y)
            state='verified' if valid else ('invalid' if (dest/'complete.json').exists() else 'pending')
        except Exception as e:state=f'invalid: {e}'
        rows.append((name,state));print(f'{name}: {state}',flush=True)
    print(f'Benchmark verified: {sum(s=="verified" for _,s in rows)}/{len(rows)}',flush=True)
    count=0
    for n in args.imbalance_n:
        dest=args.out/'imbalance'/f'N_{n}'
        try:
            marker=json.loads((dest/'complete.json').read_text()); d=pd.read_csv(dest/'imbalance_details.csv');q=pd.read_csv(dest/'imbalance_summary.csv')
            allowed={signature_for(v,repeats=args.repeats,n=n) for v in signatures} | {signature_for({**v,'runner':r},repeats=args.repeats,n=n) for v in signatures for r in LEGACY_RUNNERS}
            valid=(marker['signature'] in allowed and len(d)==90*args.repeats and len(q)==90 and not d.duplicated(['scenario','ratio_requested','seed','variant']).any() and ((d.n1+d.n2)==n).all() and (q.repeats==args.repeats).all())
        except (OSError,ValueError,KeyError):valid=False
        print(f'Imbalance N={n}: {"verified" if valid else "not verified"}',flush=True)
        count+=int(valid)
    print(f'Imbalance verified: {count}/{len(args.imbalance_n)}',flush=True)
    if differences:print('Audit uses recorded environment; resume requires the original environment or a separate fresh output directory.',flush=True)
    return int(any(s.startswith('invalid') for _,s in rows) or count!=len(args.imbalance_n))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,default=DEFAULT_ROOT);p.add_argument('--out',type=Path,default=DEFAULT_OUT)
    p.add_argument('--experiment',choices=['all','benchmark','variance','scale','ablation','imbalance'],default='all')
    p.add_argument('--workers',type=int,default=DEFAULT_WORKERS);p.add_argument('--timeout',type=int,default=DEFAULT_TIMEOUT)
    p.add_argument('--datasets',nargs='+',help='Exact manuscript dataset names; default all 38')
    p.add_argument('--repeats',type=int,default=DEFAULT_REPEATS);p.add_argument('--imbalance-n',type=int,nargs="+",default=list(DEFAULT_IMBALANCE_SIZES),help="Controlled graph sizes (default: 384 768 1536)")
    p.add_argument('--restart',action='store_true',help='Recompute completed cases; default resume')
    p.add_argument('--resume',action='store_true',help='Explicit resume (already default)')
    p.add_argument('--plot-only',action='store_true',help='Redraw figures from existing CSVs in --out')
    p.add_argument('--inventory-only',action='store_true',help='Validate datasets without fitting')
    p.add_argument('--no-plots',action='store_true');p.add_argument('--case',help=argparse.SUPPRESS);p.add_argument('--signature',help=argparse.SUPPRESS)
    p.add_argument('--stage',help=argparse.SUPPRESS);p.add_argument('--heartbeat',type=int,default=DEFAULT_HEARTBEAT,help='Seconds between progress reports')
    p.add_argument('--cache-audit',action='store_true',help='Read-only validation of saved signatures against recorded environment')
    args=p.parse_args();args.out=args.out.resolve();args.data_root=args.data_root.resolve()
    if args.workers<1 or args.timeout<1 or args.heartbeat<1 or args.repeats<1 or any(n<100 for n in args.imbalance_n) or len(set(args.imbalance_n))!=len(args.imbalance_n): p.error('Invalid workers, timeout, repeats or imbalance-n (unique sizes, minimum 100).')
    if args.case: return case_run(args)
    import robust_runtime as rt
    requested_experiment=args.experiment
    if args.experiment=='benchmark':args.experiment='all'
    # Focused runs never overwrite the full benchmark summary.
    if args.experiment in ('variance','scale','ablation') and not args.plot_only and not args.cache_audit:
        args.out=args.out/'Focused'/args.experiment
    args.out.mkdir(parents=True,exist_ok=True)
    if args.plot_only:
        if not ((args.out/'benchmark_details.csv').exists() or (args.out/'imbalance'/'imbalance_summary.csv').exists()): p.error('No result CSVs found in --out')
        plot_all(args.out);return 0
    selected={e[1] for e in MANIFEST if not args.datasets or e[1] in args.datasets}
    if args.datasets and set(args.datasets)-selected:p.error(f'Unknown dataset names: {set(args.datasets)-selected}')
    expected=list(EXPECTED) if args.experiment=='all' else [args.experiment]
    runner_digest=hashlib.sha256((sha(__file__)+sha(Path(__file__).with_name('robust_runtime.py'))).encode()).hexdigest()
    code_sig={'source':sha(SOURCE),'runner':runner_digest,'numpy':np.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'python':platform.python_version(),'threads':os.environ['OPENBLAS_NUM_THREADS']}
    if args.cache_audit:return cache_audit(args,code_sig)
    # A changed environment must not silently invalidate and replace published results.
    meta=args.out/'run_metadata.json';original_meta=args.out/'imported_run_metadata.json'
    if meta.exists() and not args.inventory_only:
        old=json.loads(meta.read_text());previous=old.get('versions',{})
        changes=[key for key in ('source','numpy','scipy','sklearn','python','threads') if previous.get(key)!=code_sig.get(key)]
        if changes and (any(args.out.glob('cases/**/complete.json')) or any(args.out.glob('cases/**/stages/*.npz')) or any(args.out.glob('imbalance/**/complete.json'))):
            p.error(f'Existing cache environment differs: {changes}. Restore original versions/MDL_THREADS or use a new --out. No results changed.')
        if not original_meta.exists() and previous.get('runner') in LEGACY_RUNNERS:
            import shutil;shutil.copy2(meta,original_meta)
    # Protect complete controlled experiments from accidental protocol changes.
    if requested_experiment in ('all','imbalance') and not args.inventory_only:
        protocol_path=args.out/'imbalance'/'imbalance_protocol.json'
        if protocol_path.exists() and any(args.out.glob('imbalance/**/complete.json')):
            protocol=json.loads(protocol_path.read_text())
            if protocol.get('sample_sizes')!=sorted(args.imbalance_n) or protocol.get('seeds')!=list(range(args.repeats)):
                p.error('Controlled experiment protocol differs; use a new --out for custom sizes/repeats.')
    ok=True
    if args.experiment!='imbalance' or args.inventory_only:
        inv=[];tasks=[];status={};cases=args.out/'cases'/args.experiment;conflicts=[];migrations=[]
        previous_status={}
        try:previous_status=pd.read_csv(args.out/'completion_manifest.csv').set_index('dataset').to_dict('index')
        except (OSError,ValueError,KeyError):pass
        for entry in MANIFEST:
            name=entry[1]
            try:
                X,y,path=load_dataset(args.data_root,entry);digest=sha(path)
                inv.append(dict(dataset=name,folder=entry[0],n=len(y),d=X.shape[1],K=len(np.unique(y[y>=0])),n_noise=int(sum(y<0)),file=str(path),sha256=digest,status='validated'))
                if args.inventory_only:continue
                sig=signature_for(code_sig,data=digest,experiment=args.experiment);dest=cases/name
                done=complete_case(dest,expected,sig)
                legacy_sig=None if done else legacy_case_signature(dest,expected,code_sig,digest,args.experiment)
                done=done or bool(legacy_sig)
                if done:
                    with np.load(dest/'predictions.npz',allow_pickle=False) as z:done=np.array_equal(z['truth'],y)
                restart=args.restart and name in selected
                if (dest/'complete.json').exists() and not done and not restart:conflicts.append(name)
                if done and legacy_sig and not restart:
                    marker=json.loads((dest/'complete.json').read_text()); marker.update(signature=sig,migrated_from=legacy_sig)
                    # Delay migrations until all cache checks pass.
                    migrations.append((dest/'complete.json',marker))
                done=done and not restart
                status[name]=dict(dataset=name,status='resumed' if done else ('pending' if name in selected else 'not_selected'),elapsed_sec=previous_status.get(name,{}).get('elapsed_sec',np.nan),log=previous_status.get(name,{}).get('log',''))
                tasks.append((entry,dest,sig,done))
            except Exception as exc:
                inv.append(dict(dataset=name,status='invalid',error=str(exc)));status[name]=dict(dataset=name,status='invalid',error=str(exc));ok=False
                if (cases/name/'complete.json').exists():conflicts.append(name)
        if conflicts:p.error(f'Existing complete cache failed verification: {conflicts}. Restore original data/code/environment or use a new --out. No summaries overwritten.')
        save(inv,args.out/'dataset_inventory.csv');print(f'Validated {sum(r["status"]=="validated" for r in inv)}/{len(MANIFEST)} datasets',flush=True)
        if args.inventory_only:return 0 if ok else 1
        for path,marker in migrations:write_json(path,marker)
        write_json(meta,{'arguments':vars(args),'versions':code_sig,'evaluation':'ARI/NMI/ACC exclude explicit noise labels; all samples retained in fitting. ARI_all and NMI_all include noise. Mutual ARI uses all samples.','timeout_scope':'per variant stage'})
        def aggregate():
            frames=[]
            for entry,dest,sig,_ in tasks:
                if complete_case(dest,expected,sig):frames.append(pd.read_csv(dest/'benchmark_details.csv'))
            if frames:
                df=pd.concat(frames,ignore_index=True).sort_values(['experiment','dataset','variant']);save(df.to_dict('records'),args.out/'benchmark_details.csv');summarize_benchmark(df.to_dict('records'),args.out)
            else:
                for name in ('benchmark_details.csv','benchmark_summary.csv','variance_summary.csv','scale_summary.csv','ablation_summary.csv','topology_checks.csv'):(args.out/name).unlink(missing_ok=True)
            save(list(status.values()),args.out/'completion_manifest.csv')
            save(rt.stage_status(sys.modules[__name__],tasks,args.experiment),args.out/'variant_completion.csv')
        pending=sorted([x for x in tasks if not x[3] and x[0][1] in selected],key=lambda x:x[0][3]*x[0][4]**2)
        print(f'{sum(x[3] for x in tasks)} resumed; {len(pending)} selected pending',flush=True)
        for _,dest,_,_ in pending:
            (dest/'complete.json').unlink(missing_ok=True)
            if args.restart:
                import shutil;shutil.rmtree(dest/'stages',ignore_errors=True)
        aggregate()
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures=[pool.submit(rt.run_dataset,sys.modules[__name__],args,task) for task in pending]
            try:
                for i,f in enumerate(concurrent.futures.as_completed(futures),1):
                    result=f.result();status[result['dataset']]=result;ok=ok and result['status']=='ok';print(f'[{i}/{len(pending)}] {result}',flush=True);aggregate()
            except KeyboardInterrupt:
                rt.STOP.set()
                for f in futures:f.cancel()
                print('Interrupt requested; stopping active child processes and preserving completed stages.',flush=True)
                pool.shutdown(wait=True,cancel_futures=True)
                for f in futures:
                    if not f.cancelled() and f.done() and f.exception() is None:
                        result=f.result();status[result['dataset']]=result
                aggregate();return 130
        aggregate()
        print('Benchmark cases finished; see completion_manifest.csv and variant_completion.csv',flush=True)
    if requested_experiment=='benchmark':
        if not args.no_plots:plot_all(args.out)
        return 0 if ok else 1
    if requested_experiment=='imbalance':
        write_json(meta,{'arguments':vars(args),'versions':code_sig,'evaluation':'Same controlled graph protocol as Multiscale.'})
    if args.experiment in ('all','imbalance'):
        import shutil
        root=args.out/'imbalance';root.mkdir(parents=True,exist_ok=True)
        sizes=sorted(args.imbalance_n);primary=DEFAULT_IMBALANCE_N if DEFAULT_IMBALANCE_N in sizes else sizes[0]
        # Preserve existing validated controlled data unless explicitly restarting.
        if not args.restart:
            for n in sizes:
                dest=root/f'N_{n}'; marker=dest/'complete.json'
                if marker.exists():
                    saved=json.loads(marker.read_text());allowed={signature_for(code_sig,repeats=args.repeats,n=n)}
                    if legacy_compatible():allowed.update(signature_for({**code_sig,'runner':r},repeats=args.repeats,n=n) for r in LEGACY_RUNNERS)
                    if saved.get('signature') not in allowed:p.error(f'Imbalance N={n} cache signature differs; use a fresh --out or restore original environment.')
        design=[]; statuses=[];details=[];summaries=[]
        for n in sizes:
            for scenario,budget in [('aligned',(3,1)),('equal',(2,2)),('reversed',(1,3))]:
                for ratio in (1,2,4,8,16,32):
                    small=round(n/(ratio+1));large=n-small
                    design.append(dict(n_total=n,scenario=scenario,ratio_requested=ratio,ratio_actual=large/small,n1=large,n2=small,true_K1=budget[0],true_K2=budget[1],min_true_cluster_size=min(large//budget[0],small//budget[1]),repeats=args.repeats))
        save(design,root/'imbalance_design.csv')
        write_json(root/'imbalance_protocol.json',{'sample_sizes':sizes,'primary_size':primary,'target_K':4,'components':2,'true_budgets':[[3,1],[2,2],[1,3]],'requested_ratios':[1,2,4,8,16,32],'seeds':list(range(args.repeats)),'strategies':['harmonic','uniform','proportional','global','oracle'],'intra_cluster_weight_uniform':[.8,1.0],'weak_inter_cluster_weight':.025,'forward_neighbors_max':4,'random_candidates_max':4,'note':'Controlled fixed weighted graphs, not MDL-GBTRSC hyperparameters.'})
        protocol = ('To isolate component allocation from neighborhood construction and granular-ball refinement, '
                    'controlled weighted graphs contain two connected components and four ground-truth clusters. '
                    'The total number of vertices is '+(', '.join(str(n) for n in sizes))+'. '
                    'The primary comparison uses '+str(primary)+' vertices. '
                    'The requested component-size ratios are 1, 2, 4, 8, 16, and 32; '
                    'actual sizes are obtained by rounding the smaller component and assigning the remaining vertices to the larger component. '
                    'True budgets (3,1), (2,2), and (1,3) are evaluated. Within each component, vertices are divided into '
                    'near-equal ground-truth blocks. Within a block, each vertex connects to up to four following vertices '
                    'and up to four randomly sampled candidate vertices, excluding self-loops and duplicate edges. '
                    'Intra-block edge weights are sampled uniformly from [0.8,1.0]. Adjacent blocks within a component '
                    'are connected by one edge of weight 0.025. No inter-component edges are introduced. '
                    'Each condition uses '+str(args.repeats)+' independently seeded graph realizations (seeds 0 through '+str(args.repeats-1)+'). '
                    'All five strategies use the same graph in each realization; the oracle receives the true budget only as a diagnostic reference. '
                    'The global strategy has no explicit budget, so its allocation error is undefined. '
                    'These settings define the controlled experiment rather than the hyperparameters of MDL-GBTRSC.')
        (root/'imbalance_protocol_en.txt').write_text(protocol+'\n',encoding='utf-8')
        for n in sizes:
            print(f'Controlled imbalance N={n}',flush=True)
            dest=root/f'N_{n}';dest.mkdir(parents=True,exist_ok=True)
            signature=hashlib.sha256(json.dumps({**code_sig,'repeats':args.repeats,'n':n},sort_keys=True).encode()).hexdigest()
            marker=dest/'complete.json';done=False
            if not args.restart and not marker.exists() and (root/'complete.json').exists():
                try:
                    d0=pd.read_csv(root/'imbalance_details.csv')
                    if len(d0) and ((d0.n1+d0.n2)==n).all():
                        for f in ('imbalance_details.csv','imbalance_summary.csv','imbalance_errors.csv','complete.json'):
                            if (root/f).exists():shutil.copy2(root/f,dest/f)
                except (OSError,ValueError,KeyError):pass
            if not args.restart:
                try:
                    saved=json.loads(marker.read_text())
                    legacy_sigs={hashlib.sha256(json.dumps({**code_sig,'runner':runner,'repeats':args.repeats,'n':n},sort_keys=True).encode()).hexdigest() for runner in LEGACY_RUNNERS} if legacy_compatible() else set()
                    done=(saved['signature']==signature or saved['signature'] in legacy_sigs) and len(pd.read_csv(dest/'imbalance_details.csv'))==3*6*5*args.repeats and (dest/'imbalance_summary.csv').exists()
                    if done and saved['signature'] in legacy_sigs: write_json(marker,{**saved,'signature':signature,'migrated_from':saved['signature']})
                except (OSError,ValueError,KeyError):pass
            if not done:
                marker.unlink(missing_ok=True);imb_ok=run_imbalance(dest,args.repeats,n);ok=ok and imb_ok
                if imb_ok:write_json(marker,{'signature':signature})
            else:print(f'Imbalance N={n} resumed.',flush=True)
            # Only report complete scales. Root CSVs remain the primary-size view.
            complete=marker.exists()
            if complete:
                d=pd.read_csv(dest/'imbalance_details.csv');q=pd.read_csv(dest/'imbalance_summary.csv')
                complete=(len(d)==90*args.repeats and not d.duplicated(['scenario','ratio_requested','seed','variant']).any() and ((d.n1+d.n2)==n).all() and len(q)==90 and not q.duplicated(['scenario','ratio_requested','variant']).any() and (q.repeats==args.repeats).all())
            statuses.append(dict(n_total=n,primary=n==primary,status='complete' if complete else 'failed',expected_runs=90*args.repeats))
            if complete:
                d['n_total']=n;q['n_total']=n; q=q.merge(pd.DataFrame(design)[['n_total','scenario','ratio_requested','ratio_actual','n1','n2','min_true_cluster_size']],on=['n_total','scenario','ratio_requested'],how='left',validate='many_to_one');details.append(d);summaries.append(q)
                if n==primary:
                    save(d.to_dict('records'),root/'imbalance_details.csv');save(q.to_dict('records'),root/'imbalance_summary.csv')
                    shutil.copy2(dest/'imbalance_errors.csv',root/'imbalance_errors.csv'); (root/'complete.json').unlink(missing_ok=True)
            else:ok=False;marker.unlink(missing_ok=True)
            save(statuses,root/'imbalance_completion.csv')
        (root/'complete.json').unlink(missing_ok=True)
        if not any(r['primary'] and r['status']=='complete' for r in statuses):
            for f in ('imbalance_details.csv','imbalance_summary.csv','imbalance_errors.csv'):(root/f).unlink(missing_ok=True)
        for frames,name in [(details,'imbalance_multiscale_details.csv'),(summaries,'imbalance_multiscale_summary.csv')]:
            if frames:save(pd.concat(frames,ignore_index=True).to_dict('records'),root/name)
            else:(root/name).unlink(missing_ok=True)
        if summaries:
            q=pd.concat(summaries,ignore_index=True)
            z=q.groupby(['n_total','scenario','variant'],as_index=False)[['ARI_mean','NMI_mean','allocation_error_mean']].mean()
            save(z.to_dict('records'),root/'imbalance_size_summary.csv')
        else:(root/'imbalance_size_summary.csv').unlink(missing_ok=True)
    if not args.no_plots:plot_all(args.out)
    return 0 if ok else 1

if __name__=='__main__':
    sys.exit(main())
