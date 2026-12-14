"""Execution-only helpers for the original MDL-GBTRSC supplementary kernels.
Checkpoints are local, trusted Python objects. Never load checkpoints from an untrusted source.
"""
from __future__ import annotations
import functools
import hashlib
import json
import os
import pickle
import subprocess
import sys
import time
import threading
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
try:
    import psutil
except ImportError:
    psutil = None

STOP = threading.Event()

STAGES = ('full','exact','none','radius','dispersion','without_continuity','completed_only','global_only','completed_global')
STAGE_ROWS = {'full': [('variance','full'),('scale','full'),('ablation','full')],
              'exact':[('variance','exact')], 'none':[('scale','none'),('ablation','without_leaf_scale')],
              'radius':[('scale','radius')], 'dispersion':[('scale','dispersion')],
              'without_continuity':[('ablation','without_continuity')],
              'completed_only':[('ablation','completed_only')], 'global_only':[('ablation','global_only')],
              'completed_global':[('ablation','completed_global')]}


def stages_for(experiment):
    return [s for s in STAGES if any(experiment in ('all',e) for e,v in STAGE_ROWS[s])]


def rows_for(stage, experiment):
    return [(e,v) for e,v in STAGE_ROWS[stage] if experiment in ('all',e)]


def event(message, **fields):
    now=time.strftime('%Y-%m-%d %H:%M:%S')
    if psutil:
        fields['rss_mib']=round(psutil.Process().memory_info().rss/2**20,1)
    print(f'{now} {message} '+json.dumps(fields, default=str, ensure_ascii=False),flush=True)


def instrument(m):
    """Wrap original calls without changing arguments, returns, or exception handling."""
    def wrap(fn, name):
        @functools.wraps(fn)
        def call(*a, **kw):
            t=time.perf_counter();event(name+' START')
            try: result=fn(*a, **kw)
            except Exception as e:
                event(name+' ERROR',elapsed_sec=time.perf_counter()-t,error=repr(e));raise
            event(name+' DONE',elapsed_sec=time.perf_counter()-t)
            return result
        return call
    for name in ('_prepare_neighbor_cache','_estimate_resolution_variance','_build_base_continuity_graph','_build_tree','_build_sample_to_ball','_build_tree_regularized_graph','_partition_graph'):
        setattr(m.Model,name,wrap(getattr(m.Model,name),name))
    eigsh=m.mdl.eigsh
    @functools.wraps(eigsh)
    def sparse(A,*a,**kw):
        event('ARPACK START',n=A.shape[0],nnz=A.nnz,k=kw.get('k'),sigma=kw.get('sigma'),tol=kw.get('tol'))
        t=time.perf_counter()
        try: result=eigsh(A,*a,**kw)
        except Exception as e:
            event('ARPACK ERROR',elapsed_sec=time.perf_counter()-t,error=repr(e));raise
        event('ARPACK DONE',elapsed_sec=time.perf_counter()-t)
        return result
    m.mdl.eigsh=sparse
    m.mdl._robust_dense_start=lambda n,solver:event('DENSE ALLOCATION START',n=n,solver=solver,matrix_mib=n*n*8/2**20)
    m.mdl._robust_dense_eigh=wrap(np.linalg.eigh,'DENSE EIGH')
    spectral=m.mdl._deterministic_spectral_partition
    @functools.wraps(spectral)
    def partition(graph,k):
        weights=graph.data; deg=np.asarray(graph.sum(axis=1)).ravel(); n=graph.shape[0]
        stats=lambda x:dict(min=float(x.min()),median=float(np.median(x)),max=float(x.max())) if len(x) else {}
        event('SPECTRAL START',n=n,k=k,nnz=graph.nnz,density=graph.nnz/max(1,n*n),weights=stats(weights),degree=stats(deg),zero_degree=int(np.count_nonzero(deg==0)))
        t=time.perf_counter()
        try: result=spectral(graph,k)
        except Exception as e:
            event('SPECTRAL ERROR',elapsed_sec=time.perf_counter()-t,error=repr(e));raise
        event('SPECTRAL DONE',elapsed_sec=time.perf_counter()-t,solver=result[1].get('spectral_solver'),fallback_error=result[1].get('sparse_solver_error'))
        return result
    m.mdl._deterministic_spectral_partition=partition


def atomic_pickle(path,obj):
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f: pickle.dump(obj,f,protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)


def atomic_npz(path,**arrays):
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f: np.savez_compressed(f,**arrays)
    tmp.replace(path)


def read_stage(dest,stage,signature,experiment,n):
    path=dest/'stages'/f'{stage}.npz'
    try:
        with np.load(path,allow_pickle=False) as z:
            if z['signature'].item()!=signature: return None
            rows=json.loads(z['rows'].item()); pred=z['prediction'].copy()
        if sorted((r['experiment'],r['variant']) for r in rows)!=sorted(rows_for(stage,experiment)): return None
        if pred.shape!=(n,) or not np.issubdtype(pred.dtype,np.integer): return None
        if any(not np.isfinite([r['ARI'],r['NMI'],r['ACC']]).all() or r['returned_K']!=r['K'] or len(np.unique(pred))!=r['K'] for r in rows): return None
        if stage=='full':
            model=dest/'stages'/'full_model.pkl'
            if not model.is_file(): return None
            # Validate the local checkpoint before resuming (no deserialization here).
            marker=json.loads((dest/'stages'/'full_model.json').read_text())
            if marker['signature']!=signature or marker['size']!=model.stat().st_size: return None
        return rows,pred
    except (OSError,ValueError,KeyError,TypeError,EOFError): return None


def stage_run(m,args):
    dest=args.out; folder=dest/'stages';folder.mkdir(parents=True,exist_ok=True)
    entry=next(e for e in m.MANIFEST if e[1]==args.case)
    X,y,path=m.load_dataset(args.data_root,entry); k=len(np.unique(y[y>=0])); n=len(y)
    if args.stage not in stages_for(args.experiment): raise ValueError('Invalid stage')
    if read_stage(dest,args.stage,args.signature,args.experiment,n) is not None: return 0
    instrument(m); event('VARIANT START',dataset=args.case,stage=args.stage,n=n,d=X.shape[1],k=k)
    if args.stage=='full':
        full=m.Model(k);p=full.fit_predict(X);d=m.diagnostics(full)
    else:
        if read_stage(dest,'full',args.signature,args.experiment,n) is None: raise RuntimeError('Full model checkpoint missing or invalid')
        # This file is generated only by our own local full stage. Do not use untrusted checkpoint folders.
        with (folder/'full_model.pkl').open('rb') as f: full=pickle.load(f)
        p=full.labels_.copy();d=m.diagnostics(full)
    base=full.graph_.copy();rec=full.reciprocal_graph_.copy();com=full.completed_graph_.copy();regime=d['regime']
    common={'dataset':args.case,'n':n,'d':X.shape[1],'K':k,'full_regime':regime}
    if args.stage=='full':
        q=p;extra=d
    elif args.stage in ('exact','without_continuity'):
        model=m.Model(k,score_mode='exact') if args.stage=='exact' else m.Model(k,continuity=False)
        q=model.fit_predict(X)
        extra={**m.diagnostics(model),'same_selected_edges':m.support(base,model.graph_),'same_reciprocal_edges':m.support(rec,model.reciprocal_graph_),'same_completed_edges':m.support(com,model.completed_graph_),'leaf_mutual_ARI':m.ari(full.sample_to_ball_,model.sample_to_ball_)}
    else:
        scale,gm,glob={'none':('none','selected',False),'radius':('radius','selected',False),'dispersion':('dispersion','selected',False),'completed_only':('additive','completed',False),'global_only':('additive','selected',True),'completed_global':('additive','completed',True)}[args.stage]
        q,g,elapsed=m.repartition(full,scale,gm,glob)
        extra={'regime':'global_spectral' if glob else full.diagnostics_['partition_mode'], 'same_selected_edges':m.support(base,g),'same_reciprocal_edges':m.support(rec,full.reciprocal_graph_),'same_completed_edges':m.support(com,full.completed_graph_),'leaves':d['leaves'],'depth':d['depth'],'repartition_sec':elapsed,'c_selected':int(connected_components(g,directed=False,return_labels=False))}
    rows=[];score=m.scores(y,q);bscore=m.scores(y,p)
    for exp,variant in rows_for(args.stage,args.experiment):
        e=extra.copy()
        if args.stage=='full' and exp=='scale':e.update(same_selected_edges=True,same_reciprocal_edges=True,same_completed_edges=True)
        rows.append({**common,'experiment':exp,'variant':variant,**score,'delta_ARI':score['ARI']-bscore['ARI'],'delta_NMI':score['NMI']-bscore['NMI'],'delta_ARI_all':m.ari(y,q)-m.ari(y,p),'mutual_ARI':m.ari(p,q),**e})
    if score['returned_K']!=k: raise RuntimeError('Invalid returned K')
    if args.stage=='full':
        model=folder/'full_model.pkl';atomic_pickle(model,full);m.write_json(folder/'full_model.json',{'signature':args.signature,'size':model.stat().st_size})
    atomic_npz(folder/f'{args.stage}.npz',signature=np.array(args.signature),rows=np.array(json.dumps(rows)),prediction=q)
    event('VARIANT DONE',stage=args.stage,rows=len(rows));return 0


def finish_case(m,dest,entry,signature,experiment,data_root):
    n=entry[3];rows=[];pred={}
    for s in stages_for(experiment):
        result=read_stage(dest,s,signature,experiment,n)
        if result is None:return False
        r,p=result;rows+=r
        for row in r:pred[row['variant']]=p
    # Preserve original row order for direct comparison.
    order={(e,v):i for i,(e,v) in enumerate((e,v) for e,vs in m.EXPECTED.items() for v in vs)}
    rows.sort(key=lambda r:order[r['experiment'],r['variant']]);_,y,_=m.load_dataset(data_root,entry)
    m.save(rows,dest/'benchmark_details.csv');atomic_npz(dest/'predictions.npz',truth=y,**pred)
    m.write_json(dest/'complete.json',{'signature':signature,'dataset':entry[1],'rows':len(rows),'checkpoint_format':'robust-v1'})
    return True


def run_dataset(m,args,task):
    entry,dest,sig,_=task;name=entry[1];n=entry[3];dest.mkdir(parents=True,exist_ok=True)
    folder=dest/'stages';folder.mkdir(exist_ok=True);start=time.monotonic(); results=[]
    for stage in stages_for(args.experiment):
        if STOP.is_set():break
        log=folder/f'{stage}.log'; t=time.monotonic(); peak=0.; st='pending'
        if read_stage(dest,stage,sig,args.experiment,n) is not None:
            st='resumed';print(f'[{name}/{stage}] RESUMED',flush=True)
        elif stage!='full' and read_stage(dest,'full',sig,args.experiment,n) is None:
            st='blocked_full'
        else:
            print(f'[{name}/{stage}] START',flush=True)
            cmd=[sys.executable,'-u',str(Path(m.__file__).resolve()),'--case',name,'--stage',stage,'--signature',sig,'--data-root',str(args.data_root),'--out',str(dest),'--experiment',args.experiment]
            with log.open('w',encoding='utf-8') as f:
                try:
                    with subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT) as proc:
                        last=time.monotonic();st='failed'
                        try:
                            while True:
                                elapsed=time.monotonic()-t
                                if psutil:
                                    try:peak=max(peak,psutil.Process(proc.pid).memory_info().rss/2**20)
                                    except psutil.Error:pass
                                rc=proc.poll()
                                if rc is not None:
                                    st='ok' if rc==0 and read_stage(dest,stage,sig,args.experiment,n) is not None else f'failed_{rc}';break
                                if STOP.is_set():
                                    proc.kill();proc.wait();st='interrupted';break
                                if elapsed>=args.timeout:
                                    proc.kill();proc.wait();st='timeout';break
                                if time.monotonic()-last>=args.heartbeat:
                                    try:
                                        with log.open('rb') as lf:
                                            lf.seek(max(0,log.stat().st_size-8192));tail=lf.read().decode('utf-8',errors='replace').strip().splitlines()
                                        phase=tail[-1][:230] if tail else 'starting'
                                    except OSError:phase='starting'
                                    mem=f', RSS peak≈{peak:.0f} MiB' if psutil else ''
                                    print(f'[{name}/{stage}] {elapsed:.0f}s{mem} | {phase}',flush=True);last=time.monotonic()
                                time.sleep(.25)
                        finally:
                            if proc.poll() is None:proc.kill();proc.wait()
                except OSError as e:st=f'launch_failed: {e}'
            print(f'[{name}/{stage}] {st.upper()} {time.monotonic()-t:.1f}s',flush=True)
        previous=folder/f'{stage}.status.json'
        if st=='resumed' and previous.exists():
            try:r=json.loads(previous.read_text());r['status']='resumed'
            except (ValueError,OSError):r={}
        else:r={}
        if not r:r=dict(dataset=name,stage=stage,status=st,elapsed_sec=time.monotonic()-t,peak_rss_mib=peak if psutil and peak else None,log=str(log))
        m.write_json(previous,r);results.append(r)
    done=finish_case(m,dest,entry,sig,args.experiment,args.data_root)
    return dict(dataset=name,status='ok' if done else 'incomplete',elapsed_sec=time.monotonic()-start,log=str(folder),failed_stages=';'.join(r['stage'] for r in results if r['status'] not in ('ok','resumed')))


def stage_status(m,tasks,experiment):
    rows=[]
    for entry,dest,sig,_ in tasks:
        complete=m.complete_case(dest,list(m.EXPECTED) if experiment=='all' else [experiment],sig)
        for stage in stages_for(experiment):
            if complete:
                status='complete_case'
            else:status='checkpointed' if read_stage(dest,stage,sig,experiment,entry[3]) is not None else 'pending'
            f=dest/'stages'/f'{stage}.status.json';r={}
            if f.exists():
                try:r=json.loads(f.read_text())
                except (ValueError,OSError):pass
            if status=='pending' and r.get('status') not in ('ok','resumed',None):status=r['status']
            rows.append({**r,'dataset':entry[1],'stage':stage,'status':status})
    return rows
