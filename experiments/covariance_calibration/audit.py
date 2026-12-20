"""Reviewer follow-up, archived detector predictions only; no fresh inference."""
from pathlib import Path
import argparse, hashlib, io, json, zipfile
import numpy as np
import pandas as pd
MODES=('reflect','wrap')
FACTORS=np.linspace(0,1,11)
AXES={'x':(0,2),'y':(1,3)}
KEY=['scene','object','detector','axis','fold','mode']
SEED=91827
def sha_bytes(x):return hashlib.sha256(x).hexdigest()
def corr(x):
    x=x-x.mean(0); den=np.sqrt((x[:,0]**2).sum()*(x[:,1]**2).sum())
    return float(x[:,0]@x[:,1]/den) if den>0 else np.nan
def moments(x):return (np.mean(x[:,0]**2),np.mean(x[:,1]**2),np.mean(x[:,0]*x[:,1]))
def delta(r,a,b,c):
    return .5*np.log1p(-r*r)+(r*r*(a+b)-2*r*c)/(2*(1-r*r))
def stratum(d):return np.where(d<=35,'boundary',np.where(d>=105,'interior','middle'))
def interval(x):
    a=np.asarray(x,float);a=a[np.isfinite(a)]
    if not len(a):return dict(n=0,mean=np.nan,lo97_5=np.nan,hi97_5=np.nan)
    rng=np.random.default_rng(SEED); samples=a[rng.integers(0,len(a),(10000,len(a)))].mean(axis=1)
    lo,hi=np.quantile(samples,[.0125,.9875])
    return dict(n=len(a),mean=a.mean(),lo97_5=lo,hi97_5=hi)
def oas_cov(x):
    # Chen et al.'s OAS formula for centered rows, p=2, MLE covariance.
    x=x-x.mean(0); n,p=x.shape; S=x.T@x/n
    tr=np.trace(S); tr2=np.sum(S*S); den=(n+1-2/p)*(tr2-tr*tr/p)
    lam=1. if den<=1e-20 else float(np.clip(((1-2/p)*tr2+tr*tr)/den,0,1))
    return (1-lam)*S+lam*(tr/p)*np.eye(p),lam
def nll_cov(test,mu,C):
    v,U=np.linalg.eigh(C);v=np.maximum(v,1e-4)
    q=(test-mu)@U
    return float(np.log(2*np.pi)+.5*np.log(v).sum()+.5*np.mean(np.sum(q*q/v,axis=1)))
def score(train,test,geo,train_g=None):
    mu=train.mean(0);sd=np.maximum(train.std(0,ddof=1),.01)
    a,b,c=moments((test-mu)/sd)
    re=corr(train);re=np.clip(re if np.isfinite(re) else 0.,-.95,.95)
    diag=float(np.log(2*np.pi)+np.log(sd).sum()+.5*(a+b))
    co,lam=oas_cov((train-mu)/sd)
    den=np.sqrt(co[0,0]*co[1,1]); ro=np.clip(co[0,1]/den,-.95,.95) if den>0 else 0.
    raw_oas,_=oas_cov(train)
    v=dict(diagonal_abs=diag,rho_e=re,test_a=a,test_b=b,test_c=c,
           empirical=delta(re,a,b,c),shrink_0_5=delta(.5*re,a,b,c),
           oas_corr=delta(ro,a,b,c),oas_full=nll_cov(test,mu,raw_oas)-diag,oas_lambda=lam)
    for f in FACTORS:v[f'factor_{f:.1f}']=delta(f*re,a,b,c)
    if geo is not None:
        rg=corr(geo)
        if not np.isfinite(rg):return None
        rg=np.clip(rg,-.95,.95)
        v.update(rho_g=rg,geometric=delta(rg,a,b,c),
          analytic_gate=delta(rg,a,b,c) if delta(rg,*moments((train-mu)/sd))<0 else 0.)
    if train_g is not None:
        ro=corr(train_g);v['rho_oracle']=np.clip(ro,-.95,.95) if np.isfinite(ro) else 0.
        v['oracle_geo']=delta(v['rho_oracle'],a,b,c)
    return v
def read_archive(path):
    with zipfile.ZipFile(path) as z:
        protocol=json.loads(z.read('fresh_checkpoints/protocol.json'))
        assert len(protocol['ids'])==len(set(protocol['ids']))==200
        rows=[]
        for scene in protocol['ids']:
            name=f'fresh_checkpoints/scene_{scene}'
            b=z.read(name+'.csv.gz'); meta=json.loads(z.read(name+'.json'))
            assert sha_bytes(b)==meta['raw_sha256'],scene
            d=pd.read_csv(io.BytesIO(b),compression='gzip')
            assert len(d)==meta['rows'] and set(d.scene)=={scene}
            rows.append(d[(d.match_setting=='original')&d['mode'].isin(MODES)].drop(columns='match_setting'))
        raw=pd.concat(rows,ignore_index=True)
    assert not raw.duplicated(['scene','object','detector','mode','rep']).any()
    return protocol,raw
def per_object(raw, min_matches=8, geo_cols=('g0','g1','g2','g3'), oracle_cols=None):
    folds=[];ret=[];pool=[]
    for (scene,obj,det),t in raw.groupby(['scene','object','detector'],sort=False):
        h={m:t[t['mode']==m].sort_values('rep') for m in MODES}
        if any(not np.array_equal(x.rep.to_numpy(),np.arange(32)) for x in h.values()):raise ValueError('Incomplete replicate grid')
        common=np.logical_and.reduce([x.matched.to_numpy()==1 for x in h.values()])
        dist=float(t.distance.iloc[0]);st=str(stratum(dist))
        if st=='middle':continue
        valid_parity=[int((common&(np.arange(32)%2==k)).sum()) for k in (0,1)]
        ret.append(dict(scene=scene,object=obj,detector=det,stratum=st,reflect_matches=int(h['reflect'].matched.sum()),wrap_matches=int(h['wrap'].matched.sum()),common_matches=int(common.sum()),eligible=min(valid_parity)>=min_matches))
        for m,x in h.items():
            temp=x.loc[common,['scene','object','detector','mode','rep','e0','e1','e2','e3']].copy()
            temp['stratum']=st;pool.append(temp)
        if min(valid_parity)<min_matches:continue
        for axis,(i,j) in AXES.items():
            E={m:x[[f'e{i}',f'e{j}']].to_numpy() for m,x in h.items()}
            G={m:x[[geo_cols[i],geo_cols[j]]].to_numpy() for m,x in h.items()}
            O={m:x[[oracle_cols[i],oracle_cols[j]]].to_numpy() for m,x in h.items()} if oracle_cols else None
            for fold in (0,1):
                par=np.arange(32)%2==fold;tr=common&par;te=common&~par;rec=[]
                for m in MODES:
                    e=E[m];g=G[m][par]
                    if not all(np.isfinite(x).all() for x in (e[tr],e[te],g)):break
                    o=O[m][par] if O is not None else None
                    if o is not None and not np.isfinite(o).all():break
                    v=score(e[tr],e[te],g,o)
                    if v is None:break
                    rec.append(dict(scene=scene,object=obj,detector=det,axis=axis,fold=fold,mode=m,distance=dist,stratum=st,n_cal=tr.sum(),n_test=te.sum(),**v))
                if len(rec)==2:folds.extend(rec)
    return pd.DataFrame(folds),pd.DataFrame(ret),pd.concat(pool,ignore_index=True)
def summary(f,cols):
    rows=[]
    for det,g in f.groupby('detector'):
        for c in cols:
            rows.append(dict(detector=det,endpoint='overall',model=c,**interval(g.groupby('scene')[c].mean())))
            p=g.pivot(index=['scene','object','axis','fold','stratum'],columns='mode',values=c).dropna()
            if set(MODES)<=set(p):
                q=(p.reflect-p.wrap).groupby(['scene','stratum']).mean().unstack()
                if {'boundary','interior'}<=set(q):
                    rows.append(dict(detector=det,endpoint='R-W boundary interaction',model=c,**interval(q.boundary-q.interior)))
    return pd.DataFrame(rows)
def pooled(pool,ids):
    # Fixed five disjoint scene folds following frozen scene order, no target-scene training.
    foldmap={s:i%5 for i,s in enumerate(ids)}
    pool=pool.assign(split=pool.scene.map(foldmap))
    rows=[]
    for (det,mode),g in pool.groupby(['detector','mode']):
        for axis,(i,j) in AXES.items():
            ecols=[f'e{i}',f'e{j}']
            for k in range(5):
                train=g.loc[g.split!=k,ecols].to_numpy()
                assert np.isfinite(train).all() and len(train)>1
                # Directly score each heldout scene, same fixed training set.
                for scene,t in g[g.split==k].groupby('scene'):
                    v=score(train,t[ecols].to_numpy(),None)
                    rows.append(dict(scene=scene,detector=det,axis=axis,mode=mode,split=k,n_cal=len(train),n_test=len(t),**v))
    t=pd.DataFrame(rows);out=[]
    for det,g in t.groupby('detector'):
        for c in ['diagonal_abs','empirical','shrink_0_5','oas_corr','oas_full']:
            out.append(dict(detector=det,model=c,**interval(g.groupby('scene')[c].mean())))
    return t,pd.DataFrame(out)
def count_report(ret,f,protocol):
    rows=[]
    for (det,st),g in ret.groupby(['detector','stratum']):
        n=len(g)*32
        rows.append(dict(detector=det,stratum=st,objects=len(g),possible=n,reflect_matches=g.reflect_matches.sum(),wrap_matches=g.wrap_matches.sum(),common_matches=g.common_matches.sum(),eligible_objects=g.eligible.sum(),eligible_scenes=g.loc[g.eligible,'scene'].nunique()))
    return pd.DataFrame(rows)
def historical(path,out):
    if not path:return
    rows=[]
    with zipfile.ZipFile(path) as z:
        for n in z.namelist():
            if not n.endswith('_fold_scores.csv'):continue
            t=pd.read_csv(z.open(n));t=t[t.stratum.isin(['boundary','interior'])]
            for det,g in t.groupby('detector'):
                scene_sets={s:set(g.loc[g.stratum==s,'scene']) for s in ('boundary','interior')}
                rows.append(dict(cohort=n.replace('_fold_scores.csv',''),detector=det,overall_scenes=g.scene.nunique(),boundary_scenes=len(scene_sets['boundary']),interior_scenes=len(scene_sets['interior']),both_strata=len(scene_sets['boundary']&scene_sets['interior']),fold_rows=len(g)))
    pd.DataFrame(rows).to_csv(out/'historical_scene_counts.csv',index=False)
def run(archive,out,history=None):
    out.mkdir(parents=True,exist_ok=True)
    protocol,raw=read_archive(archive);print('Verified raw:',len(raw),'rows;',len(protocol['ids']),'scenes',flush=True)
    f,ret,pool=per_object(raw)
    with zipfile.ZipFile(archive) as z:
        orig=pd.read_csv(io.BytesIO(z.read('fresh_results/two_mode_original_folds.csv.gz')),compression='gzip')
        orig=orig[stratum(orig.distance)!='middle'].set_index(KEY).sort_index()
    chk=f.set_index(KEY).sort_index();assert chk.index.equals(orig.index)
    for col in ['geometric','empirical','shrink_0_5','analytic_gate','rho_g','rho_e']:
        assert np.max(np.abs(chk[col]-orig[col]))<1e-8,col
    print('Archived original fold scores reproduced',len(f),flush=True)
    f.to_csv(out/'object_folds.csv.gz',index=False);ret.to_csv(out/'common_match_objects.csv.gz',index=False)
    count_report(ret,f,protocol).to_csv(out/'retention_counts.csv',index=False)
    cols=['diagonal_abs','geometric','empirical','shrink_0_5','analytic_gate','oas_corr','oas_full']+[f'factor_{x:.1f}' for x in FACTORS]
    s=summary(f,cols);s.to_csv(out/'object_summary.csv',index=False)
    t,ps=pooled(pool,protocol['ids']);t.to_csv(out/'pooled_scene_scores.csv.gz',index=False);ps.to_csv(out/'pooled_summary.csv',index=False)
    historical(history,out)
    rows=[]
    for (det,mode,st),g in f.groupby(['detector','mode','stratum']):
        for col in ['rho_g','rho_e']:
            x=g[col].to_numpy()
            rows.append(dict(detector=det,mode=mode,stratum=st,variable=col,n=len(x),mean=x.mean(),mean_abs=np.abs(x).mean(),q05=np.quantile(x,.05),median=np.median(x),q95=np.quantile(x,.95)))
    pd.DataFrame(rows).to_csv(out/'sample_correlation_distribution.csv',index=False)
    # Reviewer M6's calculation under unit held-out moments and zero true residual correlation.
    pd.DataFrame([dict(rho=r,penalty=delta(r,1,1,0)) for r in [0,.1,.2,1/3,.4,.45,.5,.6,.8,.95]]).to_csv(out/'theoretical_penalty.csv',index=False)
    (out/'scope.json').write_text(json.dumps(dict(status='retrospective results on reused 200-scene cohort; no new detector inference',reference='clean annotation, archived original matches',pooled='five scene-disjoint folds, group by detector/mode/axis; train on other scenes only; normalize errors by clean annotation dimensions, evaluation is still conditional on matches',oas='Chen OAS; correlation-only uses standardized training cov, unchanged marginal scores; full raw OAS covariance uses eigenvalue floor 0.01 squared',intervals='descriptive 97.5% scene bootstrap, not simultaneous',sweep='all factors 0–1 step .1, no new factor selected',scene_ids=protocol['ids']),indent=2))
    print(s[(s.endpoint=='overall')&s.model.isin(['diagonal_abs','geometric','shrink_0_5','oas_corr','oas_full'])].to_string(index=False),flush=True)
    print('Pooled',ps.to_string(index=False),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--archive',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--history',type=Path);x=a.parse_args();run(x.archive,x.out,x.history)
