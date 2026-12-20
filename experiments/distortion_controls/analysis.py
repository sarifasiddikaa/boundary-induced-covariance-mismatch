"""Retrospective audit and frozen prospective scoring. No inference here."""
from pathlib import Path
import argparse,json,zipfile
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
import previous_sensitivity as old
MODELS=old.MODELS
SPECS=[('original',.01,.95,8),('floor005',.005,.95,8),('floor020',.02,.95,8),('clip080',.01,.8,8),('clip099',.01,.99,8),('min6',.01,.95,6),('min12',.01,.95,12)]

def corr(x):
    x=x-x.mean(0);den=np.sqrt(np.sum(x[:,0]**2)*np.sum(x[:,1]**2));return np.sum(x[:,0]*x[:,1])/den if den>0 else np.nan

def folds(d,specs=SPECS,modes=('reflect','wrap')):
    if d.duplicated(old.OBS).any():raise ValueError('duplicate observations')
    rows=[]
    for (scene,obj,det),g in d.groupby(['scene','object','detector'],sort=False):
        h={m:g[g['mode']==m].sort_values('rep') for m in modes}
        if any(not np.array_equal(v.rep.to_numpy(),np.arange(32)) for v in h.values()):raise ValueError('incomplete replicate grid')
        common=np.logical_and.reduce([v.matched.to_numpy()==1 for v in h.values()]);distance=float(g.distance.iloc[0])
        for axis,i,j in [('x',0,2),('y',1,3)]:
            E={m:v[[f'e{i}',f'e{j}']].to_numpy() for m,v in h.items()};G={m:v[[f'g{i}',f'g{j}']].to_numpy() for m,v in h.items()}
            for fold in (0,1):
                parity=np.arange(32)%2==fold;tr=common&parity;te=common&~parity;ncal=tr.sum();ntest=te.sum()
                if min(ncal,ntest)<min(s[3] for s in specs):continue
                p=[]
                for m in modes:
                    e,t,geo=E[m][tr],E[m][te],G[m][parity]
                    if not all(np.isfinite(x).all() for x in (e,t,geo)):break
                    rg,re=corr(geo),corr(e)
                    if not np.isfinite(rg):break
                    p.append((m,e,t,rg,re if np.isfinite(re) else 0.))
                if len(p)!=len(modes):continue
                for m,e,t,rg,re in p:
                    mu=e.mean(0);sd=e.std(0,ddof=1);cache={}
                    for spec,floor,clip,nmin in specs:
                        if min(ncal,ntest)<nmin:continue
                        if floor not in cache:
                            scale=np.maximum(sd,floor);cache[floor]=(old.moments((t-mu)/scale),old.moments((e-mu)/scale))
                        test,train=cache[floor];r=np.clip(rg,-clip,clip);q=np.clip(re,-clip,clip);v=old.delta(r,*test)
                        rows.append((scene,obj,det,axis,fold,m,distance,ncal,ntest,spec,r,q,*test,0.,v,old.delta(q,*test),old.delta(.5*q,*test),v if old.delta(r,*train)<0 else 0.))
    return pd.DataFrame(rows,columns=['scene','object','detector','axis','fold','mode','distance','n_cal','n_test','spec','rho_g','rho_e','test_a','test_b','test_c']+MODELS)

def interval(v):
    v=np.asarray(v,dtype=float);v=v[np.isfinite(v)];n,mean,lo,hi=old.ci(v,np.random.default_rng(91827));return dict(n=n,mean=mean,lo97_5=lo,hi97_5=hi,sd=v.std(ddof=1) if n>1 else np.nan,halfwidth=(hi-lo)/2)

def summarize(t,sigma,config,regime='fixed',pairs=(('reflect','wrap'),)):
    b,i=(35,105) if regime=='fixed' else (sigma,3*sigma)
    t=t.assign(stratum=np.where(t.distance<=b,'boundary',np.where(t.distance>=i,'interior','middle')));t=t[t.stratum!='middle'];out=[];sc=[]
    for (spec,det),g in t.groupby(['spec','detector']):
        s=g.groupby('scene')[MODELS].mean()
        p=g.pivot(index=['scene','object','axis','fold','stratum'],columns='mode',values=MODELS)
        for m in MODELS:
            values=[('overall_NLL_vs_diagonal',s[m])]
            for a,bmode in pairs:
                if not all((m,x) in p for x in (a,bmode)):continue
                q=(p[m,a]-p[m,bmode]).dropna().groupby(['scene','stratum']).mean().unstack();v=(q.boundary-q.interior).dropna() if {'boundary','interior'}<=set(q) else pd.Series(dtype=float)
                values.append((f'boundary_interaction_{a}_minus_{bmode}',v))
            for endpoint,v in values:
                meta=dict(config=config,regime=regime,spec=spec,detector=det,endpoint=endpoint,model=m);out.append(dict(meta,**interval(v)));sc.extend(dict(meta,scene=k,value=w) for k,w in v.items())
    return pd.DataFrame(out),pd.DataFrame(sc)

def math_audit(out):
    rows=[];edges=[];N=640
    for s in [15.,35.,60.]:
        H=gaussian_filter1d(np.eye(N),s,axis=0,mode='reflect');W=gaussian_filter1d(np.eye(N),s,axis=0,mode='wrap');V=(H*H).sum(1);Vw=(W*W).sum(1);ratio=V/Vw;d=np.arange(N//2)+.5;approx=1+np.exp(-(d/s)**2)
        for i in range(N//2):rows.append(dict(sigma=s,pixel=i,distance_half_sample=d[i],distance_over_sigma=d[i]/s,exact_discrete_ratio=ratio[i],half_plane_approx=approx[i],error=ratio[i]-approx[i],corner_ratio=ratio[i]*ratio[0]))
        for left in [0,15,35,60,105]:
            for width in [20,40,80,160]:
                C=H[[left,left+width]]@H[[left,left+width]].T/Vw[0];J=np.array([[.5,.5],[-1,1]])/width;P=J@C@J.T;Q=J@(C/np.sqrt(np.outer(C.diagonal(),C.diagonal())))@J.T;rr=P[0,1]/np.sqrt(P[0,0]*P[1,1]);closed=(C[1,1]-C[0,0])/np.sqrt((C[0,0]+C[1,1])**2-4*C[0,1]**2);edges.append(dict(sigma=s,left=left,width=width,proxy_rho=rr,closed_form_rho=closed,vm_rho=Q[0,1]/np.sqrt(Q[0,0]*Q[1,1]),error=rr-closed))
    t=pd.DataFrame(rows);t.to_csv(out/'boundary_layer_exact.csv',index=False);pd.DataFrame(edges).to_csv(out/'boundary_layer_proxy.csv',index=False);print('Max half-plane approximation error:',t.groupby('sigma').error.apply(lambda x:x.abs().max()).to_dict(),flush=True)

def retrospective(sensitivity,audit,out):
    out.mkdir(parents=True,exist_ok=True);math_audit(out);summ=[];scene=[];checks=[];ret=[]
    with zipfile.ZipFile(sensitivity) as z:
        ids=set(json.load(z.open('protocol.json'))['selected_ids']);assert len(ids)==24
        for cfg,(sigma,amp) in old.CONFIGS.items():
            names=[n for n in z.namelist() if n.startswith(f'raw/{cfg}/') and n.endswith('.csv')];d=pd.concat([pd.read_csv(z.open(n)) for n in names],ignore_index=True);assert set(d.scene)==ids
            t=folds(d);t.to_csv(out/f'{cfg}_ablation_folds.csv.gz',index=False)
            orig=pd.read_csv(z.open(f'{cfg}_within_config_folds.csv'));a=t[t.spec=='original'].set_index(old.KEY).sort_index();b=orig.set_index(old.KEY).sort_index();assert a.index.equals(b.index),cfg
            err=float(np.max(np.abs(a[MODELS].to_numpy()-b[MODELS].to_numpy())));assert err<1e-8,(cfg,err);checks.append(dict(config=cfg,folds=len(a),max_score_error=err))
            for regime in ['fixed','normalized']:
                u,v=summarize(t,sigma,cfg,regime);summ.append(u);scene.append(v);lo,hi=(35,105) if regime=='fixed' else (sigma,3*sigma)
                ret.append(d.assign(config=cfg,regime=regime,stratum=np.where(d.distance<=lo,'boundary',np.where(d.distance>=hi,'interior','middle'))).groupby(['config','regime','detector','mode','stratum']).matched.agg(['mean','count']).reset_index())
            print(cfg,'recomputed',len(a),'folds; max error',err,flush=True)
    pd.DataFrame(checks).to_csv(out/'baseline_checks.csv',index=False);a=pd.concat(summ);a.to_csv(out/'ablation_summary.csv',index=False);pd.concat(scene).to_csv(out/'ablation_scene_scores.csv.gz',index=False);pd.concat(ret).to_csv(out/'retention.csv',index=False)
    rows=[]
    with zipfile.ZipFile(audit) as z:
        for tag in ['development_shared_E19_E20','E21_retrospective','E22_candidate_1']:
            d=pd.read_csv(z.open(tag+'_fold_scores.csv'));d=d[d.stratum.isin(['boundary','interior'])];assert not d.duplicated(old.KEY).any()
            for det,g in d.groupby('detector'):
                s=g.groupby('scene')[MODELS].mean()
                for m in MODELS:rows.append(dict(dataset=tag,detector=det,model=m,**interval(s[m])))
    pd.DataFrame(rows).to_csv(out/'table_III_intervals.csv',index=False);a[(a.spec=='original')&(a.regime=='fixed')&(a.endpoint=='overall_NLL_vs_diagonal')].to_csv(out/'table_IV_intervals.csv',index=False)
    (out/'scope.json').write_text(json.dumps(dict(retrospective=True,confidence='descriptive 97.5% percentile scene bootstrap; not simultaneous',thresholds='one-factor-at-a-time floors/clips/minimum matches; confidence and IoU require saved predictions',normalized='boundary <= sigma, interior >= 3 sigma; changing object sets; no causal comparison',math='half-sample symmetric filter, truncate=4; half-plane approximation at d=i+0.5'),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--sensitivity',type=Path,required=True);p.add_argument('--audit',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();retrospective(a.sensitivity,a.audit,a.out)
