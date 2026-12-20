"""Reconstruct the exact archived displacement fields and evaluate warped mask boxes.
No detector inference. Reuses original clean-box associations; cannot recover predictions
that were never matched to a clean box. A stricter sensitivity requires archived matches
also satisfy warped-box IoU >= .5. All results are retrospective."""
from pathlib import Path
import argparse, hashlib, json, os, time
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter,gaussian_filter1d
import audit as A
SIZE=640;SIGMA=35.;AMP=6.;REPS=32
MODES=A.MODES
G=[f'g{i}' for i in range(4)];E=[f'e{i}' for i in range(4)]
O=[f'o{i}' for i in range(4)];D=[f'd{i}' for i in range(4)]
def cx(b): return np.r_[(b[:2]+b[2:])/2,b[2:]-b[:2]]
def corners(c):return np.r_[c[:2]-c[2:]/2,c[:2]+c[2:]/2]
def box_from_ann(ann,im):
    x,y,w,h=ann['bbox'];scale=np.array([SIZE/im['width'],SIZE/im['height']]*2)
    return np.clip(np.array([x,y,x+w,y+h])*scale,0,SIZE-1)
def geom(f,b):
    l,t,r,bot=np.rint(b).astype(int);mx=(l+r)//2;my=(t+bot)//2
    u,v=f;L,R=u[my,l],u[my,r];T,B=v[t,mx],v[bot,mx]
    return -np.array([(L+R)/2,(T+B)/2,R-L,B-T])/np.r_[b[2:]-b[:2],b[2:]-b[:2]]
def bbox_from_mask(mask):
    y,x=np.nonzero(mask>=.5)
    if len(x)==0:return np.full(4,np.nan)
    return np.array([x.min(),y.min(),x.max()+1,y.max()+1],float)
def iou(b,p):
    inter=np.maximum(np.minimum(b[2:],p[2:])-np.maximum(b[:2],p[:2]),0).prod()
    union=(b[2:]-b[:2]).prod()+(p[2:]-p[:2]).prod()-inter
    return float(inter/union) if union>0 else np.nan
def setup():
    imp=np.zeros(SIZE);imp[SIZE//2]=1;norm=np.sum(gaussian_filter(imp,SIGMA,mode='wrap')**2)
    cov={}
    for m in MODES:
        H=gaussian_filter1d(np.eye(SIZE),SIGMA,axis=0,mode=m)
        cov[m]=H@H.T
    return AMP/norm,cov
def pop_rho(C,i,j):
    v,w,k=C[i,i],C[j,j],C[i,j]
    den=np.sqrt(max((v+w)**2-4*k*k,0))
    return (w-v)/den if den>0 else np.nan
def scene_oracle(scene,t,im,anns,seed,scale,cache):
    import cv2
    from pycocotools import mask as maskUtils
    cv2.setNumThreads(1)
    ids=sorted(t.object.unique());bs={};masks={};clean={}
    for obj in ids:
        ann=anns[int(obj)];b=box_from_ann(ann,im);assert min(b[2:]-b[:2])>=20
        assert int(ann['image_id'])==scene and not ann['iscrowd']
        seg=ann['segmentation']
        if isinstance(seg,list):r=maskUtils.merge(maskUtils.frPyObjects(seg,im['height'],im['width']))
        elif isinstance(seg,dict) and isinstance(seg['counts'],list):r=maskUtils.frPyObjects(seg,im['height'],im['width'])
        else:r=seg
        a=maskUtils.decode(r).astype(np.float32)
        assert a.ndim==2
        # Bilinear support at threshold 0.5, consistent with image resize and inverse remap.
        m=cv2.resize(a,(SIZE,SIZE),interpolation=cv2.INTER_LINEAR)
        bs[obj]=b;masks[obj]=m;clean[obj]=bbox_from_mask(m)
    refs=t.drop_duplicates(['object','rep','mode']).set_index(['object','rep','mode'])
    y,x=np.mgrid[:SIZE,:SIZE].astype(np.float32);rows=[];maxdiff=0.
    for rep in range(REPS):
        noise=np.random.default_rng(np.random.SeedSequence([seed,scene,rep])).standard_normal((2,SIZE,SIZE),dtype=np.float32)
        for mode in MODES:
            field=np.stack([gaussian_filter(a,SIGMA,mode=mode)*scale for a in noise])
            mx=np.ascontiguousarray(x+field[0],dtype=np.float32);my=np.ascontiguousarray(y+field[1],dtype=np.float32)
            for obj in ids:
                b=bs[obj];dims=np.r_[b[2:]-b[:2],b[2:]-b[:2]]
                gp=geom(field,b);saved=refs.loc[(obj,rep,mode),G].to_numpy(float)
                maxdiff=max(maxdiff,float(np.max(np.abs(gp-saved))))
                if maxdiff>2e-6:raise ValueError(f'Field replay disagrees with archived proxy on scene {scene}; max error {maxdiff}')
                warped=bbox_from_mask(cv2.remap(masks[obj],mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101))
                cb=clean[obj]
                oracle=(cx(warped)-cx(cb))/dims if np.isfinite(warped).all() and np.isfinite(cb).all() else np.full(4,np.nan)
                shift=(cx(warped)-cx(b))/dims if np.isfinite(warped).all() else np.full(4,np.nan)
                rows.append((scene,int(obj),rep,mode,*list(warped),*list(oracle),*list(shift),*list(b),*list(cb)))
    names=['scene','object','rep','mode']+[f'w{i}' for i in range(4)]+O+D+[f'b{i}' for i in range(4)]+[f'm{i}' for i in range(4)]
    ans=pd.DataFrame(rows,columns=names);assert not ans.duplicated(['scene','object','rep','mode']).any()
    tmp=cache/f'scene_{scene}.tmp';path=cache/f'scene_{scene}.csv.gz'
    ans.to_csv(tmp,index=False,compression='gzip');tmp.replace(path)
    (cache/f'scene_{scene}.json').write_text(json.dumps(dict(rows=len(ans),raw_sha256=A.sha_bytes(path.read_bytes()),max_geo_error=maxdiff)))
    return ans,maxdiff
def population(oracle,cov):
    rows=[]
    for (scene,obj),g in oracle.groupby(['scene','object']):
        b=g.iloc[0][[f'b{i}' for i in range(4)]].to_numpy(float)
        ind=np.rint(b).astype(int)
        d=min(b[0],b[1],SIZE-1-b[2],SIZE-1-b[3])
        for axis,(i,j) in A.AXES.items():
            length=b[j]-b[i]
            ratio=length/SIGMA
            sb='<=1' if ratio<=1 else '1–2' if ratio<=2 else '>2'
            for mode in MODES:
                r=pop_rho(cov[mode],ind[i],ind[j]);rows.append(dict(scene=scene,object=obj,axis=axis,mode=mode,edge_distance=d,size_over_sigma=ratio,size_bin=sb,clipped=bool(np.any(b[:2]==0) or np.any(b[2:]==SIZE-1)),rho_population=r,unit_uncorrelated_penalty=A.delta(np.clip(r,-.999999,.999999),1,1,0)))
    return pd.DataFrame(rows)
def analyse(protocol,raw,oracle,out,cov):
    pop=population(oracle,cov);pop.to_csv(out/'population_by_object.csv.gz',index=False)
    m=raw.merge(oracle,on=['scene','object','rep','mode'],validate='many_to_one')
    assert len(m)==len(raw)
    # Recover archived prediction center/size exactly from normalized residual.
    b=m[[f'b{i}' for i in range(4)]].to_numpy(float)
    dims=np.concatenate([b[:,2:]-b[:,:2]]*2,axis=1)
    c=np.concatenate([(b[:,2:]+b[:,:2])/2,b[:,2:]-b[:,:2]],axis=1)
    predcs=c+m[E].to_numpy(float)*dims
    pred=np.concatenate([predcs[:,:2]-predcs[:,2:]/2,predcs[:,:2]+predcs[:,2:]/2],axis=1)
    w=m[[f'w{i}' for i in range(4)]].to_numpy(float)
    inter=np.maximum(np.minimum(w[:,2:],pred[:,2:])-np.maximum(w[:,:2],pred[:,:2]),0).prod(axis=1)
    union=(w[:,2:]-w[:,:2]).prod(axis=1)+(pred[:,2:]-pred[:,:2]).prod(axis=1)-inter
    m['warp_iou']=np.divide(inter,union,out=np.full(len(m),np.nan),where=union>0)
    m['mask_valid']=np.isfinite(m[D]).all(axis=1)&np.isfinite(m[O]).all(axis=1)
    m['orig_match']=m.matched
    m['orig_match_mask_valid']=(m.matched==1)&m.mask_valid
    m['orig_match_warp_iou05']=m.orig_match_mask_valid&(m.warp_iou>=.5)
    m['stratum']=A.stratum(m.distance)
    m.groupby(['detector','mode','stratum'])[['orig_match','mask_valid','orig_match_mask_valid','orig_match_warp_iou05']].agg(['sum','count','mean']).to_csv(out/'oracle_match_retention.csv')
    # No outcome-based choice: both predeclared populations.
    summaries=[];fr=[]
    for scope,criterion in [('fixed_archived_associations','orig_match_mask_valid'),('also_warp_iou05','orig_match_warp_iou05')]:
        t=m.copy()
        t['matched']=t[criterion].astype(int)
        clean=t.copy()
        warped=t.copy();warped[E]=warped[E].to_numpy()-warped[D].to_numpy()
        # Equal populations, same proxy values, clean-relative versus warped-mask residuals.
        for ref,v in [('clean_box',clean),('warped_mask_box',warped)]:
            f,ret,_=A.per_object(v,oracle_cols=O)
            f=f.merge(pop,on=['scene','object','axis','mode'],validate='many_to_one')
            f['population_geo']=A.delta(np.clip(f.rho_population,-.95,.95),f.test_a,f.test_b,f.test_c)
            f['sampling_excess']=f.geometric-f.population_geo
            f['scope']=scope;f['reference']=ref
            cols=['diagonal_abs','geometric','population_geo','sampling_excess','oracle_geo','empirical','shrink_0_5','oas_corr']
            s=A.summary(f,cols);s['scope']=scope;s['reference']=ref;summaries.append(s);fr.append(f)
            print(scope,ref,len(f),'scored folds',flush=True)
    allf=pd.concat(fr,ignore_index=True);allf.to_csv(out/'oracle_folds.csv.gz',index=False)
    outsum=pd.concat(summaries,ignore_index=True);outsum.to_csv(out/'oracle_summary.csv',index=False)
    # Explicit paired scene differences for the primary reference change, including boundary interactions.
    comparisons=[]
    for scope,grp in allf.groupby('scope'):
      for det,gg in grp.groupby('detector'):
        for c in ['geometric','population_geo','oracle_geo','diagonal_abs','shrink_0_5']:
          vals=gg.pivot(index=['scene','object','axis','fold','mode','stratum'],columns='reference',values=c).dropna()
          change=vals.warped_mask_box-vals.clean_box
          comparisons.append(dict(scope=scope,detector=det,model=c,endpoint='warped minus clean',**A.interval(change.groupby('scene').mean())))
          q=change.unstack('mode').dropna()
          q=(q.reflect-q.wrap).groupby(['scene','stratum']).mean().unstack()
          if {'boundary','interior'}<=set(q):comparisons.append(dict(scope=scope,detector=det,model=c,endpoint='warped minus clean R-W boundary interaction',**A.interval(q.boundary-q.interior)))
    pd.DataFrame(comparisons).to_csv(out/'paired_reference_changes.csv',index=False)
    rows=[]
    for keys,g in allf.groupby(['scope','reference','detector','mode','axis','stratum','size_bin','clipped']):
        for col in ['rho_g','rho_population','rho_oracle','rho_e','geometric','population_geo','sampling_excess','diagonal_abs']:
            rows.append(dict(zip(['scope','reference','detector','mode','axis','stratum','size_bin','clipped'],keys),variable=col,n_folds=len(g),n_scenes=g.scene.nunique(),mean=g[col].mean(),mean_abs=g[col].abs().mean(),q05=g[col].quantile(.05),median=g[col].median(),q95=g[col].quantile(.95)))
    pd.DataFrame(rows).to_csv(out/'size_population_sampling.csv',index=False)
    # Oracle proxy agreement, one row per draw independent of detector matching.
    o=oracle.merge(pop[['scene','object','axis','mode','size_bin','clipped']].drop_duplicates(),on=['scene','object','mode'])
    proxy=raw.drop_duplicates(['scene','object','mode','rep'])[['scene','object','mode','rep','distance']+G]
    o=o.merge(proxy,on=['scene','object','mode','rep'],validate='many_to_one')
    o['stratum']=A.stratum(o.distance)
    stats=[]
    for keys,g in o.groupby(['mode','axis','stratum','size_bin','clipped']):
        i,j=A.AXES[keys[1]]
        for k in (i,j):
            good=g[[f'g{k}',f'o{k}']].dropna();diff=good.iloc[:,0]-good.iloc[:,1]
            stats.append(dict(zip(['mode','axis','stratum','size_bin','clipped'],keys),component='center' if k==i else 'size',n_draws=len(diff),n_scenes=g.scene.nunique(),bias=diff.mean(),mae=diff.abs().mean(),rmse=np.sqrt((diff**2).mean()),proxy_oracle_corr=good.corr().iloc[0,1] if len(good)>1 else np.nan))
    pd.DataFrame(stats).to_csv(out/'proxy_oracle_agreement.csv',index=False)
    print(outsum[(outsum.endpoint=='R-W boundary interaction')&outsum.model.isin(['geometric','population_geo','oracle_geo'])].to_string(index=False),flush=True)
def run(archive,ann_path,out):
    import cv2
    from pycocotools import mask as maskUtils
    out.mkdir(exist_ok=True,parents=True);cache=out/'mask_checkpoints';cache.mkdir(exist_ok=True)
    protocol,raw=A.read_archive(archive)
    assert (protocol['size'],protocol['sigma'],protocol['amp'],protocol['reps'])==(SIZE,SIGMA,AMP,REPS)
    ann_bytes=ann_path.read_bytes();actual=hashlib.sha256(ann_bytes).hexdigest()
    if actual!=protocol['annotations_sha256']:raise RuntimeError('COCO annotation file differs from frozen original; stop.')
    coco=json.loads(ann_bytes);infos={x['id']:x for x in coco['images']};anns={x['id']:x for x in coco['annotations']}
    scale,cov=setup()
    manifest=dict(archive_sha256=A.sha_bytes(archive.read_bytes()),annotations_sha256=actual,ids=protocol['ids'],oracle_code_sha256=A.sha_bytes(Path(__file__).read_bytes()),cv2=cv2.__version__,numpy=np.__version__,method='resize instance masks bilinear; inverse-remap bilinear REFLECT_101; threshold >= .5; visible support half-open box, original GT dims normalization; archived associations only; stricter warped IoU subset separately')
    path=out/'oracle_protocol.json'
    if path.exists() and json.loads(path.read_text())!=manifest:raise RuntimeError('Oracle protocol changed: use new output directory.')
    path.write_text(json.dumps(manifest,indent=2))
    rows=[];start=time.time()
    for k,scene in enumerate(protocol['ids'],1):
        t=raw[raw.scene==scene];p=cache/f'scene_{scene}.csv.gz';j=cache/f'scene_{scene}.json'
        if p.exists() and j.exists():
            meta=json.loads(j.read_text());assert A.sha_bytes(p.read_bytes())==meta['raw_sha256']
            ans=pd.read_csv(p);assert len(ans)==meta['rows'];err=meta['max_geo_error']
            print(f'{k}/200 cached {scene}',flush=True)
        else:
            ans,err=scene_oracle(scene,t,infos[scene],anns,protocol['seed'],scale,cache)
            print(f'{k}/200 completed {scene}; replay error {err:.2g}; elapsed {(time.time()-start)/60:.1f} min',flush=True)
        rows.append(ans)
    oracle=pd.concat(rows,ignore_index=True);oracle.to_csv(out/'mask_oracle.csv.gz',index=False)
    analyse(protocol,raw,oracle,out,cov)
    (out/'COMPLETE.json').write_text(json.dumps(dict(scenes=len(protocol['ids']),actual_warped_mask_analysis=True,scope='archived clean matches only; cannot recover unseen/new warped associations without rerunning detector inference'),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--annotations',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.archive,a.annotations,a.out)
