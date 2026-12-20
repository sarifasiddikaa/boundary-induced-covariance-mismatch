"""One-factor-at-a-time detector sensitivity; independent of original outputs."""
import argparse, json, hashlib, platform, sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parent
CONFIGS={'baseline':(35.,6.),'sigma15':(15.,6.),'sigma60':(60.,6.),'amp3':(35.,3.),'amp9':(35.,9.)}
MODES=['reflect','wrap']; DETS=['YOLO','RTDETR']; SIZE=640; REPS=32; SEED=210327
KEY=['scene','object','detector','axis','fold','mode']; OBS=['scene','object','detector','rep','mode']; MODELS=['diagonal','geometric','empirical','shrink_0_5','analytic_gate']

def delta(r,a,b,c):
    return .5*np.log1p(-r*r)+(r*r*(a+b)-2*r*c)/(2*(1-r*r))

def corr(a):
    return float(np.clip(np.corrcoef(a.T)[0,1],-.95,.95)) if np.all(a.std(0)>0) else 0.

def moments(z):
    return np.mean(z[:,0]**2),np.mean(z[:,1]**2),np.mean(z[:,0]*z[:,1])

def validate(d,scene):
    req=set(OBS+['distance','matched']+[f'{x}{i}' for x in 'eg' for i in range(4)])
    if not req<=set(d) or d.empty or set(d.scene)!={scene} or d.duplicated(OBS).any(): raise ValueError(f'Invalid raw observations for {scene}')
    if set(d['mode'])!=set(MODES) or set(d.detector)!=set(DETS) or not d.matched.isin([0,1]).all(): raise ValueError('Unexpected modes/detectors/matches')
    for _,g in d.groupby(['object','detector','mode']):
        if sorted(g.rep)!=list(range(REPS)): raise ValueError('Incomplete replicates')
    if len(d)!=d.object.nunique()*len(DETS)*len(MODES)*REPS: raise ValueError('Incomplete observation grid')
    if not np.isfinite(d[[f'g{i}' for i in range(4)]]).all().all() or not np.isfinite(d.loc[d.matched==1,[f'e{i}' for i in range(4)]]).all().all(): raise ValueError('Nonfinite geometry or matched errors')

def folds(d):
    rows=[]
    for (scene,obj,det),g in d.groupby(['scene','object','detector']):
        h={m:g[g['mode']==m].set_index('rep').sort_index() for m in MODES}
        distance=float(g.distance.iloc[0]); st='boundary' if distance<=35 else 'interior' if distance>=105 else 'middle'
        common=np.arange(REPS)[np.logical_and.reduce([v.matched.to_numpy()==1 for v in h.values()])]
        for axis,i,j in [('x',0,2),('y',1,3)]:
            for fold in [0,1]:
                tr=common[common%2==fold]; te=common[common%2!=fold]
                if min(len(tr),len(te))<8: continue
                pending=[]
                for mode,v in h.items():
                    e=v.loc[tr,[f'e{i}',f'e{j}']].to_numpy(); test=v.loc[te,[f'e{i}',f'e{j}']].to_numpy(); geo=v.loc[v.index%2==fold,[f'g{i}',f'g{j}']].to_numpy()
                    if not all(np.isfinite(x).all() for x in (e,test,geo)) or np.any(geo.std(0)==0): break
                    r=corr(geo); er=corr(e); scale=np.maximum(e.std(0,ddof=1),.01); a,b,c=moments((test-e.mean(0))/scale); train=moments((e-e.mean(0))/scale)
                    s=delta(r,a,b,c)
                    pending.append(dict(scene=scene,object=obj,detector=det,axis=axis,fold=fold,mode=mode,stratum=st,distance=distance,n_cal=len(tr),n_test=len(te),rho_g=r,rho_e=er,test_a=a,test_b=b,test_c=c,diagonal=0.,geometric=s,empirical=delta(er,a,b,c),shrink_0_5=delta(.5*er,a,b,c),analytic_gate=s if delta(r,*train)<0 else 0.))
                if len(pending)==len(MODES): rows.extend(pending)
    return pd.DataFrame(rows,columns=KEY+['stratum','distance','n_cal','n_test','rho_g','rho_e','test_a','test_b','test_c']+MODELS)

def ci(v, rng):
    v=np.asarray(v,dtype=float); n=len(v)
    if not n:return (0,np.nan,np.nan,np.nan)
    if n<2:return (n,float(v.mean()),np.nan,np.nan)
    b=v[rng.integers(0,n,(10000,n))].mean(1); lo,hi=np.quantile(b,[.0125,.9875]);return n,v.mean(),lo,hi

def summarize(t,tag,scope):
    means=[]; inter=[]; rng=np.random.default_rng(230327)
    t=t[t.stratum!='middle']
    for det,g in t.groupby('detector'):
        s=g.groupby('scene')[MODELS].mean()
        for m in MODELS:
            n,v,lo,hi=ci(s[m],rng);means.append(dict(config=tag,scope=scope,detector=det,model=m,scenes=n,mean_delta=v,lo97_5=lo,hi97_5=hi))
        p=g.pivot(index=['scene','object','axis','fold','stratum'],columns='mode',values=MODELS)
        for m in MODELS:
            if not all((m,x) in p for x in MODES):continue
            q=(p[m,'reflect']-p[m,'wrap']).dropna().groupby(['scene','stratum']).mean().unstack()
            if not {'boundary','interior'}<=set(q):continue
            q=q.dropna(subset=['boundary','interior']);v=q.boundary-q.interior
            for scene,x in v.items():inter.append(dict(config=tag,scope=scope,detector=det,model=m,scene=scene,interaction=x))
    return means,inter

def analyze(raw,ids,out):
    out.mkdir(parents=True,exist_ok=True); means=[]; inter=[]; retention=[]; common_mask=None
    for tag,d in raw.items():
        a=d.set_index(OBS).matched.astype(bool).sort_index(); common_mask=a if common_mask is None else (common_mask & a.reindex(common_mask.index,fill_value=False))
        if not a.index.equals(common_mask.index):raise ValueError('Observation grids differ across configurations')
        q=d.assign(config=tag,stratum=np.where(d.distance<=35,'boundary',np.where(d.distance>=105,'interior','middle'))).groupby(['config','scene','detector','mode','stratum']).matched.agg(['mean','count']).reset_index(); retention.append(q)
    for tag,d in raw.items():
        for scope in ['within_config','common_all_configs']:
            a=d if scope=='within_config' else d.assign(matched=common_mask.reindex(pd.MultiIndex.from_frame(d[OBS])).to_numpy().astype(int))
            t=folds(a); t.to_csv(out/f'{tag}_{scope}_folds.csv',index=False)
            m,i=summarize(t,tag,scope);means.extend(m);inter.extend(i)
    pd.DataFrame(means).to_csv(out/'baseline_comparisons.csv',index=False); pd.concat(retention).to_csv(out/'retention_by_scene.csv',index=False)
    si=pd.DataFrame(inter,columns=['config','scope','detector','model','scene','interaction']);si.to_csv(out/'scene_interactions.csv',index=False)
    rng=np.random.default_rng(230328); summary=[]; changes=[]
    for (tag,scope,det,m),g in si.groupby(['config','scope','detector','model']):
        n,v,lo,hi=ci(g.interaction,rng);summary.append(dict(config=tag,scope=scope,detector=det,model=m,scenes=n,interaction=v,lo97_5=lo,hi97_5=hi))
        if tag!='baseline':
            b=si[(si.config=='baseline')&(si.scope==scope)&(si.detector==det)&(si.model==m)].set_index('scene').interaction
            d=g.set_index('scene').interaction; q=pd.concat([d,b],axis=1,join='inner').dropna(); n,v,lo,hi=ci(q.iloc[:,0]-q.iloc[:,1],rng)
            changes.append(dict(config=tag,scope=scope,detector=det,model=m,paired_scenes=n,change_vs_baseline=v,lo97_5=lo,hi97_5=hi))
    pd.DataFrame(summary,columns=['config','scope','detector','model','scenes','interaction','lo97_5','hi97_5']).to_csv(out/'interaction_summary.csv',index=False)
    pd.DataFrame(changes,columns=['config','scope','detector','model','paired_scenes','change_vs_baseline','lo97_5','hi97_5']).to_csv(out/'paired_changes.csv',index=False)
    print(pd.DataFrame(summary).to_string(index=False),flush=True)
    print('Selected scenes:',len(ids),'All results retrospective sensitivity; not fresh-scene confirmation.',flush=True)

def run(root,full,device):
    import original_functions as f
    import cv2,torch,scipy,ultralytics
    from scipy.ndimage import gaussian_filter
    from ultralytics import YOLO,RTDETR
    protocol=json.loads((root/'results/e21/protocol.json').read_text()); ids=list(map(int,protocol['ids']))
    expected=json.loads((BASE/'expected_e21_ids.json').read_text())
    if len(ids)!=24 or sorted(ids)!=expected or len(set(ids))!=24 or any(protocol.get(k)!=v for k,v in dict(seed=SEED,reps=REPS,size=SIZE,sigma=35,amp=6,threshold=.15,iou=.5).items()):raise ValueError('Local E21 protocol does not match recovered audit. Do not proceed.')
    # Fixed random subset, independent of outcome. Full run extends subset and reuses checkpoints.
    order=np.random.default_rng(231216).permutation(sorted(ids)).tolist(); ids=order if full else order[:12]
    f.ROOT=root/'data/coco_val'; f.SIZE=SIZE; coco=json.loads((f.ROOT/'annotations/instances_val2017.json').read_text()); f.cat={c['id']:i for i,c in enumerate(sorted(coco['categories'],key=lambda x:x['id']))}; f.anns={}; info={i['id']:i for i in coco['images']}
    for a in coco['annotations']:
        if not a['iscrowd']:f.anns.setdefault(a['image_id'],[]).append(a)
    missing=[str(f.ROOT/'images'/info[s]['file_name']) for s in ids if not (f.ROOT/'images'/info[s]['file_name']).is_file()]
    if missing:raise FileNotFoundError('Missing local COCO images; no automatic download: '+str(missing[:5]))
    weights={'YOLO':root/'yolo11n.pt','RTDETR':root/'rtdetr-l.pt'}
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    device=device or ('mps' if torch.backends.mps.is_available() else 'cpu')
    meta=dict(configs={k:list(v) for k,v in CONFIGS.items()},scene_order=order,seed=SEED,reps=REPS,size=SIZE,boundary_px=35,interior_px=105,device=device,python=sys.version,platform=platform.platform(),versions=dict(numpy=np.__version__,pandas=pd.__version__,torch=torch.__version__,scipy=scipy.__version__,cv2=cv2.__version__,ultralytics=ultralytics.__version__),weights={k:sha(v) for k,v in weights.items()},annotations_sha256=sha(f.ROOT/'annotations/instances_val2017.json'),source_protocol_sha256=sha(root/'results/e21/protocol.json'),code_sha256={n:sha(BASE/n) for n in ['sensitivity.py','original_functions.py']},analysis='retrospective within-E21 sensitivity; no new scenes; pilot 12, full 24')
    cache=BASE/'checkpoints';cache.mkdir(exist_ok=True); pm=cache/'protocol.json'
    if pm.exists() and json.loads(pm.read_text())!=meta:raise ValueError('Environment/protocol changed. Move checkpoints aside before rerunning; do not mix inference environments.')
    pm.write_text(json.dumps(meta,indent=2)); print('Device:',device,'Scenes:',len(ids),'Configurations:',len(CONFIGS),'Expected predictions:',len(ids)*len(CONFIGS)*REPS*4,flush=True)
    models=None; y,x=np.mgrid[:SIZE,:SIZE].astype(np.float32); raw={}
    for tag,(sigma,amp) in CONFIGS.items():
        folder=cache/tag;folder.mkdir(exist_ok=True); imp=np.zeros(SIZE);imp[SIZE//2]=1;k=gaussian_filter(imp,sigma,mode='wrap');scale=amp/np.sum(k*k); data=[]
        for ix,scene in enumerate(ids,1):
            path=folder/f'scene_{scene}.csv'
            if path.exists():d=pd.read_csv(path);validate(d,scene);data.append(d);print(f'{tag} {ix}/{len(ids)} scene {scene}: cached',flush=True);continue
            if models is None:models={'YOLO':YOLO(str(weights['YOLO'])),'RTDETR':RTDETR(str(weights['RTDETR']))}
            im=f.load(info[scene]);bs=f.boxes(info[scene]);gt=np.array([v[2] for v in bs]);gc=np.array([v[1] for v in bs]);rows=[]
            for rep in range(REPS):
                noise=np.random.default_rng(np.random.SeedSequence([SEED,scene,rep])).standard_normal((2,SIZE,SIZE),dtype=np.float32)
                for mode in MODES:
                    field=np.stack([gaussian_filter(a,sigma,mode=mode)*scale for a in noise]); frame=cv2.remap(im,np.ascontiguousarray(x+field[0],dtype=np.float32),np.ascontiguousarray(y+field[1],dtype=np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
                    for name,model in models.items():
                        kw=dict(imgsz=SIZE,conf=.15,device=device,verbose=False,max_det=300)
                        if name=='YOLO':kw['iou']=.5
                        res=model.predict(frame,**kw)[0];p=res.boxes.xyxy.cpu().numpy();pc=res.boxes.cls.cpu().numpy().astype(int);m=f.match(gt,gc,p,pc)
                        for j,(aid,_,b) in enumerate(bs):
                            g=f.geom(field,b);e=(f.cx(m[j][0])-f.cx(b))/np.r_[b[2:]-b[:2],b[2:]-b[:2]] if j in m else np.full(4,np.nan)
                            rows.append(dict(scene=scene,object=aid,rep=rep,mode=mode,detector=name,distance=f.dist(b),matched=int(j in m),**{f'g{i}':g[i] for i in range(4)},**{f'e{i}':e[i] for i in range(4)}))
            d=pd.DataFrame(rows);validate(d,scene);tmp=path.with_suffix('.tmp');d.to_csv(tmp,index=False);tmp.replace(path);data.append(d);print(f'{tag} {ix}/{len(ids)} scene {scene}: completed',flush=True)
        raw[tag]=pd.concat(data,ignore_index=True)
    out=BASE/('full_results' if full else 'pilot_results');analyze(raw,ids,out); (out/'protocol.json').write_text(json.dumps(dict(meta,selected_ids=ids),indent=2))
    # Compare new baseline raw observations to the archived E21 observations on exactly these scenes.
    try:
        old=pd.concat([pd.read_csv(root/'results/e21'/f'scene_{s}.csv') for s in ids],ignore_index=True);new=raw['baseline'];old=old.set_index(OBS).sort_index();new=new.set_index(OBS).sort_index(); assert old.index.equals(new.index)
        both=(old.matched==1)&(new.matched==1); ec=[f'e{i}' for i in range(4)];gc=[f'g{i}' for i in range(4)]
        check=dict(rows=len(old),match_agreement=float((old.matched==new.matched).mean()),max_abs_geometry_error=float(np.max(np.abs(old[gc].to_numpy()-new[gc].to_numpy()))),mean_abs_residual_difference=float(np.mean(np.abs(old.loc[both,ec].to_numpy()-new.loc[both,ec].to_numpy()))) if both.any() else None)
    except Exception as e:check=dict(status='unverified',reason=str(e))
    (out/'archived_baseline_check.json').write_text(json.dumps(check,indent=2)); archive=BASE/'sensitivity_results.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p.is_file():z.write(p,p.name)
        for tag in CONFIGS:
            for scene in ids:
                p=cache/tag/f'scene_{scene}.csv';z.write(p,f'raw/{tag}/{p.name}')
    print('FINISHED:',archive,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--full',action='store_true');ap.add_argument('--device',choices=['cpu','mps']);a=ap.parse_args();run(a.root,a.full,a.device)
