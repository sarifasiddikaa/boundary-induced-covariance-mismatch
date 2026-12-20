"""Fixed-design follow-up on previously studied scenes; never changes original repo."""
import argparse, hashlib, json, sys, zipfile, io
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
import analysis as A
import fresh as F
import original_functions as O
import previous_sensitivity as S
BASE=Path(__file__).resolve().parent
P=json.loads((BASE/'baseline_protocol.json').read_text()); META=json.loads((BASE/'baseline_checksums.json').read_text())
IDS=P['ids']; SUB=IDS[:100]; SIZE=640; REPS=32; SEED=P['seed']; AMP=6.; SIGMA=35.
# Frozen before new inference. The subset is the first 100 in the original randomized order.
EXTRA=('reflect_blur','wrap_blur','reflect_s15','wrap_s15','reflect_s60','wrap_s60')
COLS=['scene','object','rep','mode','detector','distance','matched']+[f'g{i}' for i in range(4)]+[f'e{i}' for i in range(4)]
KEY=['scene','object','detector','rep','mode']
Y,X=np.mgrid[:SIZE,:SIZE].astype(np.float32)

def scale(s):
    k=np.zeros(SIZE); k[SIZE//2]=1; k=gaussian_filter(k,s,mode='wrap',truncate=4.); return AMP/np.sum(k*k)
SCALES={s:scale(s) for s in (15.,35.,60.)}

def noise_for(scene,rep):
    return np.random.default_rng(np.random.SeedSequence([SEED,scene,rep])).standard_normal((2,SIZE,SIZE),dtype=np.float32)

def crop_field(noise,scene,rep,sigma=35.):
    # Retain the original noise in the central 640x640 region. Independent Gaussian halo.
    # At least one entire truncated-kernel radius on every side: no boundary contribution.
    h=int(4*sigma+.5); n=SIZE+2*h
    pad=np.random.default_rng(np.random.SeedSequence([SEED,scene,rep,31001])).standard_normal((2,n,n),dtype=np.float32)
    pad[:,h:h+SIZE,h:h+SIZE]=noise
    return np.stack([(gaussian_filter(a,sigma,mode='constant',cval=0.,truncate=4.)*SCALES[sigma])[h:h+SIZE,h:h+SIZE] for a in pad])

def field(noise,sigma,mode):
    return np.stack([gaussian_filter(a,sigma,mode=mode,truncate=4.)*SCALES[sigma] for a in noise])

def conditions(scene,rep):
    noise=noise_for(scene,rep)
    yield 'crop',crop_field(noise,scene,rep),False
    if scene in SUB:
        for mode in ('reflect','wrap'): yield mode+'_blur',field(noise,35.,mode),True
        for sigma in (15.,60.):
            for mode in ('reflect','wrap'):yield mode+'_s'+str(int(sigma)),field(noise,sigma,mode),False

def get_baseline(previous,scene):
    name=f'fresh_checkpoints/scene_{scene}.csv.gz'; p=previous/name
    if p.is_file(): b=p.read_bytes()
    else:
        zp=previous/'spl_revision_results.zip'
        if not zp.is_file(): zp=previous.parent/'spl_revision_results.zip'
        if not zp.is_file(): raise FileNotFoundError(f'Missing original checkpoint and results ZIP: {p}')
        with zipfile.ZipFile(zp) as z:b=z.read(name)
    if hashlib.sha256(b).hexdigest()!=META[str(scene)]['raw_sha256']:raise ValueError(f'Previous checkpoint checksum mismatch: {scene}')
    t=pd.read_csv(io.BytesIO(b),compression='gzip')
    if len(t)!=META[str(scene)]['rows']:raise ValueError('Previous row count mismatch')
    return t[t.match_setting=='original'][COLS].copy()

def get_image(root,previous,im):
    import cv2
    name=im['file_name']; paths=[root/'data/coco_val/images'/name,previous/'downloaded_images'/name]
    for p in paths:
        if p.is_file() and F.sha(p)==META[str(im['id'])]['image_sha256']:
            a=cv2.imread(str(p));
            if a is not None:return cv2.resize(a,(SIZE,SIZE))
    raise FileNotFoundError(f'Original image missing or changed: {name}. Restore original cached image under {previous}/downloaded_images; no substitute images allowed.')

def validate(t,scene,objects,modes):
    if set(t.scene)!={scene} or set(t.object)!=set(objects) or set(t.detector)!=set(S.DETS) or set(t['mode'])!=set(modes):raise ValueError('Invalid scene grid')
    if t.duplicated(KEY).any() or len(t)!=len(objects)*len(modes)*2*REPS:raise ValueError('Missing/duplicate rows')
    if not t.matched.isin([0,1]).all() or not np.isfinite(t[[f'g{i}' for i in range(4)]]).all().all() or not np.isfinite(t.loc[t.matched==1,[f'e{i}' for i in range(4)]]).all().all():raise ValueError('Invalid values')
    for _,g in t.groupby(['object','detector','mode']):
        if sorted(g.rep)!=list(range(REPS)):raise ValueError('Replicate grid mismatch')

def collect(root,previous,cache):
    import cv2,torch,scipy,ultralytics
    from ultralytics import YOLO,RTDETR
    if len(IDS)!=200 or len(set(IDS))!=200 or len(SUB)!=100:raise ValueError('Unexpected prior protocol')
    ann=root/'data/coco_val/annotations/instances_val2017.json'; weights={'YOLO':root/'yolo11n.pt','RTDETR':root/'rtdetr-l.pt'}
    if F.sha(ann)!=P['annotations_sha256'] or {k:F.sha(v) for k,v in weights.items()}!=P['weights']:raise ValueError('Annotations or detector weights changed')
    for n,h in P['code'].items():
        if F.sha(BASE/n)!=h:raise ValueError(f'Original source changed: {n}')
    versions=dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,cv2=cv2.__version__,torch=torch.__version__,ultralytics=ultralytics.__version__)
    if versions!=P['versions']:raise ValueError('Environment differs from the original run. Do not combine baseline predictions across changed software versions.')
    device=P['device']
    if device=='mps' and not torch.backends.mps.is_available():raise RuntimeError('Original MPS device unavailable')
    coco=json.loads(ann.read_text());O.SIZE=SIZE;O.cat={c['id']:i for i,c in enumerate(sorted(coco['categories'],key=lambda x:x['id']))};O.anns={};info={i['id']:i for i in coco['images']}
    for a in coco['annotations']:
        if not a['iscrowd']:O.anns.setdefault(a['image_id'],[]).append(a)
    # Verify all baseline and image inputs before starting any expensive inference.
    for scene in IDS:
        t=get_baseline(previous,scene); bs=O.boxes(info[scene]);validate(t,scene,[x[0] for x in bs],P['modes']);get_image(root,previous,info[scene])
    protocol=dict(scene_ids=IDS,subset_ids=SUB,selection='All previously studied 200 scenes for crop; first 100 in prior random order for blur and sigma sensitivity, no new independent scene claims',seed=SEED,reps=REPS,size=SIZE,amp=AMP,blur_sigma_px=2.,blur_kernel=17,blur_border='REFLECT_101',blur_order='warp then uniform Gaussian blur, uint8; not physical turbulence PSF',crop_halo_px=140,crop_halo_seed_suffix=31001,conditions=['crop']+list(EXTRA),baseline_protocol_sha256=F.sha(BASE/'baseline_protocol.json'),baseline_checksums_sha256=F.sha(BASE/'baseline_checksums.json'),code={n:F.sha(BASE/n) for n in ['extension.py','analysis.py','fresh.py','original_functions.py','previous_sensitivity.py']},device=device,versions=versions,matching=[.15,.5],scoring='original even/odd calibration, clip .95, floor .01, min 8; descriptive 97.5% scene-bootstrap intervals; comparisons conditional on common matches')
    pp=cache/'protocol.json'
    if pp.exists() and json.loads(pp.read_text())!=protocol:raise RuntimeError('Follow-up protocol changed; do not mix checkpoints')
    if not pp.exists():pp.write_text(json.dumps(protocol,indent=2))
    print('Verified 200 baseline checkpoints and images. 51,200 new detector predictions; device',device,flush=True)
    models=None
    for n,scene in enumerate(IDS,1):
        p=cache/f'scene_{scene}.csv.gz'; mp=cache/f'scene_{scene}.json';bs=O.boxes(info[scene]);obj=[v[0] for v in bs]; modes=['crop']+list(EXTRA if scene in SUB else ())
        if p.exists() and mp.exists():
            validate(pd.read_csv(p),scene,obj,modes)
            if F.sha(p)!=json.loads(mp.read_text())['sha256']:raise ValueError('Checkpoint checksum mismatch')
            print(f'{n}/200 cached: {scene}',flush=True);continue
        im=get_image(root,previous,info[scene]);gt=np.array([v[2] for v in bs]);gc=np.array([v[1] for v in bs]);dims=np.concatenate([gt[:,2:]-gt[:,:2]]*2,axis=1)
        if models is None:models={'YOLO':YOLO(str(weights['YOLO'])),'RTDETR':RTDETR(str(weights['RTDETR']))}
        rows=[]
        for rep in range(REPS):
            for mode,g,blur in conditions(scene,rep):
                frame=cv2.remap(im,np.ascontiguousarray(X+g[0],dtype=np.float32),np.ascontiguousarray(Y+g[1],dtype=np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
                if blur:frame=cv2.GaussianBlur(frame,(17,17),2.,sigmaY=2.,borderType=cv2.BORDER_REFLECT_101)
                geo=[O.geom(g,b) for _,_,b in bs]
                for det,model in models.items():
                    kw=dict(imgsz=SIZE,conf=.15,device=device,verbose=False,max_det=300)
                    if det=='YOLO':kw['iou']=.5
                    res=model.predict(frame,**kw)[0];pb=res.boxes.xyxy.cpu().numpy();pc=res.boxes.cls.cpu().numpy().astype(int);conf=res.boxes.conf.cpu().numpy();take=conf>=.15;m=F.match(gt,gc,pb[take],pc[take],.5)
                    for j,(aid,_,b) in enumerate(bs):
                        e=(O.cx(m[j])-O.cx(b))/dims[j] if j in m else np.full(4,np.nan)
                        rows.append((scene,aid,rep,mode,det,O.dist(b),int(j in m),*geo[j],*e))
        t=pd.DataFrame(rows,columns=COLS);validate(t,scene,obj,modes);F.write_csv(t,p);mp.write_text(json.dumps(dict(sha256=F.sha(p),rows=len(t),image_sha256=META[str(scene)]['image_sha256'])));print(f'{n}/200 completed: {scene}',flush=True)

def analyze(previous,cache,out):
    # All new inference must finish before analysis. Same object/axis/fold/replicate matching.
    base=pd.concat([get_baseline(previous,s) for s in IDS],ignore_index=True)
    new=pd.concat([pd.read_csv(cache/f'scene_{s}.csv.gz') for s in IDS],ignore_index=True)
    d=pd.concat([base,new],ignore_index=True); out.mkdir(exist_ok=True)
    summaries=[];scenes=[];ret=[];changes=[]
    def score(tag,modes,ids,sigma=35.,regimes=('fixed','normalized'),pairs=None):
        a=d[d.scene.isin(ids)&d['mode'].isin(modes)];t=A.folds(a,specs=A.SPECS[:1],modes=modes)
        F.write_csv(t,out/f'{tag}_folds.csv.gz')
        pairs=pairs or ((modes[0],modes[1]),)
        for r in regimes:
            u,v=A.summarize(t,sigma,tag,r,pairs);summaries.append(u);scenes.append(v)
            b,i=(35,105) if r=='fixed' else (sigma,3*sigma)
            rr=a.assign(stratum=np.where(a.distance<=b,'boundary',np.where(a.distance>=i,'interior','middle'))).groupby(['scene','detector','mode','stratum']).matched.agg(['mean','count']).reset_index();rr['config']=tag;rr['regime']=r;ret.append(rr)
        return t
    score('crop_three_mode',('reflect','wrap','crop'),IDS,pairs=(('reflect','wrap'),('reflect','crop'),('wrap','crop')))
    # Pairwise comparisons also report pair-specific eligible populations.
    score('reflect_crop',('reflect','crop'),IDS);score('wrap_crop',('wrap','crop'),IDS)
    score('baseline_subset',('reflect','wrap'),SUB)
    for label,sigma in [('blur',35.),('s15',15.),('s60',60.)]:
        r,w='reflect_'+label,'wrap_'+label
        score(label,(r,w),SUB,sigma)
        # Four-way common matches: compare the original and modified R-W interaction on identical records.
        t=score(label+'_common',('reflect','wrap',r,w),SUB,sigma,('fixed',),pairs=(('reflect','wrap'),(r,w)))
        for det,g in t.groupby('detector'):
            g=g.assign(stratum=np.where(g.distance<=35,'boundary',np.where(g.distance>=105,'interior','middle')));g=g[g.stratum!='middle'];p=g.pivot(index=['scene','object','axis','fold','stratum'],columns='mode',values=S.MODELS)
            for m in S.MODELS:
                if not all((m,x) in p for x in ('reflect','wrap',r,w)):continue
                q=((p[m,r]-p[m,w])-(p[m,'reflect']-p[m,'wrap'])).dropna().groupby(['scene','stratum']).mean().unstack()
                v=(q.boundary-q.interior).dropna() if {'boundary','interior'}<=set(q) else pd.Series(dtype=float)
                changes.append(dict(config=label,detector=det,model=m,endpoint='change_in_boundary_interaction_vs_baseline_common_matches_fixed_strata',**A.interval(v)))
        # Mode-specific shrinkage/geometry estimates for common-matched subset, with per-mode scene weights.
        for det,g in t.groupby('detector'):
            g=g[(g.distance<=35)|(g.distance>=105)]
            for mode,h in g.groupby('mode'):
                for m in S.MODELS:
                    changes.append(dict(config=label,detector=det,mode=mode,model=m,endpoint='mode_specific_NLL_vs_diagonal_common_matches_fixed_strata',**A.interval(h.groupby('scene')[m].mean())))
    pd.concat(summaries,ignore_index=True).to_csv(out/'summary.csv',index=False);F.write_csv(pd.concat(scenes,ignore_index=True),out/'scene_scores.csv.gz');pd.concat(ret,ignore_index=True).to_csv(out/'retention.csv',index=False);pd.DataFrame(changes).to_csv(out/'paired_changes.csv',index=False)
    (out/'scope.json').write_text(json.dumps(dict(scenes=200,subset=100,new_predictions=51200,claim='Follow-up on reused scenes, not new independent validation. Crop is a stationary finite-kernel comparator; blur is a uniform post-warp Gaussian control, not a spatially varying PSF. Normalized regimes use changing strata; compare fixed strata on four-way common matches for paired changes. All intervals descriptive, not simultaneous or confirmatory.'),indent=2))
    archive=BASE/'spl_final_experiment_results.zip';tmp=archive.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for folder in (cache,out):
            for p in sorted(folder.iterdir()):
                if p.is_file():z.write(p,str(p.relative_to(BASE)))
        for name in ('extension.py','analysis.py','fresh.py','original_functions.py','previous_sensitivity.py','known_exclusions.json','baseline_protocol.json','baseline_checksums.json','README.txt','self_test.py','run_all.sh'):z.write(BASE/name,name)
    tmp.replace(archive);print(pd.concat(summaries).query("model == 'geometric' and regime == 'fixed'").to_string(index=False),flush=True);print('FINISHED:',archive,flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--previous',type=Path,required=True);a=p.parse_args();cache=BASE/'checkpoints';cache.mkdir(exist_ok=True);collect(a.root,a.previous,cache);analyze(a.previous,cache,BASE/'results')
if __name__=='__main__':main()
