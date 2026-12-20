"""Prospective scene validation; writes only under this package, never source repository."""
import argparse,hashlib,json,os,platform,sys,urllib.request,zipfile,re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter,gaussian_filter1d
from scipy.optimize import linear_sum_assignment
import analysis as A
import previous_sensitivity as old
BASE=Path(__file__).resolve().parent
SEED=261218; N=200; SIZE=640; REPS=32; SIGMA=35.; AMP=6.
MODES=('reflect','wrap','reflect_vm')
# Primary uses the original 2-mode matching population; VM is a secondary 3-mode check.
# Fixed stricter postprocessing thresholds, obtained from the same detector forward pass.
MATCHES={'original':(.15,.5),'confidence025':(.25,.5),'iou060':(.15,.6)}
IDCOLS={'scene','scene_id','image_id','coco_id','source_id','imageid','cocoid','sceneid'}
IDKEYS={'ids','scene_ids','image_ids','selected_ids','scene_order','train_ids','test_ids','val_ids','development_ids','validation_ids','exclude','excluded_ids'}

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def collect_ids(obj,ids,active=False):
    if isinstance(obj,dict):
        for k,v in obj.items():collect_ids(v,ids,active or str(k).lower() in IDKEYS|IDCOLS)
    elif isinstance(obj,list):
        for v in obj:collect_ids(v,ids,active)
    elif active and (isinstance(obj,int) or isinstance(obj,str) and obj.isdigit()):ids.add(int(obj))

def exclusions(root,coco_ids):
    known=set(json.loads((BASE/'known_exclusions.json').read_text())); sources=[];errors=[]
    for name in ['split_manifest.json','recovery_e10_manifest.json','recovery_e11_manifest.json']:
        p=root/'data/coco_val'/name
        if not p.is_file():raise FileNotFoundError(f'Required historical exclusion manifest missing: {p}')
        found=set();collect_ids(json.loads(p.read_text()),found,True);known.update(found);sources.append(dict(path=str(p.relative_to(root)),ids=len(found)))
    for p in (root/'data/coco128').rglob('*.jpg'):
        if p.stem.isdigit():known.add(int(p.stem))
    for p in sorted((root/'results').rglob('*')):
        if not p.is_file():continue
        found=set();m=re.fullmatch(r'scene_(\d+)(?:\.[^.]+)+',p.name)
        if m:found.add(int(m[1]))
        try:
            if p.suffix=='.json' and any(k in p.name.lower() for k in ('protocol','manifest','split','scene','config')):
                collect_ids(json.loads(p.read_text()),found,True if 'manifest' in p.name.lower() else False)
            elif p.suffix=='.csv' or p.name.endswith('.csv.gz'):
                cols=[c for c in pd.read_csv(p,nrows=0).columns if c.lower() in IDCOLS]
                if cols:
                    for t in pd.read_csv(p,usecols=cols,chunksize=100000):
                        for c in cols:
                            vals=pd.to_numeric(t[c],errors='coerce').dropna();found.update(vals[vals%1==0].astype(int))
        except Exception as e:errors.append(dict(path=str(p.relative_to(root)),error=str(e)))
        found&=coco_ids
        if found:known.update(found);sources.append(dict(path=str(p.relative_to(root)),ids=len(found)))
    return known&coco_ids,sources,errors

def match(gt,gc,p,pc,threshold):
    if not len(p):return {}
    inter=np.maximum(np.minimum(gt[:,None,2:],p[None,:,2:])-np.maximum(gt[:,None,:2],p[None,:,:2]),0).prod(2)
    iou=inter/np.maximum((gt[:,2:]-gt[:,:2]).prod(1)[:,None]+(p[:,2:]-p[:,:2]).prod(1)[None,:]-inter,1e-8)
    valid=(gc[:,None]==pc[None,:])&(iou>=threshold);r,c=linear_sum_assignment(-valid.astype(float)*(min(len(gt),len(p))+1+iou))
    return {i:p[j] for i,j in zip(r,c) if valid[i,j]}

def field_parameters():
    imp=np.zeros(SIZE);imp[SIZE//2]=1;k=gaussian_filter(imp,SIGMA,mode='wrap');norm=np.sum(k*k);H=gaussian_filter1d(np.eye(SIZE),SIGMA,axis=0,mode='reflect');v=(H*H).sum(1);M=norm/np.sqrt(np.outer(v,v));return AMP/norm,M.astype(np.float32)

def fields(noise,scale,M):
    R=np.stack([gaussian_filter(a,SIGMA,mode='reflect')*scale for a in noise]);W=np.stack([gaussian_filter(a,SIGMA,mode='wrap')*scale for a in noise]);return {'reflect':R,'wrap':W,'reflect_vm':R*M}

def load_image(im,root):
    import cv2
    p=root/'data/coco_val/images'/im['file_name']
    if not p.is_file():
        p=BASE/'downloaded_images'/im['file_name'];p.parent.mkdir(exist_ok=True)
        if not p.is_file():
            tmp=p.with_suffix('.tmp');url='https://images.cocodataset.org/val2017/'+im['file_name']
            try:
                with urllib.request.urlopen(url,timeout=60) as r,open(tmp,'wb') as f:
                    while True:
                        b=r.read(1024*1024)
                        if not b:break
                        f.write(b)
                tmp.replace(p)
            finally:tmp.unlink(missing_ok=True)
    a=cv2.imread(str(p));
    if a is None:raise ValueError(f'Unreadable image: {p}')
    return cv2.resize(a,(SIZE,SIZE)),sha(p)

def write_csv(t,p):
    tmp=p.with_name(p.name+'.tmp');t.to_csv(tmp,index=False,compression='gzip' if p.name.endswith('.gz') else None);tmp.replace(p)

def validate_raw(t,scene,nobjects):
    if set(t.scene)!={scene} or set(t.detector)!=set(old.DETS) or set(t['mode'])!=set(MODES) or set(t.match_setting)!=set(MATCHES):raise ValueError('Unexpected raw protocol')
    if t.duplicated(['match_setting']+old.OBS).any() or len(t)!=nobjects*2*3*32*len(MATCHES):raise ValueError('Incomplete or duplicate raw rows')
    if not t.matched.isin([0,1]).all() or not np.isfinite(t[[f'g{i}' for i in range(4)]]).all().all() or not np.isfinite(t.loc[t.matched==1,[f'e{i}' for i in range(4)]]).all().all():raise ValueError('Invalid raw values')
    for _,g in t.groupby(['match_setting','object','detector','mode']):
        if sorted(g.rep)!=list(range(REPS)):raise ValueError('Missing replicates')

def run(root,device):
    import cv2,torch,scipy,ultralytics
    from ultralytics import YOLO,RTDETR
    import original_functions as f
    root=root.resolve();ann=root/'data/coco_val/annotations/instances_val2017.json';weights={'YOLO':root/'yolo11n.pt','RTDETR':root/'rtdetr-l.pt'}
    # Match known annotations and weights so new results use the same detector versions/data as previous experiments.
    expected=json.loads((BASE/'source_fingerprints.json').read_text());hashes={k:sha(v) for k,v in weights.items()};ann_hash=sha(ann)
    if hashes!=expected['weights'] or ann_hash!=expected['annotations_sha256']:raise ValueError('Original annotations or detector weights differ from archived E21. Do not mix protocols.')
    coco=json.loads(ann.read_text());f.SIZE=SIZE;f.ROOT=root/'data/coco_val';f.cat={c['id']:i for i,c in enumerate(sorted(coco['categories'],key=lambda x:x['id']))};f.anns={};info={i['id']:i for i in coco['images']}
    for a in coco['annotations']:
        if not a['iscrowd']:f.anns.setdefault(a['image_id'],[]).append(a)
    excluded,sources,errors=exclusions(root,set(info));eligible=[]
    for scene in sorted(set(info)-excluded):
        boxes=f.boxes(info[scene]);distances=[f.dist(b) for _,_,b in boxes]
        if any(d<=35 for d in distances) and any(d>=105 for d in distances):eligible.append(scene)
    if len(eligible)<100:raise RuntimeError(f'Only {len(eligible)} fresh eligible scenes after exclusions; do not relax without protocol review.')
    ids=np.random.default_rng(SEED).permutation(eligible)[:N].tolist();device=device or ('mps' if torch.backends.mps.is_available() else 'cpu')
    meta=dict(ids=ids,target_n=N,available_eligible=len(eligible),selection='fixed seed; up to 200 from all remaining annotation-eligible scenes, minimum 100; no outcome selection',excluded_ids=sorted(excluded),seed=SEED,sigma=SIGMA,amp=AMP,size=SIZE,reps=REPS,modes=list(MODES),match_settings={k:list(v) for k,v in MATCHES.items()},device=device,versions=dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,cv2=cv2.__version__,torch=torch.__version__,ultralytics=ultralytics.__version__),weights=hashes,annotations_sha256=ann_hash,code={n:sha(BASE/n) for n in ['fresh.py','analysis.py','original_functions.py','previous_sensitivity.py','known_exclusions.json']},primary='two-mode reflect/wrap common matches, original thresholds, fixed 0.5 clipped empirical correlation vs diagonal, equal scene means over boundary/interior records; both detectors upper 97.5% scene-bootstrap bounds <0; no tuning or early stopping',secondary='geometric and empirical comparisons, gate, boundary interactions, VM 3-mode common matches, stricter confidence and IoU matching, descriptive intervals only')
    cache=BASE/'fresh_checkpoints';cache.mkdir(exist_ok=True);protocol=cache/'protocol.json'
    if protocol.exists() and json.loads(protocol.read_text())!=meta:raise RuntimeError('Frozen protocol changed. Restore original environment; do not mix checkpoints.')
    if not protocol.exists():protocol.write_text(json.dumps(meta,indent=2))
    (cache/'exclusion_audit.json').write_text(json.dumps(dict(sources=sources,errors=errors,known_limit='fresh relative to recovered archives, local historical manifests and discoverable scene identifiers; cannot prove absence from unrecorded experiments or detector training'),indent=2))
    print(f'Frozen {len(ids)} scenes; {len(ids)*32*3*2} model predictions; device {device}; {len(errors)} exclusion scan warnings',flush=True)
    scale,M=field_parameters();y,x=np.mgrid[:SIZE,:SIZE].astype(np.float32);models=None
    for n,scene in enumerate(ids,1):
        p=cache/f'scene_{scene}.csv.gz';im_meta=cache/f'scene_{scene}.json';bs=f.boxes(info[scene]);gt=np.array([v[2] for v in bs]);gc=np.array([v[1] for v in bs]);dims=np.concatenate([gt[:,2:]-gt[:,:2]]*2,axis=1)
        if p.exists() and im_meta.exists():
            d=pd.read_csv(p);validate_raw(d,scene,len(bs));assert sha(p)==json.loads(im_meta.read_text())['raw_sha256'];print(f'{n}/{len(ids)} cached: {scene}',flush=True);continue
        im,image_sha=load_image(info[scene],root)
        if models is None:models={'YOLO':YOLO(str(weights['YOLO'])),'RTDETR':RTDETR(str(weights['RTDETR']))}
        rows=[]
        for rep in range(REPS):
            noise=np.random.default_rng(np.random.SeedSequence([SEED,scene,rep])).standard_normal((2,SIZE,SIZE),dtype=np.float32)
            for mode,field in fields(noise,scale,M).items():
                frame=cv2.remap(im,np.ascontiguousarray(x+field[0],dtype=np.float32),np.ascontiguousarray(y+field[1],dtype=np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
                geo=[f.geom(field,b) for _,_,b in bs]
                for det,model in models.items():
                    kw=dict(imgsz=SIZE,conf=.15,device=device,verbose=False,max_det=300)
                    if det=='YOLO':kw['iou']=.5
                    res=model.predict(frame,**kw)[0];pb=res.boxes.xyxy.cpu().numpy();pc=res.boxes.cls.cpu().numpy().astype(int);conf=res.boxes.conf.cpu().numpy()
                    for setting,(conf_min,iou_min) in MATCHES.items():
                        take=conf>=conf_min;m=match(gt,gc,pb[take],pc[take],iou_min)
                        for j,(aid,_,b) in enumerate(bs):
                            e=(f.cx(m[j])-f.cx(b))/dims[j] if j in m else np.full(4,np.nan)
                            rows.append((scene,aid,rep,mode,det,f.dist(b),int(j in m),setting,*geo[j],*e))
        d=pd.DataFrame(rows,columns=['scene','object','rep','mode','detector','distance','matched','match_setting']+[f'g{i}' for i in range(4)]+[f'e{i}' for i in range(4)]);validate_raw(d,scene,len(bs));write_csv(d,p);im_meta.write_text(json.dumps(dict(image_sha256=image_sha,raw_sha256=sha(p),rows=len(d))));print(f'{n}/{len(ids)} completed: {scene}',flush=True)
    # Do not score or declare success until every selected scene is collected.
    out=BASE/'fresh_results';out.mkdir(exist_ok=True);d=pd.concat([pd.read_csv(cache/f'scene_{s}.csv.gz') for s in ids],ignore_index=True);summary=[];scene_scores=[];elig=[]
    for setting in MATCHES:
        for scope,modes in [('two_mode',MODES[:2]),('three_mode',MODES)]:
            if scope=='three_mode' and setting!='original':continue
            a=d[(d.match_setting==setting)&d['mode'].isin(modes)];t=A.folds(a,specs=A.SPECS[:1],modes=modes);write_csv(t,out/f'{scope}_{setting}_folds.csv.gz')
            pairs=(('reflect','wrap'),) if scope=='two_mode' else (('reflect','wrap'),('reflect_vm','wrap'),('reflect','reflect_vm'))
            u,v=A.summarize(t,35,f'{scope}_{setting}',pairs=pairs);summary.append(u);scene_scores.append(v)
            rr=a.assign(stratum=np.where(a.distance<=35,'boundary',np.where(a.distance>=105,'interior','middle'))).groupby(['scene','detector','mode','stratum']).matched.agg(['mean','count']).reset_index();rr['setting']=setting;rr['scope']=scope;elig.append(rr)
    s=pd.concat(summary,ignore_index=True);s.to_csv(out/'summary.csv',index=False);write_csv(pd.concat(scene_scores),out/'scene_scores.csv.gz');pd.concat(elig).to_csv(out/'retention_by_scene.csv',index=False)
    primary=s[(s.config=='two_mode_original')&(s.endpoint=='overall_NLL_vs_diagonal')&(s.model=='shrink_0_5')];criterion=bool(set(primary.detector)==set(old.DETS) and (primary.hi97_5<0).all());primary.to_csv(out/'primary.csv',index=False)
    (out/'decision.json').write_text(json.dumps(dict(criterion_met=criterion,selected_scenes=len(ids),exclusion_scan_errors=len(errors),qualification='Conditional on common matched detections. Independent of documented study scene sets, not a new unseen-object or training-independent estimator; calibration is within object on opposite parity.',confirmatory_status='prospectively fixed in this code; not externally preregistered; inspect exclusion audit before claiming independence'),indent=2));print(primary.to_string(index=False),flush=True);print('Fixed criterion met:',criterion,flush=True)
    archive=BASE/'spl_revision_results.zip';tmp=archive.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for folder in [BASE/'retrospective_results',out,cache]:
            for p in sorted(folder.iterdir()):
                if p.is_file():z.write(p,str(p.relative_to(BASE)))
        for name in ['fresh.py','analysis.py','previous_sensitivity.py','original_functions.py','known_exclusions.json','source_fingerprints.json','README.txt']:z.write(BASE/name,name)
    tmp.replace(archive);print('FINISHED:',archive,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--device',choices=['cpu','mps']);a=p.parse_args();run(a.root,a.device)
