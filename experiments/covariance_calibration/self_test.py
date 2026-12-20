"""Synthetic end-to-end scoring/association checks, not real COCO results."""
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
import audit as A
import oracle as O
rng=np.random.default_rng(987)
assert abs(A.delta(1/3,1,1,0)-0.066108482171808)<1e-5
C,lam=A.oas_cov(rng.normal(size=(16,2)))
assert 0<=lam<=1 and np.linalg.eigvalsh(C).min()>0
assert np.allclose(O.corners(O.cx(np.array([5.,10.,50.,40.]))),[5,10,50,40])
assert O.iou(np.array([0.,0.,2.,2.]),np.array([0.,0.,2.,2.]))==1
assert np.allclose(O.bbox_from_mask(np.pad(np.ones((3,4)),((2,0),(1,0)))),[1,2,5,5])
raw=[];oracle=[]
for scene in (11,22,33):
 for obj,b in ((1,np.array([0.,10.,35.,45.])),(2,np.array([200.,200.,270.,260.]))):
  for rep in range(32):
   for mode in A.MODES:
    d=rng.normal(0,.02,4)
    w=O.corners(O.cx(b)+d*np.r_[b[2:]-b[:2],b[2:]-b[:2]])
    g=d+rng.normal(0,.01,4)
    oracle.append((scene,obj,rep,mode,*w,*d,*d,*b,*b))
    for det in ('RTDETR','YOLO'):
      e=d+rng.normal(0,.025,4)
      raw.append((scene,obj,rep,mode,det,0. if obj==1 else 200.,1,*g,*e))
r=pd.DataFrame(raw,columns=['scene','object','rep','mode','detector','distance','matched']+O.G+O.E)
o=pd.DataFrame(oracle,columns=['scene','object','rep','mode']+[f'w{i}' for i in range(4)]+O.O+O.D+[f'b{i}' for i in range(4)]+[f'm{i}' for i in range(4)])
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp);scale,cov=O.setup()
 O.analyse({'ids':[11,22,33]},r,o,p,cov)
 t=pd.read_csv(p/'oracle_summary.csv')
 assert len(t)>0 and set(t['reference'])=={'clean_box','warped_mask_box'}
 assert (p/'paired_reference_changes.csv').stat().st_size>0
 assert (p/'proxy_oracle_agreement.csv').stat().st_size>0
 print('PASS: synthetic covariance/OAS, bounding boxes, reference pairing, population and oracle summaries')
print('Real COCO mask warping is not executed in this test; requires OpenCV and COCO instance annotations.')
