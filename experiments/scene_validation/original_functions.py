"""Functions extracted unchanged from the supplied E21 frozen collector."""
import numpy as np
import cv2, urllib.request
from scipy.optimize import linear_sum_assignment
from pathlib import Path
def boxes(im):
    z=[]
    for a in anns.get(im['id'],[]):
        x,y,w,h=a['bbox']; b=np.clip(np.array([x,y,x+w,y+h])*np.array([SIZE/im['width'],SIZE/im['height'],SIZE/im['width'],SIZE/im['height']]),0,SIZE-1)
        if min(b[2:]-b[:2])>=20: z.append((a['id'],cat[a['category_id']],b))
    return z

def dist(b): return min(b[0],b[1],SIZE-1-b[2],SIZE-1-b[3])

def load(im):
    p=ROOT/'images'/im['file_name']; p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists():
        for base in ['https://images.cocodataset.org/val2017/','https://huggingface.co/datasets/merve/coco/resolve/main/val2017/']:
            try: urllib.request.urlretrieve(base+im['file_name'],p); assert cv2.imread(str(p)) is not None; break
            except Exception: p.unlink(missing_ok=True)
    a=cv2.imread(str(p)); assert a is not None, str(p)
    return cv2.resize(a,(SIZE,SIZE))

def match(gt,gc,p,pc):
    if not len(p): return {}
    inter=np.maximum(np.minimum(gt[:,None,2:],p[None,:,2:])-np.maximum(gt[:,None,:2],p[None,:,:2]),0).prod(2)
    iou=inter/np.maximum((gt[:,2:]-gt[:,:2]).prod(1)[:,None]+(p[:,2:]-p[:,:2]).prod(1)[None,:]-inter,1e-8)
    valid=(gc[:,None]==pc[None,:])&(iou>=.5)
    r,c=linear_sum_assignment(-valid.astype(float)*(min(len(gt),len(p))+1+iou))
    return {i:(p[j],iou[i,j]) for i,j in zip(r,c) if valid[i,j]}

def cx(b): return np.r_[(b[:2]+b[2:])/2,b[2:]-b[:2]]

def geom(f,b):
    l,t,r,bot=np.rint(b).astype(int); mx=(l+r)//2; my=(t+bot)//2
    u,v=f; L,R=u[my,l],u[my,r]; T,B=v[t,mx],v[bot,mx]
    return -np.array([(L+R)/2,(T+B)/2,R-L,B-T])/(np.r_[b[2:]-b[:2],b[2:]-b[:2]])
