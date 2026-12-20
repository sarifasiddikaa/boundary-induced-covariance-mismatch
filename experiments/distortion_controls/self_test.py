"""Local numerical and synthetic smoke tests (no detector weights or images needed)."""
import tempfile
from pathlib import Path
import numpy as np, pandas as pd
import extension as E, fresh as F, analysis as A
from scipy.ndimage import gaussian_filter

def main():
    n=E.noise_for(E.IDS[0],0); assert n.shape==(2,640,640)
    s,m=F.field_parameters(); assert s==E.SCALES[35.]
    original=F.fields(n,s,m)
    for mode in ('reflect','wrap'):assert np.array_equal(E.field(n,35.,mode),original[mode])
    crop=E.crop_field(n,E.IDS[0],0);assert crop.shape==n.shape and np.isfinite(crop).all()
    assert np.array_equal(crop,E.crop_field(n,E.IDS[0],0))
    assert np.array_equal(crop[:,140:500,140:500],original['wrap'][:,140:500,140:500])
    # Independent halo leaves the variance of every retained point exactly A^2 in the separable model.
    k=np.zeros(640);k[320]=1;k=gaussian_filter(k,35.,mode='wrap');assert abs(E.SCALES[35.]**2*np.sum(k*k)**2-36)<1e-10
    assert len(E.IDS)*64+len(E.SUB)*6*64==51200
    rng=np.random.default_rng(43);rows=[];modes=('reflect','wrap','crop','reflect_blur','wrap_blur')
    for scene in (1,2,3):
        for obj,d in [(10,5),(20,150)]:
            for rep in range(32):
                for mode in modes:
                    for det in ('YOLO','RTDETR'):
                        rows.append((scene,obj,rep,mode,det,d,1,*rng.normal(size=4),*rng.normal(size=4)))
    df=pd.DataFrame(rows,columns=E.COLS)
    E.validate(df[df.scene==1],1,[10,20],modes)
    for subset in [modes[:3],('reflect','wrap','reflect_blur','wrap_blur')]:
        t=A.folds(df[df['mode'].isin(subset)],specs=A.SPECS[:1],modes=subset)
        u,v=A.summarize(t,35.,'test',pairs=((subset[0],subset[1]),));assert len(u)==20 and set(u.n)=={3} and np.isfinite(u['mean']).all()
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'data.csv.gz';F.write_csv(df,p);assert len(pd.read_csv(p))==len(df)
    print('PASS: original fields bitwise reproduced; stationary crop interior and variance; paired scoring, checkpoint grid and planned prediction count. Synthetic tests only.',flush=True)
if __name__=='__main__':main()
