"""Freeze geometry and coarse terminal-topology choices for an independent sequence test."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

from buckling_direct_stage_data import FIT, MASKS, CONFIG, CODES, REF, VERSION, bank, calc, path
from buckling_latent_sensing import calibrate
from buckling_single_rail import Case, decode


SEEDS=(
 (24,.52,1,.062,.57,.34,.65,8,8,"Shore95"),
 (27,.66,2,-.089,.43,.73,.26,7,6,"Shore70"),
 (30,.35,4,.079,.58,.27,.68,6,8,"Shore95"),
 (33,.57,2,-.033,.46,.61,.31,8,7,"Shore70"),
 (36,.42,3,.076,.63,.32,.58,7,8,"Shore95"),
 (39,.63,1,-.055,.37,.69,.29,6,7,"Shore70"),
 (42,.37,4,.047,.56,.72,.61,8,8,"Shore70"),
 (45,.55,2,-.080,.44,.37,.55,8,6,"Shore95"),
 (48,.61,3,.085,.61,.32,.71,7,8,"Shore70"),
 (51,.33,1,-.060,.48,.64,.42,8,7,"Shore95"),
 (54,.51,4,.041,.60,.58,.29,8,7,"Shore95"),
 (57,.65,2,-.078,.40,.28,.67,7,8,"Shore70"),
)
HOLDOUT={}
for i,(span,tie,width,bias,reserve,lo,up,hlo,hup,phase) in enumerate(SEEDS,1):
    name=f"BT{i:02d}"
    HOLDOUT[name]=Case(name,"binary_search_rl",span,tie,width,bias,phase,reserve,lo,up,hlo,hup)
assert not set(HOLDOUT)&set(CONFIG)
CONFIG.update(HOLDOUT)

COLS=["compliance","lateral_c","exact"]


def lock(frame,dest):
    if dest.exists():
        pd.testing.assert_frame_equal(frame,pd.read_csv(dest),check_dtype=False)
    else:
        frame.to_csv(dest,index=False)


def select(name):
    mat=[]
    for h in MASKS:
        data=pd.read_csv(path(f"{name}_{h}_1x_{VERSION}")).set_index("state").loc[list(CODES),COLS]
        mat.append((data/data.loc[REF]).to_numpy())
    result=np.stack(mat,axis=1)
    scores=result[:,:,2].min(axis=1)-1.
    stable=(result[:,:,:2]<=1.05*(1.+1.e-10)).all(axis=(1,2))&(result[:,:,2]>=.95).all(axis=1)
    j=int(np.argmax(np.where(stable,scores,-np.inf)))
    n=sum(bool(s) for s in decode(CODES[j]))
    return dict(case=name,target=CODES[j],regions=n,estimated_gain=scores[j],
                estimated_axial=result[j,:,0].max(),estimated_lateral=result[j,:,1].max())


def prepare(workers,group):
    if group=="fit":
        lock(pd.DataFrame(select(n) for n in FIT),path("binary_search_rl_fit_targets"))
        return
    lock(pd.DataFrame(calibrate(c,validation_rtol=1.e-9) for c in HOLDOUT.values()),path("binary_search_rl_cohorts"))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(bank,product(HOLDOUT,MASKS,(1,))))
    a=pd.DataFrame(select(n) for n in HOLDOUT)
    lock(a,path("binary_search_rl_holdout_targets"))
    jobs=[(row.case,h,4,tuple(dict.fromkeys((REF,row.target))),"binary_rl_endpoint")
          for row in a.itertuples() for h in MASKS]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(calc,jobs))
    raw=[]
    for row in a.itertuples():
        ratios=[]
        for h in MASKS:
            q=pd.read_csv(path(f"{row.case}_{h}_4x_binary_rl_endpoint")).set_index("state")
            ratios.append((q.loc[row.target,COLS]/q.loc[REF,COLS]).to_numpy(dtype=float))
        ratio=np.asarray(ratios)
        raw.append(dict(case=row.case,target=row.target,gain_4x=ratio[:,2].min()-1.,
                        axial_4x=ratio[:,0].max(),lateral_4x=ratio[:,1].max(),
                        endpoint_ok=bool((ratio[:,:2]<=1.05*(1.+1.e-10)).all() and (ratio[:,2]>=.95).all())))
    checked=pd.DataFrame(raw)
    checked.to_csv(path("binary_search_rl_holdout_endpoints"),index=False)
    print(checked.round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("group",choices=("fit","holdout"))
    p.add_argument("--workers",type=int,default=6)
    a=p.parse_args()
    prepare(a.workers,a.group)
