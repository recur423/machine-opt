"""Frozen new geometries for cross-arm, fixed-budget policy verification."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from os import environ

import pandas as pd

from buckling_arm_features import generate
from buckling_latent_sensing import calibrate
from buckling_single_rail import Case
from buckling_spectral_joint_data import first, static
from buckling_spectral_shortlist_data import CONFIG, MASKS, REF, calc, graph, path
from buckling_spectral_transfer import freeze_file


DESIGNS=(
    (24,.34,1,.078,.45,.34,.72,7,7,"Shore95"),
    (27,.60,4,-.068,.56,.70,.37,8,6,"Shore70"),
    (30,.42,2,.061,.59,.24,.76,6,8,"Shore95"),
    (33,.68,3,-.082,.40,.73,.27,8,7,"Shore70"),
    (36,.29,2,.096,.54,.61,.31,7,8,"Shore95"),
    (39,.57,4,-.080,.63,.30,.75,8,6,"Shore70"),
    (42,.46,1,.034,.41,.70,.36,6,8,"Shore95"),
    (45,.67,2,-.045,.61,.34,.66,7,8,"Shore70"),
    (48,.37,3,.088,.39,.72,.26,8,8,"Shore95"),
    (51,.55,1,-.074,.57,.28,.71,8,6,"Shore70"),
    (54,.63,3,.071,.46,.60,.32,7,7,"Shore95"),
    (57,.42,2,-.064,.55,.39,.65,8,7,"Shore70"),
)
CASES={}
for i,(length,tie,width,bias,reserve,xl,xu,lo,hi,material) in enumerate(DESIGNS,1):
    n=f"JI{i:02d}"
    CASES[n]=Case(n,"arm_validation",length,tie,width,bias,material,reserve,xl,xu,lo,hi)
assert not set(CASES)&set(CONFIG)
CONFIG.update(CASES)
environ["SPECTRAL_SHORTLIST_FIRST"]="arm_validation_first"


def prepare(workers):
    fixture=pd.DataFrame(calibrate(c,validation_rtol=1.e-9) for c in CASES.values())
    freeze_file(fixture,path("arm_validation_cohorts"))
    known=pd.read_csv(path("shortlist_transfer_first"))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        valid=pd.DataFrame(pool.map(first,CASES),columns=known.columns)
        freeze_file(valid,path("arm_validation_eligibility"))
        admitted=valid[valid["first"]!=REF]
        print("JI first-step certification",len(admitted),"/",len(valid),flush=True)
        freeze_file(pd.concat([known,admitted],ignore_index=True),path("arm_validation_first"))
        tickets=[(n,h,graph(s)) for n,s in admitted[["case","first"]].itertuples(index=False,name=None) for h in MASKS]
        list(pool.map(generate,product(admitted.case,MASKS)))
        list(pool.map(calc,[(n,h,2,states,"full") for n,h,states in tickets]))
        list(pool.map(static,tickets))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    prepare(a.workers)
