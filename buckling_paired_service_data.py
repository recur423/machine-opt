"""New geometric holdout for controlled, equal-volume paired changes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import pandas as pd

from buckling_direct_stage_data import CONFIG, MASKS, bank, path
from buckling_latent_sensing import calibrate
from buckling_single_rail import Case


DESIGNS=(
 (24,.66,2,-.052,.49,.57,.29,8,6,"Shore70"),
 (27,.37,3,.085,.52,.30,.66,7,8,"Shore95"),
 (30,.45,1,-.071,.62,.70,.55,6,7,"Shore95"),
 (33,.62,3,.056,.41,.38,.75,8,7,"Shore70"),
 (36,.32,4,-.092,.57,.48,.23,7,6,"Shore70"),
 (39,.54,2,.048,.46,.73,.36,8,8,"Shore95"),
 (42,.61,1,-.067,.62,.28,.59,8,7,"Shore95"),
 (45,.37,4,.080,.40,.67,.34,6,8,"Shore70"),
 (48,.68,3,-.057,.55,.37,.71,8,6,"Shore70"),
 (51,.43,1,.097,.43,.74,.25,7,8,"Shore95"),
 (54,.56,2,-.063,.60,.25,.49,8,7,"Shore70"),
 (57,.39,3,.034,.47,.52,.74,7,7,"Shore95"),
)
CASES={}
for j,(length,tie,width,bias,reserve,xl,xu,lo,hi,material) in enumerate(DESIGNS,1):
    n=f"NS{j:02d}"
    CASES[n]=Case(n,"paired_service",length,tie,width,bias,material,reserve,xl,xu,lo,hi)
assert not set(CASES)&set(CONFIG)
CONFIG.update(CASES)


def prepare(workers):
    file=path("paired_service_cohorts")
    rows=pd.DataFrame(calibrate(x,validation_rtol=1.e-9) for x in CASES.values())
    if file.exists():
        pd.testing.assert_frame_equal(rows,pd.read_csv(file),check_dtype=False)
    else:
        rows.to_csv(file,index=False)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(bank,product(CASES,MASKS,(1,2))))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=5)
    a=p.parse_args()
    prepare(a.workers)
