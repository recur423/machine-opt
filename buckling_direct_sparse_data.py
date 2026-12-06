"""Frozen independent cohort for limited coarse previews during direct redesign."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import pandas as pd

from buckling_latent_sensing import calibrate
from buckling_single_rail import Case
from buckling_direct_stage_data import CONFIG, MASKS, bank, path
from buckling_direct_stage_fields import make


DESIGNS=(
    (24,.38,1,.073,.57,.24,.70,8,7,"Shore95"),
    (27,.59,4,-.087,.41,.68,.29,7,8,"Shore70"),
    (30,.57,2,.040,.64,.60,.73,6,7,"Shore95"),
    (33,.30,3,-.094,.43,.40,.28,8,7,"Shore70"),
    (36,.44,2,.058,.52,.70,.25,7,8,"Shore95"),
    (39,.68,1,-.075,.57,.26,.63,8,6,"Shore70"),
    (42,.40,4,.086,.42,.60,.72,7,6,"Shore70"),
    (45,.60,2,-.036,.61,.34,.25,8,8,"Shore95"),
    (48,.43,3,.064,.45,.74,.29,6,8,"Shore95"),
    (51,.62,1,-.089,.59,.32,.67,8,7,"Shore70"),
    (54,.51,4,.075,.38,.68,.51,7,8,"Shore70"),
    (57,.34,2,-.050,.55,.30,.72,8,6,"Shore95"),
)
VALIDATION={}
for i,(span,at,w,b,m,xl,xu,lo,hi,tag) in enumerate(DESIGNS,1):
    name=f"LM{i:02d}"
    VALIDATION[name]=Case(name,"direct_sparse",span,at,w,b,tag,m,xl,xu,lo,hi)
assert not set(VALIDATION)&set(CONFIG)
CONFIG.update(VALIDATION)


def prepare(workers):
    frozen=path("direct_sparse_cohorts")
    frame=pd.DataFrame(calibrate(case,validation_rtol=1.e-9) for case in VALIDATION.values())
    if frozen.exists():
        pd.testing.assert_frame_equal(pd.read_csv(frozen),frame,check_dtype=False)
    else:
        frame.to_csv(frozen,index=False)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(bank,product(VALIDATION,MASKS,(1,2))))
        list(pool.map(make,product(VALIDATION,MASKS)))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--workers",type=int,default=6)
    prepare(p.parse_args().workers)
