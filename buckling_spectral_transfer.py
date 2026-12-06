"""Frozen transfer cohort for the fixed-budget modal and fitted-Q study."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from os import environ

import joblib
import pandas as pd

from buckling_latent_sensing import calibrate
from buckling_single_rail import Case
from buckling_spectral_joint_data import first, static
from buckling_spectral_modal_library import generate as modal_features
from buckling_spectral_shortlist_data import CONFIG, MASKS, REF, calc, features, graph, path


DESIGNS = (
    (24,.64,1,.094,.60,.71,.33,8,6,"Shore95"),
    (27,.33,3,-.093,.42,.30,.65,6,8,"Shore70"),
    (30,.69,2,.089,.39,.52,.34,8,8,"Shore70"),
    (33,.41,1,-.062,.57,.72,.58,7,6,"Shore95"),
    (36,.51,4,.033,.55,.29,.67,6,8,"Shore70"),
    (39,.31,2,-.092,.47,.24,.79,8,7,"Shore95"),
    (42,.62,4,.082,.39,.74,.30,7,7,"Shore70"),
    (45,.36,2,-.089,.64,.30,.73,8,6,"Shore95"),
    (48,.58,3,.046,.41,.69,.62,6,7,"Shore95"),
    (51,.48,2,-.055,.58,.41,.32,7,8,"Shore70"),
    (51,.61,4,.076,.46,.64,.70,8,7,"Shore95"),
    (54,.35,2,-.081,.60,.35,.68,8,8,"Shore70"),
)
CASES={}
for i,(length,tie,width,bias,reserve,xl,xu,lo,hi,material) in enumerate(DESIGNS,1):
    name=f"GH{i:02d}"
    CASES[name]=Case(name,"shortlist_transfer",length,tie,width,bias,material,reserve,xl,xu,lo,hi)
assert not set(CASES)&set(CONFIG)
CONFIG.update(CASES)
environ["SPECTRAL_SHORTLIST_FIRST"]="shortlist_transfer_first"


def freeze_file(rows,dest):
    if dest.exists():
        pd.testing.assert_frame_equal(pd.read_csv(dest),rows,check_dtype=False)
    else:
        rows.to_csv(dest,index=False)


def prepare(workers):
    fixture=pd.DataFrame(calibrate(c) for c in CASES.values())
    freeze_file(fixture,path("shortlist_transfer_cohorts"))
    known=pd.read_csv(path("shortlist_first"))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        verification=pd.DataFrame(pool.map(first,CASES),columns=known.columns)
        freeze_file(verification,path("shortlist_transfer_eligibility"))
        admitted=verification[verification["first"]!=REF]
        print("transfer feasibility",len(admitted),"/",len(verification),flush=True)
        freeze_file(pd.concat([known,admitted],ignore_index=True),path("shortlist_transfer_first"))
        names=admitted.case.tolist()
        tickets=[(n,h,graph(s)) for n,s in admitted[["case","first"]].itertuples(index=False,name=None) for h in MASKS]
        list(pool.map(features,product(names,MASKS)))
        list(pool.map(modal_features,product(names,MASKS,("global","patch"))))
        list(pool.map(calc,[(n,h,2,z,"full") for n,h,z in tickets]))
        list(pool.map(static,tickets))


def evaluate(weights_suffix):
    from buckling_spectral_fitted_q import ByDepth, SUPPORTED
    import buckling_spectral_shortlist_policy as evaluation
    # Legacy weights from the first script invocation were serialized as __main__.ByDepth.
    globals()["ByDepth"]=ByDepth
    prior,oracle=joblib.load(path("shortlist_weights"+evaluation.VARIANT).with_suffix(".joblib"))
    learned=joblib.load(path("shortlist_bellman_weights"+weights_suffix).with_suffix(".joblib"))
    if isinstance(learned[0],dict):
        learned=tuple(ByDepth(p) for p in learned)
    eligible=pd.read_csv(path("shortlist_transfer_eligibility"))
    qualified=eligible.loc[eligible["first"]!=REF,"case"].tolist()
    plans,stats=evaluation.freeze(prior,(*oracle,*learned),cases=qualified,methods=SUPPORTED)
    evaluation.fine(plans,stats)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("prepare","evaluate"))
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--weights-suffix",default="_bellman_base")
    a=p.parse_args()
    prepare(a.workers) if a.stage=="prepare" else evaluate(a.weights_suffix)
