"""Nonlinear candidate banks for robust two-material rail layouts."""
import argparse
from itertools import product
from pathlib import Path
from time import process_time

import numpy as np
import pandas as pd

from buckling_nonlinear import coordinates, section_sensor
from buckling_q4 import Buckling
from buckling_service_cohort import FORECASTS, Service, TEST as P
from buckling_service_stability import guarded_curve
from buckling_single_rail import HEIGHT, ROOT, ZERO, Case, Layout, decode, encode, force, level, states
from credit_control import MATERIALS_FRESH


CAP = 1.05
SCENARIOS = tuple(product((.8,1.2),(1.,-1.)))
INTERIOR = ((1.,0.),(1.1,-.5))
CANDIDATES = 8
TRAIN = {name:c for name,(c,_) in P.items() if name[:-1] in
         {"P01","P02","P03","P04","P05","P07"}}
GEOMETRIES = (
    ("V01",24,.48,2,.061,.33,.66,.47,6,8),
    ("V02",33,.35,3,-.061,.61,.56,.24,8,6),
    ("V03",39,.57,2,.070,.39,.28,.66,7,7),
    ("V04",42,.43,3,-.076,.64,.41,.70,7,6),
    ("V05",48,.52,4,.038,.43,.64,.23,6,7),
    ("V06",51,.66,2,-.032,.65,.75,.35,8,7),
    ("V07",63,.36,3,.051,.45,.26,.58,6,7),
    ("V08",66,.47,2,-.063,.57,.52,.73,7,8),
)
TEST = {}
for (name,length,tie,width,bias,reserve,x0,x1,lower,upper) in GEOMETRIES:
    for suffix,phase in (("a","Shore95"),("b","Shore70")):
        key=name+suffix
        TEST[key]=Case(key,"external",length,tie,width,bias,phase,reserve,x0,x1,lower,upper)
ALL = {**TRAIN,**TEST}


def path(tag):
    return Path("results")/f"buckling_robust_service_{tag}.csv"


def build(case, division, factor, upper_sign, *, soft_poisson=None):
    hard,soft=MATERIALS_FRESH[f"VeroWhite–{case.tag}"]
    nu=soft[1] if soft_poisson is None else soft_poisson
    engine=Buckling(case.length,HEIGHT,division,(hard,(soft[0]*factor,nu)),domain=case.region)
    height=min(case.heights)
    reference=coordinates(engine.mesh,division)
    x,y=reference.T
    axis=np.maximum(x-ROOT,0.)/(case.length-ROOT)
    blend=np.interp(y,[case.lower_height,HEIGHT-case.upper_height],[1.,upper_sign])
    reference[:,1]+=.002*height*(1.-np.cos(.5*np.pi*axis))*blend
    return engine,reference,force(engine,case.bias,case.heights),section_sensor(engine,ROOT,case.heights),height


def preview(case,contexts,designs):
    records=[]
    for scenario,(factor,shape) in enumerate(SCENARIOS):
        engine,reference,f,sensor,height=contexts[scenario]
        for state,layout in designs.items():
            runner=Service(engine,layout,reference,f,sensor,height)
            forecast,c=runner.forecast()
            records.append(dict(case=case.name,scenario=scenario,state=state,initial_c=c,
                              modulus_factor=factor,upper_sign=shape,**dict(zip(FORECASTS,forecast))))
    return pd.DataFrame(records)


def shortlist(previews):
    a=previews.assign(lvl=previews[list(FORECASTS)].min(axis=1))
    league=a.pivot(index="state",columns="scenario",values="lvl")
    c=a.pivot(index="state",columns="scenario",values="initial_c")
    z=encode(ZERO)
    ratios=league.div(league.loc[z])
    feasible=c.div(c.loc[z]).max(axis=1).le(CAP+1.e-10)
    options=ratios.drop(index=z).loc[feasible.drop(index=z)]
    best=lambda x: x.sort_values(ascending=False,kind="stable").index.tolist()
    if len(options)<CANDIDATES:
        raise ValueError("Fewer than eight designs meet the four-scenario compliance cap")
    bulk=best(options.min(axis=1))
    mean=best(options.mean(axis=1))
    specialists=[best(options[s])[0] for s in options]
    states=list(dict.fromkeys(bulk[:3]+mean[:2]+specialists+bulk))[:CANDIDATES]
    return [z,*states]


def bank(case,division,selection,interior=False,witness=False):
    layout=Layout(case)
    scenarios=INTERIOR if interior else SCENARIOS
    contexts=[build(case,division,*setting) for setting in scenarios]
    if selection is None:
        designs={encode(s):layout.design(s).ravel() for s in states() if level(s)<=2}
        estimates=preview(case,contexts,designs)
        estimates.to_csv(path(f"{case.name}_preview"),index=False)
        selected=shortlist(estimates)
    else:
        selected=sorted(selection.loc[selection.case.eq(case.name),"state"].unique())
        designs={s:layout.design(decode(s)).ravel() for s in selected}
    assert encode(ZERO) in selected
    out=[]
    for j,(factor,shape) in enumerate(scenarios):
        engine,reference,f,sensor,height=contexts[j]
        for state in selected:
            cpu=process_time()
            design=designs[state]
            runner=Service(engine,design,reference,f,sensor,height)
            forecast,c=runner.forecast()
            result,_=guarded_curve(runner,forecast,c,.0875)
            out.append(dict(case=case.name,geometry=case.name[:-1],phase=case.tag,scenario=j,
                            modulus_factor=factor,upper_sign=shape,state=state,
                            initial_c=c,hard_cells=int(design.sum()),cpu=process_time()-cpu,
                            **dict(zip(FORECASTS,forecast)),**result))
    endpoints=pd.DataFrame(out)
    tag=f"{case.name}_{division}x"
    suffix="_interior" if interior else "_witness" if witness else ""
    endpoints.to_csv(path(tag+suffix),index=False)
    print(case.name,division,len(endpoints),endpoints.status.value_counts().to_dict(),
          "rejected negative",int(endpoints.rejected_unstable.sum()),flush=True)


if __name__=="__main__":
    cmd=argparse.ArgumentParser()
    cmd.add_argument("--cases",required=True)
    cmd.add_argument("--division",type=int,choices=(1,2,4),default=1)
    cmd.add_argument("--selection",type=Path)
    cmd.add_argument("--interior",action="store_true")
    cmd.add_argument("--witness",action="store_true")
    args=cmd.parse_args()
    if (args.interior or args.witness) and args.selection is None:
        cmd.error("a frozen layout selection is required")
    selection=pd.read_csv(args.selection) if args.selection else None
    for name in args.cases.split(","):
        bank(ALL[name],args.division,selection,args.interior,args.witness)
