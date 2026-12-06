"""Two-exchange layout banks evaluated by geometric serviceability limits."""
import argparse
from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.linalg import splu

from buckling_allocation_confirmation_cohort import TEST as M
from buckling_bellman_cohort import TEST as K
from buckling_branch_cohort import TEST as L
from buckling_nonlinear import Nonlinear, imperfect, section_sensor, track
from buckling_q4 import Buckling
from buckling_recourse_cohort import record
from buckling_single_rail import HEIGHT, ROOT, ZERO, Layout, decode, encode, force, level, states
from credit_control import MATERIALS_FRESH


RESULTS=Path("results")
LIMITS={"lateral_over_height":.03,"tail_green":.05,"max_green_strain":.15}
FORECASTS=("pred_lateral","pred_soft_tail","pred_local")
PHASES=("Shore95","Shore70")
BASE=(
    ("P01",21,.36,3,.039,-.061,.41,.29,.57,7,6),
    ("P02",27,.56,2,.074,-.032,.64,.75,.21,6,8),
    ("P03",36,.49,3,.037,-.082,.55,.18,.72,7,7),
    ("P04",45,.62,4,.066,-.047,.36,.37,.19,6,7),
    ("P05",54,.38,2,.058,-.034,.71,.61,.24,8,6),
    ("P06",57,.51,2,.029,-.073,.47,.25,.62,7,8),
    ("P07",60,.57,1,.071,-.055,.62,.71,.36,6,8),
    ("P08",63,.31,3,.047,-.083,.51,.47,.68,7,6),
)
TEST={}
for name,*values,lower,upper in BASE:
    for suffix,material in zip(("a","b"),PHASES):
        settings,other=record(name+suffix,"external",*values,material)
        TEST[settings.name]=replace(settings,lower_height=lower,upper_height=upper),other

TRAIN={name:d for name,d in {**K,**L,**M}.items() if name[:-1] in
       ("K03","K06","L02","L05","M04","M08")}
ALL={**TRAIN,**TEST}
PRIMARY=("lateral_over_height","tail_green","max_green_strain")


def path(tag):
    return RESULTS/f"buckling_service_{tag}.csv"


def principal(E):
    a=(E[...,0,0]+E[...,1,1])/2.
    b=np.sqrt((E[...,0,0]-E[...,1,1])**2+4*E[...,0,1]**2)/2.
    return np.abs(a)+b


class Service:
    def __init__(self,engine,layout,ref,force,measuring,height):
        self.engine=engine
        self.model=Nonlinear(engine,layout,ref)
        self.force=force
        self.shape=measuring
        self.height=height
        self.soft=~layout[engine.parent]
        self.area=self.model.weights[self.soft].ravel()
        assert self.area.size>0 and np.all(self.area>0)

    def gradient(self,u):
        e=u[self.engine.mesh.dof].reshape(-1,4,2)
        return np.einsum("eai,eqaj->eqij",e,self.model.grad,optimize=True)

    def average_highest(self,principal_strain):
        items=principal_strain[self.soft].ravel()
        rank=np.argsort(-items,kind="stable")
        weights=self.area[rank]
        tail=.05*self.area.sum()
        edges=np.r_[0.,weights.cumsum()]
        active=np.minimum(edges[1:],tail)-np.minimum(edges[:-1],tail)
        return float(items[rank]@active/tail)

    def extra(self,u):
        grad=self.gradient(u)
        strain=(grad+grad.swapaxes(-2,-1)+grad.swapaxes(-2,-1)@grad)/2.
        return dict(tail_green=self.average_highest(principal(strain)))

    def forecast(self):
        engine=self.engine
        u=np.zeros(engine.mesh.n)
        factor=splu(self.model.compute(u).tangent)
        u[engine.free]=factor.solve(self.force[engine.free])
        grad=self.gradient(u)
        strain=principal((grad+grad.swapaxes(-2,-1))/2.)
        thresholds=[self.shape(u)/self.height,self.average_highest(strain),strain.max()]
        y=np.divide(list(LIMITS.values()),np.maximum(thresholds,1e-12))
        return y,float(self.force@u)

    def curve(self,forecast,c,step):
        clear=lambda row:any(row[field]>=value for field,value in LIMITS.items())
        return track(self.model,self.force,float(np.min(forecast)),c,self.height,step_scale=step,
                           measure=self.shape,record_extra=self.extra,stop_when=clear)
    def simulation(self,forecast,c,step):
        return self.crossing(*self.curve(forecast,c,step))

    def crossing(self,trace,status):
        for a,b in pairwise(trace):
            crossings=[]
            for field,lim in LIMITS.items():
                if a[field]<lim<=b[field]:
                    x=(lim-a[field])/(b[field]-a[field])
                    load=a["load"]+x*(b["load"]-a["load"])
                    crossings.append((x,load,field))
            if crossings:
                _,load,active=min(crossings)
                assert load>0
                return dict(service_load=load,governing=active,status=status,steps=len(trace),
                            load_lower=min(a["load"],b["load"]),load_upper=max(a["load"],b["load"]),
                            final_lateral=b["lateral_over_height"],final_tail=b["tail_green"],
                            final_max_strain=b["max_green_strain"],
                            max_residual=max(q["residual"] for q in trace),
                            min_det=min(q["min_det"] for q in trace))
        return dict(service_load=np.nan,governing="unobserved",status=status,steps=len(trace),
                    load_lower=np.nan,load_upper=np.nan,final_lateral=trace[-1]["lateral_over_height"],
                    final_tail=trace[-1]["tail_green"],final_max_strain=trace[-1]["max_green_strain"],
                    max_residual=max(q["residual"] for q in trace),min_det=min(q["min_det"] for q in trace))


def bank(name,division,selection,step,suffix=""):
    case,other=ALL[name]
    phase=MATERIALS_FRESH[f"VeroWhite–{case.tag}"]
    engine=Buckling(case.length,HEIGHT,division,phase,domain=case.region)
    layout=Layout(case)
    h=min(case.heights)
    xy=imperfect(engine,.002,ROOT,h)
    measure=section_sensor(engine,ROOT,case.heights)
    chosen=list(z for z in states() if level(z)<=2) if selection is None else [
        decode(w) for w in selection[selection.case.eq(name)].state
    ]
    assert len(chosen)==len(set(chosen)) and ZERO in chosen
    f=force(engine,case.bias,case.heights)
    result=[]
    for s in chosen:
        z=layout.design(s).ravel()
        solve=Service(engine,z,xy,f,measure,h)
        forecasts,c=solve.forecast()
        actual=solve.simulation(forecasts,c,step)
        result.append(dict(case=name,geometry=name[:-1],phase=case.tag,length=case.length,
                           ties=case.link_width,tie_position=case.tie_start/case.length,
                           upper_height=case.upper_height,lower_height=case.lower_height,bias=case.bias,
                           reserve_lower=case.reserve_lower,reserve_x_lower=case.reserve_x_lower,
                           reserve_x_upper=case.reserve_x_upper,state=encode(s),depth=level(s),
                           division=division,step_scale=step,hard_cells=int(z.sum()),initial_c=c,
                           **dict(zip(FORECASTS,forecasts)),**actual))
    data=pd.DataFrame(result)
    data.to_csv(path(f"{name}_{division}x_bank{suffix}"),index=False)
    print(name,division,len(data),"service events",data.service_load.notna().sum(),
          "local numerical fence",data.governing.eq("max_green_strain").sum(),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--cases",required=True)
    cli.add_argument("--division",type=int,choices=(1,2,4),required=True)
    cli.add_argument("--step",type=float)
    cli.add_argument("--refined",action="store_true")
    cli.add_argument("--selection",type=Path)
    args=cli.parse_args()
    chosen=pd.read_csv(args.selection) if args.selection else None
    h=args.step if args.step is not None else {1:.14,2:.09,4:.07}[args.division]
    for name in args.cases.split(","):
        bank(name,args.division,chosen,h,"_refined" if args.refined else "")

