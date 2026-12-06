"""Common nonlinear traces with projected and face-averaged interface readings."""
import argparse
from pathlib import Path
from time import process_time

import numpy as np
import pandas as pd

from buckling_interface_projection import Projection
from buckling_edge_equilibrium import EdgeEquilibrium
from buckling_interface_service import ALLOWANCE, Bond, ROOT, TRAIN, build, first_bond, forecast
from buckling_service_cohort import FORECASTS, Service
from buckling_service_stability import guarded_curve
from buckling_single_rail import Case, Layout, decode, encode, level, states
from credit_control import MATERIALS_FRESH


TEST={}
# Fixed before computing any responses in the prospective holdout.
for i,(length,tie,width,bias,reserve,xl,xu,lower,upper) in enumerate((
    (24,.32,3,-.079,.38,.57,.16,8,6),
    (27,.58,2,.057,.60,.21,.64,6,7),
    (30,.49,2,-.036,.55,.45,.34,7,7),
    (33,.68,2,.082,.49,.74,.24,8,6),
    (36,.35,4,.064,.34,.23,.71,7,8),
    (39,.61,3,-.071,.66,.70,.20,8,6),
    (42,.44,4,.035,.56,.33,.59,6,7),
    (45,.53,2,-.049,.44,.56,.69,7,8),
),1):
    for tag,phase in (("a","Shore95"),("b","Shore70")):
        key=f"X{i:02d}{tag}"
        TEST[key]=Case(key,"prospective",length,tie,width,bias,phase,reserve,xl,xu,lower,upper)
CASES={**TRAIN,**TEST}


def path(label):
    return Path("results")/f"buckling_consistent_interface_{label}.csv"


def record_selection():
    keys=[]
    for n,c in CASES.items():
        keys.append(dict(case=n,split="test" if n in TEST else "train",material=c.tag,
                         length=c.length,lower=c.lower_height,upper=c.upper_height,
                         tie=c.link_position,tie_width=c.link_width,pressure_bias=c.bias,
                         hard_lower_fraction=c.reserve_lower,
                         reserve_lower_x=c.reserve_x_lower,reserve_upper_x=c.reserve_x_upper))
    data=pd.DataFrame(keys)
    p=path("cohorts")
    if p.exists():
        old=pd.read_csv(p)
        pd.testing.assert_frame_equal(data,old,check_dtype=False)
    else:
        data.to_csv(p,index=False)


def truncate(load,demands,bulk):
    if len(load)>1 and load[-1]>bulk>=load[-2]:
        w=(bulk-load[-2])/(load[-1]-load[-2])
        demands[-1]=demands[-2]+w*(demands[-1]-demands[-2])
        load[-1]=bulk


class ResponseTape:
    """Compute linear forecasts freely and solve nonlinear observations on demand."""

    def __init__(self,case,division,step=.0875,*,soft_factor=1.,soft_poisson=None,keep_curve=False):
        self.case=case
        self.division=division
        self.step=step
        hard,soft=MATERIALS_FRESH[f"VeroWhite–{case.tag}"]
        self.hard_e=hard[0]
        self.soft_e=soft[0]*soft_factor
        self.soft_nu=soft[1] if soft_poisson is None else soft_poisson
        self.eng,self.xy,self.f,self.measure,self.h=build(case,division,soft_factor,1.,soft_poisson=soft_poisson)
        self.curves={} if keep_curve else None
        self.layout=Layout(case)
        self.forecasts={}
        self.observed={}

    def prepare(self,s):
        c=self.case
        z=self.layout.design(decode(s)).ravel()
        model=Service(self.eng,z,self.xy,self.f,self.measure,self.h)
        edge=Bond(model.model,z)
        proj=Projection(model.model,z,self.f)
        alternate=EdgeEquilibrium(model.model,z,self.f,edge) if self.division==4 else None
        if s==ROOT:
            self.tail=.10*edge.total
        np.testing.assert_allclose(edge.total,proj.total,atol=1.e-10)
        if s not in self.forecasts:
            bulk,compliance,face,u=forecast(model,edge,self.tail,return_displacement=True)
            a=[proj.values(u,self.tail,linear=True)[0],face[1]]
            if alternate is not None:
                a.append(alternate.values(u,self.tail,linear=True)[0])
            row=dict(case=c.name,geometry=c.name[:-1],phase=c.tag,state=s,division=self.division,
                     initial_c=compliance,length=c.length,lower_height=c.lower_height,
                     upper_height=c.upper_height,ties=c.link_width,
                     tie_position=c.tie_start/c.length,bias=c.bias,reserve_lower=c.reserve_lower,
                     reserve_x_lower=c.reserve_x_lower,reserve_x_upper=c.reserve_x_upper,
                     hard_cells=int(z.sum()),interface_length=proj.total,step_scale=self.step,
                     tail_length=self.tail,hard_e_mpa=self.hard_e,soft_e_mpa=self.soft_e,
                     soft_nu=self.soft_nu,**dict(zip(FORECASTS,bulk)))
            self.forecasts[s]=(row,np.asarray(a))
        return model,edge,proj,alternate

    def predictions(self,s):
        row,linear=self.forecasts[s]
        out=row.copy()
        labels=("", "_face", "_linear_edge")
        for label,unit,limit in zip(labels,linear,self.reference):
            out["limit_bond1"+label]=limit
            out["pred_bond1"+label]=limit/max(unit,1.e-12)
        return out

    def preview(self,s):
        if s not in self.forecasts:
            self.prepare(s)
        return self.predictions(s)

    def observe(self,s):
        if s in self.observed:
            return self.observed[s]
        model,edge,proj,alternate=self.prepare(s)
        forecasts,linear=self.forecasts[s]
        load=[0.]
        demands=[np.zeros(len(linear))]
        edge_error=[0.]
        residual=[0.]

        def accepted(row,u):
            value,error=proj.values(u,self.tail)
            face,_=edge.values(u,self.tail)
            load.append(row["load"])
            readings=[value,face[1]]
            if alternate is not None:
                alt,er=alternate.values(u,self.tail)
                readings.append(alt)
                edge_error.append(er)
            demands.append(np.asarray(readings))
            residual.append(error)

        tick=process_time()
        bulk_linear=[forecasts[key] for key in FORECASTS]
        t,_=guarded_curve(model,bulk_linear,forecasts["initial_c"],self.step,accept=accepted)
        bulk=t["service_load"]
        if not np.isfinite(bulk):
            raise RuntimeError((self.case.name,s,self.division,t["status"]))
        p=np.asarray(load)
        q=np.asarray(demands)
        truncate(p,q,bulk)
        if self.curves is not None:
            self.curves[s]=(p,q,bulk)
        if s==ROOT:
            self.reference=q.max(axis=0)
            assert (self.reference>1.e-12).all()
        row=dict(self.predictions(s),max_equilibrium_residual=max(residual),
                 max_linear_edge_residual=max(edge_error),process_seconds=process_time()-tick,**t)
        for col,label in enumerate(("", "_face", "_linear_edge")[:len(linear)]):
            for k,multiplier in enumerate(ALLOWANCE):
                row[f"capacity_1_{k}"+label]=first_bond(p,q[:,col],self.reference[col]*multiplier,bulk)
        self.observed[s]=row
        return row


def bank(name,division,plans=None,step=.0875,suffix=""):
    tape=ResponseTape(CASES[name],division,step)
    selected=[encode(s) for s in states() if level(s)<=2] if plans is None else plans.loc[
        plans.case.eq(name),"state"].unique().tolist()
    assert ROOT in selected
    selected=sorted(set(selected),key=lambda s:(s!=ROOT,s))
    out=[]
    for i,s in enumerate(selected,1):
        out.append(tape.observe(s))
        if i%24==0:
            print(name,division,i,"/",len(selected),flush=True)
    raw=pd.DataFrame(out)
    raw.to_csv(path(f"{name}_{division}x{suffix}"),index=False)
    print(name,division,len(raw),int((raw.capacity_1_2<raw.service_load-1.e-12).sum()),
          f"balance={raw.max_equilibrium_residual.max():.4%}",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--cases")
    cli.add_argument("--division",type=int,choices=(1,2,4),default=1)
    cli.add_argument("--selection",type=Path)
    cli.add_argument("--step",type=float,default=.0875)
    cli.add_argument("--suffix",default="")
    cli.add_argument("--cohorts",action="store_true")
    a=cli.parse_args()
    if a.cohorts:
        record_selection()
    plans=pd.read_csv(a.selection) if a.selection is not None else None
    for n in a.cases.split(",") if a.cases else ():
        bank(n,a.division,plans,a.step,a.suffix)
