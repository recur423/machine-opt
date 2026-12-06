"""Independent nonlinear load-displacement audit of fixed material layouts."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from buckling_allocation_confirmation_cohort import TEST as M
from buckling_bellman_cohort import TEST as K
from buckling_nonlinear import Nonlinear, coordinates, imperfect, section_sensor, threshold, track
from buckling_q4 import Buckling
from buckling_single_rail import HEIGHT, ROOT, ZERO, Layout, decode, force
from credit_control import MATERIALS_FRESH


RESULTS=Path("results")
SPECS={
    "K06": ((0,1),"s000222","s020022"),
    "M07": ((1,),"s000222","s220020"),
    "M08": ((0,),"s000222","s020022"),
    "M12": ((0,),"s222000","s022020"),
}
PRIMARY=.03
THRESHOLDS=(.02,.03,.05)
PHASE_CASES={**K,**M}


def path(kind):
    return RESULTS / f"buckling_nonlinear_{kind}.csv"


def validation():
    had=[]
    engine=Buckling(12,6,2,MATERIALS_FRESH["VeroWhite–Shore70"])
    m=engine.mesh
    xy=coordinates(m,2)
    z=np.arange(72)%3!=0
    solver=Nonlinear(engine,z,xy)
    start=np.zeros(m.n)
    reference=solver.compute(start)
    k=engine.matrix(np.where(z[engine.parent,None,None],engine.k1,engine.k0))
    error=np.linalg.norm((k-reference.tangent).data)/np.linalg.norm(k.data)
    assert error<1e-12
    had.append(dict(control="linear_tangent",measured=error,limit=1e-12))
    angle=.15
    rotation=np.asarray([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    witness=solver.compute(((xy@rotation.T)-xy).ravel(),tangent=False)
    rigid=np.linalg.norm(witness.force)
    assert rigid<5.e-12
    had.append(dict(control="rigid_rotation_force",measured=rigid,limit=5e-12))
    for amt in (0.,.004):
        new=Nonlinear(engine,z,imperfect(engine,amt,0.,6.))
        rng=np.random.default_rng(173)
        d=np.zeros_like(start)
        d[engine.free]=rng.normal(0,.006,engine.free.sum())
        v=np.zeros_like(start)
        v[engine.free]=rng.normal(size=engine.free.sum())
        v/=np.linalg.norm(v)
        h=2e-6
        plus=new.compute(d+h*v,tangent=False)
        mins=new.compute(d-h*v,tangent=False)
        here=new.compute(d)
        df=(plus.force-mins.force)/(2*h)
        dk=here.tangent@v[engine.free]
        fd=np.linalg.norm(df-dk)/np.linalg.norm(dk)
        dw=(plus.energy-mins.energy)/(2*h)
        b=here.force@v[engine.free]
        de=abs(dw-b)/max(abs(b),1e-8)
        assert fd<2.e-7 and de<2.e-6
        had.append(dict(control=f"directional_tangent_{amt}",measured=fd,limit=2e-7))
        had.append(dict(control=f"directional_energy_{amt}",measured=de,limit=2e-6))
    results=[]
    for scale in (1,2):
        for magnitude in (.002,.004):
            engine=Buckling(64,4,scale,MATERIALS_FRESH["VeroWhite–Shore95"])
            fed=engine.force()
            z=np.ones(256,dtype=bool)
            perfect=engine.solve(z,fed,modes=2)
            model=Nonlinear(engine,z,imperfect(engine,magnitude,0.,4.,skew=0.))
            curve,status=track(model,fed,perfect[0][0],perfect[1],4.,step_scale=.06)
            theta=threshold(curve,PRIMARY)
            euler=np.pi**2*4**3/(48*64**2)
            analytical=euler*PRIMARY/(PRIMARY+magnitude)
            err=theta["response_load"]/analytical-1.
            assert status=="covering_threshold" and abs(err)<.11
            result=dict(division=scale,amplitude=magnitude,analytic_load=analytical,euler=euler,
                        linear_mode1=perfect[0][0],nonlinear_error=err,status=status,**theta)
            results.append(result)
            print("Euler check",scale,magnitude,"error",err,"path",len(curve),flush=True)
    pd.DataFrame(had).to_csv(path("implementation_checks"),index=False)
    pd.DataFrame(results).to_csv(path("euler_checks"),index=False)


def value_at_load(curve, reference):
    for a,b in zip(curve,curve[1:]):
        if a["load"]<reference<=b["load"]:
            f=(reference-a["load"])/(b["load"]-a["load"])
            return ((1-f)*a["shortening"]+f*b["shortening"])/reference
    return np.nan


def physical(case, division, amount, step, scenarios, stability, sensor):
    groups=case[:-1]
    (settings,alternate)=PHASE_CASES[case]
    possible,reference,opposite=SPECS[groups]
    use=possible if scenarios is None else [k for k in scenarios if k in possible]
    phases=MATERIALS_FRESH[f"VeroWhite–{settings.tag}"]
    engine=Buckling(settings.length,HEIGHT,division,phases,domain=settings.region)
    layout=Layout(settings)
    smaller=min(settings.heights)
    w=imperfect(engine,abs(amount),ROOT,smaller,sign=np.sign(amount))
    measure=section_sensor(engine,ROOT,settings.heights) if sensor=="section" else None
    samples=(("initial",ZERO),("reference",decode(reference)),("alternative",decode(opposite)))
    paths,summaries=[],[]
    for j in use:
        load=force(engine,(settings.bias,alternate)[j],settings.heights)
        frozen=engine.solve(layout.design(ZERO).ravel(),load,modes=2)
        nominal_load=0.30*frozen[0][0]
        hard=None
        for role,q in samples:
            design=layout.design(q).ravel()
            if hard is None:
                hard=int(design.sum())
            assert hard==int(design.sum())
            linear=frozen if role=="initial" else engine.solve(design,load,modes=2)
            solver=Nonlinear(engine,design,w)
            curve,status=track(solver,load,linear[0][0],linear[1],smaller,step_scale=step,stability=stability,measure=measure)
            info=dict(case=case,geometry=groups,scenario=j,material=settings.tag,layout="s"+"".join(map(str,q)),
                      role=role,division=division,amplitude=amount,step_scale=step,hard_cells=hard,sensor=sensor)
            paths.extend(dict(info,**z) for z in curve)
            for cap in THRESHOLDS:
                hit=threshold(curve,cap)
                summaries.append(dict(info,**hit,linear_load=linear[0][0],linear_c=linear[1],
                                      secant_service=value_at_load(curve,nominal_load),
                                      service_load=nominal_load,status=status,steps=len(curve),
                                      max_residual=max(r["residual"] for r in curve)))
            print(case,j,division,amount,role,status,len(curve),
                  round(summaries[-2]["response_load"],7),flush=True)
    tag=f"{case}_{division}x_a{amount:.4f}_s{step:.3f}" + ("_section" if sensor=="section" else "")
    pd.DataFrame(paths).to_csv(path(f"{tag}_curves"),index=False)
    pd.DataFrame(summaries).to_csv(path(f"{tag}_thresholds"),index=False)


def compare():
    tally=[f for f in RESULTS.glob("buckling_nonlinear_*_thresholds.csv") if f!=path("all_thresholds")]
    data=pd.concat([pd.read_csv(f) for f in tally],ignore_index=True)
    data["sensor"] = data["sensor"].fillna("nodal") if "sensor" in data else "nodal"
    keys=["case","geometry","scenario","material","division","amplitude","step_scale","sensor","threshold"]
    assert not data.duplicated(keys+["role"]).any()
    selected=[]
    for k,sub in data.groupby(keys):
        ref=sub.set_index("role")
        start,a,b=(ref.loc[s] for s in ("initial","reference","alternative"))
        nl=100*(b.response_load-a.response_load)/start.response_load
        ll=100*(b.linear_load-a.linear_load)/start.linear_load
        lower=100*(b.load_bracket_lower-a.load_bracket_upper)/start.response_load
        upper=100*(b.load_bracket_upper-a.load_bracket_lower)/start.response_load
        selected.append(dict(zip(keys,k),nonlinear_difference_pp=nl,linear_difference_pp=ll,
                             nl_lower_pp=lower,nl_upper_pp=upper,bracket_excludes_zero=bool(lower>0 or upper<0),
                             ratio_reference=a.response_load/start.response_load,
                             ratio_alternative=b.response_load/start.response_load,
                             strain_reference=a.response_strain,strain_alternative=b.response_strain,
                             linear_compliance_reference=a.linear_c/start.linear_c,
                             linear_compliance_alternative=b.linear_c/start.linear_c,
                             secant_reference=a.secant_service/start.secant_service,
                             secant_alternative=b.secant_service/start.secant_service))
    w=pd.DataFrame(selected)
    w.to_csv(path("comparisons"),index=False)
    data.to_csv(path("all_thresholds"),index=False)
    print(w[w.threshold.eq(PRIMARY)].round(5).to_string(index=False))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices=("validate","trace","compare"))
    cli.add_argument("--cases")
    cli.add_argument("--division",type=int,choices=(1,2,4))
    cli.add_argument("--amplitude",type=float,default=.002)
    cli.add_argument("--step",type=float,default=.08)
    cli.add_argument("--scenarios")
    cli.add_argument("--stability",action="store_true")
    cli.add_argument("--sensor",choices=("nodal","section"),default="nodal")
    args=cli.parse_args()
    if args.stage=="trace":
        scenario=list(map(int,args.scenarios.split(","))) if args.scenarios else None
        for case in args.cases.split(","):
            physical(case,args.division,args.amplitude,args.step,scenario,args.stability,args.sensor)
    else:
        {"validate":validation,"compare":compare}[args.stage]()

