"""Audit numerical path quality and compare displacement-load forecasts."""
from itertools import pairwise

import numpy as np
import pandas as pd
from scipy.sparse.linalg import splu

from buckling_nonlinear import Nonlinear, imperfect, section_sensor
from buckling_nonlinear_study import PHASE_CASES, PRIMARY, RESULTS, path
from buckling_q4 import Buckling
from buckling_single_rail import HEIGHT, ROOT, Layout, decode, force
from credit_control import MATERIALS_FRESH


INDEX=["case","scenario","division","amplitude","step_scale","sensor","role","layout"]
DIAGNOSTIC_STRAIN=.05


def before(rows,field,limit):
    v=rows.to_dict("records")
    for a,b in pairwise(v):
        if a[field]<limit<=b[field]:
            t=(limit-a[field])/(b[field]-a[field])
            return tuple((1-t)*a[x]+t*b[x] for x in ("shortening","load"))
    return np.inf,np.nan


def audits():
    tables=[]
    for item in RESULTS.glob("buckling_nonlinear_*_curves.csv"):
        t=pd.read_csv(item)
        t["sensor"]=t["sensor"].fillna("nodal") if "sensor" in t else "nodal"
        tables.append(t)
    raw=pd.concat(tables,ignore_index=True)
    assert not raw.duplicated(INDEX+["step"]).any()
    assert raw.residual.lt(5e-8).all()
    assert raw.min_det.gt(0.).all()
    output=[]
    for ids,g in raw.groupby(INDEX):
        ordered=g.sort_values("step")
        assert ordered.shortening.diff().dropna().gt(0.).all()
        d1,f1=before(ordered,"lateral_over_height",PRIMARY)
        d2,f2=before(ordered,"max_green_strain",DIAGNOSTIC_STRAIN)
        use="strain" if d2<d1 else "lateral"
        w=f2 if use=="strain" else f1
        output.append(dict(zip(INDEX,ids),response_load=f1,strain_warning_load=f2,combined_load=w,
                           governing=use if np.isfinite(w) else "censored",peak_strain=ordered.max_green_strain.max(),
                           peak_lateral=ordered.lateral_over_height.max(),steps=len(ordered),
                           max_residual=ordered.residual.max(),min_det=ordered.min_det.min()))
    result=pd.DataFrame(output)
    result.to_csv(path("response_audit"),index=False)
    print("Curves",len(result),"steps",len(raw),"maximum residual",raw.residual.max(),"minimum det F",raw.min_det.min())
    return result


def linear_lateral(item):
    settings,other=PHASE_CASES[item.case]
    d=int(item.division)
    phase=MATERIALS_FRESH[f"VeroWhite–{settings.tag}"]
    engine=Buckling(settings.length,HEIGHT,d,phase,domain=settings.region)
    h=min(settings.heights)
    shape=imperfect(engine,abs(item.amplitude),ROOT,h,sign=np.sign(item.amplitude))
    body=Layout(settings).design(decode(item.layout)).ravel()
    f=force(engine,(settings.bias,other)[item.scenario],settings.heights)
    model=Nonlinear(engine,body,shape)
    u=np.zeros(engine.mesh.n)
    v=splu(model.compute(u).tangent).solve(f[model.free])
    u[model.free]=v
    if item.sensor=="section":
        v=section_sensor(engine,ROOT,settings.heights)(u)
    else:
        keep=engine.free.copy()
        keep[0::2]=False
        v=np.max(np.abs(u[keep]))
    bound=PRIMARY*h/v
    return dict(zip(INDEX,tuple(getattr(item,k) for k in INDEX)),initial_linear_lateral=bound)


def main():
    events=audits()
    baseline=(events.division.eq(2)&events.amplitude.eq(.002)&events.step_scale.eq(.08)
              &events.sensor.eq("nodal"))
    core=events[baseline].copy()
    assert len(core)==30
    predicted=pd.DataFrame(map(linear_lateral,core.itertuples(index=False)))
    fine=pd.read_csv(path("all_thresholds"))
    response=fine[fine.threshold.eq(PRIMARY)][INDEX+["linear_load"]]
    joined=core.merge(predicted,on=INDEX,validate="one_to_one").merge(response,on=INDEX,validate="one_to_one")
    joined["modal_ratio_to_displ_limit"]=joined.linear_load/joined.response_load
    joined["lin_displ_ratio_to_limit"]=joined.initial_linear_lateral/joined.response_load
    joined.to_csv(path("lateral_predictor_2x"),index=False)
    print("Positive finite threshold paths",joined.response_load.notna().sum())
    print(joined[["modal_ratio_to_displ_limit","lin_displ_ratio_to_limit"]].median())
    print("relative absolute differences")
    print(joined[["modal_ratio_to_displ_limit","lin_displ_ratio_to_limit"]].sub(1).abs().median())
    result=[]
    for key,g in joined.groupby(["case","scenario"]):
        layout=g.set_index("role")
        a,b=layout.loc["reference"],layout.loc["alternative"]
        d={"case":key[0],"scenario":key[1]}
        for metric in ("initial_linear_lateral","linear_load","response_load","combined_load"):
            d[metric]=b[metric]/a[metric]-1
        result.append(d)
    delta=pd.DataFrame(result)
    delta.to_csv(path("metric_crosscheck"),index=False)
    print(delta.round(5).to_string(index=False))


if __name__=="__main__":
    main()

