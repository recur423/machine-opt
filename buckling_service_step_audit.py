"""Refine the loading increment for selected final layouts and their references."""
from time import process_time

import numpy as np
import pandas as pd

from buckling_nonlinear import imperfect, section_sensor
from buckling_q4 import Buckling
from buckling_service_cohort import ALL, Service, path
from buckling_single_rail import HEIGHT, ROOT, ZERO, Layout, decode, encode, force
from credit_control import MATERIALS_FRESH


CASES=("P03b", "P05a", "P05b", "P06a", "P08a", "P08b")
METHODS=("learn_first", "learn_two", "learn_path", "physics_two", "coarse_oracle")


def run():
    frozen=pd.read_csv(path("4x_manifest"))
    data=[]
    for name in CASES:
        case,_=ALL[name]
        material=MATERIALS_FRESH[f"VeroWhite–{case.tag}"]
        engine=Buckling(case.length,HEIGHT,2,material,domain=case.region)
        layout=Layout(case)
        height=min(case.heights)
        xy=imperfect(engine,.002,ROOT,height)
        measure=section_sensor(engine,ROOT,case.heights)
        f=force(engine,case.bias,case.heights)
        old=pd.read_csv(path(f"{name}_2x_bank")).set_index("state")
        a=frozen[frozen.case.eq(name)&frozen.policy.isin(METHODS)]
        for state in sorted(set(a.state)|{encode(ZERO)}):
            cpu=process_time()
            s=Service(engine,layout.design(decode(state)).ravel(),xy,f,measure,height)
            forecasts,c=s.forecast()
            preview_cpu=process_time()-cpu
            uniform=s.average_highest(np.full((len(engine.mesh.dof),4),.014))
            assert abs(uniform-.014)<1e-12
            cpu=process_time()
            trace,status=s.curve(forecasts,c,.045)
            curve_cpu=process_time()-cpu
            res=s.crossing(trace,status)
            force_steps=np.diff([r["load"] for r in trace])
            prior=old.loc[state]
            data.append(dict(case=name,state=state,phase=case.tag,full_step_load=prior.service_load,
                             full_step_governing=prior.governing,
                             relative_step_change=res["service_load"]/prior.service_load-1.,
                             positive_increments=int(sum(force_steps>0)),
                             nonpositive_increments=int(sum(force_steps<=0)),
                             preview_cpu_seconds=preview_cpu,curve_cpu_seconds=curve_cpu,**res))
        print(name, len(data), flush=True)
    df=pd.DataFrame(data)
    assert df.service_load.gt(0).all() and df.max_residual.lt(5e-8).all() and df.min_det.gt(0).all()
    df.to_csv(path("half_step_audit"),index=False)
    print(df[["case","state","full_step_governing","governing","relative_step_change","nonpositive_increments"]]
          .round(6).to_string(index=False))


if __name__=="__main__":
    run()
