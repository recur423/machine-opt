"""Re-run selected candidate purchases with actual finite-element calls."""
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from buckling_single_rail import decode
from buckling_spectral_joint_data import static_factor
from buckling_spectral_shortlist_data import MASKS, REF, Projection, build, graph, path
from buckling_spectral_shortlist_policy import Episode, choose


class Live(Episode):
    def __init__(self,n,prior):
        super().__init__(n,prior)
        self.reference_C=self.C.copy()
        self.reference_e=self.eig.copy()
        self.C=np.full_like(self.C,np.nan)
        self.eig=np.full_like(self.eig,np.nan)
        self.C[self.first]=self.reference_C[self.first]
        self.eig[self.first]=self.reference_e[self.first]
        self.truth[:]=False
        self.truth[self.first]=self.C[self.first]<=1.05*(1.+1.e-10)
        self.calls=[]
        self.seconds=0.
        self.live=[]
        for h in MASKS:
            engines={d:build(n,h,d) for d in (2,4)}
            bank=pd.read_csv(path(f"{n}_{h}_2x_full")).set_index("state")
            sta=pd.read_csv(path(f"{n}_{h}_joint_static_4x")).set_index("state")
            self.live.append((engines,sta.loc[REF,"compliance"],bank.loc[REF,"exact"]))

    def assessed(self,seen):
        for i in np.flatnonzero(seen&~np.isfinite(self.C[:,0])):
            tick=perf_counter()
            code=self.codes[i]
            for j,(info,c0,e0) in enumerate(self.live):
                _,e,l,f,w=info[4]
                static,_=static_factor(e,l,f,w,code)
                _,e,l,f,w=info[2]
                state=l.design(decode(code)).ravel()
                val=e.solve(state,f,2,soft_scale=w)[0][0]
                self.C[i,j]=static/c0
                self.eig[i,j]=val/e0
            np.testing.assert_allclose(self.C[i],self.reference_C[i],rtol=1.e-10)
            np.testing.assert_allclose(self.eig[i],self.reference_e[i],rtol=1.e-9)
            self.truth[i]=self.C[i]<=1.05*(1.+1.e-10)
            self.calls.append(code)
            self.seconds+=perf_counter()-tick
        return super().assessed(seen)


def run():
    priors,models=joblib.load(path("shortlist_weights").with_suffix(".joblib"))
    expected=pd.read_csv(path("shortlist_purchased"))
    report=[]
    for n in ("FG01","FG04","FG08"):
        t0=perf_counter()
        a=[Projection(n,h) for h in MASKS]
        for h in a:
            for s in graph(h.first):
                if s!=REF:
                    h.values(s)
        preview=perf_counter()-t0
        for mode in ("path_expected","learn_return","guarded_return","exhaustive"):
            live=Live(n,priors)
            tick=perf_counter()
            endpoints,asked,merit=choose(live,models,4,mode)
            elapsed=perf_counter()-tick
            known=expected[(expected.case.eq(n))&(expected.budget.eq(4))&(expected.policy.eq(mode))]
            assert list(live.codes[asked])==known.layout.to_list()
            assert set(live.calls)==set(known.layout)
            report.append(dict(case=n,policy=mode,calls=len(asked),candidate_wall=live.seconds,
                               estimated_features_wall=preview if mode!="exhaustive" else 0.,
                               on_demand_search_wall=elapsed,
                               extra_wall=elapsed+(preview if mode!="exhaustive" else 0.),coarse_gain=merit))
        print("direct FE replay",n,flush=True)
    t=pd.DataFrame(report)
    t.to_csv(path("shortlist_live_timings"),index=False)
    print(t.round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    run()