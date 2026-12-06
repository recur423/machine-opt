"""Replay selected current-only policies with no unvisited candidate solution in use."""

import joblib
import numpy as np
import pandas as pd

from buckling_latent_sensing import probe_load
from buckling_single_rail import decode
from buckling_direct_stage_current import CurrentTape
from buckling_direct_stage_data import CODES, MASKS, build, path
from buckling_direct_stage_fields import preview
from buckling_direct_stage_policy import ROOT, CAPS, Tape, State, pick


class LiveTape(CurrentTape):
    def __init__(self,name):
        Tape.__init__(self,name,coarse_bank=False)
        self._archive=self.real.copy()
        self._archive_safe=self.safe.copy()
        self.real[:]=np.nan
        self.safe[:]=False
        self.merit[:]=np.nan
        self.models=[]
        for h in MASKS:
            case,e,l,f,w=build(name,h,2)
            self.models.append((e,l,f,probe_load(e,case),w))
        self.checked={}
        self.static_count=0
        self.spectrum_count=0
        self.measure(ROOT)
        self.static_count=0
        self.spectrum_count=0

    def measure(self,i):
        if i in self.checked:
            return
        candidate=[]
        measured=[]
        for e,l,f,q,w in self.models:
            rho=l.design(decode(CODES[i])).ravel()
            K,G,F,u,_,_=e.assemble(rho,f,soft_scale=w)
            c=f@u
            v=q[e.free]@F.solve(q[e.free])
            measured.append([c,v,np.nan,np.nan])
            candidate.append((K,G,F,u))
        self.static_count+=2
        physical=np.asarray(measured)
        ratios=physical[:,:2]/self.reference[:,:2]
        valid=(ratios<=CAPS*(1.+1.e-10)).all()
        assert bool(valid)==bool(self._archive_safe[i])
        self.safe[i]=valid
        path_state=[]
        if valid:
            for j,((K,G,F,u),(e,_,_,_,_)) in enumerate(zip(candidate,self.models)):
                load,_,modes=e.spectrum(K,G,F,2)
                physical[j,2:]=load
                path_state.append((K,G,F,u,load,modes))
            self.spectrum_count+=2
        normalized=physical/self.reference
        np.testing.assert_allclose(normalized[:,:2],self._archive[i,:,:2],rtol=2.e-8,atol=2.e-10)
        if valid:
            np.testing.assert_allclose(normalized[:,2:],self._archive[i,:,2:],rtol=2.e-8,atol=2.e-10)
            self.merit[i]=normalized[:,2].min()-1.
        self.real[i]=normalized
        self.checked[i]=path_state

    def advance(self,state,choice):
        self.measure(choice)
        return super().advance(state,choice)

    def load_preview(self,i):
        result=[]
        assert self.checked[i] and self.safe[i]
        for bundle,exact in zip(self.models,self.checked[i]):
            rows=preview(*bundle,i,*exact)
            result.append(pd.DataFrame(rows).set_index("candidate"))
        return result


def main():
    reference=pd.read_csv(path("direct_stage_paths_current"))
    ideas=joblib.load(path("direct_stage_weights_current").with_suffix(".joblib"))
    records=[]
    for name in ("KD02","KD07"):
        for mode in ("coarse_path","fitted_q","rollout"):
            trial=LiveTape(name)
            s=State()
            rows=[]
            for left in range(3,0,-1):
                actions=trial.actions(s,left)
                j=pick(actions,mode,left,ideas)
                if j is None:
                    break
                candidate=actions[j][0]
                transitioned,gain=trial.advance(s,candidate)
                rows.append((CODES[candidate],transitioned.current==candidate,gain))
                s=transitioned
            earlier=reference[reference.case.eq(name)&reference.budget.eq(3)&reference.policy.eq(mode)].sort_values("attempt")
            assert [p[:2] for p in rows]==list(earlier[["candidate","committed"]].itertuples(index=False,name=None))
            np.testing.assert_allclose([p[2] for p in rows],earlier.reward,atol=1.e-10)
            records.append(dict(case=name,policy=mode,attempts=len(rows),rejections=sum(not r[1] for r in rows),
                                fine_static_h=trial.static_count,fine_spectra_h=trial.spectrum_count,
                                cheap_candidate_solutions=0,final=CODES[s.current],gain=trial.merit[s.current]))
    out=pd.DataFrame(records)
    out.to_csv(path("direct_stage_current_live"),index=False)
    print(out.round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    main()
