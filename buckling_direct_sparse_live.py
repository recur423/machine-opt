"""Direct sparse previews and accepted-action replays on freshly solved finite elements."""
from time import perf_counter

import numpy as np
import pandas as pd

from buckling_latent_sensing import probe_load
from buckling_single_rail import decode
from buckling_direct_sparse_policy import MASKS, CODES, ROOT, METHODS, TEMPLATES, ATTEMPTS, VERSION, SparseTape, path, run, models
from buckling_direct_stage_current_live import LiveTape
from buckling_direct_stage_data import build
from buckling_direct_stage_policy import Tape


class LiveSparse(LiveTape,SparseTape):
    def __init__(self,n):
        super().__init__(n)
        self.coarse_cache={}
        self.coarse_fields=[]
        self.coarse_solving=0.
        for h in MASKS:
            c,e,l,f,w=build(n,h,1)
            self.coarse_fields.append((e,l,f,probe_load(e,c)[e.free],w))

    def coarse(self,index):
        if index in self.coarse_cache:
            return self.coarse_cache[index]
        tick=perf_counter()
        rows=[]
        for e,l,f,q,w in self.coarse_fields:
            rho=l.design(decode(CODES[index])).ravel()
            K,G,F,u,_,_=e.assemble(rho,f,soft_scale=w)
            modes,_,_=e.spectrum(K,G,F,2)
            rows.append([f@u,q@F.solve(q),*modes])
        answer=np.asarray(rows)
        self.coarse_cache[index]=answer
        self.coarse_solving+=perf_counter()-tick
        return answer


class FullLive(LiveSparse):
    def __init__(self,n):
        super().__init__(n)
        fine=self.reference
        bank=np.stack([self.coarse(i) for i in range(len(CODES))])
        self.cheap=bank/bank[ROOT]
        self.lower=bank[:,:,:2]/fine[:,:2]
        self.excluded=(self.lower>np.array([1.05,1.05])*(1.+1.e-10)).any(axis=(1,2))
        self.gap=np.log(bank[:,:,3]/bank[:,:,2])

    def context(self,current):
        return Tape.context(self,current)


def main():
    learned,guide=models()
    widths=(2,4)
    names=("LM03","LM09")
    report=[]
    for width in widths:
        dat=pd.read_csv(path(f"direct_stage_paths_sparse{width}"))
        detail=pd.read_csv(path(f"direct_sparse_coarse_log_{width}"))
        states=pd.read_csv(path(f"direct_stage_2x_sparse{width}"))
        for n in names:
            modes=("sparse_physics","guided_rollout","sparse_rollout")
            if width==4:
                modes=(*modes,"full_physics")
            for p in modes:
                t=perf_counter()
                solver=FullLive(n) if p=="full_physics" else LiveSparse(n)
                if p!="full_physics":
                    for j in (ROOT,*TEMPLATES):
                        solver.coarse(j)
                actual,moves,probes=run(solver,p,width,learned,guide)
                elapsed=perf_counter()-t
                expected=dat[dat.policy.eq(p)&dat.case.eq(n)].sort_values("attempt")
                assert [(a["candidate"],a["committed"]) for a in moves]==list(expected[["candidate","committed"]].itertuples(index=False,name=None))
                if p!="full_physics":
                    seen=detail[detail.policy.eq(p)&detail.case.eq(n)&(detail.left<=ATTEMPTS)]
                    assert [a["candidate"] for a in probes]==seen.candidate.tolist()
                assert len(solver.coarse_cache)-1==actual["coarse_candidates"]
                want=states[states.policy.eq(p)&states.case.eq(n)].gain_2x.item()
                np.testing.assert_allclose(actual["gain_2x"],want,rtol=1.e-8,atol=1.e-10)
                report.append(dict(case=n,width=width,policy=p,coarse_state_material_solves=2*(len(solver.coarse_cache)-1),
                                   coarse_seconds=solver.coarse_solving,double_static=solver.static_count,
                                   double_spectra=solver.spectrum_count,total_seconds=elapsed,**actual))
                print("live",n,width,p,actual["coarse_candidates"],flush=True)
    out=pd.DataFrame(report)
    out.to_csv(path("direct_sparse_live"),index=False)
    print(out.round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    main()
