"""Two-mode projections available before a full candidate finite-element evaluation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.linalg import eigh

from buckling_single_rail import decode
from buckling_spectral_depth import CONFIG, root_arm
from buckling_spectral_modal_library import ModalLibrary
from buckling_spectral_shortlist_data import MASKS, REF, TEST, TRAIN, first_table, graph, path


class ArmModes(ModalLibrary):
    def __init__(self,n,h):
        super().__init__(n,h,"global")
        self.case=CONFIG[n]

    def spectrum_preview(self,s):
        t=perf_counter()
        st,initial=decode(s),decode(self.first)
        matches=[self.bybit[i,x] for i,x in enumerate(st) if x!=initial[i]]
        updates=[self.update[a] for a in matches]
        kr,lr,gr=(v+sum(u[i] for u in updates) for i,v in enumerate(self.base))
        coeff=np.linalg.solve(kr,self.rhs)
        compression=np.tensordot(coeff,gr,axes=1)
        compression=(compression+compression.T)/2.
        elastic=(lr+lr.T)/2.
        length=len(elastic)
        vals,basis=eigh(compression,elastic,subset_by_index=(length-2,length-1))
        k=self.old_modes
        mu=eigh(compression[:k,:k],elastic[:k,:k],eigvals_only=True)[-1]
        assert vals[-1]>0. and mu>0.
        critical=1./(vals[-1]*self.ref)
        gap=np.log(vals[-1]/max(vals[-2],vals[-1]*np.exp(-4.)))
        upper=root_arm(self.case,self.e,self.modal_basis@basis[:,-1])
        upper_second=root_arm(self.case,self.e,self.modal_basis@basis[:,-2])
        work=sum((self.diff[x]@self.delta_energy for x in matches),0.)
        return dict(compliance_lb=float(self.rhs@coeff),projected=critical,unexpanded=1./(mu*self.ref),
                    local_work=float(work/self.c0),static_rank=self.n_static,modal_rank=self.n_modal,
                    shared_seconds=self.setup,increment_seconds=perf_counter()-t,
                    arm_upper=upper,arm_second_upper=upper_second,arm_gap=gap)


def generate(ticket):
    n,h=ticket
    if n.startswith("GH"):
        import buckling_spectral_transfer
    target=path(f"{n}_{h}_arm_modes")
    states=[s for s in graph(first_table().loc[n,"first"]) if s!=REF]
    if target.exists():
        assert set(pd.read_csv(target).state)==set(states)
        return
    calc=ArmModes(n,h)
    frame=pd.DataFrame(dict(case=n,h=h,state=s,**calc.spectrum_preview(s)) for s in states)
    normal=path(f"{n}_{h}_reference_ritz_global24")
    if normal.exists():
        old=pd.read_csv(normal).set_index("state")
        pd.testing.assert_series_equal(frame.set_index("state").projected,old.projected,rtol=1.e-8)
    else:
        frame.drop(columns=["arm_upper","arm_second_upper","arm_gap"]).to_csv(normal,index=False)
    frame.to_csv(target,index=False)
    print("arm signatures",n,h,len(frame),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--replay",action="store_true")
    a=p.parse_args()
    if a.replay:
        from buckling_spectral_transfer import CASES as GH
        names=(*TEST,*GH)
    else:
        names=TRAIN
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(generate,product(names,MASKS)))
