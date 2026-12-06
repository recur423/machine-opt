"""Separate the static-direction error from a missing buckling mode."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

from buckling_single_rail import decode
from buckling_spectral_shortlist_data import MASKS, TEST, Projection, build, path
from buckling_spectral_budget import ritz


def diagnose(job):
    n,h=job
    model=Projection(n,h)
    basis=model.modal_basis
    _,e,lay,f,w=build(n,h,2)
    quick=pd.read_csv(path(f"{n}_{h}_reference_ritz")).set_index("state")
    cg=pd.read_csv(path(f"{n}_{h}_reference_ritz_cg5")).set_index("state")
    exact=pd.read_csv(path(f"{n}_{h}_2x_full")).set_index("state")
    diag=[]
    for s in quick.index:
        z=lay.design(decode(s)).ravel()
        K,G,F,u,err,_=e.assemble(z,f,soft_scale=w)
        spec,_,vec=e.spectrum(K,G,F,2)
        projected,_=ritz(K,G,basis,F)
        a=K@vec[:,0]
        form=basis.T@(K@basis)
        moment=basis.T@a
        capture=float(moment@np.linalg.solve(form,moment)/(vec[:,0]@a))
        assert projected>=spec[0]*(1.-1.e-8) and 0.<=capture<=1.+1.e-8
        np.testing.assert_allclose(spec[0],exact.loc[s,"exact"],rtol=1.e-9)
        old=quick.loc[s,"projected"]*model.ref
        new=cg.loc[s,"projected"]*model.ref
        diag.append(dict(case=n,h=h,state=s,mode_capture=capture,full_lam=spec[0],
                         base_static_ratio=quick.loc[s,"compliance_lb"]/(f@u),
                         cg_static_ratio=cg.loc[s,"compliance_lb"]/(f@u),
                         mode_only_ratio=projected/spec[0],reduced_ratio=old/spec[0],
                         cg_ratio=new/spec[0],reduced_static_shift=old/projected-1.,
                         cg_static_shift=new/projected-1.,
                         cg_residual=cg.loc[s,"residual"]))
    print("prestress split",n,h,len(diag),flush=True)
    return pd.DataFrame(diag)


if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=6) as pool:
        data=pd.concat(pool.map(diagnose,product(TEST,MASKS)),ignore_index=True)
    data.to_csv(path("shortlist_exact_prestress_audit"),index=False)
    print(data.drop(columns=["case","h","state","full_lam"]).quantile([.05,.5,.95,1.]).round(6).to_string())
    for label in ("mode_only_ratio","reduced_ratio","cg_ratio"):
        a=abs(data[label]-1.).mul(100)
        print(label,a.quantile([.5,.95,1.]).round(6).to_dict(),flush=True)
    print("residual static and error cancel",
          int(((data.reduced_ratio-1.).abs()<(data.mode_only_ratio-1.).abs()-1.e-8).sum()),len(data))