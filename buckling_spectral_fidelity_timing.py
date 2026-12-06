"""Time the three numerical fidelities on the same assembled stiffness matrices."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from time import perf_counter, process_time

import numpy as np
import pandas as pd

from buckling_spectral_budget import MASKS, PREVIEWS, REF, environment, path, ritz
from buckling_single_rail import ZERO, decode


def single(task):
    n,h,d=task
    c,e,lay,load,weak=environment(n,d,h)
    z=lay.design(ZERO).ravel()
    _,_,_,_,_,B=e.solve(z,load,4,soft_scale=weak)
    seq=[REF,*PREVIEWS[1:13],*[PREVIEWS[i] for i in range(14,73,5)]]
    rows=[]
    for j,key in enumerate(seq):
        z=lay.design(decode(key)).ravel()
        a=perf_counter()
        K,G,L,_,_,_=e.assemble(z,load,soft_scale=weak)
        s=perf_counter()-a
        tick=perf_counter()
        cheap=ritz(K,G,B,L)[0]
        p=perf_counter()-tick
        cpu=[0.,0.]
        wall=[0.,0.]
        results=[0.,0.]
        for t in (0,1) if j%2 else (1,0):
            a=perf_counter()
            k=process_time()
            if t==0:
                U,_,_=np.linalg.svd(np.column_stack((B,L.solve(G@B))),full_matrices=False)
                results[0]=ritz(K,G,U,L)[0]
            else:
                results[1]=e.spectrum(K,G,L,2)[0][0]
            cpu[t]=process_time()-k
            wall[t]=perf_counter()-a
        assert results[1]<=results[0]*(1.+1.e-7)<=cheap*(1.+1.e-6)
        rows.append(dict(case=n,h=h,d=d,state=key,setup=s,cheap= p,refine=wall[0],exact=wall[1],
                         refine_cpu=cpu[0],exact_cpu=cpu[1],old=cheap,new=results[0],truth=results[1]))
    return pd.DataFrame(rows)


if __name__=="__main__":
    tasks=list(product(("DE01","DE04","DE07"),MASKS,(2,4)))
    with ProcessPoolExecutor(max_workers=3) as pool:
        data=pd.concat(pool.map(single,tasks),ignore_index=True)
    data.to_csv(path("fidelity_timing"),index=False)
    print(data.groupby("d")[["setup","cheap","refine","exact","refine_cpu","exact_cpu"]].sum().round(5))
    print(data.groupby("d")[["setup","cheap","refine","exact"]].median().round(6))