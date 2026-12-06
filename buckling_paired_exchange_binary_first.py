"""Check every possible first one-cell binary swap of the selected regional transitions."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

from buckling_latent_sensing import probe_load
from buckling_single_rail import decode
from buckling_paired_exchange_transitions import (GEOMETRIES, CAP, BUCKLING_FLOOR, MASKS, REF,
                                                   decomposition, build, path)


def solve(job):
    n,h,edges=job
    c,e,l,f,w=build(n,h,4)
    search=probe_load(e,c)[e.free]
    root=l.design(decode(REF)).ravel()
    K,G,F,u,_,_=e.assemble(root,f,soft_scale=w)
    baseline=np.array([f@u,search@F.solve(search),e.spectrum(K,G,F,2)[0][0]])
    rows=[]
    for source,target in edges:
        base,_,groups,_=decomposition(l,source,target)
        for g,axis in enumerate(groups):
            for col,(a,b) in sorted(axis.items()):
                new=base.copy()
                assert new[a] and not new[b]
                new[a]=False
                new[b]=True
                K,G,F,u,r,_=e.assemble(new,f,soft_scale=w)
                ar,lat=np.array([f@u,search@F.solve(search)])/baseline[:2]
                eigen=np.nan
                error=np.nan
                if max(ar,lat)<=CAP+1.e-10:
                    spectrum,errors,_=e.spectrum(K,G,F,2)
                    eigen=spectrum[0]/baseline[2]
                    error=errors[0]
                rows.append(dict(case=n,h=h,source=source,target=target,region=g,column=col,
                                 axial=ar,lateral=lat,buckling=eigen,force_residual=r,eigen_residual=error))
    return pd.DataFrame(rows)


def main():
    t=pd.read_csv(path("paired_exchange_screen"))
    t=t[t.case.isin(GEOMETRIES)&t.cap.eq(CAP)&t.target.eq("robust")].set_index("case")
    edges={n:[tuple(edge.split(">")) for edge in t.loc[n,"paired_path"].split("|")] for n in GEOMETRIES}
    with ProcessPoolExecutor(max_workers=5) as pool:
        out=pd.concat(pool.map(solve,[(n,h,edges[n]) for n,h in product(GEOMETRIES,MASKS)]),ignore_index=True)
    out.to_csv(path("paired_exchange_binary_first_4x"),index=False)
    grouped=out.groupby(["case","source","target","region","column"]).agg(
         max_axial=("axial","max"),max_lateral=("lateral","max"),min_buckling=("buckling","min"))
    grouped["C_ok"]=(grouped[["max_axial","max_lateral"]]<=CAP+1.e-10).all(axis=1)
    grouped["all_ok"]=grouped.C_ok&(grouped.min_buckling>=BUCKLING_FLOOR)
    result=grouped.groupby(["case","source","target"]).agg(
         candidates=("C_ok","count"),compliance_pass=("C_ok","sum"),both_pass=("all_ok","sum"))
    result.to_csv(path("paired_exchange_binary_first_summary_4x"))
    print(result.to_string(),flush=True)


if __name__=="__main__":
    main()
