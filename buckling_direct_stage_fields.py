"""Rayleigh and Galerkin previews from the current dual-material design only."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product

import numpy as np
import pandas as pd
from scipy.linalg import eigh

from buckling_latent_sensing import probe_load
from buckling_single_rail import decode
from buckling_direct_stage_data import FIT, HOLDOUT, MASKS, REF, CODES, VERSION, CAP_AXIAL, CAP_LATERAL, build, path, calc
from buckling_direct_stage_policy import CHILDREN, INDEX


@lru_cache
def descendants(i):
    return tuple(sorted({i,*[k for j in CHILDREN[i] for k in descendants(j)]}))


def preview(e,layout,f,q,weak,i,K,G,F,u,loads,vectors):
    """The candidate stiffness is never factored; the current stress is held fixed."""
    fields=np.zeros((e.mesh.n,4))
    fields[:,0]=u
    fields[e.free,1]=F.solve(q[e.free])
    fields[e.free,2:]=vectors
    reduced=fields[e.free]
    base=reduced.T@(K@reduced)
    force=fields.T@np.column_stack((f,q))
    local=fields[e.mesh.dof]
    dk=e.k1-e.k0*weak[:,None,None]
    code=decode(CODES[i])
    parent=layout.design(code).ravel()[e.parent].astype(int)
    edits={}
    for j in CHILDREN[i]:
        target=decode(CODES[j])
        spot,=np.flatnonzero(np.asarray(target)!=code)
        phases=layout.design(target).ravel()[e.parent].astype(int)-parent
        changed=np.flatnonzero(phases)
        w=local[changed]
        edits[(spot,target[spot])]=np.einsum("eia,eij,ejb,e->ab",w,dk[changed],w,
                                             phases[changed],optimize=True)
    geometric=reduced[:,2:].T@(G@reduced[:,2:])
    geometric=(geometric+geometric.T)/2.
    rows=[]
    for j in descendants(i):
        keys=[(k,x) for k,x in enumerate(decode(CODES[j])) if x!=code[k]]
        elastic=base+sum(edits[key] for key in keys)
        elastic=(elastic+elastic.T)/2.
        sites=(force*np.linalg.solve(elastic,force)).sum(axis=0)
        factors=eigh(geometric,elastic[2:,2:],eigvals_only=True)[::-1]
        assert (factors>0.).all()
        spectra=1./factors
        rows.append(dict(current=CODES[i],candidate=CODES[j],axial_lb=sites[0],lateral_lb=sites[1],
                         first_proxy=spectra[0],second_proxy=spectra[1]))
    np.testing.assert_allclose((rows[0]["axial_lb"],rows[0]["lateral_lb"]),
                               (f@u,q@fields[:,1]),rtol=1.e-7)
    np.testing.assert_allclose((rows[0]["first_proxy"],rows[0]["second_proxy"]),loads,rtol=1.e-7)
    return rows


def make(job):
    name,h=job
    dest=path(f"{name}_{h}_direct_local_fields")
    if dest.exists():
        return
    force=[pd.read_csv(path(f"{name}_{m}_2x_{VERSION}")).set_index("state").loc[list(CODES)] for m in MASKS]
    valid=np.ones(len(CODES),dtype=bool)
    for source in force:
        valid&=(source.compliance<=CAP_AXIAL*source.loc[REF,"compliance"]*(1.+1.e-10))
        valid&=(source.lateral_c<=CAP_LATERAL*source.loc[REF,"lateral_c"]*(1.+1.e-10))
    archive=force[MASKS.index(h)]
    c,e,layout,f,w=build(name,h,2)
    q=probe_load(e,c)
    entries=[]
    for i in np.flatnonzero(valid):
        if not CHILDREN[i]:
            continue
        initial=CODES[i]
        z=layout.design(decode(initial)).ravel()
        K,G,F,u,_,_=e.assemble(z,f,soft_scale=w)
        lags,_,modes=e.spectrum(K,G,F,2)
        np.testing.assert_allclose(lags,archive.loc[initial,["exact","second"]].to_numpy(dtype=float),rtol=5.e-8)
        rows=preview(e,layout,f,q,w,i,K,G,F,u,lags,modes)
        truth=archive.loc[[r["candidate"] for r in rows],["compliance","lateral_c"]].to_numpy()
        minima=np.array([[r["axial_lb"],r["lateral_lb"]] for r in rows])
        assert np.max(minima/truth)<1.+1.e-7
        entries.extend(rows)
    out=pd.DataFrame(entries)
    out.to_csv(dest,index=False)
    print("current mode fields",name,h,len(out),flush=True)


def witnesses():
    reach=pd.read_csv(path("direct_stage_reachability")).set_index("case")
    observed={}
    kinds=(*reach.no_path_gap.nlargest(2).index,)
    for n in kinds:
        terminal=reach.loc[n,"optimal_terminal"]
        edits=[i for i,a in enumerate(decode(terminal)) if a!=0]
        subsets=[s for s in CODES if all(a==0 or a==b for a,b in zip(decode(s),decode(terminal)))]
        observed[n]=(terminal,subsets,reach.loc[n,"monotone_route"].split("|"))
    kind="direct_stage_barrier"
    jobs=[(n,h,4,sorted({REF,*subsets,*path2}),kind)
          for n,(target,subsets,path2) in observed.items() for h in MASKS]
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(calc,jobs))
    records=[]
    for n,(terminal,subsets,path2) in observed.items():
        response=[pd.read_csv(path(f"{n}_{h}_4x_{kind}")).set_index("state") for h in MASKS]
        for s in sorted({REF,*subsets,*path2}):
            vals=[d.loc[s,["compliance","lateral_c","exact"]]/d.loc[REF,["compliance","lateral_c","exact"]] for d in response]
            t=pd.DataFrame(vals)
            records.append(dict(case=n,state=s,is_terminal=s==terminal,qualifying_path=s in path2,
                                necessary_prefix=s in subsets,robust_gain=t.exact.min()-1.,
                                axial_ratio=t.compliance.max(),lateral_ratio=t.lateral_c.max(),
                                safe=t.compliance.max()<=CAP_AXIAL and t.lateral_c.max()<=CAP_LATERAL))
    out=pd.DataFrame(records)
    out.to_csv(path("direct_stage_barrier_4x"),index=False)
    print(out.round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("group",choices=("train","holdout","barrier"))
    p.add_argument("--workers",type=int,default=5)
    args=p.parse_args()
    if args.group=="barrier":
        witnesses()
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(make,product(FIT if args.group=="train" else HOLDOUT,MASKS)))
