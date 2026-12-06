"""Test static checks during budgeted three-step spectral search."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from time import process_time

import joblib
import numpy as np
import pandas as pd
from scipy.sparse.linalg import splu

from buckling_latent_sensing_policy import probability
from buckling_single_rail import decode
from buckling_spectral_depth import CAP, MASKS, REF, TEST, build, calc, path
from buckling_spectral_depth_policy import Depth, NOISE, WEIGHTS, data


def static(args):
    n,h=args
    filename=path(f"{n}_{h}_static_4x")
    if filename.is_file():
        return
    c,e,l,f,w=build(n,h,4)
    ends=data(n)[0]
    force=f[e.free]
    rows=[]
    for s in ends:
        tick=process_time()
        z=l.design(decode(s)).ravel()[e.parent]
        local=np.where(z[:,None,None],e.k1,e.k0*w[:,None,None])
        K=e.matrix(local)
        u=splu(K).solve(force)
        r=np.linalg.norm(K@u-force)/np.linalg.norm(force)
        rows.append(dict(case=n,h=h,state=s,compliance=force@u,relative_residual=r,cpu=process_time()-tick))
    raw=pd.DataFrame(rows)
    raw.to_csv(filename,index=False)
    print("static4",n,h,len(raw),flush=True)


def read_checks(n):
    controls=[pd.read_csv(path(f"{n}_{h}_static_4x")).set_index("state") for h in MASKS]
    for h,r in zip(MASKS,controls):
        y=pd.read_csv(path(f"{n}_{h}_4x_selected")).set_index("state")
        np.testing.assert_allclose(r.loc[y.index,"compliance"],y.compliance,rtol=1.e-10)
    return {(s,h):r.loc[s,"compliance"]/r.loc[REF,"compliance"]
            for h,r in enumerate(controls) for s in r.index}


def transaction(task,bank,remaining,mode,q):
    while remaining>0:
        observed=task.reset()
        for i,s in enumerate(task.codes):
            for h in range(2):
                if (s,h) in bank and task.ok[i,h]:
                    observed[i,h]=bank[s,h]-1.
        ids,meta,_,_=task.acquisition(observed,remaining)
        if not ids:
            return observed
        if mode=="physical":
            choice=max(range(len(ids)),key=lambda j:(meta[j][1],meta[j][3],-j))
        else:
            scores=q.predict([m[0] for m in meta])
            choice=max(range(len(ids)),key=lambda j:(scores[j],meta[j][2],-j))
        i,h=ids[choice]
        s=task.codes[i]
        assert (s,h) not in bank
        # Under a previous static test a response can be disallowed. Its measured
        # spectrum is still cached in physical units for a later route if needed.
        idx,_,_,_,exact,*_=data(task.n)
        j=np.where(idx==s)[0].item()
        bank[s,h]=exact[j,h]
        remaining-=1
    observed=task.reset()
    for i,s in enumerate(task.codes):
        for h in range(2):
            if (s,h) in bank and task.ok[i,h]:
                observed[i,h]=bank[s,h]-1.
    return observed


def plan(n,fit,model,mode,protocol,budget):
    truth=read_checks(n)
    proxy=Depth(n,fit)
    fst=proxy.first
    if protocol=="all_static":
        checks=truth.copy()
    else:
        checks={(s,h):truth[s,h] for s in (REF,fst) for h in range(2)}
    bank={}
    entries=[]
    for iteration in range(30):
        task=Depth(n,fit,reviewed=checks)
        left=budget-len(bank)
        if protocol=="early":
            cost=min(left,2) if iteration==0 else left
        else:
            cost=left
        observed=transaction(task,bank,cost,mode,model)
        r=task.choices(observed)
        needed={(s,h) for a in np.unique(r) for s in (task.via[a],task.codes[a]) for h in range(2)}
        add=sorted(needed-set(checks))
        entries.append(dict(case=n,method=mode,protocol=protocol,round=iteration+1,
                            added_checks=len(add),spectra=len(bank),
                            simulated_value=task.options(observed).max(axis=0).sum()))
        if not add:
            break
        for key in add:
            checks[key]=truth[key]
    else:
        raise RuntimeError("Static verification did not finish")
    assert len(bank)<=budget
    controls=[]
    for i,j in enumerate(r):
        controls.append(dict(case=n,method=mode,protocol=protocol,bin=i,
                             first=fst,mid=task.via[j],terminal=task.codes[j],
                             lo=task.edges[i],hi=task.edges[i+1],spectra=len(bank),
                             static_checks=len(checks),passes=len(entries)))
    return controls,entries


def prepare():
    x=joblib.load(WEIGHTS)
    frozen,log=[],[]
    for n,method,timing in product(TEST,("physical","learned"),("early","late","all_static")):
        chosen,steps=plan(n,x[0],x[1][1],method,timing,8)
        frozen.extend(chosen)
        log.extend(steps)
    p=pd.DataFrame(frozen)
    p.to_csv(path("static_review_bins"),index=False)
    pd.DataFrame(log).to_csv(path("static_review_rounds"),index=False)
    tasks=[]
    for n,g in p.groupby("case"):
        states=sorted({REF}|set(g["first"])|set(g.mid)|set(g.terminal))
        tasks.extend((n,h,4,states,"static_review") for h in MASKS)
    with ProcessPoolExecutor(max_workers=6) as pool:
        list(pool.map(calc,tasks))
    return p


def assess(p):
    results=[]
    for n,g in p.groupby("case"):
        raw=[pd.read_csv(path(f"{n}_{h}_4x_static_review")).set_index("state") for h in MASKS]
        for (method,stage),p in g.groupby(["method","protocol"]):
            p=p.sort_values("bin")
            first=p["first"].iloc[0]
            lam=np.array([r.loc[p.terminal,"exact"].to_numpy()/r.loc[REF,"exact"]-1. for r in raw])
            ratios=np.array([np.maximum(np.maximum(r.loc[p.terminal,"compliance"].to_numpy(),
                                                  r.loc[p.mid,"compliance"].to_numpy()),
                                       r.loc[first,"compliance"])/r.loc[REF,"compliance"] for r in raw])
            law=.5*probability(np.array([np.log(r.loc[first,"lateral_c"]/r.loc[REF,"lateral_c"]) for r in raw]),
                               np.r_[p.lo,p.hi.iloc[-1]],NOISE)
            eligible=ratios<=CAP
            results.append(dict(case=n,method=method,protocol=stage,gain=(law*np.where(eligible,lam,0.)).sum(),
                                risk=(law*~eligible).sum(),fine_statics=p.static_checks.iloc[0],
                                exact_spectra=p.spectra.iloc[0],passes=p.passes.iloc[0]))
    table=pd.DataFrame(results)
    table.to_csv(path("static_review_4x_results"),index=False)
    print(table.groupby(["method","protocol"])[["gain","risk","fine_statics","exact_spectra","passes"]].mean(),
          flush=True)


if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=6) as pool:
        list(pool.map(static,product(TEST,MASKS)))
    assess(prepare())