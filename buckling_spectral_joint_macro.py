"""Commit a bounded action to completing or ruling out a material path."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import joblib
import numpy as np
import pandas as pd

from buckling_latent_sensing_policy import probability
from buckling_service_policy import model_fit
from buckling_spectral_joint_data import CAP, FIT, HOLDOUT, MASKS, REF, calc, path
from buckling_spectral_joint_policy import BUDGETS, COST, EIGEN, NOISE, RISK, STATIC, WEIGHTS, Tape
from buckling_spectral_joint_oracle import Ceiling


METHODS=("route_expected","route_per_cost","route_immediate","route_return")


def routes(t,c,e,left,features=True):
    terminal,upper,known,_,bad=t.evaluate(c,e)
    current=terminal.max(axis=0)
    prize=np.maximum(upper-current,0.).sum(axis=1)
    p=t.pass_prob(c)
    mu=np.where(np.isfinite(e),e,t.mean)
    ev=np.zeros(t.nr)
    for s,pat in enumerate(t.patterns):
        g=np.where(pat,mu[t.end],0.)@t.law
        improvement=np.where(t.permitted[s],np.maximum(g-current,0.),0.).sum(axis=1)
        ev+=improvement*np.prod(np.where(pat,p[t.end],1.-p[t.end]),axis=1)
    ev*=p[t.mid].prod(axis=1)
    ans=[]
    for r in np.flatnonzero(prize>1.e-10):
        k,i=t.mid[r],t.end[r]
        statics=[(STATIC,s,h) for s in {k,i} for h in range(2) if not known[s,h]]
        spectra=[(EIGEN,i,h) for h in range(2) if not np.isfinite(e[i,h]) and not bad[i,h]]
        cost=2*len(statics)+len(spectra)
        if not 0<cost<=left:
            continue
        vector=None
        if features:
            vector=np.r_[t.X[i].ravel(),t.X[k].ravel(),cost,left,current.sum(),ev[r],prize[r],p[i],
                         p[k],known[i],known[k],np.isfinite(e[i]),np.isfinite(c).sum()]
        ans.append((r,ev[r],cost,prize[r],vector))
    return ans


def move(t,c,e,r,left):
    """Order hard feasibility checks first and reuse all measured outcomes."""
    a=[]
    k,i=t.mid[r],t.end[r]
    for h in sorted(range(2),key=lambda j:t.pass_prob(c)[k,j]):
        if np.isnan(c[k,h]):
            t.acquire(c,e,(STATIC,k,h))
            a.append((STATIC,k,h))
        if c[k,h]>CAP:
            return a
    for h in sorted(range(2),key=lambda j:t.pass_prob(c)[i,j]):
        if np.isnan(c[i,h]):
            t.acquire(c,e,(STATIC,i,h))
            a.append((STATIC,i,h))
        known_fail=np.isfinite(c[i])&(c[i]>CAP)
        if np.min(known_fail@t.post)>RISK:
            return a
    for h in sorted(range(2),key=lambda j:-t.upper[i,j]):
        curr,up,_,_,_=t.evaluate(c,e)
        if np.max(up[r]-curr.max(axis=0))<=1.e-12:
            break
        if np.isnan(e[i,h]) and c[i,h]<=CAP:
            t.acquire(c,e,(EIGEN,i,h))
            a.append((EIGEN,i,h))
    assert 0<len(a) and sum(COST[s[0]] for s in a)<=left
    return a


def choose(rows,tag,fits):
    if tag=="route_expected":
        return max(range(len(rows)),key=lambda j:(rows[j][1],rows[j][3],-rows[j][2]))
    if tag=="route_per_cost":
        return max(range(len(rows)),key=lambda j:(rows[j][1]/rows[j][2],rows[j][3]/rows[j][2]))
    net=fits[0 if tag=="route_immediate" else 1]
    scores=net.predict([row[-1] for row in rows])
    return max(range(len(rows)),key=lambda j:(scores[j],rows[j][1],rows[j][3],-rows[j][2]))


def fit(regressions):
    x,y=[],[]
    data=[]
    rng=np.random.default_rng(779)
    for n,b,guide in product(FIT,BUDGETS,("route_expected","route_per_cost")):
        t=Tape(n,regressions)
        oracle=Ceiling(t)
        s,e=t.start()
        left=b
        seen=0
        while left>0:
            options=routes(t,s,e,left)
            if not options:
                break
            before=t.evaluate(s,e)[0].max(axis=0).sum()
            top=sorted(range(len(options)),key=lambda j:options[j][1],reverse=True)
            ii=list(dict.fromkeys(top[:8]+rng.choice(len(options),min(len(options),4),replace=False).tolist()))
            for j in ii:
                a=s.copy()
                z=e.copy()
                query=move(t,a,z,options[j][0],left)
                rest=left-sum(COST[q[0]] for q in query)
                immediate=t.evaluate(a,z)[0].max(axis=0).sum()
                last,_=oracle.solve(rest,seen|oracle.paid_mask(query))
                x.append(options[j][-1])
                y.append((max(0.,immediate-before),max(0.,last-before)))
            i=choose(options,guide,None)
            q=move(t,s,e,options[i][0],left)
            data.append(dict(case=n,budget=b,guide=guide,remaining=left,cost=sum(COST[a[0]] for a in q),
                             labels=len(ii),end=t.codes[t.end[options[i][0]]]))
            left-=sum(COST[a[0]] for a in q)
            seen|=oracle.paid_mask(q)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    pd.DataFrame(data).to_csv(path("joint_route_training"),index=False)
    target=np.asarray(y)
    pd.DataFrame(target,columns=["immediate","remaining_budget"]).to_csv(path("joint_route_targets"),index=False)
    print("macro labels",len(x),flush=True)
    return tuple(model_fit(x,yy) for yy in target.T)


def plan(reg,fits):
    outcomes,policy,log=[],[],[]
    for n,b,m in product(HOLDOUT,BUDGETS,METHODS):
        t=Tape(n,reg)
        s,e=t.start()
        left=b
        count=0
        seen=[]
        while left>0:
            rows=routes(t,s,e,left)
            if not rows:
                break
            i=choose(rows,m,fits)
            r=rows[i][0]
            checks=move(t,s,e,r,left)
            count+=1
            for u,(f,j,h) in enumerate(checks,1):
                log.append(dict(case=n,budget=b,policy=m,macro=count,step=u,kind=f,layout=t.codes[j],
                                hypothesis=MASKS[h],selected_mid=t.codes[t.mid[r]],selected_end=t.codes[t.end[r]]))
            left-=sum(COST[a[0]] for a in checks)
            seen.extend(checks)
        assert left>=0 and len(set(seen))==len(seen)
        final=t.evaluate(s,e)[0]
        chosen=final.argmax(axis=0)
        outcomes.append(dict(case=n,budget=b,policy=m,coarse_gain=final.max(axis=0).sum(),
                             units=b-left,paid_static=sum(a[0]==STATIC for a in seen),
                             paid_eigen=sum(a[0]==EIGEN for a in seen)))
        for j,r in enumerate(chosen):
            policy.append(dict(case=n,budget=b,policy=m,bin=j,first=t.first_name,mid=t.codes[t.mid[r]],
                               terminal=t.codes[t.end[r]],lo=t.edges[j],hi=t.edges[j+1]))
    p=pd.DataFrame(policy)
    q=pd.DataFrame(outcomes)
    p.to_csv(path("joint_route_paths"),index=False)
    q.to_csv(path("joint_route_coarse"),index=False)
    pd.DataFrame(log).to_csv(path("joint_route_queries"),index=False)
    return p,q


def verify(choices,metrics):
    jobs=[]
    for n,g in choices.groupby("case"):
        keys=sorted(set(g["first"])|set(g.mid)|set(g.terminal)|{REF})
        jobs.extend((n,h,4,keys,"joint_macro") for h in MASKS)
    with ProcessPoolExecutor(max_workers=6) as pool:
        list(pool.map(calc,jobs))
    out=[]
    for n,g in choices.groupby("case"):
        banks=[pd.read_csv(path(f"{n}_{h}_4x_joint_macro")).set_index("state") for h in MASKS]
        for (b,m),q in g.groupby(["budget","policy"]):
            q=q.sort_values("bin")
            f=q["first"].iloc[0]
            mean=np.asarray([np.log(x.loc[f,"lateral_c"]/x.loc[REF,"lateral_c"]) for x in banks])
            law=.5*probability(mean,np.r_[q.lo,q.hi.iloc[-1]],NOISE)
            risk=[]
            eig=[]
            for z in banks:
                worst=np.maximum(np.maximum(z.loc[q.mid,"compliance"].to_numpy(),
                                            z.loc[q.terminal,"compliance"].to_numpy()),z.loc[f,"compliance"])
                risk.append(worst>CAP*z.loc[REF,"compliance"])
                eig.append(z.loc[q.terminal,"exact"].to_numpy()/z.loc[REF,"exact"]-1.)
            f=np.asarray(risk)
            out.append(dict(case=n,budget=b,policy=m,gain=(np.where(f,0.,eig)*law).sum(),
                            risk=(f*law).sum()))
    results=pd.DataFrame(out).merge(metrics,on=["case","budget","policy"],validate="one_to_one")
    results.to_csv(path("joint_route_4x"),index=False)
    print(results.groupby(["budget","policy"])[["gain","risk","units","paid_static","paid_eigen"]].mean(),
          flush=True)


if __name__=="__main__":
    r,_=joblib.load(WEIGHTS)
    f=fit(r)
    p,m=plan(r,f)
    verify(p,m)