"""Test long-horizon search over deeper material layouts and noisy state observations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product

import joblib
import numpy as np
import pandas as pd

from buckling_latent_sensing_policy import probability
from buckling_service_policy import model_fit
from buckling_single_rail import decode,level
from buckling_spectral_budget_policy import AUR, Episode, act
from buckling_spectral_depth import CAP, CONFIG, MASKS, REF, TEST, TRAIN, calc, path


BUDGETS=(4,8)
NOISE=.012
METHODS=("upper_bound","expected_improvement","learn_immediate","learn_return","full_spectrum")
PAIRS=(("learn_return","expected_improvement"),("learn_return","upper_bound"),
       ("learn_return","learn_immediate"),("learn_return","full_spectrum"))
WEIGHTS=path("weights").with_suffix(".joblib")


@lru_cache
def data(n):
    raw=[pd.read_csv(path(f"{n}_{h}_2x_full")).set_index("state") for h in MASKS]
    idx=raw[0].index
    pd.testing.assert_index_equal(idx,raw[1].index)
    for t in raw:
        assert t.hard_count.nunique()==1 and t.index.is_unique
    first=pd.read_csv(path("common_first")).set_index("case").loc[n,"first"]
    def cols(field):
        return np.column_stack([f[field].to_numpy() for f in raw])
    C=cols("compliance")/cols("compliance")[0]
    u=np.log(cols("lateral_c")/cols("lateral_c")[0])
    lam=cols("exact")/cols("exact")[0]
    high=cols("ritz")/cols("exact")[0]
    rho=cols("residual")
    old=cols("old")/cols("exact")[0]
    case=CONFIG[n]
    g=[case.length,case.lower_height,case.upper_height,case.link_width,case.link_position,
       case.bias,case.reserve_lower,case.reserve_x_lower,case.reserve_x_upper,case.tag=="Shore95"]
    feature=[]
    for i,s in enumerate(idx):
        for h in range(2):
            feature.append(np.r_[g,decode(first),decode(s),h,C[i],u[i],min(high[i,h],10.),
                                 min(old[i,h],10.),rho[i],level(decode(s))])
    X=np.asarray(feature).reshape(len(idx),2,-1)
    return idx.to_numpy(),first,C,u,lam,high,rho,X


class Depth(Episode):
    def __init__(self,n,fit,depth=3,*,reviewed=None):
        self.n=n
        idx,self.first,C,u,exact,high,error,X=data(n)
        pivot=np.where(idx==self.first)[0].item()
        if reviewed:
            C=C.copy()
            check={key:i for i,key in enumerate(idx)}
            for (key,h),value in reviewed.items():
                C[check[key],h]=value
        d=decode(self.first)
        chosen,vias=[pivot],[self.first]
        stage_last=level(d)+depth-1
        base=fit[0]
        self.scale=fit[1]
        self.ok_full=C<=CAP*(1.+1.e-10)
        assert self.ok_full[pivot].all()
        for i,s in enumerate(idx):
            if s in (REF,self.first):
                continue
            v=decode(s)
            if not (level(d)<level(v)<=stage_last):
                continue
            if level(v)==level(d)+1:
                mid=self.first
            else:
                pool=[(C[j].max(),str(t)) for j,t in enumerate(idx)
                      if level(decode(t))==level(d)+1 and self.ok_full[j].all()
                      and all(y==0 or y==z for y,z in zip(decode(t),v))]
                if not pool:
                    continue
                mid=min(pool)[1]
            chosen.append(i)
            vias.append(mid)
        self.codes=idx[chosen]
        self.via=np.asarray(vias)
        self.ok=self.ok_full[chosen]
        self.projected=high[chosen]-1.
        self.error=error[chosen]
        x=X[chosen]
        pred=base.predict(x.reshape(-1,x.shape[-1])).reshape(len(chosen),2)
        self.predicted=np.minimum(high[chosen],np.minimum(high[chosen],10.)*np.exp(-np.maximum(pred,0.)))-1.
        self.root_features=x
        points=u[pivot]
        inner=np.linspace(points.min()-5.*NOISE,points.max()+5.*NOISE,80)
        self.edges=np.r_[-np.inf,inner,np.inf]
        self.law=.5*probability(points,self.edges,NOISE)
        self.bincount=self.law.shape[1]
        total=self.law.sum(axis=0)
        self.posterior=np.divide(self.law,total,out=np.full_like(self.law,.5),where=total>0.)
        self.allowed=(~self.ok)@self.posterior<=AUR+1.e-10
        self.eig=np.where(self.ok,exact[chosen]-1.,0.)


def fit_projection():
    x,y=[],[]
    for n in TRAIN:
        *_,real,upper,_,f=data(n)
        x.extend(f.reshape(-1,f.shape[-1]))
        y.extend(np.log(np.minimum(upper,10.)/real).ravel())
    r=model_fit(x,y)
    scale=max(.06,float(np.sqrt(np.mean((np.asarray(y)-r.predict(x))**2))))
    return r,scale


def follow(episode,state,count):
    for left in range(count,0,-1):
        keys,m,_,_=episode.acquisition(state,left,build_features=False)
        if not keys:
            break
        i,h=keys[max(range(len(keys)),key=lambda j:(m[j][2],m[j][3],-j))]
        state[i,h]=episode.eig[i,h]
    return episode.options(state).max(axis=0).sum()


def fit():
    proxy=fit_projection()
    x,y,history=[],[],[]
    rnd=np.random.default_rng(421)
    for n,budget,mode in product(TRAIN,BUDGETS,("bound","improvement","random")):
        e=Depth(n,proxy)
        real=e.weighted(e.eig)
        current=e.reset()
        for left in range(budget,0,-1):
            keys,m,v,c=e.acquisition(current,left)
            if not keys:
                break
            top=sorted(range(len(keys)),key=lambda j:(m[j][2],m[j][1],m[j][3]),reverse=True)
            chosen=list(dict.fromkeys(top[:10]+rnd.choice(len(keys),min(5,len(keys)),replace=False).tolist()))
            v0=v.sum()
            for j in chosen:
                i,h=keys[j]
                state=current.copy()
                state[i,h]=e.eig[i,h]
                now=np.maximum(real[i]-v,0.).sum()/c[i]
                after=follow(e,state,left-1)
                x.append(m[j][0])
                y.append((now,max(0.,after-v0)))
            if mode=="random":
                k=top[int(rnd.integers(min(len(top),12)))]
            else:
                field=1 if mode=="bound" else 2
                k=max(range(len(keys)),key=lambda j:(m[j][field],m[j][3],-j))
            i,h=keys[k]
            current[i,h]=e.eig[i,h]
            history.append(dict(case=n,budget=budget,method=mode,remaining=left,
                                state=e.codes[i],h=MASKS[h],samples=len(chosen)))
    pd.DataFrame(history).to_csv(path("training_traces"),index=False)
    dep=np.asarray(y)
    assert np.isfinite(dep).all() and np.isfinite(x).all()
    models=tuple(model_fit(x,v) for v in dep.T)
    joblib.dump((proxy,models),WEIGHTS)
    print("depth training labels",len(x),flush=True)


def freeze():
    proxy,models=joblib.load(WEIGHTS)
    a,b,c=[],[],[]
    for n in TEST:
        t=Depth(n,proxy)
        for depth in (2,3):
            task=t if depth==3 else Depth(n,proxy,depth=2)
            controls=list(product(BUDGETS,METHODS)) if depth==3 else [(8,"full_spectrum")]
            for budget,method in controls:
                selected,logs,value,bound=act(task,models,budget,method)
                a.append(dict(case=n,depth=depth,budget=budget,method=method,queries=len(logs),
                              value=value,bound=bound,feasible_options=int(task.allowed.any(axis=1).sum())))
                for j,(i,h) in enumerate(logs,1):
                    b.append(dict(case=n,depth=depth,budget=budget,method=method,step=j,state=task.codes[i],
                                  hypothesis=MASKS[h],revealed_gain=task.eig[i,h]))
                for i,j in enumerate(selected):
                    c.append(dict(case=n,depth=depth,budget=budget,method=method,bin=i,
                                  first=task.first,intermediate=task.via[j],terminal=task.codes[j],
                                  lo=task.edges[i],hi=task.edges[i+1]))
    pd.DataFrame(a).to_csv(path("strategies_2x"),index=False)
    pd.DataFrame(b).to_csv(path("reveals"),index=False)
    pd.DataFrame(c).to_csv(path("frozen_bins"),index=False)
    print(pd.DataFrame(a).groupby(["depth","budget","method"])[["queries","value","feasible_options"]].mean(),
          flush=True)


def fine():
    p=pd.read_csv(path("frozen_bins"))
    jobs=[]
    for n,g in p.groupby("case"):
        keys=sorted(set(g["first"])|set(g.intermediate)|set(g.terminal)|{REF})
        jobs.extend((n,h,4,keys,"selected") for h in MASKS)
    with ProcessPoolExecutor(max_workers=6) as pool:
        list(pool.map(calc,jobs))


def summary():
    p=pd.read_csv(path("frozen_bins"))
    track=[]
    for n,g in p.groupby("case"):
        rows=[pd.read_csv(path(f"{n}_{h}_4x_selected")).set_index("state") for h in MASKS]
        for (depth,budget,method),section in g.groupby(["depth","budget","method"]):
            s=section.sort_values("bin")
            first=s["first"].iloc[0]
            modes=np.array([np.log(x.loc[first,"lateral_c"]/x.loc[REF,"lateral_c"]) for x in rows])
            probs=.5*probability(modes,np.r_[s.lo,s.hi.iloc[-1]],NOISE)
            route=list(s.intermediate)
            terminal=list(s.terminal)
            for a,b in zip(route,terminal):
                d1,d2,d3=map(decode,(first,a,b))
                assert all(x==0 or x==y for x,y in zip(d1,d2))
                assert all(x==0 or x==y for x,y in zip(d2,d3))
            ratios=[]
            for x in rows:
                last=x.loc[terminal,"compliance"].to_numpy()
                mid=x.loc[route,"compliance"].to_numpy()
                peak=np.maximum(np.maximum(last,mid),x.loc[first,"compliance"])
                ratios.append(peak/x.loc[REF,"compliance"])
            faulty=np.asarray(ratios)>CAP
            eig=np.asarray([x.loc[terminal,"exact"].to_numpy()/x.loc[REF,"exact"]-1. for x in rows])
            track.append(dict(case=n,depth=depth,budget=budget,method=method,
                              gain=(np.where(faulty,0.,eig)*probs).sum(),risk=(faulty*probs).sum()))
    out=pd.DataFrame(track)
    raw=pd.read_csv(path("strategies_2x"))
    out=out.merge(raw,on=["case","depth","budget","method"],validate="one_to_one")
    out.to_csv(path("outcomes_4x"),index=False)
    rng=np.random.default_rng(272)
    tab=[]
    for b,y in out[out.depth.eq(3)].groupby("budget"):
        w=y.pivot(index="case",columns="method",values="gain")
        for a,c in PAIRS:
            d=100*(w[a]-w[c])
            low,high=np.quantile(rng.choice(d,(20000,len(d))).mean(axis=1),[.025,.975])
            tab.append(dict(budget=b,model=a,baseline=c,mean_pp=d.mean(),low=low,high=high))
    delta=pd.DataFrame(tab)
    delta.to_csv(path("paired_4x"),index=False)
    print(out.groupby(["depth","budget","method"])[["gain","risk","queries"]].mean().round(6),flush=True)
    print(delta.round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("fit","freeze","fine","summary"))
    a=p.parse_args()
    {"fit":fit,"freeze":freeze,"fine":fine,"summary":summary}[a.stage]()