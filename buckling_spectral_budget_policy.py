"""Budgeted value learning over material-specific spectral queries."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product

import joblib
import numpy as np
import pandas as pd
from scipy.special import ndtr

from buckling_latent_sensing_policy import probability
from buckling_service_policy import model_fit
from buckling_single_rail import children, decode, encode
from buckling_spectral_budget import CAP, CONFIG, FIRST, MASKS, NOISE, PREVIEWS, REF, TEST, TRAIN
from buckling_spectral_budget import independent_bank, path


BUDGETS=(3,5)
AUR=.05
METHODS=("upper_bound","expected_improvement","learn_immediate","learn_return","full_spectrum")
COMPARE=(("learn_return","upper_bound"),("learn_return","expected_improvement"),
         ("learn_return","learn_immediate"),("learn_return","full_spectrum"))
WEIGHTS=path("weights").with_suffix(".joblib")


def exact_data(n,h):
    if n in TRAIN:
        f=path("dummy").parent/f"buckling_latent_sensing_{n}_{h}_2x.csv"
    else:
        f=path(f"{n}_{h}_2x_observations")
    return pd.read_csv(f).set_index("state").loc[list(PREVIEWS)]


@lru_cache
def physical(n):
    a=[pd.read_csv(path(f"{n}_{h}_projections")).set_index("state").loc[list(PREVIEWS)]
       for h in MASKS]
    def values(field):
        return np.column_stack([x[field].to_numpy() for x in a])
    roots=values("root_load")[0]
    upper=values("ritz")/roots
    old=values("ritz_old")/roots
    ratio=values("compliance")/values("compliance")[0]
    dg=np.log(values("lateral_c")/values("lateral_c")[0])
    c=CONFIG[n]
    static=[c.length,c.lower_height,c.upper_height,c.link_width,c.link_position,c.bias,
            c.reserve_lower,c.reserve_x_lower,c.reserve_x_upper,c.tag=="Shore95"]
    shift=values("residual")
    finite=lambda z:np.clip(np.nan_to_num(z,posinf=6.),0.,6.)
    lattice=[]
    for i,s in enumerate(PREVIEWS):
        for h in range(2):
            lattice.append(np.r_[static,decode(s),h,finite(upper[i,h]),finite(old[i,h]),
                                 shift[i,h],values("residual_old")[i,h],ratio[i],
                                 *(values(f"c0{j}")[i,h] for j in range(4)),dg[i,h]])
    layout_features=np.asarray(lattice).reshape(len(PREVIEWS),2,-1)
    assert PREVIEWS[0]==REF
    return upper,old,ratio,dg,shift,layout_features,roots


@lru_cache
def pool_truth(n):
    p,_,r,delta,_,_,root=physical(n)
    a=[exact_data(n,h) for h in MASKS]
    val=np.column_stack([x.eigenload.to_numpy() for x in a])/root
    comp=np.column_stack([x.compliance.to_numpy() for x in a])
    disp=np.column_stack([x.lateral_c.to_numpy() for x in a])
    np.testing.assert_allclose(comp/comp[0],r,rtol=2.e-9)
    np.testing.assert_allclose(np.log(disp/disp[0]),delta,rtol=1.e-8,atol=2.e-10)
    assert np.all(val<=p*(1.+1.e-7))
    return val


def fit_spectrum():
    x,y=[],[]
    for n in TRAIN:
        p,_,_,_,_,features,_=physical(n)
        exact=pool_truth(n)
        x.extend(features.reshape(len(PREVIEWS)*2,-1))
        y.extend(np.log(np.minimum(p,10.)/exact).ravel())
    reg=model_fit(x,y)
    e=np.asarray(y)-reg.predict(x)
    # A residual scale fitted only on training layouts, used by both the greedy EI
    # scheduler and the features of the two learned policies.
    scale=max(.06,float(np.sqrt(np.mean(e**2))))
    return reg,scale


@lru_cache
def index():
    return {s:i for i,s in enumerate(PREVIEWS)}


def distribution(n,first):
    mu=physical(n)[3][index()[first]]
    inner=np.linspace(mu.min()-5*NOISE,mu.max()+5*NOISE,80)
    edges=np.r_[-np.inf,inner,np.inf]
    law=.5*probability(mu,edges,NOISE)
    return edges,law


class Episode:
    def __init__(self,n,fit,first=None):
        self.n=n
        p,o,c,d,res,x,root=physical(n)
        estimator,self.scale=fit
        self.estimate=np.minimum(p,np.minimum(p,10.)*
                                np.exp(-np.maximum(0.,estimator.predict(x.reshape(len(x)*2,-1))
                                                   .reshape(p.shape))))
        self.full_feasible=c<=CAP*(1.+1.e-10)
        self.first=first if first is not None else self.pick_first()
        i=index()[self.first]
        assert self.full_feasible[i].all()
        codes=[self.first,*map(encode,children(decode(self.first)))]
        self.indices=np.array([index()[s] for s in codes])
        self.codes=np.array(codes)
        self.ok=self.full_feasible[self.indices]
        self.projected=p[self.indices]-1.
        self.predicted=self.estimate[self.indices]-1.
        self.error=res[self.indices]
        self.root_features=x[self.indices]
        self.edges,self.law=distribution(n,self.first)
        denom=self.law.sum(axis=0)
        self.posterior=np.divide(self.law,denom,out=np.full_like(self.law,.5),where=denom>0.)
        self.allowed=(~self.ok)@self.posterior <= AUR+1.e-10
        self.bincount=self.law.shape[1]
        self.eig=pool_truth(n)[self.indices]-1.
        self.eig=np.where(self.ok,self.eig,0.)
        assert self.allowed[0].all()

    def pick_first(self):
        imp=-np.inf
        first=REF
        for key in FIRST:
            i=index()[key]
            if not self.full_feasible[i].all():
                continue
            _,law=distribution(self.n,key)
            weights=law.sum(axis=0)
            belief=np.divide(law,weights,out=np.full_like(law,.5),where=weights>0.)
            opts=[i,*[index()[encode(s)] for s in children(decode(key))]]
            ok=self.full_feasible[opts]
            valid=(~ok)@belief<=AUR+1.e-10
            value=np.where(valid,(ok*(self.estimate[opts]-1.))@law,-np.inf).max(axis=0).sum()
            if value>imp+1.e-12:
                imp=value
                first=key
        return first

    def weighted(self,t):
        if np.isfinite(t).all():
            payoff=np.where(self.ok,t,0.)@self.law
        else:
            v=np.where(self.ok,t,0.)
            scaled=np.multiply(v[:,:,None],self.law[None,:,:],where=self.law[None,:,:]>0.,
                               out=np.zeros((len(v),2,self.bincount)))
            payoff=scaled.sum(axis=1)
        return np.where(self.allowed,payoff,-np.inf)

    def reset(self):
        # Active budget is before the material observation. Both physical hypotheses
        # need to be simulated unless static compliance already disqualifies one.
        v=np.where(self.ok,np.nan,0.)
        v[0]=self.eig[0]
        return v

    def options(self,observed):
        seen=np.isfinite(observed).all(axis=1)
        f=self.weighted(np.where(np.isfinite(observed),observed,0.))
        return np.where(seen[:,None],f,-np.inf)

    def choices(self,observed):
        return self.options(observed).argmax(axis=0)

    def acquisition(self,observed,remaining,*,build_features=True):
        unknown=~np.isfinite(observed)
        costs=unknown.sum(axis=1)
        current=self.options(observed).max(axis=0)
        optimistic=np.where(unknown,self.projected,observed)
        projected=self.weighted(optimistic)
        upper=np.maximum(projected-current,0.).sum(axis=1)
        mean=self.weighted(np.where(unknown,self.predicted,observed))
        sig=np.sqrt(((unknown*np.maximum(self.predicted+1.,0.)*self.scale)**2)@
                    (self.law**2))
        gap=np.where(self.allowed,mean-current,0.)
        z=np.divide(gap,sig,where=sig>1.e-15,out=np.zeros_like(gap))
        ei=np.where(sig>1.e-15,gap*ndtr(z)+sig*np.exp(-.5*z*z)/np.sqrt(2*np.pi),
                    np.maximum(gap,0.))
        ei=np.where(self.allowed,np.maximum(ei,0.),0.).sum(axis=1)
        eligible=np.where(unknown &(costs[:,None]<=remaining)&(upper[:,None]>1.e-10))
        keys=list(zip(*eligible))
        extra=[]
        for i,h in keys:
            f=None
            if build_features:
                f=np.r_[self.root_features[i,h],decode(self.first),decode(self.codes[i]),
                        min(6.,upper[i]),ei[i],costs[i],remaining,current.sum(),np.sum(costs==0),
                        self.predicted[i],self.error[i],np.where(unknown[i],0.,observed[i]),
                        ~unknown[i],np.sum(self.allowed[i])/self.bincount]
            error=max(0.,min(6.,self.projected[i,h])-self.predicted[i,h])
            extra.append((f,upper[i]/costs[i],ei[i]/costs[i],error))
        return keys,extra,current,costs


class Oracle:
    def __init__(self,task):
        k=len(task.codes)
        self.sets=((np.arange(1<<k)[:,None]>>np.arange(k))&1).astype(np.int8)
        self.bitweights=1<<np.arange(k)
        self.value=np.zeros(1<<k)
        self.terminal=task.weighted(task.eig)
        # Enumerating completed-layout sets is far smaller than enumerating all query sequences.
        for j in range(0,1<<k,128):
            rows=self.sets[j:j+128]
            payoff=np.where(rows[:,:,None],self.terminal[None,:,:],-np.inf)
            payoff[:,0]=self.terminal[0]
            self.value[j:j+128]=payoff.max(axis=1).sum(axis=1)

    def baseline(self,counts,budget,extra=-1):
        complete=counts==0
        costs=self.sets@counts
        if extra>=0:
            costs-=self.sets[:,extra]
            if counts[extra]==1:
                complete[extra]=True
        mask=complete@self.bitweights
        return self.value[(np.flatnonzero(costs<=budget)|mask)].max()


def oracle_training(fit):
    rng=np.random.default_rng(591)
    features,y,summary=[],[],[]
    for n in TRAIN:
        safe=physical(n)[2]<=CAP*(1.+1.e-10)
        options=[s for s in FIRST if safe[index()[s]].all()]
        for first in options:
            task=Episode(n,fit,first)
            oracle=Oracle(task)
            for budget,discovery in product(BUDGETS,("upper","ei","random")):
                left=budget
                observed=task.reset()
                used=set()
                while left>0:
                    keys,m,current,cost=task.acquisition(observed,left)
                    if not keys:
                        break
                    direct=np.maximum(oracle.terminal-current,0.).sum(axis=1)
                    labels={}
                    for i in {key[0] for key in keys}:
                        # The first query into a layout changes its future completion
                        # cost regardless of which hypothesis is solved first.
                        labels[i]=max(0.,oracle.baseline(cost,left-1,extra=i)-current.sum())
                    for j,(i,h) in enumerate(keys):
                        features.append(m[j][0])
                        y.append((direct[i]/cost[i],labels[i]))
                    if discovery=="random":
                        j=int(rng.integers(len(keys)))
                    else:
                        k=1 if discovery=="upper" else 2
                        j=max(range(len(keys)),key=lambda r:(m[r][k],m[r][3],-r))
                    i,h=keys[j]
                    observed[i,h]=task.eig[i,h]
                    assert (i,h) not in used
                    used.add((i,h))
                    left-=1
                summary.append(dict(case=n,first=first,budget=budget,trajectory=discovery,
                                    queries=budget-left,best_seen=task.options(observed).max(axis=0).sum()))
    train=np.asarray(features)
    labels=np.asarray(y)
    assert np.isfinite(train).all() and np.isfinite(labels).all()
    dd=pd.DataFrame(summary)
    dd.to_csv(path("training_trajectories"),index=False)
    print("state-action labels",len(train),"rollouts",len(dd),flush=True)
    return tuple(model_fit(train,value) for value in labels.T)


def fit():
    reg=fit_spectrum()
    q=oracle_training(reg)
    joblib.dump((reg,q),WEIGHTS)


def act(task,q,budget,method):
    observed=task.reset()
    log=[]
    if method=="full_spectrum":
        eligible=(~np.isfinite(observed))&task.allowed.any(axis=1)[:,None]
        for i,h in zip(*np.where(eligible)):
            log.append((i,h))
            observed[i,h]=task.eig[i,h]
    else:
        for left in range(budget,0,-1):
            choices,m,_,_=task.acquisition(observed,left)
            if not choices:
                break
            if method in ("upper_bound","expected_improvement"):
                column=1 if method=="upper_bound" else 2
                best=max(range(len(choices)),key=lambda j:(m[j][column],m[j][3],-j))
            else:
                model=q[0] if method=="learn_immediate" else q[1]
                prob=model.predict([v[0] for v in m])
                best=max(range(len(choices)),key=lambda j:(prob[j],m[j][2],m[j][3],-j))
            i,h=choices[best]
            log.append((i,h))
            observed[i,h]=task.eig[i,h]
    used=task.choices(observed)
    assert len(log)==len(set(log)) and (len(log)<=budget or method=="full_spectrum")
    assert np.isfinite(observed[used]).all()
    value=task.options(observed).max(axis=0).sum()
    optimistic=np.where(np.isfinite(observed),observed,task.projected)
    upper=task.weighted(optimistic).max(axis=0).sum()
    assert value<=upper+1.e-8
    return used,log,value,upper


def plan():
    proxy,models=joblib.load(WEIGHTS)
    result,trace,fine=[],[],[]
    for n in TEST:
        b=Episode(n,proxy)
        records={h:exact_data(n,h) for h in MASKS}
        for budget,method in product(BUDGETS,METHODS):
            r,l,value,upper=act(b,models,budget,method)
            for j,(i,h) in enumerate(l):
                state=b.codes[i]
                trace.append(dict(case=n,budget=budget,method=method,number=j+1,state=state,
                                  h=MASKS[h],bound=b.projected[i,h],observed=b.eig[i,h],
                                  cpu_seconds=records[MASKS[h]].loc[state,"seconds"]))
            result.append(dict(case=n,budget=budget,method=method,first=b.first,queries=len(l),
                               value=value,bound=upper,gap_to_certificate=upper-value,n_selected=len(set(r))))
            for j,s in enumerate(b.codes[r]):
                fine.append(dict(case=n,budget=budget,method=method,first=b.first,terminal=s,bin=j,
                                 lo=b.edges[j],hi=b.edges[j+1]))
    for rows,tag in ((result,"plans_2x"),(trace,"reveals"),(fine,"frozen_bins")):
        pd.DataFrame(rows).to_csv(path(tag),index=False)
    print(pd.DataFrame(result).groupby(["budget","method"])[["queries","value","n_selected"]].mean(),
          flush=True)


def fine():
    plans=pd.read_csv(path("frozen_bins"))
    jobs=[]
    for n,g in plans.groupby("case"):
        keys=sorted(set(g.terminal)|set(g["first"])|{REF})
        jobs.extend((n,h,4,keys) for h in MASKS)
    with ProcessPoolExecutor(max_workers=6) as pool:
        list(pool.map(independent_bank,jobs))


def report():
    data=pd.read_csv(path("frozen_bins"))
    out=[]
    manifests=[]
    for n,gr in data.groupby("case"):
        a=[pd.read_csv(path(f"{n}_{h}_4x_observations")).set_index("state") for h in MASKS]
        for h,r in zip(MASKS,a):
            manifests.append(r)
            assert set(r.index)==set(gr.terminal)|set(gr["first"])|{REF}
        for (budget,m),rows in gr.groupby(["budget","method"]):
            g=rows.sort_values("bin")
            assert g.bin.tolist()==list(range(81))
            first=g["first"].iloc[0]
            state=list(g.terminal)
            base=np.array([np.log(r.loc[first,"lateral_c"]/r.loc[REF,"lateral_c"]) for r in a])
            edges=np.r_[g.lo,g.hi.iloc[-1]]
            law=.5*probability(base,edges,NOISE)
            ratio=np.asarray([r.loc[state,"compliance"].to_numpy()/r.loc[REF,"compliance"] for r in a])
            eig=np.asarray([r.loc[state,"eigenload"].to_numpy()/r.loc[REF,"eigenload"]-1. for r in a])
            v=(np.where(ratio<=CAP,eig,0.)*law).sum()
            out.append(dict(case=n,budget=budget,method=m,first=first,value=v,n_selected=len(set(state)),
                            violation=((ratio>CAP)*law).sum()))
    x=pd.DataFrame(out)
    x.to_csv(path("results_4x"),index=False)
    pd.concat(manifests).to_csv(path("verified_layouts_4x"),index=False)
    rng=np.random.default_rng(17)
    tables=[]
    for budget,g in x.groupby("budget"):
        w=g.pivot(index="case",columns="method",values="value")
        for a,b in COMPARE:
            t=100.*(w[a]-w[b]).to_numpy()
            low,hi=np.quantile(rng.choice(t,(20000,len(t))).mean(axis=1),[.025,.975])
            tables.append(dict(budget=budget,model=a,baseline=b,mean_pp=t.mean(),low=low,high=hi,
                               wins=sum(t>1.e-7),losses=sum(t<-1.e-7)))
    result=pd.DataFrame(tables)
    result.to_csv(path("paired_4x"),index=False)
    print(x.groupby(["budget","method"])[["value","violation","n_selected"]].mean().round(6),flush=True)
    print(result.round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("fit","plan","fine","report"))
    a=p.parse_args()
    {"fit":fit,"plan":plan,"fine":fine,"report":report}[a.stage]()