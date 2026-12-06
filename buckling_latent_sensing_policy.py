"""Fitted finite-horizon values with a physical Bayesian observation update."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import joblib
import numpy as np
import pandas as pd
from scipy.special import ndtr

from buckling_latent_sensing import CASES, FIRST, PREVIEWS, REF, bank_entry, path
from buckling_service_policy import model_fit
from buckling_single_rail import children,decode,encode


SIGMAS=(.004,.012,.04)
PRIMARY=.012
CAP=1.05
SIZE=81
METHODS=("physics_adaptive","physics_blind","physics_immediate","pure_information",
         "learned_adaptive","learned_immediate","same_first_ignore_signal")
PAIRS=(("learned_adaptive","physics_adaptive"),
       ("learned_adaptive","learned_immediate"),
       ("learned_adaptive","same_first_ignore_signal"),
       ("physics_adaptive","physics_blind"),
       ("physics_adaptive","physics_immediate"),
       ("physics_adaptive","pure_information"))
TRAIN=[n for n in CASES if CASES[n].split=="train"]
TEST=[n for n in CASES if CASES[n].split=="test"]
WEIGHTS=path("weights").with_suffix(".joblib")


def probability(values,edges,sigma):
    cdf=ndtr((edges[None,:]-values[:,None])/sigma)
    law=np.diff(cdf,axis=1)
    np.testing.assert_allclose(law.sum(axis=1),1.,atol=1.e-12)
    return law


def mutual_information(law):
    ref=law.mean(axis=0)
    valid=law>1.e-30
    den=np.broadcast_to(ref,law.shape)
    return float(.5*np.sum(law[valid]*np.log2(law[valid]/den[valid])))


def sample_frame(n,d,suffix=""):
    parts=[pd.read_csv(path(f"{n}_{g}_{d}x{suffix}")).set_index("state") for g in ("lower","upper")]
    pd.testing.assert_index_equal(parts[0].index,parts[1].index)
    assert all(x.index.is_unique and x.hard_count.nunique()==1 for x in parts)
    return parts


class Mechanics:
    def __init__(self,n,d,suffix=""):
        self.n=n
        self.c=CASES[n]
        self.rows=sample_frame(n,d,suffix)
        axis=self.rows[0].index
        self.index={s:i for i,s in enumerate(axis)}
        self.axis=axis.to_numpy()
        self.initial=self.index[REF]
        self.buckling=self.field("eigenload")
        self.compliance=self.field("compliance")
        self.lateral=self.field("lateral_c")
        self.upper=self.field("mode_upper")
        self.gain=self.buckling/self.buckling[self.initial]-1.
        self.ratio=self.compliance/self.compliance[self.initial]
        self.ok=self.ratio<=CAP*(1.+1.e-10)
        self.reward=np.where(self.ok,self.gain,0.)
        self.observed=np.log(self.lateral/self.lateral[self.initial])
        self.reference_gap=np.log(self.lateral[self.initial,1]/self.lateral[self.initial,0])
        self.options={}
        if all(s in self.index for s in PREVIEWS):
            for key in FIRST:
                legal=[key,*map(encode,children(decode(key)))]
                self.options[key]=np.array(list(dict.fromkeys(self.index[s] for s in legal)))

    def field(self,field):
        return np.column_stack([p[field].to_numpy() for p in self.rows])

    def law(self,first,edges,sigma):
        return probability(self.observed[self.index[first]],edges,sigma)

    def adjudicate(self,idx,law):
        a=np.asarray(idx)
        u=self.reward[a]
        failure=~self.ok[a]
        return float(.5*np.sum(u.T*law)),float(.5*np.sum(failure.T*law))

    def terminal(self,state,law,robust=True):
        opts=self.options[state]
        if robust:
            opts=opts[self.ok[opts].all(axis=1)]
        if not len(opts):
            return np.full(law.shape[1],self.index[state],dtype=int)
        values=self.reward[opts]@law
        return opts[np.argmax(values,axis=0)]

    def choose_blind(self,first,nb,robust=True):
        k=self.terminal(first,np.ones((2,1)),robust=robust).item()
        return np.full(nb,k,dtype=int)

    def oracle(self,trial,sigma):
        # All feasible alternatives from one actual first exchange. True fine material
        # signals and returns are used only in this after-the-fact bound.
        values=[]
        for first,edges in trial.edges.items():
            if not trial.valid[FIRST.index(first)]:
                continue
            law=self.law(first,edges,sigma)
            closed=self.terminal(first,law,robust=False)
            blind=self.choose_blind(first,law.shape[1],robust=False)
            opts=self.options[first]
            values.append((first,self.adjudicate(closed,law)[0],self.adjudicate(blind,law)[0],
                           float(self.reward[opts].max(axis=0).mean())))
        return values


class Trial:
    def __init__(self,n,sigma):
        self.mu=Mechanics(n,1)
        self.sigma=sigma
        self.edges={}
        self.law={}
        self.terminal={}
        self.blind={}
        self.immediate=[]
        self.two=[]
        self.open=[]
        self.info=[]
        self.x=[]
        c=self.mu.c
        base=self.mu
        ref=base.initial
        root_allowed=base.ok.all(axis=1)
        self.valid=np.array([root_allowed[base.index[a]] for a in FIRST])
        geo=[c.length,c.lower_height,c.upper_height,c.link_width,c.link_position,c.bias,
             c.reserve_lower,c.reserve_x_lower,c.reserve_x_upper,np.log(sigma),
             c.tag=="Shore95",*np.log(base.buckling[ref]),*np.log(base.compliance[ref]),
             *base.upper[ref],base.reference_gap]
        for first in FIRST:
            a=base.index[first]
            mean=base.observed[a]
            inner=np.linspace(min(mean)-5.*sigma,max(mean)+5.*sigma,SIZE-1)
            edges=np.r_[-np.inf,inner,np.inf]
            law=base.law(first,edges,sigma)
            ix=base.terminal(first,law)
            no=base.choose_blind(first,law.shape[1])
            now=float(base.reward[a].mean()) if root_allowed[a] else 0.
            later=base.adjudicate(ix,law)[0]
            blind=base.adjudicate(no,law)[0]
            bits=mutual_information(law)
            self.edges[first]=edges
            self.law[first]=law
            self.terminal[first]=ix
            self.blind[first]=no
            self.immediate.append(now)
            self.two.append(later)
            self.open.append(blind)
            self.info.append(bits)
            children_gain=base.reward[base.options[first]]
            self.x.append(np.r_[geo,decode(first),base.gain[a],base.ratio[a],base.upper[a],mean,
                                bits,now,later,blind,children_gain.mean(axis=0),
                                children_gain.max(axis=0),children_gain.min(axis=0)])
        self.x=np.asarray(self.x)
        self.immediate=np.asarray(self.immediate)
        self.two=np.asarray(self.two)

    def fine_values(self,fine,first,which="terminal"):
        coded=self.mu.axis[getattr(self,which)[first]]
        return fine.adjudicate([fine.index[k] for k in coded],
                               fine.law(first,self.edges[first],self.sigma))

    def choose(self,models):
        current,late=models
        i0=self.immediate+current.predict(self.x)
        i2=self.two+late.predict(self.x)
        pick=lambda values:np.argmax(np.where(self.valid,values,-np.inf))
        winner=pick(i2)
        choices=(pick(self.two),pick(self.open),pick(self.immediate),
                 pick(self.info),winner,pick(i0),winner)
        for m,i in zip(METHODS,choices):
            first=FIRST[i]
            mode="blind" if m in ("physics_blind","same_first_ignore_signal") else "terminal"
            yield m,first,mode


def fit():
    x,y,raw=[],[],[]
    for n,sigma in product(TRAIN,SIGMAS):
        t=Trial(n,sigma)
        ob=Mechanics(n,2)
        v1=np.array([ob.reward[ob.index[s]].mean() for s in FIRST])
        v2=np.array([t.fine_values(ob,s)[0] for s in FIRST])
        x.extend(t.x[t.valid])
        y.extend(np.column_stack((v1-t.immediate,v2-t.two))[t.valid])
        raw.extend(dict(case=n,noise=sigma,state=s,immediate=v1[i],return_=v2[i],
                        coarse_immediate=t.immediate[i],coarse_return=t.two[i],
                        information=t.info[i],eligible_first=bool(t.valid[i])) for i,s in enumerate(FIRST))
    models=[model_fit(x,v) for v in np.asarray(y).T]
    pd.DataFrame(raw).to_csv(path("learning"),index=False)
    joblib.dump(models,WEIGHTS)
    print("training labels",len(raw),flush=True)


def plan():
    models=joblib.load(WEIGHTS)
    plans,base,ceiling,witness=[],[],[],[]
    for n,sigma in product(TEST,SIGMAS):
        t=Trial(n,sigma)
        fine=Mechanics(n,2)
        best=fine.oracle(t,sigma)
        ceiling.append(dict(case=n,noise=sigma,
                            exact_adaptive=max(v[1] for v in best),
                            exact_blind=max(v[2] for v in best),
                            reveal_upper=max(v[3] for v in best),
                            root_only_gap=fine.reference_gap))
        for s,adaptive,no,reveal in best:
            i=FIRST.index(s)
            edges=t.edges[s]
            law=fine.law(s,edges,sigma)
            witness.append(dict(case=n,noise=sigma,first=s,adaptive=adaptive,blind=no,
                                reveal=reveal,info_2x=mutual_information(law),info_1x=t.info[i],
                                difference_2x=np.diff(fine.observed[fine.index[s]]).item()))
        for method,s,which in t.choose(models):
            outcomes=t.fine_values(fine,s,which)
            law=fine.law(s,t.edges[s],sigma)
            n2=t.mu.axis[getattr(t,which)[s]]
            assert all(decode(k) in (decode(s),*children(decode(s))) for k in n2)
            base.append(dict(case=n,noise=sigma,method=method,first=s,
                             expected_gain=outcomes[0],failure=outcomes[1],information=mutual_information(law)))
            for j,k in enumerate(n2):
                plans.append(dict(case=n,noise=sigma,method=method,first=s,bin=j,endpoint=k,
                                  edge_low=t.edges[s][j],edge_high=t.edges[s][j+1]))
    for data,out in ((plans,"frozen_bins"),(base,"outcomes_2x"),
                     (ceiling,"policy_bounds_2x"),(witness,"per_action_2x")):
        pd.DataFrame(data).to_csv(path(out),index=False)
    print("frozen",len(plans),"decision-bin outcomes",flush=True)
    report(2)


def fine_bank(workers):
    p=pd.read_csv(path("frozen_bins"))
    primary=p[p.noise.eq(PRIMARY)]
    jobs=[]
    schedule=[]
    for n,g in primary.groupby("case"):
        states=sorted(set(g.endpoint)|set(g["first"])|{REF})
        for scenario in ("lower","upper"):
            jobs.append((n,4,scenario,states))
            schedule.extend(dict(case=n,scenario=scenario,state=s) for s in states)
    pd.DataFrame(schedule).to_csv(path("selection_4x"),index=False)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        sizes=list(pool.map(bank_entry,jobs))
    assert sum(k[2] for k in sizes)==len(schedule)


def fine():
    p=pd.read_csv(path("frozen_bins"))
    p=p[p.noise.eq(PRIMARY)]
    out=[]
    for (n,sigma,method),g in p.groupby(["case","noise","method"]):
        fine=Mechanics(n,4)
        g=g.sort_values("bin")
        first=g["first"].iloc[0]
        assert g["first"].nunique()==1 and g.bin.tolist()==list(range(SIZE))
        edges=np.r_[g.edge_low.to_numpy(),g.edge_high.iloc[-1]]
        law=fine.law(first,edges,sigma)
        positions=[fine.index[x] for x in g.endpoint]
        mean,fail=fine.adjudicate(positions,law)
        out.append(dict(case=n,noise=sigma,method=method,first=first,expected_gain=mean,
                        failure=fail,information=mutual_information(law)))
    pd.DataFrame(out).to_csv(path("outcomes_4x"),index=False)
    report(4)


def report(d):
    p=pd.read_csv(path(f"outcomes_{d}x"))
    diag=[]
    rng=np.random.default_rng(157)
    for noise,g in p.groupby("noise"):
        w=g.pivot(index="case",columns="method",values="expected_gain")
        for a,b in PAIRS:
            h=100.*(w[a]-w[b]).to_numpy()
            lo,hi=np.quantile(rng.choice(h,(20000,len(h))).mean(axis=1),[.025,.975])
            diag.append(dict(noise=noise,method=a,baseline=b,mean_pp=h.mean(),
                             low=lo,high=hi,wins=sum(h>1.e-7),losses=sum(h<-1.e-7)))
    tab=pd.DataFrame(diag)
    tab.to_csv(path(f"paired_{d}x"),index=False)
    print(p.groupby(["noise","method"])[["expected_gain","failure","information"]].mean().round(5),flush=True)
    print(tab[tab.noise.eq(PRIMARY)].round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices=("fit","plan","bank4","final"))
    cli.add_argument("--workers",type=int,default=6)
    a=cli.parse_args()
    if a.stage=="fit":
        fit()
    elif a.stage=="plan":
        plan()
    elif a.stage=="bank4":
        fine_bank(a.workers)
    else:
        fine()