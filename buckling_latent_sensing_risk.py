"""Exploratory posterior feasibility checks after a noisy material measurement."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from buckling_latent_sensing import FIRST, REF, bank_entry, path
from buckling_latent_sensing_policy import Mechanics, PRIMARY, TEST, TRAIN, Trial
from buckling_service_policy import model_fit


ALPHA=.05


class Branch:
    def __init__(self,n,d,cap_probability,*,evaluate_truth=True):
        self.t=Trial(n,PRIMARY)
        self.truth=Mechanics(n,2) if evaluate_truth or d==2 else None
        self.verify=self.truth if d==2 else self.t.mu
        self.alpha=cap_probability
        self.codes={}
        self.blind={}
        self.valid=[]
        self.coarse=[]
        self.real=[]
        self.x=[]
        for i,key in enumerate(FIRST):
            model=self.t.mu
            a=self.verify.index[key]
            self.valid.append(self.verify.ok[a].all())
            opts=model.axis[model.options[key]]
            vix=[self.verify.index[s] for s in opts]
            feasibility=self.verify.ok[vix]
            gain=model.gain[model.options[key]]*feasibility
            law=self.t.law[key]
            chosen=self.select(feasibility,gain,law)
            no_signal=self.select(feasibility,gain,np.full_like(law,.5))
            self.codes[key]=opts[chosen]
            self.blind[key]=opts[no_signal]
            estimate=.5*np.sum(law*gain[chosen].T)
            self.coarse.append(estimate)
            if self.truth is not None:
                real_ids=[self.truth.index[s] for s in opts[chosen]]
                self.real.append(self.truth.adjudicate(
                    real_ids,self.truth.law(key,self.t.edges[key],PRIMARY))[0])
            gain_scale=law.sum(axis=0)
            fit_law=np.divide(law,gain_scale,where=gain_scale>0,out=np.full_like(law,.5))
            elig=(~feasibility)@fit_law
            self.x.append(np.r_[self.t.x[i],estimate,feasibility.mean(axis=0),
                                self.verify.ratio[a],elig[chosen,np.arange(len(chosen))].mean()])
        self.coarse=np.asarray(self.coarse)
        self.real=np.asarray(self.real)
        self.valid=np.asarray(self.valid)
        self.x=np.asarray(self.x)

    def select(self,ok,gain,law):
        scale=law.sum(axis=0)
        post=np.divide(law,scale,out=np.full_like(law,.5),where=scale>0)
        risk=(~ok)@post
        values=np.where(risk<=self.alpha+1.e-12,gain@post,-np.inf)
        fallback=np.argmax(ok.sum(axis=1))
        return np.where(np.isfinite(values).any(axis=0),values.argmax(axis=0),fallback)

    def first(self,model=None):
        value=self.coarse if model is None else self.coarse+model.predict(self.x)
        return FIRST[int(np.argmax(np.where(self.valid,value,-np.inf)))]


def plan():
    specs=(("verified_both",2,0.),("chance_coarse",1,ALPHA),("chance_verified",2,ALPHA))
    fit={}
    for label,d,alpha in specs:
        if label.startswith("chance"):
            train=[Branch(n,d,alpha) for n in TRAIN]
            x=np.concatenate([s.x[s.valid] for s in train])
            y=np.concatenate([(s.real-s.coarse)[s.valid] for s in train])
            fit[label]=model_fit(x,y)
    rows=[]
    for n in TEST:
        for label,d,alpha in specs:
            b=Branch(n,d,alpha)
            policies={label+"_mechanics":(b.first(),b.codes)}
            if label in fit:
                a=b.first(fit[label])
                policies[label+"_learn"]=(a,b.codes)
                policies[label+"_learn_blind"]=(a,b.blind)
            if n=="DV04" and label=="chance_verified":
                for key in ("s020000","s000002"):
                    assert b.valid[FIRST.index(key)]
                    policies["witness_"+key]=(key,b.codes)
                    policies["witness_blind_"+key]=(key,b.blind)
            for pol,(first,actions) in policies.items():
                for j,s in enumerate(actions[first]):
                    rows.append(dict(case=n,policy=pol,first=first,bin=j,terminal=s,
                                     edge_lo=b.t.edges[first][j],edge_hi=b.t.edges[first][j+1]))
    data=pd.DataFrame(rows)
    p=pd.read_csv(path("frozen_bins"))
    select=p[p.noise.eq(PRIMARY)][["case","first","endpoint"]].rename(columns={"endpoint":"terminal"})
    union=pd.concat([data[["case","first","terminal"]],select])
    task=[]
    for n,row in union.groupby("case"):
        states=sorted(set(row["first"])|set(row.terminal)|{REF})
        task.extend((n,4,scenario,states,"_posterior") for scenario in ("lower","upper"))
    data.to_csv(path("posterior_branches"),index=False)
    pd.DataFrame([(n,h,s) for n,_,h,states,_ in task for s in states],
                 columns=["case","group","state"]).to_csv(path("posterior_layouts"),index=False)
    return data,task


def evaluate(data,d):
    out=[]
    for (n,m),g in data.groupby(["case","policy"]):
        ob=Mechanics(n,d,"_posterior" if d==4 else "")
        g=g.sort_values("bin")
        first=g["first"].iloc[0]
        law=ob.law(first,np.r_[g.edge_lo,g.edge_hi.iloc[-1]],PRIMARY)
        positions=[ob.index[s] for s in g.terminal]
        utility,failure=ob.adjudicate(positions,law)
        first_fail=float((~ob.ok[ob.index[first]]).mean())
        out.append(dict(case=n,policy=m,first=first,gain=utility,invalid=failure,
                        invalid_first=first_fail,endpoints=g.terminal.nunique()))
    answer=pd.DataFrame(out)
    answer.to_csv(path(f"posterior_outcomes_{d}x"),index=False)
    print(d,answer[~answer.policy.str.startswith("witness")].groupby("policy")[
        ["gain","invalid","invalid_first"]].mean().round(6),flush=True)
    print(answer[answer.case.eq("DV04")].round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    data,tasks=plan()
    evaluate(data,2)
    with ProcessPoolExecutor(max_workers=6) as pool:
        list(pool.map(bank_entry,tasks))
    evaluate(data,4)