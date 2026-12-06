"""Learn layout selection without access to unpurchased candidate analyses."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from os import environ

import numpy as np
import pandas as pd
from scipy.special import ndtr

from buckling_latent_sensing_policy import probability
from buckling_service_policy import model_fit
from buckling_single_rail import decode, level
from buckling_spectral_depth import CAP, calc
from buckling_spectral_shortlist_data import CONFIG, MASKS, REF, TEST, TRAIN, first_table, path


RISK=.05
NOISE=.012
BUDGETS=(2,4)
VARIANT=environ.get("SPECTRAL_SHORTLIST_VARIANT","")
OUTPUT_VARIANT=environ.get("SPECTRAL_SHORTLIST_OUTPUT",VARIANT)

def output(label):
    return path(label+OUTPUT_VARIANT)

METHODS=("path_expected","path_per_cost","learn_immediate","learn_return","guarded_return","exhaustive")


@lru_cache
def bank(n):
    x=[pd.read_csv(path(f"{n}_{h}_2x_full")).set_index("state") for h in MASKS]
    y=[pd.read_csv(path(f"{n}_{h}_joint_static_4x")).set_index("state").loc[x[0].index] for h in MASKS]
    p=[pd.read_csv(path(f"{n}_{h}_reference_ritz"+VARIANT)).set_index("state") for h in MASKS]
    v=x[0].index.to_numpy()
    opts=[s for s in v if s!=REF]
    idx={s:i for i,s in enumerate(opts)}
    f=first_table().loc[n,"first"]
    assert f!=REF
    c=CONFIG[n]
    g=(c.length,c.lower_height,c.upper_height,c.link_width,c.link_position,c.bias,
       c.reserve_lower,c.reserve_x_lower,c.reserve_x_upper,c.tag=="Shore95")
    def columns(rows,field):
        return np.column_stack([r.loc[opts,field].to_numpy() for r in rows])
    ref_c=np.array([r.loc[REF,"compliance"] for r in y])
    ref_e=np.array([r.loc[REF,"exact"] for r in x])
    lb=columns(p,"compliance_lb")/ref_c
    cc=columns(x,"compliance")/ref_c
    critical=columns(x,"exact")/ref_e
    co=columns(y,"compliance")/ref_c
    assert np.all(lb<=cc*(1.+1.e-8)) and np.all(cc<=co*(1.+1.e-8))
    pole=columns(p,"projected")
    orig=columns(p,"unexpanded")
    work=columns(p,"local_work")
    mu=np.log([r.loc[f,"lateral_c"]/r.loc[REF,"lateral_c"] for r in x])
    geo=np.array([np.r_[g,decode(f),decode(s),h,lb[i],min(pole[i,h],20.),min(orig[i,h],20.),work[i],mu[h]]
                  for i,s in enumerate(opts) for h in range(2)]).reshape(len(opts),2,-1)
    return np.asarray(opts),idx[f],lb,pole,co,critical,mu,geo


def fit_priors():
    x,c,e=[],[],[]
    for n in TRAIN:
        _,_,lb,pole,real,eig,_,feat=bank(n)
        x.extend(feat.reshape(-1,feat.shape[-1]))
        c.extend(np.log(real/lb).ravel())
        e.extend(np.log(eig/np.minimum(pole,12.)).ravel())
    stat=model_fit(x,c)
    eig=model_fit(x,e)
    return stat,eig,max(.004,np.std(np.asarray(c)-stat.predict(x)))


class Episode:
    def __init__(self,n,learned):
        self.n=n
        self.codes,self.first,self.lb,self.prior,self.C,self.eig,mu,self.X=bank(n)
        self.f=self.codes[self.first]
        self.guard=self.lb>CAP*(1.+1.e-10)
        self.truth=self.C<=CAP*(1.+1.e-10)
        assert self.truth[self.first].all()
        z=self.X.reshape(-1,self.X.shape[-1])
        self.c_bias=np.maximum(0.,learned[0].predict(z).reshape(self.C.shape))
        self.e_center=np.minimum(self.prior,12.)*np.exp(learned[1].predict(z).reshape(self.eig.shape))
        self.sigma=learned[2]
        states=np.array([decode(s) for s in self.codes])
        depth=np.count_nonzero(states,axis=1)
        mids=np.flatnonzero(depth==depth[self.first]+1)
        routes=[(self.first,self.first),*[(self.first,m) for m in mids]]
        for i in np.flatnonzero(depth==depth[self.first]+2):
            routes.extend((j,i) for j in mids if np.all((states[j]==0)|(states[j]==states[i])))
        r=[(m,i) for m,i in routes if not self.guard[m].any() and not self.guard[i].all()]
        self.mid,self.end=np.asarray(r).T
        self.edges=np.r_[-np.inf,np.linspace(mu.min()-5*NOISE,mu.max()+5*NOISE,80),np.inf]
        self.law=.5*probability(mu,self.edges,NOISE)
        p=self.law.sum(axis=0)
        self.post=np.divide(self.law,p,out=np.full_like(self.law,.5),where=p>0.)
        d=np.sum(states[:,None,:]!=states[None,:,:],axis=2)
        self.weights=.45*np.exp(-d/1.2)*(d<=2)
        self.patterns=np.asarray([(1,1),(1,0),(0,1)],dtype=bool)
        self.admissible=(~self.patterns)@self.post<=RISK+1.e-10
        self.pair=[[j] if i==j else [i,j] for i,j in zip(self.mid,self.end)]

    def initial(self):
        seen=np.zeros(len(self.codes),dtype=bool)
        seen[self.first]=True
        return seen

    def assessed(self,seen):
        safe=np.zeros_like(self.truth)
        responses=np.ones_like(self.eig)
        # The test policy only loads certificate values at purchased layouts.
        safe[seen]=self.truth[seen]
        responses[seen]=self.eig[seen]
        return safe,responses

    def observe(self,seen):
        tested,eigen=self.assessed(seen)
        known=seen[self.mid]&seen[self.end]&tested[self.mid].all(axis=1)
        usable=(~tested[self.end])@self.post<=RISK+1.e-10
        y=np.where(tested[self.end],eigen[self.end]-1.,0.)@self.law
        return np.where(known[:,None]&usable,y,-np.inf)

    def options(self,seen,left,*,features=True):
        known,eigen=self.assessed(seen)
        safe=self.observe(seen)
        best=safe.max(axis=0)
        weights=self.weights[:,seen]
        relative=np.log(self.C[seen]/self.lb[seen])-self.c_bias[seen]
        reestimate=self.c_bias+(weights@relative)/(1.+weights.sum(axis=1)[:,None])
        probability_ok=ndtr((np.log(CAP/self.lb)-reestimate)/self.sigma)
        p=np.where(self.guard,0.,probability_ok)
        p[seen]=known[seen]
        delta=np.log(eigen[seen]/self.e_center[seen])
        predicted=self.e_center*np.exp((weights@delta)/(1.+weights.sum(axis=1)[:,None]))
        predicted[seen]=eigen[seen]
        expected=np.zeros(len(self.mid))
        for k,pat in enumerate(self.patterns):
            q=np.prod(np.where(pat,p[self.end],1.-p[self.end]),axis=1)
            s=np.where(pat,predicted[self.end]-1.,0.)@self.law
            inc=np.where(self.admissible[k],np.maximum(s-best,0.),0.).sum(axis=1)
            expected+=q*inc
        expected*=p[self.mid].prod(axis=1)
        viable=np.where(seen[self.mid],known[self.mid].all(axis=1),True)
        unknown=[(r,[a for a in self.pair[r] if not seen[a]]) for r in np.where(viable)[0]]
        choices={}
        for j,a in unknown:
            if not 0<len(a)<=left or self.guard[self.end[j]].all():
                continue
            for i in a:
                choices.setdefault(i,[]).append((j,len(a),expected[j]))
        actions=[]
        for i,items in choices.items():
            ar=np.asarray(items)
            inds=ar[:,0].astype(int)
            absolute=ar[:,2].max()
            density=(ar[:,2]/ar[:,1]).max()
            continuation=ar[ar[:,2].argmax()]
            feature=None
            if features:
                feature=np.r_[self.X[i].ravel(),best.sum(),left,seen.sum(),len(items),
                              ar[:,1].min(),ar[:,1].max(),absolute,density,ar[:,2].mean(),p[i],
                              predicted[i],self.X[self.end[inds],:, -4:].mean(axis=0).ravel(),
                              int(i in self.mid),int(i==self.mid[int(continuation[0])])]
            actions.append((i,float(absolute),float(density),feature))
        return (self.enrich_actions(actions,seen,left) if features else actions),best

    def enrich_actions(self,actions,seen,left):
        return actions

    def first_unseen_on_best(self,seen,left,mode,actions):
        # Prefer the intermediate on tied routes, which can rule out several leaves.
        column=1 if mode=="path_expected" else 2
        best=max(x[column] for x in actions)
        contenders=[j for j,a in enumerate(actions) if a[column]>=best-1.e-13]
        return max(contenders,key=lambda j:(actions[j][column],int(actions[j][0] in self.mid),-j))


class Completion:
    def __init__(self,t):
        self.t=t
        self.start=t.initial()
        self.base=t.observe(self.start).max(axis=0)
        values=t.observe(np.ones_like(self.start))
        masks=[]
        improvement=[]
        for r,states in enumerate(t.pair):
            v=np.maximum(values[r]-self.base,0.)
            if v.max()>1.e-12:
                mask=sum(1<<int(i) for i in states if not self.start[i])
                masks.append(mask)
                improvement.append(v)
        self.mask=np.asarray(masks,dtype=object)
        self.values=np.asarray(improvement).reshape(len(masks),len(self.base))
        order=np.argsort(-self.values.sum(axis=1),kind="stable")
        self.mask=self.mask[order].tolist()
        self.values=self.values[order]
        self.suffix=np.zeros((len(self.mask)+1,len(self.base)))
        for i in range(len(self.mask)-1,-1,-1):
            self.suffix[i]=np.maximum(self.suffix[i+1],self.values[i])
        self.cache={}

    def max_value(self,seen,left):
        already=sum(1<<int(j) for j in np.flatnonzero(seen&~self.start))
        key=(already,left)
        if key in self.cache:
            return self.cache[key]
        answer=0.
        def search(k,used,val):
            nonlocal answer
            answer=max(answer,float(val.sum()))
            if np.maximum(val,self.suffix[k]).sum()<=answer+1.e-12:
                return
            for j in range(k,len(self.mask)):
                w=used|self.mask[j]
                if (w&~already).bit_count()>left:
                    continue
                next_=np.maximum(val,self.values[j])
                if (next_-val).max()<=1.e-12:
                    continue
                search(j+1,w,next_)
        search(0,already,np.zeros_like(self.base))
        self.cache[key]=answer+self.base.sum()
        return self.cache[key]


def fit():
    prior=fit_priors()
    x,y,log=[],[],[]
    rng=np.random.default_rng(287)
    for n,budget,teacher in product(TRAIN,BUDGETS,("path_expected","path_per_cost","random")):
        tape=Episode(n,prior)
        teacher_oracle=Completion(tape)
        seen=tape.initial()
        for left in range(budget,0,-1):
            choices,current=tape.options(seen,left)
            if not choices:
                break
            expected=sorted(range(len(choices)),key=lambda j:choices[j][1],reverse=True)
            selected=list(dict.fromkeys(expected[:9]+rng.choice(len(choices),min(4,len(choices)),replace=False).tolist()))
            start=current.sum()
            for j in selected:
                i=choices[j][0]
                next_=seen.copy()
                next_[i]=True
                immediate=tape.observe(next_).max(axis=0).sum()
                end=teacher_oracle.max_value(next_,left-1)
                x.append(choices[j][-1])
                y.append((max(0.,immediate-start),max(0.,end-start)))
            if teacher=="random":
                chosen=expected[int(rng.integers(min(12,len(expected))))]
            else:
                chosen=tape.first_unseen_on_best(seen,left,teacher,choices)
            decision=choices[chosen][0]
            seen[decision]=True
            log.append(dict(case=n,budget=budget,remaining=left,teacher=teacher,state=tape.codes[decision],
                            labels=len(selected)))
    pd.DataFrame(log).to_csv(output("shortlist_training"),index=False)
    y=np.asarray(y)
    assert np.isfinite(y).all() and np.isfinite(x).all()
    print("shortlist training labels",len(x),flush=True)
    return prior,tuple(model_fit(x,r) for r in y.T)


def choose(t,models,budget,mode):
    seen=t.initial()
    chosen=[]
    if mode=="exhaustive":
        chosen=[j for j in range(len(seen)) if j!=t.first and not t.guard[j].all()]
        seen[chosen]=True
    else:
        for left in range(budget,0,-1):
            choices,current=t.options(seen,left)
            if not choices:
                break
            phys=t.first_unseen_on_best(seen,left,"path_expected",choices)
            if mode in ("path_expected","path_per_cost"):
                j=t.first_unseen_on_best(seen,left,mode,choices)
            else:
                learner = {"learn_immediate":0,"learn_return":1,"guarded_return":1,
                           "fitted_immediate":2,"fitted_q":3,"arm_immediate":4,"arm_q":5,"rollout_plain":6,"rollout_arm":7}[mode]
                features=[a[-1] for a in choices]
                model=models[learner]
                pred=model.predict(features,left=left) if learner>=2 else model.predict(features)
                take=list(range(len(choices)))
                if mode=="guarded_return":
                    take=[i for i in take if choices[i][1]>=.65*choices[phys][1]]
                j=max(take,key=lambda i:(pred[i],choices[i][1],i==phys))
                if mode=="guarded_return" and pred[j]-pred[phys]<.002:
                    j=phys
            i=choices[j][0]
            assert not seen[i]
            seen[i]=True
            chosen.append(i)
    scores=t.observe(seen)
    endpoint=scores.argmax(axis=0)
    return endpoint,chosen,scores.max(axis=0).sum()

def freeze(prior,models,*,cases=TEST,methods=METHODS,episode_type=Episode):
    plans,calls,stats=[],[],[]
    for n in cases:
        t=episode_type(n,prior)
        oracle=Completion(t)
        for budget,method in product(BUDGETS,methods):
            best,asked,score=choose(t,models,budget,method)
            limit=oracle.max_value(t.initial(),budget)
            if method!="exhaustive":
                assert len(asked)<=budget and score<=limit+1.e-9
            for j,i in enumerate(asked,1):
                calls.append(dict(case=n,budget=budget,policy=method,step=j,layout=t.codes[i],
                                  fine_c_lower=t.C[i,0],fine_c_upper=t.C[i,1],
                                  mode_lower=t.eig[i,0],mode_upper=t.eig[i,1]))
            stats.append(dict(case=n,budget=budget,policy=method,called=len(asked),gain_2x=score,
                              complete_ceiling=limit,probable_routes=len(t.mid)))
            for j,k in enumerate(best):
                plans.append(dict(case=n,budget=budget,policy=method,bin=j,
                                  first=t.f,mid=t.codes[t.mid[k]],terminal=t.codes[t.end[k]],
                                  lo=t.edges[j],hi=t.edges[j+1]))
    p=pd.DataFrame(plans)
    q=pd.DataFrame(stats)
    p.to_csv(output("shortlist_frozen_paths"),index=False)
    q.to_csv(output("shortlist_results_2x"),index=False)
    pd.DataFrame(calls).to_csv(output("shortlist_purchased"),index=False)
    print(q.groupby(["budget","policy"])[["called","gain_2x","complete_ceiling"]].mean(),flush=True)
    return p,q


def fine(p,q):
    jobs=[]
    for n,g in p.groupby("case"):
        codes=sorted({REF}|set(g["first"])|set(g.mid)|set(g.terminal))
        jobs.extend((n,h,4,codes,"shortlist_verified"+OUTPUT_VARIANT) for h in MASKS)
    with ProcessPoolExecutor(max_workers=6) as pool:
        list(pool.map(calc,jobs))
    log=pd.read_csv(output("shortlist_purchased"))
    rows=[]
    for n,g in p.groupby("case"):
        data=[pd.read_csv(output(f"{n}_{h}_4x_shortlist_verified")).set_index("state") for h in MASKS]
        for key,z in g.groupby(["budget","policy"]):
            b,m=key
            z=z.sort_values("bin")
            f=z["first"].iloc[0]
            observed=log[(log.case==n)&(log.budget==b)&(log.policy==m)]
            assert observed.layout.is_unique
            assert set(z.mid)|set(z.terminal)<=set(observed.layout)|{f}
            assert len(observed)<=b or m=="exhaustive"
            mu=[np.log(t.loc[f,"lateral_c"]/t.loc[REF,"lateral_c"]) for t in data]
            L=.5*probability(np.array(mu),np.r_[z.lo,z.hi.iloc[-1]],NOISE)
            c=[]
            e=[]
            for t in data:
                check=np.maximum(t.loc[z.mid,"compliance"].to_numpy(),
                                 t.loc[z.terminal,"compliance"].to_numpy())
                check=np.maximum(check,t.loc[f,"compliance"])
                c.append(check<=CAP*t.loc[REF,"compliance"])
                e.append(t.loc[z.terminal,"exact"].to_numpy()/t.loc[REF,"exact"]-1.)
            valid=np.array(c)
            merit=(np.where(valid,e,0.)*L).sum()
            rows.append(dict(case=n,budget=b,policy=m,gain=merit,risk=((~valid)*L).sum()))
    raw=pd.DataFrame(rows).merge(q,on=["case","budget","policy"],validate="one_to_one")
    raw.to_csv(output("shortlist_results_4x"),index=False)
    stats=[]
    rng=np.random.default_rng(231)
    combinations=(("learn_return","path_expected"),("learn_return","learn_immediate"),
                  ("guarded_return","path_expected"),("path_expected","exhaustive"),
                  ("path_per_cost","path_expected"),("fitted_q","fitted_immediate"),
                  ("fitted_q","path_expected"),("fitted_q","learn_return"),
                  ("arm_q","arm_immediate"),("arm_q","fitted_q"),("arm_q","path_expected"),
                  ("arm_q","learn_return"),("rollout_arm","arm_q"),
                  ("rollout_arm","arm_immediate"),("rollout_arm","path_per_cost"),
                  ("rollout_arm","rollout_plain"),("rollout_plain","fitted_q"))
    for b,z in raw.groupby("budget"):
        w=z.pivot(index="case",columns="policy",values="gain")
        for a,h in combinations:
            if a not in w or h not in w:
                continue
            d=100.*(w[a]-w[h]).to_numpy()
            lo,hi=np.quantile(rng.choice(d,(20000,len(d))).mean(axis=1),[.025,.975])
            stats.append(dict(budget=b,policy=a,baseline=h,delta_pp=d.mean(),low=lo,high=hi))
    tab=pd.DataFrame(stats)
    tab.to_csv(output("shortlist_paired_4x"),index=False)
    print(raw.groupby(["budget","policy"])[["called","gain","risk"]].mean().round(6),flush=True)
    print(tab.round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    import joblib
    r,p=fit()
    joblib.dump((r,p),output("shortlist_weights").with_suffix(".joblib"))
    frozen,evaluation=freeze(r,p)
    fine(frozen,evaluation)