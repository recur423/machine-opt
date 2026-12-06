"""Choose nonlinear checks using observed corner responses and a fixed query budget."""
import argparse
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.ensemble import ExtraTreesRegressor

from buckling_robust_service_bank import ALL, CAP, CANDIDATES, SCENARIOS, TEST, TRAIN, path
from buckling_service_cohort import FORECASTS
from buckling_single_rail import ZERO, decode, encode
from credit_control import MATERIALS_FRESH


BUDGET = 8
CORNERS = 4
RUNS = ("nominal", "robust_static", "adaptive", "learn_completion",
        "learn_return", "guarded_return", "shortlist_oracle")
PRIOR_FLOOR = .025


class Bank:
    def __init__(self, name, division=1):
        raw=pd.read_csv(path(f"{name}_{division}x"))
        if not raw.service_load.gt(0.).all():
            raise ValueError(raw.loc[raw.service_load.isna(),["case","state","scenario","status"]])
        assert raw.max_residual.lt(5.e-8).all() and raw.min_det.gt(0.).all()
        assert raw.hard_cells.nunique()==1 and not raw.duplicated(["state","scenario"]).any()
        self.name = name
        self.phase = raw.phase.iloc[0]
        root = encode(ZERO)
        states = sorted(set(raw.state)-{root})
        self.states = states
        if division==1:
            assert len(states)==CANDIDATES and len(raw)==(CANDIDATES+1)*CORNERS

        def spread(column):
            a=raw.pivot(index="state",columns="scenario",values=column)
            return a.loc[states].to_numpy(),a.loc[root].to_numpy()

        raw["forecast"]=raw[list(FORECASTS)].min(axis=1)
        initial,f0=spread("forecast")
        exact,y0=spread("service_load")
        c,c0=spread("initial_c")
        self.load = np.log(exact/y0)
        self.preview = np.log(initial/f0)
        self.preview_modes = np.stack([np.log(values/ref) for values,ref in map(spread,FORECASTS)],axis=-1)
        self.c = c/c0
        self.true = spread("governing")[0]
        self.root_quality = np.log(y0/f0)
        self.feasible = self.c.max(axis=1)<=CAP+1.e-10
        self.value = np.where(self.feasible,np.expm1(self.load.min(axis=1)),0.)
        self.x = np.array([decode(s) for s in states])
        self.physics = np.array([ALL[name].length,np.mean(ALL[name].heights),ALL[name].bias,
                                 ALL[name].link_position])
        self.elastic_ratio = MATERIALS_FRESH[f"VeroWhite–{self.phase}"][0][0]/MATERIALS_FRESH[f"VeroWhite–{self.phase}"][1][0]
        if division==1:
            assert self.feasible.all()

    def evaluate(self, state):
        if state==encode(ZERO):
            return 0., True, 1.
        j=self.states.index(state)
        return max(0.,self.value[j]), self.feasible[j], self.c[j].max()


def calibrate(banks,phase):
    error=np.concatenate([(b.load-b.preview).ravel() for b in banks if b.phase==phase])
    center=float(np.median(error))
    sigma=max(PRIOR_FLOOR,float(np.sqrt(np.mean((error-center)**2))))
    return center,sigma


class Replay:
    def __init__(self,bank,prior,budget=BUDGET):
        self.bank=bank
        self.budget=budget
        self.sigma=prior[1]
        design=np.repeat(bank.x,CORNERS,axis=0)
        corner=np.tile(np.array(SCENARIOS),(len(bank.states),1))
        distance=np.count_nonzero(design[:,None]!=design[None,:],axis=-1)
        change=corner[:,None]!=corner[None,:]
        self.kernel=.63**distance * .78**change[...,0] * .55**change[...,1]
        self.truth=bank.load.ravel()
        self.initial=bank.preview.ravel()+prior[0]
        self.flags=1 << np.arange(len(self.initial),dtype=np.int64)
        self.scenario=corner

    def observations(self,mask):
        seen=(self.flags&mask)!=0
        count=seen.reshape(-1,CORNERS).sum(axis=1)
        complete=(count==CORNERS)&self.bank.feasible
        winner=int(np.argmax(np.where(complete,self.bank.value,-np.inf)))
        best=max(0.,float(self.bank.value[winner])) if complete.any() else 0.
        return seen,count,best,winner if best>0. else -1

    @lru_cache(maxsize=4500)
    def view(self,mask):
        left=self.budget-int(mask).bit_count()
        seen,count,best,winner=self.observations(mask)
        if left<=0:
            return np.array([],dtype=int),np.empty((0,1)),best,winner
        mean=self.initial.copy()
        std=np.full(len(mean),self.sigma)
        if seen.any():
            known=np.flatnonzero(seen)
            mixed=self.kernel[:,known]
            fold=self.kernel[np.ix_(known,known)]+1.e-7*np.eye(len(known))
            response=self.truth[known]-mean[known]
            mean+=mixed@np.linalg.solve(fold,response)
            std*=np.sqrt(np.maximum(1.-np.sum(mixed*np.linalg.solve(fold,mixed.T).T,axis=1),0.))
            mean[seen],std[seen]=self.truth[seen],0.
        center=mean.reshape(-1,CORNERS)
        error=std.reshape(-1,CORNERS)
        delta=np.where(seen,self.truth,np.inf).reshape(-1,CORNERS).min(axis=1)
        needed=CORNERS-count
        legal=np.flatnonzero((needed>0)&(needed<=left)&(delta>np.log1p(best)+1.e-12))
        if not len(legal):
            return np.array([],dtype=int),np.empty((0,1)),best,winner
        upper=np.max(center+4.*error,axis=1)
        low=np.log1p(best)
        width=np.maximum(upper-low,0.)
        thresholds=low+width[:,None]*(np.arange(12)+.5)/12.
        margin=center[:,:,None]-thresholds[:,None,:]
        success=np.where(error[:,:,None]>0.,
                         ndtr(margin/np.maximum(error[:,:,None],1.e-9)),margin>0.).prod(axis=1)
        improvement=success.mean(axis=1)*width
        improvement*=np.exp(low+.5*width)
        priority=improvement/np.maximum(needed,1)
        promising=sorted(legal,key=lambda n:(priority[n],center[n].min(),-n),reverse=True)
        # Include the most likely limiting corner and an uncertainty probe of the leading layouts.
        actions=[]
        for rank,i in enumerate(promising):
            available=np.flatnonzero(~seen[i*CORNERS:(i+1)*CORNERS])
            order=available[np.argsort(center[i,available]-.50*error[i,available],kind="stable")]
            actions.append(i*CORNERS+order[0])
            if rank<2:
                unknown=available[np.argmax(error[i,available])]
                if unknown!=order[0]:
                    actions.append(i*CORNERS+unknown)
        a=np.asarray(actions,dtype=int)
        i,j=np.divmod(a,CORNERS)
        p=self.bank.preview
        prior_delta=np.log(self.bank.elastic_ratio)
        fixed=np.broadcast_to(np.r_[self.bank.physics,prior_delta,best,left,
                                    np.max(priority[legal]),np.max(improvement[legal]),len(legal)],(len(a),10))
        x=np.c_[fixed,self.scenario[a],self.bank.x[i],
                p[i].min(axis=1),p[i].mean(axis=1),np.ptp(p[i],axis=1),
                self.bank.c[i].max(axis=1),self.bank.preview_modes[i,j],
                self.bank.root_quality[j],count[i],np.where(np.isfinite(delta[i]),delta[i],0.),
                mean[a],std[a],center[i].min(axis=1),center[i].mean(axis=1),
                error[i].mean(axis=1),improvement[i],priority[i]]
        return a,x,best,winner

    def after(self,mask,action):
        return mask|int(self.flags[action])


    def complete_candidate(self,mask,action):
        i=action//CORNERS
        moves=[action]
        mask=self.after(mask,action)
        while True:
            options,_,_,_=self.view(mask)
            follow=options[options//CORNERS==i]
            if not len(follow):
                return mask,moves
            j=int(follow[0])
            mask=self.after(mask,j)
            moves.append(j)

    def roll(self,mask,model=None,override=False,committed=False):
        moves=[]
        while True:
            choices,x,value,winner=self.view(mask)
            if not len(choices):
                return value,winner,moves
            chosen=0
            if model is not None:
                pred=model.predict(x)
                q=int(np.argmax(pred))
                if not override or pred[q]>pred[0]+.003:
                    chosen=q
            action=int(choices[chosen])
            if committed:
                mask,new_moves=self.complete_candidate(mask,action)
                moves.extend(new_moves)
            else:
                mask=self.after(mask,action)
                moves.append(action)


def fit_models(training,budget,committed):
    xall,yall,zall=[],[],[]
    rng=np.random.default_rng(9652)
    for b in training:
        peers=[other for other in training if other.name[:-1]!=b.name[:-1]]
        env=Replay(b,calibrate(peers,b.phase),budget)
        recorded=set()
        for episode in range(24 if committed else 10):
            state=0
            while True:
                a,x,current,_=env.view(state)
                if not len(a):
                    break
                if state not in recorded:
                    nexts=[env.complete_candidate(state,int(action))[0] if committed else
                           env.after(state,int(action)) for action in a]
                    candidate=a//CORNERS
                    xall.append(x)
                    yall.extend(np.maximum(b.value[candidate]-current,0.))
                    zall.extend(max(env.roll(nxt,committed=committed)[0]-current,0.) for nxt in nexts)
                    recorded.add(state)
                pick=0 if episode==0 or rng.random()<.33 else int(rng.integers(len(a)))
                action=int(a[pick])
                state=env.complete_candidate(state,action)[0] if committed else env.after(state,action)
        env.view.cache_clear()
    x=np.concatenate(xall)
    print("learning rows",len(x),"long target unequal",sum(abs(np.asarray(yall)-zall)>1.e-6),flush=True)
    setup=dict(n_estimators=96,max_depth=10,min_samples_leaf=10,random_state=86,n_jobs=2)
    return tuple(ExtraTreesRegressor(**setup).fit(x,y) for y in (yall,zall))


def static(env,rank):
    moves=[]
    mask=0
    for i in rank[:env.budget//CORNERS]:
        for c in np.argsort(env.bank.preview[i],kind="stable"):
            action=int(i*CORNERS+c)
            mask=env.after(mask,action)
            moves.append(action)
    _,_,best,winner=env.observations(mask)
    return best,winner,moves


def obtain(env,models,committed):
    a=env.bank.preview
    yield "nominal",static(env,np.argsort(-a[:,::2].mean(axis=1),kind="stable"))
    yield "robust_static",static(env,np.argsort(-a.min(axis=1),kind="stable"))
    yield "adaptive",env.roll(0,committed=committed)
    yield "learn_completion",env.roll(0,models[0],committed=committed)
    yield "learn_return",env.roll(0,models[1],committed=committed)
    yield "guarded_return",env.roll(0,models[1],True,committed=committed)
    r=int(np.argmax(env.bank.value))
    yield "shortlist_oracle",(max(0.,env.bank.value[r]),r if env.bank.value[r]>0 else -1,[])


def output(tag,budget,committed=False):
    name=tag if budget==BUDGET else f"{tag}_b{budget}"
    return path(name+"_committed" if committed else name)


def freeze(budget,committed):
    training=[Bank(n) for n in TRAIN]
    models=fit_models(training,budget,committed)
    out,trace,diagnostic=[],[],[]
    for name in TEST:
        b=Bank(name)
        env=Replay(b,calibrate(training,b.phase),budget)
        for method,(gain,chosen,actions) in obtain(env,models,committed):
            state=encode(ZERO) if chosen<0 else b.states[chosen]
            key=dict(case=name,geometry=name[:-1],phase=b.phase,policy=method)
            out.append(dict(key,state=state,gain_1x=gain,queries=len(actions)))
            assert len(set(actions))==len(actions)<=budget
            for step,a in enumerate(actions,1):
                i,j=divmod(a,CORNERS)
                trace.append(dict(key,step=step,state=b.states[i],scenario=j))
            if method!="shortlist_oracle" and chosen>=0:
                assert all(chosen*CORNERS+j in actions for j in range(CORNERS))
        for i,state in enumerate(b.states):
            diagnostic.append(dict(case=name,state=state,nominal_proxy=b.preview[i,::2].mean(),
                                   robust_proxy=b.preview[i].min(),verified_robust=b.value[i],
                                   best_corner=np.expm1(b.load[i].max()),worst_corner=int(b.load[i].argmin())))
        env.view.cache_clear()
        print("frozen",name,flush=True)
    trial=pd.DataFrame(out)
    trial.to_csv(output("policy_paths",budget,committed),index=False)
    pd.DataFrame(trace).to_csv(output("queries",budget,committed),index=False)
    pd.DataFrame(diagnostic).to_csv(output("candidate_limits",budget,committed),index=False)
    selected=trial[["case","state"]]
    keys=pd.concat([selected,selected[["case"]].assign(state=encode(ZERO))]).drop_duplicates()
    keys.to_csv(output("fine_selection",budget,committed),index=False)
    print(trial.groupby("policy")[["gain_1x","queries"]].mean().round(5).to_string())
    print("fine layouts",len(keys),flush=True)


def audit(division,budget,committed):
    source=pd.read_csv(output("policy_paths",budget,committed))
    tables={n:Bank(n,division) for n in TEST}
    updates=[]
    for r in source.itertuples(index=False):
        gain,feasible,c=tables[r.case].evaluate(r.state)
        updates.append(dict(gain=gain,compliance_ratio=c,eligible=feasible))
    res=source.join(pd.DataFrame(updates))
    res.to_csv(output(f"policies_{division}x",budget,committed),index=False)
    print(res.groupby("policy")[["gain","queries","eligible"]].mean().round(5).to_string())
    rng=np.random.default_rng(1852)
    effects=[]
    for phase in ("both","Shore95","Shore70"):
        w=res if phase=="both" else res[res.phase.eq(phase)]
        w=w.pivot_table(index="geometry",columns="policy",values="gain")
        assert len(w)==8
        for lhs in ("learn_return","guarded_return"):
            for rhs in ("nominal","robust_static","adaptive","learn_completion"):
                d=100*(w[lhs]-w[rhs]).to_numpy()
                low,high=np.quantile(rng.choice(d,(20000,len(d))).mean(axis=1),[.025,.975])
                effects.append(dict(phase=phase,policy=lhs,baseline=rhs,delta_pp=d.mean(),low_pp=low,
                                    high_pp=high,wins=int(np.sum(d>1.e-9)),losses=int(np.sum(d<-1.e-9))))
    e=pd.DataFrame(effects)
    e.to_csv(output(f"paired_{division}x",budget,committed),index=False)
    print(e[e.phase.eq("both")].round(5).to_string(index=False))


if __name__=="__main__":
    cmd=argparse.ArgumentParser()
    cmd.add_argument("--stage",choices=("freeze","2","4"),required=True)
    cmd.add_argument("--budget",type=int,choices=(5,8),default=BUDGET)
    cmd.add_argument("--commitment",action="store_true")
    opt=cmd.parse_args()
    if opt.stage=="freeze":
        freeze(opt.budget,opt.commitment)
    else:
        audit(int(opt.stage),opt.budget,opt.commitment)
