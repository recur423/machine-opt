"""Physics-guided offline value learning for decoupled structural evaluations."""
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
from buckling_single_rail import decode, level
from buckling_spectral_joint_data import CAP, CONFIG, FIT, HOLDOUT, MASKS, REF, calc, path


RISK=.05
NOISE=.012
BUDGETS=(10,18)
STATIC=0
EIGEN=1
COST=(2,1)
METHODS=("joint_ei","static_priority","eigen_priority","learn_immediate","learn_return","exhaustive")
PAIRS=(("learn_return","joint_ei"),("learn_return","learn_immediate"),
       ("learn_return","static_priority"),("learn_return","exhaustive"))
WEIGHTS=path("joint_weights").with_suffix(".joblib")


@lru_cache
def raw(n):
    a=[pd.read_csv(path(f"{n}_{h}_2x_full")).set_index("state") for h in MASKS]
    b=[pd.read_csv(path(f"{n}_{h}_joint_static_4x")).set_index("state").loc[a[0].index] for h in MASKS]
    pd.testing.assert_index_equal(a[0].index,a[1].index)
    def pair(x,key):
        return np.column_stack([r[key].to_numpy() for r in x])
    codes=a[0].index.to_numpy()
    lookup={s:i for i,s in enumerate(codes)}
    r=lookup[REF]
    f=pd.read_csv(path("joint_first")).set_index("case").loc[n,"first"]
    initial=lookup[f]
    C2=pair(a,"compliance")
    C4=pair(b,"compliance")
    assert np.all(C2<=C4*(1.+1.e-8))
    assert np.all(C4[initial]<=C4[r]*CAP*(1.+1.e-9))
    latent=pair(a,"lateral_c")
    mu=np.log(latent[initial]/latent[r])
    root=pair(a,"exact")[r]
    eigen=pair(a,"exact")/root-1.
    bound=pair(a,"ritz")/root-1.
    assert np.all(eigen<=bound+1.e-7)
    c=CONFIG[n]
    geo=[c.length,c.lower_height,c.upper_height,c.link_width,c.link_position,c.bias,
         c.reserve_lower,c.reserve_x_lower,c.reserve_x_upper,c.tag=="Shore95"]
    ed=[decode(s) for s in codes]
    features=[]
    for i,s in enumerate(codes):
        for h in range(2):
            features.append(np.r_[geo,ed[initial],ed[i],h,np.log(C2[i]/C4[r]),min(bound[i,h],8.),
                                  pair(a,"residual")[i,h],mu[h]])
    x=np.array(features).reshape(len(codes),2,-1)
    return codes,r,initial,C2/C4[r],C4/C4[r],eigen,bound,mu,x,np.asarray(ed)


def train_regressions():
    x,s,e=[],[],[]
    for n in FIT:
        _,_,_,low,high,eig,bound,_,v,_=raw(n)
        x.extend(v.reshape(-1,v.shape[-1]))
        s.extend(np.log(high/low).ravel())
        e.extend(np.log(np.minimum(bound+1.,10.)/(eig+1.)).ravel())
    model_s=model_fit(x,s)
    model_e=model_fit(x,e)
    sigma=max(.003,float(np.std(np.asarray(s)-model_s.predict(x))))
    table=pd.DataFrame([dict(training_geometries=len(FIT),training_responses=len(x),
                             compliance_log_sigma=sigma)])
    table.to_csv(path("joint_calibration"),index=False)
    return model_s,model_e,sigma


class Tape:
    def __init__(self,n,models):
        self.n=n
        (self.codes,self.root,self.first,self.C2,self.C4,self.eig,
         self.upper,mu,self.X,states)=raw(n)
        levels=np.count_nonzero(states,axis=1)
        self.analytical_fail=self.C2>CAP*(1.+1.e-10)
        self.first_name=self.codes[self.first]
        opts=np.flatnonzero(levels==levels[self.first]+1)
        routes=[(self.first,self.first)]
        for j in opts:
            routes.append((self.first,j))
        for j in np.flatnonzero(levels==levels[self.first]+2):
            routes.extend((i,j) for i in opts if np.all((states[i]==0)|(states[i]==states[j])))
        self.mid,self.end=np.asarray(routes).T
        self.nr=len(routes)
        self.edges=np.r_[-np.inf,np.linspace(mu.min()-5.*NOISE,mu.max()+5.*NOISE,80),np.inf]
        self.law=.5*probability(mu,self.edges,NOISE)
        p=self.law.sum(axis=0)
        self.post=np.divide(self.law,p,out=np.full_like(self.law,.5),where=p>0.)
        self.mdl_s,self.mdl_e,self.sigma=models
        x=self.X.reshape(-1,self.X.shape[-1])
        self.bias=np.maximum(0.,self.mdl_s.predict(x).reshape(self.C2.shape))
        self.mean=np.minimum(self.upper,np.minimum(self.upper+1.,10.)*
                             np.exp(-np.maximum(0.,self.mdl_e.predict(x).reshape(self.eig.shape)))-1.)
        dist=(states[:,None,:]!=states[None,:,:]).sum(axis=2)
        self.kernel=.55*np.exp(-dist/1.15)*(dist<=2)
        self.patterns=np.asarray([(1,1),(1,0),(0,1)],dtype=bool)
        self.permitted=(~self.patterns)@self.post<=RISK+1.e-10

    def start(self):
        c=np.full_like(self.C2,np.nan)
        c[self.analytical_fail]=self.C2[self.analytical_fail]
        c[[self.root,self.first]]=self.C4[[self.root,self.first]]
        e=np.full_like(self.eig,np.nan)
        e[[self.root,self.first]]=self.eig[[self.root,self.first]]
        return c,e

    def pass_prob(self,c):
        known=np.isfinite(c)
        measured=known&~self.analytical_fail
        drift=np.where(measured,np.log(np.maximum(c,1.e-12)/self.C2)-self.bias,0.)
        denom=1.+self.kernel@measured
        posterior=self.bias+(self.kernel@drift)/denom
        variance=self.sigma/np.sqrt(denom)
        z=(np.log(CAP/self.C2)-posterior)/variance
        return np.where(known,c<=CAP,ndtr(z))

    def evaluate(self,c,e):
        known=np.isfinite(c)
        good=known&(c<=CAP*(1.+1.e-10))
        bad=known&~good
        verified_mid=good[self.mid].all(axis=1)
        terminal_complete=known[self.end].all(axis=1)
        need_eig=good[self.end]&~np.isfinite(e[self.end])
        ready=verified_mid&terminal_complete&~need_eig.any(axis=1)
        actual=np.where(good[self.end]&np.isfinite(e[self.end]),e[self.end],0.)@self.law
        allow=bad[self.end]@self.post<=RISK+1.e-10
        terminal=np.where(allow&ready[:,None],actual,-np.inf)
        upper=np.where(np.isfinite(e[self.end]),e[self.end],self.upper[self.end])
        upper=np.where(known[self.end],np.where(good[self.end],upper,0.),np.maximum(upper,0.))
        optimistic=np.where(allow&~bad[self.mid].any(axis=1)[:,None],upper@self.law,-np.inf)
        assert np.isfinite(terminal.max(axis=0)).all()
        return terminal,optimistic,known,good,bad

    def actions(self,c,e,left,*,vectors=True):
        terminal,upper,known,good,bad=self.evaluate(c,e)
        incumbent=terminal.max(axis=0)
        useful=np.maximum(upper-incumbent,0.).sum(axis=1)
        p=self.pass_prob(c)
        forecast=np.where(np.isfinite(e),e,self.mean)
        pred=np.zeros(self.nr)
        for h,pat in enumerate(self.patterns):
            for_law=np.where(pat,forecast[self.end],0.)@self.law
            dv=np.where(self.permitted[h],np.maximum(for_law-incumbent,0.),0.).sum(axis=1)
            chance=np.prod(np.where(pat,p[self.end],1.-p[self.end]),axis=1)
            pred+=dv*chance
        pred*=p[self.mid].prod(axis=1)
        pairs={}
        lists=[]
        for j in np.flatnonzero(useful>1.e-10):
            k,i=self.mid[j],self.end[j]
            static=[(STATIC,s,h) for s in set((k,i)) for h in range(2) if not known[s,h]]
            speculative=[(EIGEN,i,h) for h in range(2) if not np.isfinite(e[i,h]) and not bad[i,h]]
            certain=sum(good[i,h] for _,_,h in speculative)
            must=int(certain)
            if not good[i].any() and not must and not np.any(np.isfinite(e[i])&~bad[i]):
                must=1
            min_work=2*len(static)+must
            if min_work>left:
                continue
            rem=max(1.,2*len(static)+sum(p[i,h] for _,_,h in speculative))
            listed=set(static+speculative)
            if not listed:
                continue
            lists.append((j,listed,min_work))
            for a in sorted(listed):
                if COST[a[0]]<=left:
                    pairs.setdefault(a,[]).append((j,pred[j]/rem,useful[j]/max(1,min_work)))
        options=[]
        for (mod,i,h),items in pairs.items():
            merit=np.asarray(items)
            q,b=merit[:,1],merit[:,2]
            analytic=float(q.max()+.06*q.mean()*np.log1p(len(q)))
            certificate=float(b.max())
            area=float(np.max(self.law[h]))
            feat=None
            if vectors:
                feat=np.r_[self.X[i,h],mod,left,incumbent.sum(),len(items),p[i],known[i],np.isfinite(e[i]),
                           np.where(np.isfinite(e[i]),e[i],0.),self.mean[i],analytic,certificate,
                           q.mean(),b.mean(),area,known.sum(),np.isfinite(e).sum()]
            options.append(((mod,i,h),analytic,certificate,feat))
        return options,lists,incumbent

    def acquire(self,c,e,a):
        mod,i,h=a
        if mod==STATIC:
            assert np.isnan(c[i,h])
            c[i,h]=self.C4[i,h]
        else:
            assert np.isnan(e[i,h])
            e[i,h]=self.eig[i,h]


def pick(options,method,model=None):
    if method=="joint_ei":
        return max(range(len(options)),key=lambda j:(options[j][1],options[j][2],-j))
    if method in ("static_priority","eigen_priority"):
        common=max(x[1] for x in options)
        same=[j for j,x in enumerate(options) if x[1]>=.8*common]
        q=STATIC if method=="static_priority" else EIGEN
        keep=[j for j in same if options[j][0][0]==q] or same
        return max(keep,key=lambda j:(options[j][1],options[j][2],-j))
    scores=model.predict([x[3] for x in options])
    return max(range(len(options)),key=lambda j:(scores[j],options[j][1],options[j][2],-j))


def simulate(t,c,e,left,steps=None):
    count=0
    while left>0 and (steps is None or count<steps):
        opts,_,_=t.actions(c,e,left,vectors=False)
        if not opts:
            break
        a=opts[pick(opts,"joint_ei")][0]
        t.acquire(c,e,a)
        left-=COST[a[0]]
        count+=1
    return t.evaluate(c,e)[0].max(axis=0).sum()


def fit():
    reg=train_regressions()
    x,y,logging=[],[],[]
    rng=np.random.default_rng(38811)
    for n,budget,guide in product(FIT,BUDGETS,("joint_ei","static_priority","eigen_priority")):
        t=Tape(n,reg)
        c,e=t.start()
        oracle=t.evaluate(t.C4,t.eig)[0]
        left=budget
        while left>0:
            opts,lists,current=t.actions(c,e,left)
            if not opts:
                break
            rank=sorted(range(len(opts)),key=lambda j:(opts[j][1],opts[j][2]),reverse=True)
            selected=list(dict.fromkeys(rank[:7]+rng.choice(len(opts),min(4,len(opts)),replace=False).tolist()))
            capped=np.maximum(oracle-current,0.).sum(axis=1)
            v0=current.sum()
            for j in selected:
                key=opts[j][0]
                last=[capped[i]/cap for i,a,cap in lists if key in a]
                before=max(last,default=0.)
                cc,ee=c.copy(),e.copy()
                t.acquire(cc,ee,key)
                after=simulate(t,cc,ee,left-COST[key[0]],steps=3)
                x.append(opts[j][3])
                y.append((before,max(0.,after-v0)))
            action=opts[pick(opts,guide)][0]
            t.acquire(c,e,action)
            logging.append(dict(case=n,budget=budget,guide=guide,remaining=left,
                                fidelity=action[0],state=t.codes[action[1]],hypothesis=MASKS[action[2]],
                                scored=len(selected)))
            left-=COST[action[0]]
    x=np.asarray(x)
    y=np.asarray(y)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    pd.DataFrame(logging).to_csv(path("joint_training_actions"),index=False)
    joblib.dump((reg,tuple(model_fit(x,v) for v in y.T)),WEIGHTS)
    print("joint labels",len(x),flush=True)

def act(t,budget,method,model=None):
    c,e=t.start()
    actions=[]
    initial_c=c.copy()
    initial_e=e.copy()
    if method=="exhaustive":
        c=t.C4.copy()
        e=t.eig.copy()
        for mod,mask in ((STATIC,np.isnan(initial_c)),(EIGEN,np.isnan(initial_e)&(c<=CAP))):
            actions.extend((mod,i,h) for i,h in zip(*np.where(mask)))
    else:
        left=budget
        while left>0:
            opts,_,_=t.actions(c,e,left,vectors=method.startswith("learn"))
            if not opts:
                break
            a=opts[pick(opts,method,model)][0]
            t.acquire(c,e,a)
            actions.append(a)
            left-=COST[a[0]]
        assert sum(COST[a[0]] for a in actions)<=budget
    assert len(actions)==len(set(actions))
    value,upper,_,_,_=t.evaluate(c,e)
    selected=value.argmax(axis=0)
    gap=upper.max(axis=0).sum()-value.max(axis=0).sum()
    assert np.isfinite(value[selected,np.arange(len(selected))]).all()
    return selected,actions,value.max(axis=0).sum(),gap


def freeze():
    regressions,models=joblib.load(WEIGHTS)
    plans,summary,history=[],[],[]
    for n in HOLDOUT:
        t=Tape(n,regressions)
        st0,_=t.start()
        raw_sta=[pd.read_csv(path(f"{n}_{h}_joint_static_4x")).set_index("state") for h in MASKS]
        raw_eig=[pd.read_csv(path(f"{n}_{h}_2x_full")).set_index("state") for h in MASKS]
        for b,m in product(BUDGETS,METHODS):
            j=0 if m=="learn_immediate" else 1
            items,used,value,gap=act(t,b,m,models[j])
            seconds=0.
            for k,(kind,i,h) in enumerate(used,1):
                state=t.codes[i]
                elapsed=(raw_sta[h].loc[state,"cpu"] if kind==STATIC else raw_eig[h].loc[state,"eigen_cpu"])
                seconds+=elapsed
                history.append(dict(case=n,budget=b,method=m,step=k,kind=kind,layout=state,
                                    hypothesis=MASKS[h],units=COST[kind],cpu=elapsed,
                                    result=t.C4[i,h] if kind==STATIC else t.eig[i,h]))
            summary.append(dict(case=n,budget=b,method=m,coarse_gain=value,gap=gap,
                                paid_static=sum(a[0]==STATIC for a in used),
                                paid_eigen=sum(a[0]==EIGEN for a in used),
                                units=sum(COST[a[0]] for a in used),incremental_cpu=seconds,
                                common_or_infeasible=np.isfinite(st0).sum(),routes=t.nr))
            for i,(mid,end) in enumerate(zip(t.codes[t.mid[items]],t.codes[t.end[items]])):
                plans.append(dict(case=n,budget=b,method=m,bin=i,first=t.first_name,mid=mid,
                                  terminal=end,lo=t.edges[i],hi=t.edges[i+1]))
    for rows,name in ((plans,"joint_frozen_bins"),(summary,"joint_plans_2x"),(history,"joint_queries")):
        pd.DataFrame(rows).to_csv(path(name),index=False)
    print(pd.DataFrame(summary).groupby(["budget","method"])[
        ["coarse_gain","units","paid_static","paid_eigen"]].mean().round(6),flush=True)


def fine():
    plan=pd.read_csv(path("joint_frozen_bins"))
    jobs=[]
    for n,rows in plan.groupby("case"):
        codes=sorted({REF}|set(rows["first"])|set(rows.mid)|set(rows.terminal))
        jobs.extend((n,h,4,codes,"joint_selected") for h in MASKS)
    with ProcessPoolExecutor(max_workers=6) as pool:
        list(pool.map(calc,jobs))


def summary():
    plan=pd.read_csv(path("joint_frozen_bins"))
    trace=pd.read_csv(path("joint_queries"))
    stats=pd.read_csv(path("joint_plans_2x"))
    rows=[]
    for n,d in plan.groupby("case"):
        actual=[pd.read_csv(path(f"{n}_{h}_4x_joint_selected")).set_index("state") for h in MASKS]
        static=[pd.read_csv(path(f"{n}_{h}_joint_static_4x")).set_index("state") for h in MASKS]
        for i,r in enumerate(actual):
            np.testing.assert_allclose(r.compliance,static[i].loc[r.index,"compliance"],rtol=1.e-10)
        for (budget,method),p in d.groupby(["budget","method"]):
            p=p.sort_values("bin")
            assert p.bin.tolist()==list(range(81))
            f=p["first"].iloc[0]
            mids=p.mid.tolist()
            leaves=p.terminal.tolist()
            if method!="exhaustive":
                details=trace[(trace.case==n)&(trace.budget==budget)&(trace.method==method)]
                assert details.units.sum()<=budget
                known_static=set(zip(details[details.kind.eq(STATIC)].layout,
                                     details[details.kind.eq(STATIC)].hypothesis))
                known_eigen=set(zip(details[details.kind.eq(EIGEN)].layout,
                                    details[details.kind.eq(EIGEN)].hypothesis))
                low=raw(n)[3]
                labels=raw(n)[0]
                map_={k:i for i,k in enumerate(labels)}
                for z,q in zip(mids,leaves):
                    for i,h in enumerate(MASKS):
                        cons={z,q}-{REF,f}
                        for k in cons:
                            assert (k,h) in known_static or low[map_[k],i]>CAP
                        if actual[i].loc[q,"compliance"]<=CAP*actual[i].loc[REF,"compliance"] and q not in (REF,f):
                            assert (q,h) in known_eigen
            mu=np.array([np.log(z.loc[f,"lateral_c"]/z.loc[REF,"lateral_c"]) for z in actual])
            L=.5*probability(mu,np.r_[p.lo,p.hi.iloc[-1]],NOISE)
            ok=[]
            eig=[]
            for q in actual:
                t=np.maximum(q.loc[leaves,"compliance"].to_numpy(),q.loc[mids,"compliance"].to_numpy())
                t=np.maximum(q.loc[f,"compliance"],t)
                ok.append(t<=CAP*q.loc[REF,"compliance"])
                eig.append(q.loc[leaves,"exact"].to_numpy()/q.loc[REF,"exact"]-1.)
            ok=np.asarray(ok)
            rows.append(dict(case=n,budget=budget,method=method,gain=(np.where(ok,eig,0.)*L).sum(),
                             probability_exceeds=((~ok)*L).sum(),distinct_endpoints=len(set(leaves))))
    o=pd.DataFrame(rows).merge(stats,validate="one_to_one",on=["case","budget","method"])
    o.to_csv(path("joint_results_4x"),index=False)
    rng=np.random.default_rng(977)
    effects=[]
    for b,grp in o.groupby("budget"):
        w=grp.pivot(index="case",columns="method",values="gain")
        for a,c in PAIRS:
            delta=100.*(w[a]-w[c]).to_numpy()
            left,right=np.quantile(rng.choice(delta,(20000,len(delta))).mean(axis=1),[.025,.975])
            effects.append(dict(budget=b,policy=a,baseline=c,delta_pp=delta.mean(),low=left,high=right,
                                wins=sum(delta>1.e-7),losses=sum(delta<-1.e-7)))
    e=pd.DataFrame(effects)
    e.to_csv(path("joint_paired_4x"),index=False)
    print(o.groupby(["budget","method"])[["gain","probability_exceeds","paid_static","paid_eigen","units",
                                         "incremental_cpu"]].mean().round(6).to_string(),flush=True)
    print(e.round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("fit","freeze","fine","summary"))
    a=p.parse_args()
    {"fit":fit,"freeze":freeze,"fine":fine,"summary":summary}[a.stage]()