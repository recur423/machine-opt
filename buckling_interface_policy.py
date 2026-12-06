"""Two-action fitted returns for nonlinear interface-constrained material changes."""
import argparse
from itertools import product

import numpy as np
import pandas as pd

from buckling_interface_service import ALLOWANCE, PRIMARY, TEST, TRAIN, path
from buckling_service_cohort import FORECASTS
from buckling_service_policy import model_fit
from buckling_single_rail import ZERO, children, decode, encode, level, states
from credit_control import MATERIALS_FRESH


CAP=1.05
FIRST=tuple(children(ZERO))
ALL_STATES={s for s in states() if level(s)<=2}
METHODS=("bulk_only","bond_greedy","bond_two","learn_immediate","learn_return",
         "guarded_return","learn_full","oracle_route")
GEOMETRY=["case","geometry","phase","allowance","policy"]


class Bank:
    def __init__(self,name,division,k,*,raw=None,partial=False):
        if raw is None:
            raw=pd.read_csv(path(f"{name}_{division}x"))
        self.k=k
        self.name=name
        self.key=f"capacity_{PRIMARY}_{k}"
        observed=raw[raw[self.key].notna()] if partial else raw
        assert raw.state.is_unique and observed[self.key].gt(0.).all()
        assert raw.hard_cells.nunique()==1
        assert observed.min_det.gt(0.).all() and observed.max_residual.lt(5.e-8).all()
        self.rows={decode(r.state):r for r in raw.itertuples(index=False)}
        if division==1:
            assert set(self.rows)==ALL_STATES
        r=self.root=self.rows[ZERO]
        self.reference=self.measured(ZERO)
        self.bulk0=r.service_load
        self.pred={s:np.asarray([*(getattr(d,x) for x in FORECASTS),
                                 ALLOWANCE[k]*getattr(d,f"pred_bond{PRIMARY}")])
                   for s,d in self.rows.items()}
        self.proxy={s:float(a.min()) for s,a in self.pred.items()}
        self.phase=r.phase
        h,p=MATERIALS_FRESH[f"VeroWhite–{r.phase}"]
        hard_e=h[0] if not np.isfinite(getattr(r,"hard_e_mpa",np.nan)) else r.hard_e_mpa
        soft_e=p[0] if not np.isfinite(getattr(r,"soft_e_mpa",np.nan)) else r.soft_e_mpa
        soft_nu=p[1] if not np.isfinite(getattr(r,"soft_nu",np.nan)) else r.soft_nu
        self.features=np.r_[r.length,r.lower_height,r.upper_height,r.ties,r.tie_position,r.bias,
                            r.reserve_lower,r.reserve_x_lower,r.reserve_x_upper,np.log(hard_e/soft_e),
                            soft_nu,ALLOWANCE[k],np.log(self.pred[ZERO]),
                            np.log(self.reference/self.proxy[ZERO]),np.log(r.initial_c)]

    def measured(self,s):
        value=getattr(self.rows[s],self.key)
        if not np.isfinite(value):
            raise ValueError(f"{self.name}: nonlinear response not observed for {encode(s)}")
        return value

    def active(self,s):
        r=self.rows[s]
        return "bond" if self.measured(s)<r.service_load*(1.-1.e-9) else r.governing

    def allowed(self,s):
        return self.rows[s].initial_c<=self.root.initial_c*(CAP+1.e-9)

    def truth(self,s):
        return max(0.,self.measured(s)/self.reference-1.) if self.allowed(s) else 0.

    def stage(self,s):
        return np.r_[s,np.log(self.pred[s]/self.pred[ZERO]),self.rows[s].initial_c/self.root.initial_c,
                     np.log(self.rows[s].interface_length/self.root.interface_length)]

    def nominal(self,s,bulk=False):
        a=self.pred[s][:3] if bulk else self.pred[s]
        b=self.pred[ZERO][:3] if bulk else self.pred[ZERO]
        return a.min()/b.min()

    def preview(self,s,bulk=False):
        return max(0.,self.nominal(s,bulk)-1.) if self.allowed(s) else 0.

    def head(self,a):
        options=list(children(a))
        nextp=np.asarray([self.preview(s) for s in options])
        immediate=self.preview(a)
        best=max(immediate,*nextp)
        v=np.r_[self.features,self.stage(a),immediate,best,nextp.mean(),nextp.std(),
                sum(self.allowed(s) for s in options),np.argmin(self.pred[a]),
                sum(np.argmin(self.pred[s])!=np.argmin(self.pred[a]) for s in options)]
        return v,immediate,best

    def corrections(self,a):
        ref=self.pred[ZERO]
        pre=self.pred[a]
        r=self.rows[a]
        db=np.log(r.service_load/pre[:3].min())-np.log(self.bulk0/ref[:3].min())
        da=np.log(self.measured(a)/self.proxy[a])-np.log(self.reference/self.proxy[ZERO])
        crossing=self.active(a)=="bond"
        return db,da,crossing

    def estimate(self,a,s,bulk=False):
        db,da,bond_first=self.corrections(a)
        if bulk:
            weight=.85 if self.pred[a][:3].argmin()==self.pred[s][:3].argmin() else .3
            return self.nominal(s,True)*np.exp(weight*db)
        observed_index=3 if bond_first else self.pred[a][:3].argmin()
        same=self.pred[s].argmin()==observed_index
        return self.nominal(s)*np.exp((.85 if same else .25)*da)

    def terminal_data(self,a,s):
        r=self.rows[a]
        q=self.estimate(a,s)
        gain=max(0.,q-1.) if self.allowed(s) else 0.
        before=self.truth(a)
        db,da,bond=self.corrections(a)
        x=np.r_[self.features,self.stage(a),self.stage(s),before,q,db,da,bond,r.governing=="tail_green",
                np.log(self.measured(a)/self.reference),self.pred[s].argmin()]
        return x,max(before,gain)

    def successor(self,a,model=None,bulk=False):
        options=list(children(a))
        physics=np.asarray([self.estimate(a,s,bulk) for s in options])
        rank=physics
        if model is not None:
            xy=[self.terminal_data(a,s) for s in options]
            x,y=zip(*xy)
            rank=np.asarray(y)+model.predict(x)
        i=max(range(len(options)),key=lambda j:(self.allowed(options[j]),rank[j],physics[j],
                                                -self.rows[options[j]].initial_c))
        return options[i]


def immediate_and_return(b,tree):
    x,summary,links=[],[],[]
    for a in FIRST:
        h,p1,p2=b.head(a)
        next1=b.successor(a)
        next2=b.successor(a,tree)
        first=b.truth(a)
        summary.append([p1,p2,first,max(first,b.truth(next1)),max(first,b.truth(next2))])
        x.append(h)
        links.append((a,next1,next2))
    return np.asarray(x),np.asarray(summary),links


def train(*,bank=Bank,training=TRAIN,label_path=None):
    per_geometry={}
    for name,k in product(training,range(len(ALLOWANCE))):
        b=bank(name,1,k)
        bucket=per_geometry.setdefault(name[:-1],[])
        for a in FIRST:
            for s in children(a):
                x,est=b.terminal_data(a,s)
                bucket.append((x,max(b.truth(a),b.truth(s))-est))
    def fitted(records):
        x,y=zip(*records)
        return model_fit(x,y)

    x,y=[],[]
    detail=[]
    for g in per_geometry:
        model=fitted([v for h,rows in per_geometry.items() if h!=g for v in rows])
        geom=[n for n in training if n[:-1]==g]
        for n,k in product(geom,range(len(ALLOWANCE))):
            b=bank(n,1,k)
            h,s,links=immediate_and_return(b,model)
            x.extend(h)
            y.extend(s[:,2:]-s[:,[0,1,1]])
            for i,(a,next1,next2) in enumerate(links):
                detail.append(dict(case=n,allowance=ALLOWANCE[k],state=encode(a),
                                   first_value=s[i,2],physical_value=s[i,3],learned_value=s[i,4],
                                   physical_next=encode(next1),learned_next=encode(next2)))
    detail=pd.DataFrame(detail)
    detail.to_csv(path("learning_labels") if label_path is None else label_path,index=False)
    print("training",len(detail),sum(map(len,per_geometry.values())),flush=True)
    return tuple(model_fit(x,yv) for yv in np.asarray(y).T),fitted(
        [v for rows in per_geometry.values() for v in rows])


def pick(b,score):
    return max(range(len(FIRST)),key=lambda j:(score[j],b.preview(FIRST[j]),
                                                -b.rows[FIRST[j]].initial_c))


def choose(b,models,terminal):
    x,v,links=immediate_and_return(b,terminal)
    p1,p2=v[:,0],v[:,1]
    myopic=p1+models[0].predict(x)
    future=p2+models[1].predict(x)
    full=p2+models[2].predict(x)
    physical_index=pick(b,p2)
    rl=pick(b,future)
    gated=rl if future[rl]-future[physical_index]>.01 else physical_index
    best_bulk=max(FIRST,key=lambda a:(max(b.preview(s,True) for s in (a,*children(a))),
                                     b.preview(a,True),-b.rows[a].initial_c))
    selected=[(best_bulk,b.successor(best_bulk,bulk=True))]
    for index,last in ((pick(b,p1),1),(physical_index,1),(pick(b,myopic),1),(rl,1),(gated,1),
                       (pick(b,full),2),(pick(b,v[:,3]),1)):
        selected.append((links[index][0],links[index][last]))
    ceiling=max(b.truth(s) for s in b.rows)
    assert max(v[:,3])<=ceiling+1.e-8
    oracle=dict(oracle_full=ceiling,oracle_route=max(v[:,3]),
                physics_two_actual=v[physical_index,3],first_actual_best=v[:,2].max(),
                oracle_interface_states=sum(b.active(s)=="bond" for s in b.rows),
                best_unconstrained_bulk=max(b.rows[s].service_load for s in b.rows if b.allowed(s)),
                best_interface_capacity=max(b.measured(s) for s in b.rows if b.allowed(s)))
    return zip(METHODS,selected),oracle


def freeze():
    models,terminal=train()
    rows,upper=[],[]
    for name,k in product(TEST,range(len(ALLOWANCE))):
        b=Bank(name,1,k)
        runs,oracle=choose(b,models,terminal)
        group=dict(case=name,geometry=name[:-1],phase=b.phase,allowance=ALLOWANCE[k])
        upper.append(dict(group,**oracle))
        for method,pair in runs:
            for j,s in enumerate((ZERO,*pair)):
                rows.append(dict(group,policy=method,state=encode(s),step=j,
                                 coarse_gain=b.truth(s),mode=b.active(s)))
    p=pd.DataFrame(rows)
    assert len(p)==len(TEST)*len(ALLOWANCE)*len(METHODS)*3
    p.to_csv(path("paths"),index=False)
    pd.DataFrame(upper).to_csv(path("ceilings"),index=False)
    subset=p[p.allowance.eq(1.)]
    subset[["case","state"]].drop_duplicates().to_csv(path("fine_selection"),index=False)
    print(p.groupby(["allowance","policy","case"]).coarse_gain.max().mul(100).groupby(
        level=["allowance","policy"]).mean().round(5).unstack(0).to_string(),flush=True)
    print("fine layouts",len(subset[["case","state"]].drop_duplicates()),flush=True)


def audit(division):
    previous=pd.read_csv(path("paths" if division==2 else "audit_2x"))
    previous=previous[previous.allowance.isin((1.,1.25))]
    banks={(n,j):Bank(n,division,j) for n,j in product(TEST,(1,2))}
    choices=[]
    for key,grp in previous.groupby(GEOMETRY,sort=True):
        b=banks[key[0],ALLOWANCE.index(float(key[3]))]
        if division==2:
            p=[decode(x) for x in grp.sort_values("step").state]
            result=max(p,key=lambda s:(b.truth(s),-level(s)))
        else:
            assert len(grp)==1
            result=decode(grp.state.iloc[0])
        r=b.rows[result]
        choices.append(dict(zip(GEOMETRY,key),state=encode(result),gain=b.truth(result),
                            eligible=b.allowed(result),mode=b.active(result),
                            by_bulk=r.service_load/b.root.service_load,
                            traction_limited=b.active(result)=="bond"))
    out=pd.DataFrame(choices)
    out.to_csv(path(f"audit_{division}x"),index=False)
    means=out.groupby(["allowance","policy"])[["gain","eligible","traction_limited"]].mean()
    print(means.round(5).to_string(),flush=True)
    if division==2:
        states=out[["case","state"]]
        pd.concat([states,states[["case"]].assign(state=encode(ZERO))]).drop_duplicates().to_csv(
            path("final_selection"),index=False)
    stats=[]
    rng=np.random.default_rng(419)
    for allowance,phase in product((1.,1.25),("both","Shore95","Shore70")):
        y=out[out.allowance.eq(allowance)]
        x=y if phase=="both" else y[y.phase.eq(phase)]
        w=x.pivot_table(index="geometry",columns="policy",values="gain")
        for a,b in product(("learn_return","guarded_return","learn_full","bond_two"),
                           ("bulk_only","bond_greedy","bond_two","learn_immediate")):
            d=100.*(w[a]-w[b]).to_numpy()
            lo,hi=np.quantile(rng.choice(d,(20000,len(d))).mean(axis=1),[.025,.975])
            stats.append(dict(allowance=allowance,phase=phase,policy=a,baseline=b,mean_pp=d.mean(),
                              low=lo,high=hi,wins=sum(d>1.e-8),losses=sum(d<-1.e-8)))
    frame=pd.DataFrame(stats)
    frame.to_csv(path(f"paired_{division}x"),index=False)
    print(frame[frame.phase.eq("both")].round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--stage",required=True,choices=("freeze","2","4"))
    opt=cli.parse_args()
    if opt.stage=="freeze":
        freeze()
    else:
        audit(int(opt.stage))
