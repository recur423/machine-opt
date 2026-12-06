"""Residual fitted action values for two sequential material changes."""
import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from buckling_service_cohort import FORECASTS, TEST, TRAIN, path
from buckling_single_rail import ZERO, children, decode, encode, level, states
from credit_control import MATERIALS_FRESH


CAPS=(1.02,1.05,1.10)
CAP=1.05
EPS=1.e-9
KEY=["case","cap","policy"]
SITE=["case","state"]
METHODS=("physics_first","physics_two","learn_first","learn_two","learn_path","coarse_oracle")
FIRST=tuple(children(ZERO))


def eligible(row,root,cap):
    return row.initial_c <= (cap+EPS)*root.initial_c


def gain(row,root,cap):
    return max(0.,row.service_load/root.service_load-1.) if eligible(row,root,cap) else 0.


class Bank:
    def __init__(self,name,division=1,suffix=""):
        self.name=name
        raw=pd.read_csv(path(f"{name}_{division}x_bank{suffix}"))
        assert raw.state.is_unique and raw.service_load.gt(0.).all(),raw[raw.service_load.isna()]
        assert raw.hard_cells.nunique()==1 and raw.min_det.gt(0.).all() and raw.max_residual.lt(5e-8).all()
        self.values={decode(r.state):r for r in raw.itertuples(index=False)}
        self.root=self.values[ZERO]
        if division==1:
            assert set(self.values)=={a for a in states() if level(a)<=2}
        self.pred={z:np.asarray([getattr(r,n) for n in FORECASTS]) for z,r in self.values.items()}
        self.proxy={z:float(p.min()) for z,p in self.pred.items()}
        v=self.root
        h,s=MATERIALS_FRESH[f"VeroWhite–{v.phase}"]
        self.base=np.r_[v.length,v.lower_height,v.upper_height,v.ties,v.tie_position,
                        v.bias,v.reserve_lower,v.reserve_x_lower,v.reserve_x_upper,
                        np.log(h[0]/s[0]),s[1],np.log(self.pred[ZERO]),np.log(v.initial_c),
                        np.log(v.service_load/self.proxy[ZERO])]
        self.v0=float(self.root.service_load)

    def feasible(self,z,cap):
        return eligible(self.values[z],self.root,cap)

    def truth(self,z,cap):
        return gain(self.values[z],self.root,cap)

    def relative(self,z):
        return np.r_[np.log(self.pred[z]/self.pred[ZERO]),self.values[z].initial_c/self.root.initial_c]

    def ratio(self,z):
        return self.proxy[z]/self.proxy[ZERO]

    def preview(self,z,cap):
        return max(0.,self.ratio(z)-1.) if self.feasible(z,cap) else 0.

    def root_data(self,a,cap):
        candidates=list(children(a))
        p1=self.preview(a,cap)
        previews=np.asarray([self.preview(b,cap) for b in candidates])
        p2=max(p1,previews.max())
        x=np.r_[self.base,cap,a,self.relative(a),p1,p2,previews.mean(),previews.std(),
                sum(self.feasible(z,cap) for z in candidates),
                sum(self.pred[z].argmin()!=self.pred[a].argmin() for z in candidates)]
        return x,p1,p2

    def compensated(self,a,b):
        root_error=np.log(self.root.service_load/self.proxy[ZERO])
        observed=np.log(self.values[a].service_load/self.proxy[a])
        same=self.pred[a].argmin()==self.pred[b].argmin()
        rho=.85 if same else .30
        return self.ratio(b)*np.exp(rho*(observed-root_error))

    def terminal_data(self,a,b,cap):
        estimate=self.compensated(a,b)
        y=max(0.,estimate-1.) if self.feasible(b,cap) else 0.
        previous=self.truth(a,cap)
        x=np.r_[self.base,cap,a,b,self.relative(a),self.relative(b),
                np.log(self.values[a].service_load/self.v0),previous,
                self.values[a].governing=="tail_green",self.values[a].governing=="lateral_over_height",
                estimate,y,float(self.pred[a].argmin()==self.pred[b].argmin())]
        return x,max(y,previous)

    def next(self,a,cap,model=None):
        options=list(children(a))
        physical=[self.compensated(a,b) for b in options]
        if model is None:
            scores=physical
        else:
            views=[self.terminal_data(a,b,cap) for b in options]
            x,y=zip(*views)
            scores=np.asarray(y)+model.predict(x)
        return max(range(len(options)),key=lambda i:(
            self.feasible(options[i],cap),scores[i],physical[i],-self.values[options[i]].initial_c)),options


def model_fit(x,y):
    model=ExtraTreesRegressor(n_estimators=140,max_depth=9,min_samples_leaf=5,n_jobs=2,random_state=688)
    model.fit(x,y)
    model.n_jobs=1
    return model


def terminal_samples(banks):
    result={}
    for item in banks:
        x,y=[],[]
        for cap in CAPS:
            for a in FIRST:
                for b in children(a):
                    view,estimate=item.terminal_data(a,b,cap)
                    x.append(view)
                    y.append(max(item.truth(a,cap),item.truth(b,cap))-estimate)
        result[item.name]=np.asarray(x),np.asarray(y)
    return result


def terminal_training(blocks):
    x,y=zip(*blocks)
    return model_fit(np.concatenate(x),np.concatenate(y))


def prepare(item,cap,terminal):
    roots,values,next_steps=[],[],[]
    for a in FIRST:
        z,p1,p2=item.root_data(a,cap)
        phys,candidates=item.next(a,cap)
        final,_=item.next(a,cap,terminal)
        first_gain=item.truth(a,cap)
        roots.append(z)
        values.append([p1,p2,first_gain,max(first_gain,item.truth(candidates[phys],cap)),
                        max(first_gain,item.truth(candidates[final],cap))])
        next_steps.append((a,candidates[phys],candidates[final]))
    return np.asarray(roots),np.asarray(values),next_steps


def train(bank_suffix="",tag=""):
    banks=[Bank(name,suffix=bank_suffix) for name in TRAIN]
    examples=terminal_samples(banks)
    total=sum(len(r[1]) for r in examples.values())
    assert total==4320
    x,y,responses=[],[],[]
    for group in sorted({b.name[:-1] for b in banks}):
        model=terminal_training([examples[n] for n in examples if n[:-1]!=group])
        for bank in (b for b in banks if b.name.startswith(group)):
            for cap in CAPS:
                root,values,next_steps=prepare(bank,cap,model)
                x.extend(root)
                y.extend(values[:,2:]-values[:,[0,1,1]])
                for rr,terminal in zip(values,next_steps):
                    responses.append(dict(case=bank.name,cap=cap,first=encode(terminal[0]),
                                          predicted_immediate=rr[0],predicted_return=rr[1],immediate=rr[2],
                                          fixed_route_return=rr[3],learned_route_return=rr[4]))
    assert len(x)==432
    regression=np.asarray(y)
    pd.DataFrame(responses).to_csv(path("training_root_labels"+tag),index=False)
    return tuple(model_fit(x,r) for r in regression.T),terminal_training(list(examples.values()))


def chosen(item,scores):
    return max(range(len(FIRST)),key=lambda i:(scores[i],item.ratio(FIRST[i]),
                                                -item.values[FIRST[i]].initial_c))


def freeze(tag="",bank_suffix="",train_suffix=""):
    regressors,last=train(train_suffix,tag)
    records,diagnostics=[],[]
    for name in TEST:
        item=Bank(name,suffix=bank_suffix)
        for cap in CAPS:
            x,v,traces=prepare(item,cap,last)
            options=np.c_[v[:,:2],v[:,0]+regressors[0].predict(x),v[:,1]+regressors[1].predict(x),
                          v[:,1]+regressors[2].predict(x),v[:,3]]
            for i,method in enumerate(METHODS):
                a,b,learned=traces[chosen(item,options[:,i])]
                t=learned if method=="learn_path" else b
                original=dict(case=name,geometry=name[:-1],phase=item.root.phase,cap=cap,policy=method)
                for z in (ZERO,a,t):
                    records.append(dict(original,state=encode(z),stage=level(z)))
            index=max(range(len(FIRST)),key=lambda i:v[i,2])
            r=max(v[:,3])
            full=max(item.truth(z,cap) for z in item.values)
            assert r<=full+1e-10
            diagnostics.append(dict(case=name,geometry=name[:-1],phase=item.root.phase,cap=cap,
                                    exact_myopic_first_then_common=v[index,3],best_common_return=r,
                                    unrestricted_pair_upper=full,oracle_immediate=v[:,2].max(),
                                    true_two_step_advantage=r-v[index,3],
                                    constraint_switching_options=sum(
                                        item.values[a].governing!=item.values[b].governing for a,b,_ in traces)))
        print("frozen",name,flush=True)
    trial=pd.DataFrame(records)
    assert len(trial)==16*3*6*3 and trial.groupby(KEY).stage.nunique().eq(3).all()
    assert trial.groupby(KEY).state.nunique().eq(3).all()
    trial.to_csv(path("policy_paths"+tag),index=False)
    pd.DataFrame(diagnostics).to_csv(path("1x_headroom"+tag),index=False)
    selected=trial[SITE].drop_duplicates()
    selected.to_csv(path("2x_selection"+tag),index=False)
    print("selected fine paths",len(selected),flush=True)


def evaluate(division,tag="",bank_suffix=""):
    fitted=pd.read_csv(path("policy_paths"+tag))
    tables={n:Bank(n,division,bank_suffix) for n in TEST}
    result=[]
    for key,g in fitted.groupby(KEY):
        case,cap,method=key
        bank=tables[case]
        designs=list(map(decode,g.sort_values("stage").state))
        kept=max(designs,key=lambda s:(bank.truth(s,cap),-level(s)))
        result.append(dict(case=case,geometry=case[:-1],phase=bank.root.phase,cap=cap,policy=method,
                           state=encode(kept),first=encode(designs[1]),second=encode(designs[2]),
                           gain=bank.truth(kept,cap),service_ratio=bank.values[kept].service_load/bank.v0,
                           compliance_ratio=bank.values[kept].initial_c/bank.root.initial_c,
                           governing=bank.values[kept].governing))
    output=pd.DataFrame(result)
    output.to_csv(path(f"{division}x"+tag),index=False)
    print(output[output.cap.eq(CAP)].groupby("policy").gain.mean().mul(100).round(6).to_string())
    if division==2:
        primary=output[output.cap.eq(CAP)]
        primary.to_csv(path("4x_manifest"+tag),index=False)
        rows=pd.concat([primary[SITE],primary[SITE].assign(state=encode(ZERO))]).drop_duplicates()
        rows.to_csv(path("4x_selection"+tag),index=False)
        print("4x selected finals and roots",len(rows),flush=True)


def audit_four(suffix="",tag=""):
    fitted=pd.read_csv(path("4x_manifest"+tag))
    tables={n:Bank(n,4,suffix) for n in TEST}
    outcome=[]
    for r in fitted.itertuples(index=False):
        b=tables[r.case]
        z=decode(r.state)
        x=b.values[z]
        outcome.append(dict(gain_4x=b.truth(z,r.cap),compliance_ratio_4x=x.initial_c/b.root.initial_c,
                            service_ratio_4x=x.service_load/b.v0,eligible_4x=b.feasible(z,r.cap),
                            governing_4x=x.governing))
    audited=fitted.join(pd.DataFrame(outcome))
    audited.to_csv(path("4x"+(tag or suffix)),index=False)
    print(audited.groupby(["phase","policy"])[["gain","gain_4x","eligible_4x"]].mean().round(6).to_string())
    boot=np.random.default_rng(991)
    result=[]
    for phase in ("both","Shore95","Shore70"):
        group=audited if phase=="both" else audited[audited.phase.eq(phase)]
        w=group.pivot_table(index="geometry",columns="policy",values="gain_4x")
        assert len(w)==8
        for lhs in ("learn_two","learn_path"):
            for rhs in ("learn_first","physics_two","physics_first"):
                delta=100*(w[lhs]-w[rhs]).to_numpy()
                a,b=np.quantile(boot.choice(delta,(20000,len(delta))).mean(axis=1),[.025,.975])
                result.append(dict(phase=phase,trained=lhs,baseline=rhs,difference_pp=delta.mean(),
                                   low_pp=a,high_pp=b,wins=int((delta>1e-7).sum()),
                                   losses=int((delta<-1e-7).sum()),ties=int((abs(delta)<=1e-7).sum())))
    paired=pd.DataFrame(result)
    paired.to_csv(path("paired"+(tag or suffix)),index=False)
    print(paired[paired.phase.eq("both")].round(5).to_string(index=False))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices=("freeze","one","two","four","four_refined"))
    cli.add_argument("--bank-suffix",default="")
    cli.add_argument("--train-suffix",default="")
    cli.add_argument("--tag",default="")
    a=cli.parse_args()
    actions={"freeze":lambda:freeze(a.tag,a.bank_suffix,a.train_suffix),
             "one":lambda:evaluate(1,a.tag,a.bank_suffix),
             "two":lambda:evaluate(2,a.tag,a.bank_suffix),
             "four":lambda:audit_four(a.bank_suffix,a.tag),
             "four_refined":lambda:audit_four("_refined")}
    actions[a.stage]()

