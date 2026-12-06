"""Sequential choice between Ritz enrichment and an exact spectral solve."""
import argparse

import numpy as np
import pandas as pd

from buckling_service_policy import model_fit
from buckling_single_rail import children, decode, encode
from buckling_spectral_budget import CAP, CONFIG, FIRST, MASKS, PREVIEWS, REF, TEST, TRAIN, path
from buckling_spectral_budget_policy import AUR, distribution, index, pool_truth


TOL=.0015
REFINE_COST=.15
METHODS=("enrich_all","exact_only","model_greedy","learn_immediate","learn_two_step")


def frames(n):
    return [pd.read_csv(path(f"{n}_{h}_projections")).set_index("state").loc[list(PREVIEWS)] for h in MASKS]


def numeric(n):
    a=frames(n)
    c=CONFIG[n]
    def columns(field):
        return np.column_stack([x[field].to_numpy() for x in a])
    K=columns("compliance")/columns("compliance")[0]
    L=columns("lateral_c")/columns("lateral_c")[0]
    roots=columns("root_load")[0]
    old=columns("ritz_old")/roots
    rich=columns("ritz")/roots
    old_q=columns("residual_old")
    rich_q=columns("residual")
    design=[c.length,c.lower_height,c.upper_height,c.link_width,c.link_position,c.bias,
            c.reserve_lower,c.reserve_x_lower,c.reserve_x_upper,c.tag=="Shore95"]
    feat=[]
    for i,s in enumerate(PREVIEWS):
        for h in range(2):
            row=np.r_[design,decode(s),h,np.minimum(old[i],10.),np.minimum(old_q[i],10.),
                      K[i],np.log(L[i]),*[columns(f"c0{j}")[i,h] for j in range(4)]]
            feat.append(row)
    x=np.asarray(feat).reshape(len(PREVIEWS),2,-1)
    return x,old,rich,rich_q,K


def fit_model():
    cheap,rich,y_rich,y_cheap,y_exact=[],[],[],[],[]
    for n in TRAIN:
        x,a,b,r,_=numeric(n)
        truth=pool_truth(n)
        for i,h in np.ndindex(a.shape):
            cheap.append(x[i,h])
            rich.append(np.r_[x[i,h],np.minimum(b[i,h],10.),min(r[i,h],10.)])
            y_rich.append(np.log(min(a[i,h],10.)/min(b[i,h],10.)))
            y_cheap.append(np.log(min(a[i,h],10.)/truth[i,h]))
            y_exact.append(np.log(min(b[i,h],10.)/truth[i,h]))
    return model_fit(cheap,y_rich), model_fit(cheap,y_cheap), model_fit(rich,y_exact)


class Context:
    def __init__(self,n,models,forced=None):
        self.n=n
        self.models=models
        x,old,rich,rich_q,ratio=numeric(n)
        self.all_old=old
        self.all_ok=ratio<=CAP*(1.+1.e-10)
        self.pred_cheap=self.predict_field(models[1],x,old)
        self.first=forced if forced is not None else self.common_first()
        rows=[index()[self.first],*[index()[encode(k)] for k in children(decode(self.first))]]
        self.codes=np.array(PREVIEWS)[rows]
        self.x=x[rows]
        self.old=old[rows]
        self.rich_truth=rich[rows]
        self.rich_features=rich_q[rows]
        self.exact_truth=pool_truth(n)[rows]
        self.ok=self.all_ok[rows]
        self.pred_rich=self.predict_field(models[0],self.x,self.old)
        self.pred_exact=self.pred_cheap[rows]
        _,self.law=distribution(n,self.first)
        self.allowed=self.allowed_choices(self.ok,self.law)
        self.k=len(rows)
        assert self.ok[0].all()

    @staticmethod
    def predict_field(model,x,upper):
        factor=np.exp(-np.maximum(model.predict(x.reshape(np.prod(x.shape[:2]),x.shape[2])),0.))
        return np.minimum(upper,np.minimum(upper,10.)*factor.reshape(upper.shape))

    @staticmethod
    def allowed_choices(ok,law):
        q=law.sum(axis=0)
        post=np.divide(law,q,out=np.full_like(law,.5),where=q>0.)
        return (~ok)@post<=AUR+1.e-10

    def common_first(self):
        value=-np.inf
        first=REF
        for s in FIRST:
            i=index()[s]
            if not self.all_ok[i].all():
                continue
            opts=[i,*[index()[encode(x)] for x in children(decode(s))]]
            ok=self.all_ok[opts]
            _,L=distribution(self.n,s)
            risk=self.allowed_choices(ok,L)
            gain=np.where(ok,self.pred_cheap[opts]-1.,0.)@L
            z=np.where(risk,gain,-np.inf).max(axis=0).sum()
            if z>value+1.e-12:
                first=s
                value=z
        return first

    def state(self):
        stage=np.where(self.ok,0,2)
        stage[0]=2
        cur=np.where(self.ok,self.old,1.)
        cur[0]=self.exact_truth[0]
        return stage,cur

    def estimates(self,stage,values):
        pred=self.pred_exact.copy()
        applied=stage==1
        if applied.any():
            z=np.column_stack((self.x[applied],np.minimum(values[applied],10.),
                               self.rich_features[applied]))
            pred[applied]=np.minimum(values[applied],np.minimum(values[applied],10.)*
                                    np.exp(-np.maximum(0.,self.models[2].predict(z))))
        predicted_rich=np.minimum(values,self.pred_rich)
        return predicted_rich,np.minimum(values,pred)

    def payoff(self,values):
        table=np.where(self.ok,values-1.,0.)
        if np.isfinite(table).all():
            a=table@self.law
        else:
            a=np.multiply(table[:,:,None],self.law[None,:,:],where=self.law[None,:,:]>0.,
                          out=np.zeros((self.k,2,self.law.shape[1]))).sum(axis=1)
        return np.where(self.allowed,a,-np.inf)

    def limits(self,stage,values):
        table=self.payoff(values)
        lower=np.where((stage==2).all(axis=1)[:,None],table,-np.inf)
        return table,lower

    def change(self,stage,values,action,truth):
        i,h,op=action
        assert stage[i,h]<op
        s=stage.copy()
        v=values.copy()
        if truth:
            v[i,h]=self.rich_truth[i,h] if op==1 else self.exact_truth[i,h]
        else:
            v[i,h]=self.estimates(stage,values)[0 if op==1 else 1][i,h]
        s[i,h]=op
        return s,v

    @staticmethod
    def cost(op):
        return REFINE_COST if op==1 else 1.

    def features(self,stage,values):
        upper,lower=self.limits(stage,values)
        v=lower.max(axis=0)
        u=upper.max(axis=0)
        gap=float((u-v).sum())
        potential=np.maximum(upper-v,0.).sum(axis=1)
        keys=[(i,h,k) for (i,h) in zip(*np.where((stage<2)&(potential[:,None]>1.e-10)))
              for k in (1,2) if k>stage[i,h]]
        rich,exact=self.estimates(stage,values)
        feats=[]
        for i,h,op in keys:
            prev=float(np.clip(values[i,h],0.,20.))
            pred=rich[i,h] if op==1 else exact[i,h]
            seen=stage[i,h]==1
            sibling=stage[i,1-h]
            proposal=values[i].copy()
            proposal[h]=pred
            seq=stage[i].copy()
            seq[h]=op
            bins=np.where(self.allowed[i],np.where(self.ok[i],proposal-1.,0.)@self.law,-np.inf)
            u1=upper.copy()
            u1[i]=bins
            lo=lower.copy()
            if (seq==2).all():
                lo[i]=bins
            new_gap=float((u1.max(axis=0)-lo.max(axis=0)).sum())
            one=max(0.,gap-max(0.,new_gap))/self.cost(op)
            pre=float(np.clip(potential[i],0.,20.))
            f=np.r_[self.x[i,h],decode(self.first),stage[i],op,gap if np.isfinite(gap) else 20.,
                    prev,pred,pre,one,v.sum(),lower[i].max() if np.isfinite(lower[i]).any() else -1.,
                    self.rich_features[i,h] if seen else 0.,seq[1-h],sibling,
                    (stage==0).sum(),(stage==1).sum(),(stage==2).sum()]
            feats.append((f,one,pre/self.cost(op)))
        return keys,feats,gap

    def gap(self,s,v):
        a,b=self.limits(s,v)
        return float((a.max(axis=0)-b.max(axis=0)).sum())


def pick(key,feats,method,model=None):
    if method=="model_greedy":
        return max(range(len(key)),key=lambda j:(feats[j][1],feats[j][2],-j))
    if method=="exact_only":
        opts=[j for j,x in enumerate(key) if x[2]==2]
        return max(opts,key=lambda j:(feats[j][2],feats[j][1],-j))
    if method=="enrich_all":
        opts=[i for i,a in enumerate(key) if a[2]==1]
        return max(opts,key=lambda j:(feats[j][2],-j)) if opts else pick(key,feats,"model_greedy")
    score=model.predict([f[0] for f in feats])
    return max(range(len(key)),key=lambda j:(score[j],feats[j][1],feats[j][2],-j))


def fit_policy(model):
    x,labels=[],[]
    teacher_steps=[]
    for n in TRAIN:
        t=Context(n,model)
        supports=[t.first]
        # Second route supplies observations around a different safe material exchange.
        for s in FIRST:
            if s not in supports and t.all_ok[index()[s]].all():
                supports.append(s)
                break
        for first in supports:
            t=Context(n,model,first)
            for baseline in ("model_greedy","exact_only","enrich_all"):
                stage,values=t.state()
                steps=0
                for _ in range(14):
                    key,f,gap=t.features(stage,values)
                    if gap<=TOL or not key:
                        break
                    targets=[]
                    for action,ft in zip(key,f):
                        s,v=t.change(stage,values,action,True)
                        g=t.gap(s,v)
                        cost=t.cost(action[2])
                        y=max(0.,gap-g)/cost
                        choices,new,_=t.features(s,v)
                        future=y
                        if g>TOL and choices:
                            shortlist=np.argsort([-(kl[1]+1.e-4*kl[2]) for kl in new])[:5]
                            for j in shortlist:
                                a=choices[j]
                                s2,v2=t.change(s,v,a,True)
                                v_after=t.gap(s2,v2)
                                future=max(future,(gap-v_after)/(cost+t.cost(a[2])))
                        targets.append((y,future))
                        x.append(ft[0])
                    labels.extend(targets)
                    j=pick(key,f,baseline)
                    stage,values=t.change(stage,values,key[j],True)
                    steps+=1
                teacher_steps.append(dict(case=n,first=first,teacher=baseline,steps=steps))
    data=np.asarray(x)
    targets=np.asarray(labels)
    assert np.isfinite(data).all() and np.isfinite(targets).all()
    out=pd.DataFrame(teacher_steps)
    out.to_csv(path("tier_training_paths"),index=False)
    print("tier labels",len(data),"rollouts",len(out),flush=True)
    return [model_fit(data,labels) for labels in targets.T]


def run():
    models=fit_model()
    m1,m2=fit_policy(models)
    logs,output,plans=[],[],[]
    for n in TEST:
        t=Context(n,models)
        for label in METHODS:
            stage,values=t.state()
            own=[]
            for i in range(44):
                actions,features,gap=t.features(stage,values)
                if gap<=TOL or not actions:
                    break
                learner=m1 if label=="learn_immediate" else m2
                action=actions[pick(actions,features,label,learner)]
                row,h,stage_type=action
                assert (row,h,stage_type) not in own
                own.append(action)
                stage,values=t.change(stage,values,action,True)
                logs.append(dict(case=n,method=label,step=i+1,state=t.codes[row],h=MASKS[h],
                                 fidelity=stage_type,gap_before=gap,gap_after=t.gap(stage,values)))
            a,b=t.limits(stage,values)
            selected=t.codes[b.argmax(axis=0)]
            _,law=distribution(n,t.first)
            edges,_=distribution(n,t.first)
            for j,terminal in enumerate(selected):
                plans.append(dict(case=n,method=label,first=t.first,terminal=terminal,bin=j,
                                  lo=edges[j],hi=edges[j+1]))
            n_rich=sum(e[-1]==1 for e in own)
            n_exact=len(own)-n_rich
            output.append(dict(case=n,method=label,first=t.first,refine=n_rich,exact=n_exact,
                               cost=n_exact+REFINE_COST*n_rich,gap=t.gap(stage,values),lower=b.max(axis=0).sum()))
    y=pd.DataFrame(output)
    y.to_csv(path("tier_costs_2x"),index=False)
    pd.DataFrame(logs).to_csv(path("tier_actions"),index=False)
    pd.DataFrame(plans).to_csv(path("tier_frozen_bins"),index=False)
    print(y.groupby("method")[["refine","exact","cost","gap","lower"]].mean().round(6),flush=True)


if __name__=="__main__":
    run()