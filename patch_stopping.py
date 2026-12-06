"""Learn when to stop fine-grid verification of a guarded material topology."""
from pathlib import Path

import numpy as np
import pandas as pd

from multiload_value import fit
from patch_verification import approximate,baseline_pick,loss,make_menus,remaining,static_model,updated
from strain_ablation import grouped_interval
from strain_exchange import CAP,FEASIBILITY_TOL,ID


HORIZON=6
COSTS=(.0005,.002,.006)
MARGINS=(0.,.25,.5,1.,1.5,2.)
METHODS=("monitored_three","six_checks","physics_stop","fitted_immediate","fitted_return","oracle_stop")


def forecasts(menus):
    groups=sorted({(m.family,m.material) for m in menus})
    for fold in range(3):
        omitted={key for j,key in enumerate(groups) if j%3==fold}
        models=static_model([m for m in menus if (m.family,m.material) not in omitted])
        for m in menus:
            if (m.family,m.material) in omitted:
                m.head=approximate(m,models)


class Verifications:
    def __init__(self,menu):
        self.m=menu
        self.history=[]
        self.bests=[]
        self.predicteds=[]
        self.x=[]
        history=(menu.first,)
        while True:
            self.history.append(history)
            observed=np.vstack((menu.zero,menu.f[list(history)]))
            best=observed[loss(observed).argmin()]
            self.bests.append(best)
            left=remaining(menu,history)
            pred=updated(menu,history)[left]
            self.predicteds.append(pred)
            if len(pred):
                pred_loss=loss(pred)
                first=pred[pred_loss.argmin()]
                top=np.sort(pred_loss)[:3]
                top=np.pad(top,(0,3-len(top)),mode="edge")
                near=abs(np.max(pred[:,2:],axis=1)-1)
                extra=np.r_[first,top,pred.std(axis=0),near.min(),near.mean(),
                            (pred[:,2:].max(axis=1)<=CAP+FEASIBILITY_TOL).mean()]
            else:
                extra=np.r_[best,np.repeat(loss(best),3),np.zeros(4),0.,0.,0.]
            verification=menu.f[history[-1]]-menu.head[history[-1]]
            self.x.append(np.r_[best,menu.zero,menu.c0,verification,extra,len(history),len(left),
                                menu.features[menu.first,-6:]])
            if len(history)==HORIZON or not len(left):
                break
            history+=(baseline_pick(menu,history),)
        self.bests=np.stack(self.bests)
        self.final=loss(self.bests)
        self.safe=self.bests[:,2:].max(axis=1)<=CAP+FEASIBILITY_TOL
        self.x=np.stack(self.x)
        assert (np.diff(self.final)<=1e-12).all()

    def labels(self,cost):
        items=[]
        for i in range(len(self.final)-1):
            if not self.safe[i]:
                continue
            after=self.final[i+1:]+cost*np.arange(1,len(self.final)-i)
            items.append((np.r_[self.x[i],cost],self.final[i]-after[0],self.final[i]-after.min()))
        return items

    def stop(self,name,cost,sigma,beta,predictors):
        if name=="six_checks":
            return len(self.final)-1
        if name=="oracle_stop":
            costs=self.final+cost*np.arange(1,len(self.final)+1)
            allowed=self.safe.copy()
            allowed[-1]=True
            return int(np.where(allowed,costs,np.inf).argmin())
        if name.startswith("fitted"):
            x=np.c_[self.x,np.full(len(self.x),cost)]
            estimates=predictors[0 if name=="fitted_immediate" else 1].predict(x)
        for i in range(len(self.final)-1):
            if not self.safe[i]:
                continue
            if name=="monitored_three":
                keep=i>=2
            elif name=="physics_stop":
                optimistic=loss(np.maximum(0.,self.predicteds[i]-beta*sigma))
                keep=optimistic.min()>=self.final[i]-cost
            else:
                keep=estimates[i]<=0.
            if keep:
                return i
        return len(self.final)-1


def fit_action_values(paths):
    labels=[row for p in paths for cost in COSTS for row in p.labels(cost)]
    x,short,long=zip(*labels)
    x=np.stack(x)
    print("training stopping states",len(x),"paths",len(paths))
    return fit(x,np.asarray(short)),fit(x,np.asarray(long))


def physics_margin(paths,sigma,cost):
    def objective(beta):
        return np.mean([p.final[i]+cost*(i+1)
                        for p in paths for i in [p.stop("physics_stop",cost,sigma,beta,None)]])
    return min(MARGINS,key=objective)


def evaluate(menus,static,sigma,betas,predictors):
    rows=[]
    for m in menus:
        m.head=approximate(m,static)
        path=Verifications(m)
        for cost,beta in zip(COSTS,betas):
            for method in METHODS:
                i=path.stop(method,cost,sigma,beta,predictors)
                g,r=path.bests[i,:2].max(),path.bests[i,2:].max()
                rows.append(dict(**m.id,method=method,cost=cost,checks=i+1,
                                 loss=path.final[i],penalized_loss=path.final[i]+cost*(i+1),
                                 G=g,R=r,violated=r>1+FEASIBILITY_TOL,
                                 stopped_before_cap=i<len(path.final)-1))
    return pd.DataFrame(rows)


def summarize(out):
    print(out.groupby(["cost","method"])[["checks","violated","G","R","penalized_loss"]].mean().round(6).to_string())
    for cost,table in out.groupby("cost"):
        fields=["checks","violated","G","penalized_loss"]
        p=table.pivot(index=[*ID,"scenario"],columns="method",values=fields)
        for baseline in ("physics_stop","fitted_immediate","monitored_three"):
            gain=(p.penalized_loss[baseline]-p.penalized_loss.fitted_return).groupby(level=ID).mean()
            print(cost,baseline,"-> fitted return",gain.mean(),grouped_interval(gain),
                  "checks saved",(p.checks[baseline]-p.checks.fitted_return).mean())


def main():
    root=Path("results")
    menus=make_menus(root,"train",2)
    forecasts(menus)
    sigma=np.std(np.vstack([m.f-m.head for m in menus]),axis=0)
    train=[Verifications(m) for m in menus]
    betas=[physics_margin(train,sigma,cost) for cost in COSTS]
    print("train-only optimized physical optimism",list(zip(COSTS,betas)),"residual sigma",sigma)
    predictors=fit_action_values(train)
    static=static_model(menus)
    for mesh in (2,4):
        out=evaluate(make_menus(root,"external",mesh),static,sigma,betas,predictors)
        out.to_csv(root/f"patch_stopping_{mesh}x.csv",index=False)
        print("mesh",mesh)
        summarize(out)


if __name__=="__main__":
    main()

