"""Allocate a fixed number of fine-grid checks among alternative material layouts."""
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from credit_control import FRESH_SHAPES,MATERIALS_FRESH
from multiload_value import fit
from patch_recourse_policy import costs,parse_cells
from strain_ablation import grouped_interval
from strain_exchange import CAP,EXTERNAL_SHAPE,FEASIBILITY_TOL,ID


COARSE=("coarse_ga","coarse_gb","coarse_ra","coarse_rb")
FINE=("fine_ga","fine_gb","fine_ra","fine_rb")
BUDGET=3
METHODS=("coarse_rank","guard_margin","fitted_residual","adaptive_residual","fitted_one","fitted_return","oracle")


def loss(v):
    return costs(v[...,:2].max(axis=-1),v[...,2:].max(axis=-1))


def edits(row):
    a1,b1,a2,b2=(set(parse_cells(row[k])) for k in ("stage1_hard","stage1_soft","stage2_hard","stage2_soft"))
    assert not a1 & a2 and not b1 & b2 and not a1 & b1 and not a2 & b2
    add=tuple(sorted((a1-b2)|(a2-b1)))
    drop=tuple(sorted((b1-a2)|(b2-a1)))
    assert len(add)==len(drop)
    return add,drop


class Menu:
    def __init__(self,raw):
        self.id={k:raw[k].iloc[0] for k in [*ID,"scenario"]}
        self.family=self.id["family"]
        self.material=self.id["material"]
        baseline=raw[(raw["first"]==0)&(raw.second==0)].iloc[0]
        self.zero=baseline[list(FINE)].to_numpy(dtype=float)
        self.c0=baseline[list(COARSE)].to_numpy(dtype=float)
        nx,ny=(FRESH_SHAPES if baseline.split=="train" else EXTERNAL_SHAPE)[self.family]
        x,y=np.meshgrid(np.arange(nx),np.arange(ny))
        inside=(x<nx//2)|(y>=ny//2) if self.family=="bracket" else np.ones(x.shape,dtype=bool)
        xy=np.c_[x[inside]/nx,y[inside]/ny]
        guard=set(parse_cells(baseline.protected))
        center=xy[sorted(guard)].mean(axis=0)
        (hard,_),(soft,nu)=MATERIALS_FRESH[self.material]
        distinct={}
        for _,row in raw[(raw["first"]>0)&(raw.second>0)].iterrows():
            a,b=key=edits(row)
            assert not (set(a)|set(b))&guard
            if not a:
                np.testing.assert_allclose(row[list(FINE)].to_numpy(dtype=float),self.zero,rtol=1e-9)
                continue
            if key in distinct:
                np.testing.assert_allclose(row[list(FINE)].to_numpy(dtype=float),
                                           distinct[key][list(FINE)].to_numpy(dtype=float),rtol=1e-9)
            else:
                distinct[key]=row
        self.rows=pd.DataFrame(list(distinct.values()))
        assert len(self.rows)>0
        self.c=self.rows[list(COARSE)].to_numpy()
        self.f=self.rows[list(FINE)].to_numpy()
        self.y=loss(self.f)
        self.prior_y=float(loss(self.zero))
        self.first=int(loss(self.c).argmin())
        self.support=[]
        self.signatures=[]
        for a,b in distinct:
            amp,drop=xy[list(a)].mean(axis=0),xy[list(b)].mean(axis=0)
            self.support.append([len(a),*amp,*drop,np.linalg.norm(amp-center),np.linalg.norm(drop-center),
                                 np.linalg.norm(amp-drop)])
            self.signatures.append({*(n+1 for n in a),*(-n-1 for n in b)})
        full=np.tile(np.r_[self.c0,self.zero,baseline.pad_left,baseline.pad_right,np.log(hard/soft),nu,nx,ny],
                     (len(self.c),1))
        self.features=np.c_[self.c,np.asarray(self.support),full]
        self.reference=self.c+(self.zero-self.c0)
        overlap=np.array([[len(a&b)/len(a|b) for b in self.signatures] for a in self.signatures])
        distance=cdist(self.c[:,2:],self.c[:,2:],metric="cityblock")
        self.kernel=(.15+.85*overlap)*np.exp(-distance/.25)
        self.overlap=overlap
        self.head=None


def make_menus(root,kind,division):
    raw=pd.read_csv(root/f"patch_uncertainty_{kind}_{division}x_pads.csv")
    return [Menu(g) for _,g in raw.groupby([*ID,"scenario"],sort=False)]


def static_model(menus):
    x=np.vstack([m.features for m in menus])
    y=np.vstack([m.f-m.reference for m in menus])
    return tuple(fit(x,y[:,i]) for i in range(y.shape[1]))


def approximate(menu,predictors):
    x=menu.features
    return menu.reference+np.column_stack([p.predict(x) for p in predictors])


def updated(menu,history):
    tried=np.array(history,dtype=int)
    w=menu.kernel[:,tried]
    adjustment=w@(menu.f[tried]-menu.head[tried])/(.65+w.sum(axis=1,keepdims=True))
    return np.maximum(0,menu.head+adjustment)


def remaining(menu,history):
    return np.setdiff1d(np.arange(len(menu.c)),history,assume_unique=True)


def state(menu,history):
    head=updated(menu,history)
    values=np.vstack((menu.zero,menu.f[np.asarray(history)]))
    best=values[loss(values).argmin()]
    hits=menu.overlap[:,history].max(axis=1)
    n=len(head)
    total=np.tile(np.r_[best,BUDGET-len(history),n],(n,1))
    return np.c_[menu.features,menu.head,head,hits,total]


def baseline_pick(menu,history):
    options=remaining(menu,history)
    return int(options[loss(updated(menu,history))[options].argmin()])


def sampled_training(menus):
    groups=sorted({(m.family,m.material) for m in menus})
    for fold in range(3):
        held_out={key for j,key in enumerate(groups) if j%3==fold}
        included=[m for m in menus if (m.family,m.material) not in held_out]
        predictors=static_model(included)
        for m in menus:
            if (m.family,m.material) in held_out:
                m.head=approximate(m,predictors)
    x,left,right=[],[],[]
    rng=np.random.default_rng(801)
    for m in menus:
        assert m.head is not None
        parents={(m.first,), (int(loss(m.reference).argmin()),), (int(loss(m.head).argmin()),),
                 (int(rng.integers(len(m.c))),)}
        visited=set(parents)
        for p in parents:
            options=remaining(m,p)
            if len(options):
                visited.add(p+(baseline_pick(m,p),))
                visited.add(p+(int(rng.choice(options)),))
        for history in sorted(visited):
            options=remaining(m,history)
            if not len(options):
                continue
            x.append(state(m,history)[options])
            best=min([m.prior_y,*m.y[list(history)]])
            direct=np.minimum(best,m.y[options])
            terminal=direct.copy()
            for i,j in enumerate(options):
                passed=history+(int(j),)
                while len(passed)<BUDGET and len(remaining(m,passed)):
                    passed=passed+(baseline_pick(m,passed),)
                terminal[i]=min([best,*m.y[list(passed)]])
            left.append(best-direct)
            right.append(best-terminal)
    return np.vstack(x),np.concatenate(left),np.concatenate(right)


def follow(menu,method,guard,estimators,steps):
    history=[menu.first]
    physics=np.maximum(0,menu.reference+guard)
    while len(history)<steps:
        options=remaining(menu,history)
        if not len(options):
            break
        if method=="coarse_rank":
            rank=loss(menu.c)[options]
        elif method=="guard_margin":
            rank=loss(physics)[options]
        elif method=="fitted_residual":
            rank=loss(menu.head)[options]
        elif method=="adaptive_residual":
            rank=loss(updated(menu,history))[options]
        elif method=="oracle":
            rank=menu.y[options]
        else:
            x=state(menu,history)[options]
            q=estimators[0 if method=="fitted_one" else 1].predict(x)
            history.append(int(options[np.lexsort((loss(updated(menu,history))[options],-q))[0]]))
            continue
        history.append(int(options[rank.argmin()]))
    return history


def controlled_pairs(menus):
    out=[]
    for m in menus:
        err=(m.f-m.c)[:,2:]
        for i,j in combinations(range(len(m.c)),2):
            delta=np.abs(err[i]-err[j]).mean()
            out.append(dict(**m.id,overlap=m.overlap[i,j],strain_residual_difference=delta))
    return pd.DataFrame(out)


def evaluate(menus,predictors,guard,estimators):
    results,checks=[],[]
    for menu in menus:
        menu.head=approximate(menu,predictors)
        for name in METHODS:
            history=follow(menu,name,guard,estimators,BUDGET)
            data=np.vstack((menu.zero,menu.f[history]))
            retained=int(loss(data).argmin())
            for i,v in enumerate(history,1):
                endpoint=menu.rows.iloc[v]
                checks.append(dict(**menu.id,method=name,verification=i,first=endpoint["first"],
                                   second=endpoint.second,fine_g=menu.f[v,:2].max(),fine_r=menu.f[v,2:].max()))
            result=data[retained]
            results.append(dict(**menu.id,method=name,verifications=len(history),candidates=len(menu.c),
                                fine_g=result[:2].max(),fine_r=result[2:].max(),
                                violated=result[2:].max()>CAP+FEASIBILITY_TOL,signed_excess=max(0.,result[2:].max()-CAP),
                                loss=float(loss(result)),changed=retained>0))
    return pd.DataFrame(results),pd.DataFrame(checks)


def summary(result):
    scores=["violated","signed_excess","fine_g","loss","verifications"]
    print(result.groupby("method")[scores].mean().round(6).to_string())
    n=result.groupby([*ID,"scenario"]).verifications.nunique()
    assert n.eq(1).all()
    d=result.pivot(index=[*ID,"scenario"],columns="method",values=scores)
    for m in ("coarse_rank","guard_margin","fitted_residual","adaptive_residual","fitted_one"):
        loss_gain=(d.loss[m]-d.loss.fitted_return).groupby(level=ID).mean()
        g_gain=100*(d.fine_g[m]-d.fine_g.fitted_return).groupby(level=ID).mean()
        fail_gain=100*(d.violated[m].astype(float)-d.violated.fitted_return.astype(float)).groupby(level=ID).mean()
        print(m,"-> fitted_return loss",loss_gain.mean(),grouped_interval(loss_gain),
              "G reduction pp",g_gain.mean(),grouped_interval(g_gain),
              "failure reduction pp",fail_gain.mean(),grouped_interval(fail_gain))


def main():
    root=Path("results")
    menus=make_menus(root,"train",2)
    predictors=static_model(menus)
    pool=np.vstack([(m.f-m.reference)[:,2:] for m in menus])
    margins=np.r_[0.,0.,np.maximum(0.,np.quantile(pool,.75,axis=0))]
    x,y,z=sampled_training(menus)
    print("training labels",len(x),"inventory",sum(len(m.c) for m in menus),"guard",margins)
    estimators=(fit(x,y),fit(x,z))
    for division in (2,4):
        all_menus=make_menus(root,"external",division)
        result,trace=evaluate(all_menus,predictors,margins,estimators)
        result.to_csv(root/f"patch_verification_{division}x.csv",index=False)
        trace.to_csv(root/f"patch_verification_steps_{division}x.csv",index=False)
        controlled=controlled_pairs(all_menus)
        controlled.to_csv(root/f"patch_verification_pairs_{division}x.csv",index=False)
        print("mesh",division,"unique candidates",sum(len(m.c) for m in all_menus))
        summary(result)
        print(controlled.assign(group=pd.cut(controlled.overlap,[-.01,0.,.50,.80,1.]))
              .groupby("group",observed=True).strain_residual_difference.agg(["size","mean"]).to_string())


if __name__=="__main__":
    main()

