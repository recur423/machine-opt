"""Compare precommitted and observed-scenario decisions on identical endpoint banks."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from credit_control import FRESH_SHAPES,MATERIALS_FRESH
from multiload_value import fit
from patch_uncertainty import choose_multi,choose_single,key_order,strict_order
from strain_ablation import grouped_interval
from strain_exchange import CAP,EXTERNAL_SHAPE,FEASIBILITY_TOL,ID


def costs(g,r):
    failed,excess,c=key_order(g,r)
    return 2.*failed+.5*np.tanh(excess)+.49*c/(1+c)


def parse_cells(value):
    return tuple(map(int,value.split())) if isinstance(value,str) and value else ()


def first_features(rows,n):
    exemplar=rows.iloc[0]
    family,material=exemplar.family,exemplar.material
    nx,ny=(FRESH_SHAPES if exemplar.split=="train" else EXTERNAL_SHAPE)[family]
    x,y=np.meshgrid(np.arange(nx),np.arange(ny))
    active=(x<nx//2)|(y>=ny//2) if family=="bracket" else np.ones(x.shape,dtype=bool)
    xy=np.c_[x[active]/nx,y[active]/ny]
    protected=xy[list(parse_cells(exemplar.protected))].mean(axis=0)
    (hard,_),(soft,nu)=MATERIALS_FRESH[material]
    patch_columns=["coarse_ga","coarse_gb","coarse_ra","coarse_rb",
                   "start_coarse_g","start_coarse_r","patch_scale"]
    fields=rows[patch_columns].to_numpy().reshape(len(rows)//n,-1)
    locations=[]
    for _,g in rows.groupby("first",sort=True):
        a,b=[parse_cells(g.iloc[0][f"stage1_{phase}"]) for phase in ("hard","soft")]
        if not a:
            locations.append([0.]*8)
            continue
        amp,drop=xy[list(a)].mean(axis=0),xy[list(b)].mean(axis=0)
        locations.append([len(a),*amp,*drop,np.linalg.norm(amp-protected),np.linalg.norm(drop-protected),
                          np.linalg.norm(amp-drop)])
    material_shape=np.array([np.log(hard/soft),nu,nx,ny])
    return np.c_[fields,locations,np.tile(material_shape,(len(rows)//n,1))]

def additive_root(current,origin,n,exactly_two):
    coarse=current[["coarse_ga","coarse_gb","coarse_ra","coarse_rb"]].to_numpy()
    coarse=coarse.reshape(len(current)//n,n,4)
    sites=[set(parse_cells(g.iloc[0].stage1_hard)+parse_cells(g.iloc[0].stage1_soft))
           for _,g in current.groupby("first",sort=True)]
    columns=["coarse_ga","coarse_gb","coarse_ra","coarse_rb"]
    start=origin[columns].to_numpy()
    additive=coarse[:,None,:,:]+coarse[None,:,:,:]-start[None,None,:,:]
    g,r=additive[...,:2].max(axis=-1).clip(min=0),additive[...,2:].max(axis=-1).clip(min=0)
    compatible=np.array([[a.isdisjoint(b) for b in sites] for a in sites])
    best_g,best_r=[],[]
    for i in range(len(sites)):
        options=np.flatnonzero(compatible[i])
        possible_g,possible_r=g[i,options],r[i,options]
        if exactly_two:
            # Undoing the first exchange is a budgeted second move.
            possible_g=np.vstack((possible_g,origin[["coarse_ga","coarse_gb"]].to_numpy().max(axis=1)))
            possible_r=np.vstack((possible_r,origin[["coarse_ra","coarse_rb"]].to_numpy().max(axis=1)))
        choices=[choose_single(possible_g[:,j],possible_r[:,j]) for j in range(n)]
        columns=np.arange(n)
        best_g.append(possible_g[choices,columns])
        best_r.append(possible_r[choices,columns])
    return choose_multi(np.stack(best_g),np.stack(best_r))

class Case:
    def __init__(self,rows,exactly_two=False):
        self.rows=rows.sort_values(["first","second","scenario"]).reset_index(drop=True)
        assert not rows.duplicated(["first","second","scenario"]).any()
        self.index=self.rows[["first","second"]].drop_duplicates().set_index(["first","second"]).index
        self.scenarios=np.sort(rows.scenario.unique())
        self.n=len(self.scenarios)
        self.endpoints=self.rows.groupby(["first","second"],sort=True).size().to_numpy()
        assert np.all(self.endpoints==self.n)
        self.exactly_two=exactly_two
        first=self.index.get_level_values("first")
        second=self.index.get_level_values("second")
        self.before=np.flatnonzero((second==0)&((first>0)|(not exactly_two)))
        active_endpoint=((first>0)&(second>0)) if exactly_two else np.ones(len(first),dtype=bool)
        self.blocks=[np.flatnonzero((first==first[k])&active_endpoint) for k in self.before]
        assert all(len(block)>0 for block in self.blocks)
        self.allowed=np.concatenate(self.blocks)
        self.g,self.r,self.cg,self.cr=[self.rows[key].to_numpy().reshape(-1,self.n)
                                      for key in ("fine_g","fine_r","coarse_g","coarse_r")]
        first_subset=[self.index[k][0] for k in self.before]
        self.current=self.rows[self.rows.second.eq(0)&self.rows["first"].isin(first_subset)].reset_index(drop=True)
        self.origin=self.rows[self.rows["first"].eq(0)&self.rows.second.eq(0)]
        self.coarse_adaptive=self.adaptive(self.cg,self.cr)
        self.fine_adaptive=self.adaptive(self.g,self.r)
        for k in ("stage1_hard","stage1_soft","stage2_hard","stage2_soft"):
            assert self.rows.groupby(["first","second"])[k].nunique(dropna=False).eq(1).all()
        for row in self.rows.drop_duplicates(["first","second"]).itertuples(index=False):
            guard=set(parse_cells(row.protected))
            for when in ("stage1","stage2"):
                a,b=[set(parse_cells(getattr(row,when+"_"+name))) for name in ("hard","soft")]
                assert len(a)==len(b) and len(a) in (0,2) and not (a&b or (a|b)&guard)
        np.testing.assert_allclose(self.g[0],self.current.start_fine_g.iloc[:self.n],rtol=1e-9)
        np.testing.assert_allclose(self.r[0],self.current.start_fine_r.iloc[:self.n],rtol=1e-9)

    def adaptive(self,g,r):
        return np.asarray([[members[choose_single(g[members,s],r[members,s])]
                            for s in range(self.n)] for members in self.blocks])

    def states(self):
        return first_features(self.current,self.n)

    def additive_first(self):
        return additive_root(self.current,self.origin,self.n,self.exactly_two)

    def action_paths(self,estimators):
        s=np.arange(self.n)
        true=self.allowed[choose_multi(self.g[self.allowed],self.r[self.allowed])]
        coarse=self.allowed[choose_multi(self.cg[self.allowed],self.cr[self.allowed])]
        flexible=choose_multi(self.g[self.fine_adaptive,s],self.r[self.fine_adaptive,s])
        coarse_flexible=choose_multi(self.cg[self.coarse_adaptive,s],self.cr[self.coarse_adaptive,s])
        greedy=choose_multi(self.cg[self.before],self.cr[self.before])
        adaptive=self.coarse_adaptive
        paths = {
            "fine_shared":np.full(self.n,true,dtype=int),
            "fine_adaptive":self.fine_adaptive[flexible],
            "fine_informed_before_first":np.array([self.allowed[choose_single(self.g[self.allowed,k],self.r[self.allowed,k])] for k in s]),
            "coarse_shared":np.full(self.n,coarse,dtype=int),
            "coarse_adaptive_search":adaptive[coarse_flexible],
            "coarse_immediate_then_adaptive":adaptive[greedy],
            "coarse_additive_then_adaptive":adaptive[self.additive_first()],
        }
        if estimators is not None:
            x=self.states()
            for label,model in zip(("fitted_immediate","fitted_recourse"),estimators):
                if isinstance(model,tuple):
                    probability,excess,compliance=(head.predict(x) for head in model)
                    violations=np.rint(self.n*np.clip(probability,0.,1.))
                    i=int(np.lexsort((compliance,excess,violations))[0])
                else:
                    i=int(model.predict(x).argmin())
                paths[label]=adaptive[i]
        return paths

    @staticmethod
    def same_or_better(a,b):
        for x,y in zip(a,b):
            if abs(x-y)>1e-9:
                return x<y
        return True

    def evaluate(self,estimators):
        outcomes=self.action_paths(estimators)
        cols=np.arange(self.n)
        shared=outcomes["fine_shared"]
        adaptive=outcomes["fine_adaptive"]
        informed=outcomes["fine_informed_before_first"]
        expected=lambda p:strict_order(self.g[p,cols],self.r[p,cols])
        assert self.same_or_better(expected(adaptive),expected(shared))
        assert self.same_or_better(expected(informed),expected(adaptive))
        traces,mean=[],[]
        root=self.rows.iloc[0]
        ids=dict(family=root.family,material=root.material,warm=root.warm,division=int(root.division))
        for name,plan in outcomes.items():
            traj=[]
            for k,p in enumerate(plan):
                a,b=self.index[p]
                traj.append(dict(**ids,method=name,first=a,second=b,scenario=k,
                                 fine_g=self.g[p,k],fine_r=self.r[p,k],
                                 feasible=self.r[p,k]<=CAP+FEASIBILITY_TOL))
            traces.extend(traj)
            failed,excess,compliance=expected(plan)
            mean.append(dict(**ids,method=name,violation_probability=float(failed),
                             mean_excess=float(excess),mean_compliance=float(compliance),
                             stage1_choices=len({j["first"] for j in traj}),
                             stage2_choices=len({j["second"] for j in traj}),
                             catalogued_first=len(self.before),catalogued_end=len(self.index)))
        return traces,mean

    def targets(self,lex=False):
        s=np.arange(self.n)
        g1,r1=self.g[self.before],self.r[self.before]
        g2,r2=self.g[self.coarse_adaptive,s],self.r[self.coarse_adaptive,s]
        if lex:
            return np.column_stack(strict_order(g1,r1)),np.column_stack(strict_order(g2,r2))
        return costs(g1,r1).mean(axis=1),costs(g2,r2).mean(axis=1)


def models(train,exactly_two=False,lex=False):
    cases=[Case(block,exactly_two) for _,block in train.groupby(ID,sort=False)]
    x=np.vstack([c.states() for c in cases])
    y1,y2=(np.concatenate(col) for col in zip(*(c.targets(lex) for c in cases)))
    print("learning labels",len(x),"training starts",len(cases))
    if lex:
        return tuple(tuple(fit(x,col) for col in y.T) for y in (y1,y2))
    return (fit(x,y1),fit(x,y2))


def summary(result):
    columns=["violation_probability","mean_excess","mean_compliance"]
    print(result.groupby("method")[columns].mean().round(5).to_string())
    r=result.pivot(index=ID,columns="method",values=columns)
    for ref,cand in (
        ("fine_shared","fine_adaptive"),
        ("coarse_shared","coarse_adaptive_search"),
        ("coarse_additive_then_adaptive","fitted_recourse"),
        ("fitted_immediate","fitted_recourse"),
    ):
        if (columns[0],cand) not in r:
            continue
        p=100*(r[columns[0]][ref]-r[columns[0]][cand])
        accept=(r[columns[0]][ref]==0)&(r[columns[0]][cand]==0)
        comp=100*(r[columns[2]][ref]-r[columns[2]][cand])
        print(ref,"->",cand,"feasibility pp",round(p.mean(),5),
              "CI",grouped_interval(p),"starts improving",sum(p>1e-6),"worsening",sum(p<-1e-6),
              "both fully feasible",int(accept.sum()),"compliance pp",
              round(comp[accept].mean(),5) if accept.any() else None)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--division",type=int,default=2)
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--spatial",action="store_true")
    p.add_argument("--two-patches",action="store_true")
    p.add_argument("--design-defect",action="store_true")
    p.add_argument("--wide",action="store_true")
    p.add_argument("--elastic-pads",action="store_true")
    p.add_argument("--learn",action="store_true")
    p.add_argument("--exactly-two",action="store_true")
    p.add_argument("--lex",action="store_true")
    args=p.parse_args()
    root=Path("results")
    mode="_defect" if args.design_defect else ("_twopatch" if args.two_patches else ("_spatial" if args.spatial else ""))
    if args.elastic_pads:
        mode="_pads"
    suffix=f"{args.division}x"+("_pilot" if args.pilot else "")+mode+("_wide" if args.wide else "")
    selected=pd.read_csv(root/f"patch_uncertainty_external_{suffix}.csv")
    estimators=models(pd.read_csv(root/f"patch_uncertainty_train_2x{mode}.csv"),args.exactly_two,args.lex) if args.learn else None
    suffix+= "_two" if args.exactly_two else ""
    suffix+= "_lex" if args.lex else ""
    traces,results=[],[]
    for _,raw in selected.groupby(ID,sort=False):
        a,b=Case(raw,args.exactly_two).evaluate(estimators)
        traces.extend(a)
        results.extend(b)
    results=pd.DataFrame(results)
    results.to_csv(root/f"patch_recourse_policy_{suffix}.csv",index=False)
    pd.DataFrame(traces).to_csv(root/f"patch_recourse_decisions_{suffix}.csv",index=False)
    summary(results)


if __name__=="__main__":
    main()

