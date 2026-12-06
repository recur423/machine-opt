"""Multi-step allocation of robust fine-mesh checks over layouts and elastic supports."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import ExtraTreesRegressor

from credit_control import FRESH_SHAPES, MATERIALS_FRESH
from patch_joint_guard_cohort import CASES, path as fresh_path
from patch_verification import edits, parse_cells
from strain_exchange import EXTERNAL_SHAPE, FEASIBILITY_TOL, ID


ROOT=Path("results")
CAP=1.02
BUDGETS=(6,9,12)
MAIN=9
WIDTH=8
METHODS=("ordered","score_static","score_updated","nominal_first","learn_completion","learn_horizon","learn_advantage")
OVERRIDE_MARGIN=.003
COARSE=("coarse_ga","coarse_gb","coarse_ra","coarse_rb")
FINE=("fine_ga","fine_gb","fine_ra","fine_rb")


def path(tag):
    return ROOT/f"patch_joint_guard_{tag}.csv"


def gains(data):
    g=data[...,:2].max(axis=(-1,-2))
    r=data[...,2:].max(axis=(-1,-2))
    return np.where(r<=CAP+FEASIBILITY_TOL,np.maximum(0.,1-g),0.)


class Menu:
    def __init__(self, raw, *, archived, selected=None):
        example=raw.iloc[0]
        self.family=example.family
        self.material=example.material
        self.warm=int(example.warm)
        self.geometry=example.get("geometry",f"{self.family}|{self.warm}")
        self.case=example.get("case",f"{self.geometry}|{self.material}")
        shape=(FRESH_SHAPES if archived=="train" else EXTERNAL_SHAPE)[self.family]
        nx,ny=int(example.get("nx",shape[0])),int(example.get("ny",shape[1]))
        on=raw[raw["first"].eq(0)&raw.second.eq(0)].sort_values("scenario")
        assert on.scenario.tolist()==[0,1,2]
        reference_c=on[list(COARSE)].to_numpy()
        reference_f=on[list(FINE)].to_numpy()
        self.pads=on[["pad_left","pad_right"]].to_numpy(dtype=float)
        hard,soft=MATERIALS_FRESH[self.material]
        self.context=np.r_[np.log(hard[0]/soft[0]),soft[1],nx,ny,np.log(reference_f[0,:2]/reference_f[0,0])]
        guard=set(parse_cells(example.protected))
        centre=np.asarray([np.mean([i%nx for i in guard]),np.mean([i//nx for i in guard])])/np.array([nx,ny])
        bank={}
        for ids, group in raw.groupby(["first","second"],sort=True):
            a,b=edits(group.iloc[0])
            assert len(a)==len(b) and not (set(a)|set(b))&guard
            sorted_group=group.sort_values("scenario")
            assert sorted_group.scenario.tolist()==[0,1,2]
            coarse=sorted_group[list(COARSE)].to_numpy()/reference_c
            fine=sorted_group[list(FINE)].to_numpy()/reference_f
            if not a:
                np.testing.assert_allclose(coarse,1,atol=1e-8)
                np.testing.assert_allclose(fine,1,atol=1e-8)
                continue
            net=(a,b)
            if net in bank:
                np.testing.assert_allclose(fine,bank[net][2],atol=1e-8)
                continue
            bank[net]=(ids,coarse,fine)
        response=list(bank.values())
        keys=list(bank)
        coarse=np.stack([v[1] for v in response])
        fine=np.stack([v[2] for v in response])
        self.full_bound=np.nan if selected is not None and example.division==4 else gains(fine).max()
        worst_g=coarse[...,:2].max(axis=(1,2))
        worst_r=coarse[...,2:].max(axis=(1,2))
        unfit=np.sum(coarse[...,2:].max(axis=2)>CAP+FEASIBILITY_TOL,axis=1)
        excess=np.maximum(worst_r-CAP,0.)
        strict=np.lexsort((worst_g,excess,unfit))
        softer=np.argsort(worst_g+.4*excess,kind="stable")
        if selected is None:
            pick=list(dict.fromkeys(np.r_[strict[:WIDTH],softer[:WIDTH]]))
        else:
            index={v[0]:i for i,v in enumerate(response)}
            pick=[index[p] for p in selected]
        assert len(pick)>1
        self.ids=[response[i][0] for i in pick]
        self.c,self.f=coarse[pick],fine[pick]
        self.truth=gains(self.f)
        signatures=[]
        geometry=[]
        for i in pick:
            a,b=keys[i]
            xy=lambda group:np.asarray([np.mean([v%nx for v in group]),
                                        np.mean([v//nx for v in group])])/np.array([nx,ny])
            hard_at,soft_at=xy(a),xy(b)
            geometry.append(np.r_[len(a),hard_at,soft_at,np.linalg.norm(hard_at-centre),
                                  np.linalg.norm(soft_at-centre),np.linalg.norm(hard_at-soft_at)])
            signatures.append({*(z+1 for z in a),*(-z-1 for z in b)})
        self.geo=np.asarray(geometry)
        overlap=np.asarray([[len(a&b)/len(a|b) for b in signatures] for a in signatures])
        support=np.ones((3,3))*.25+np.eye(3)*.75
        strain=self.c[...,2:].max(axis=-1).flatten()
        diff=abs(strain[:,None]-strain[None,:])
        self.kernel=np.kron(.1+.9*overlap,support)*np.exp(-diff/.10)
        self.coeff=np.lexsort((worst_g[pick],excess[pick],unfit[pick]))
        self.n=len(pick)


def archive(kind, division):
    raw=pd.read_csv(ROOT/f"patch_uncertainty_{kind}_{division}x_pads.csv")
    return [Menu(g,archived=kind) for _,g in raw.groupby(ID,sort=False)]


def fresh(division, manifests=None):
    menus=[]
    for case in CASES:
        data=pd.read_csv(fresh_path(case,division))
        selected=None if manifests is None else list(manifests[manifests.case.eq(case)&manifests["rank"].ge(0)]
                              .sort_values("rank")[["first","second"]].itertuples(index=False,name=None))
        menus.append(Menu(data,archived="fresh",selected=selected))
    return menus


class State:
    def __init__(self, menu, history):
        self.menu=menu
        self.history=history
        obs=np.zeros((menu.n,3),dtype=bool)
        for row,col in history:
            obs[row,col]=True
        self.obs=obs
        values=np.zeros_like(menu.c)
        values[obs]=menu.f[obs]
        self.values=values
        known_r=np.where(obs,values[...,2:].max(axis=2),0.)
        self.failed=known_r.max(axis=1)>CAP+FEASIBILITY_TOL
        self.missing=(~obs).sum(axis=1)
        self.available=[tuple(x) for x in np.argwhere((~obs)&(~self.failed[:,None]))]
        achieved=np.where(self.missing==0,gains(values),0.)
        self.best=float(achieved.max())
        self.best_i=int(achieved.argmax()) if self.best>0 else -1
        flat=obs.ravel()
        c=menu.c.reshape(-1,4)
        f=values.reshape(-1,4)
        w=menu.kernel[:,flat]
        corr=w@(f[flat]-c[flat])/(1+w.sum(axis=1,keepdims=True))
        self.pred=np.maximum(0,c.reshape(-1,4)+corr).reshape(menu.c.shape)
        self.candidate_rate,self.candidate_r,self.candidate_g=self.rates(self.pred)

    def rates(self, forecast):
        adjusted=np.where(self.obs[...,None],self.values,forecast)
        r=adjusted[...,2:].max(axis=2)
        g=adjusted[...,:2].max(axis=2).max(axis=1)
        p=np.where(self.obs,1.,expit((CAP-r)/.04)).prod(axis=1)
        expected=np.maximum(0.,1-self.best-g)*p/np.maximum(self.missing,1)
        return expected,r,g

    def mechanical(self, method):
        if method=="ordered":
            first=next(i for i in self.menu.coeff if not self.failed[i] and self.missing[i])
            return max((a for a in self.available if a[0]==first),key=lambda a: self.menu.c[a][2:].max())
        expected,r,g=self.rates(self.menu.c) if method=="score_static" else (
            self.candidate_rate,self.candidate_r,self.candidate_g)
        return max(self.available,key=lambda a:(expected[a[0]],-max(0.,r[a[0]].max()-CAP),
                                                -g[a[0]],-a[1] if method=="nominal_first" else r[a],-a[0],-a[1]))

    def features(self, actions, budget):
        m=self.menu
        corrected=np.where(self.obs[...,None],self.values,self.pred)
        result=[]
        for i,j in actions:
            result.append(np.r_[m.context,m.geo[i],m.c[i].ravel(),corrected[i].ravel(),self.obs[i],
                                m.pads[j],j,self.missing[i],self.best,budget-len(self.history),
                                self.candidate_rate[i],self.candidate_r[i,j],self.candidate_g[i],
                                self.failed.sum(),self.obs.sum()])
        return result


def completed(menu, history, budget):
    h=history
    while len(h)<budget:
        state=State(menu,h)
        if not state.available:
            break
        h=(*h,state.mechanical("score_updated"))
    return State(menu,h).best


def train(menus):
    rng=np.random.default_rng(540)
    x,y0,y1,y2,counts=[],[],[],[],[]
    for m in menus:
        size_before=len(x)
        for budget in BUDGETS:
            for kind in ("ordered","score_updated","random"):
                history=()
                for k in range(budget):
                    state=State(m,history)
                    if not state.available:
                        break
                    leading=state.mechanical("score_updated")
                    if k in (0,2,4,budget-2,budget-1):
                        index=rng.choice(len(state.available),size=min(7,len(state.available)),replace=False)
                        options=list(dict.fromkeys([leading,*(state.available[i] for i in index)]))
                        reference=completed(m,history,budget)
                        for a in options:
                            y0.append(max(0,m.truth[a[0]]-state.best)/state.missing[a[0]])
                            terminal=completed(m,(*history,a),budget)
                            y1.append(terminal-state.best)
                            y2.append(terminal-reference)
                        x.extend(state.features(options,budget))
                    chosen=(state.available[int(rng.integers(len(state.available)))] if kind=="random"
                            else state.mechanical(kind))
                    history=(*history,chosen)
        counts.append(dict(case=m.case,labels=len(x)-size_before))
    labels=len(x)
    assert labels==len(y0)==len(y1)==len(y2) and min(y1)>-1e-12
    print('label alternatives above margin',int((np.asarray(y2)>OVERRIDE_MARGIN).sum()),flush=True)
    pd.DataFrame(counts).to_csv(path("training_counts"),index=False)
    print("Offline action labels",labels,flush=True)
    models={}
    for name,y in (("learn_completion",y0),("learn_horizon",y1),("learn_advantage",y2)):
        fit=ExtraTreesRegressor(n_estimators=140,max_depth=11,min_samples_leaf=8,n_jobs=2,random_state=833)
        fit.fit(x,y)
        fit.n_jobs=1
        models[name]=fit
    return models


def replay(m,method,budget,models):
    history=()
    trace=[]
    while len(history)<budget:
        state=State(m,history)
        if not state.available:
            break
        if method in models:
            predictions=models[method].predict(state.features(state.available,budget))
            k=max(range(len(state.available)),key=lambda k:(predictions[k],
                  state.candidate_rate[state.available[k][0]],state.candidate_r[state.available[k]]))
            picked=state.available[k]
            if method=='learn_advantage' and predictions[k]<=OVERRIDE_MARGIN:
                picked=state.mechanical('score_updated')
        else:
            picked=state.mechanical(method)
        history=(*history,picked)
        truth=m.f[picked]
        condition=m.pads[picked[1]]
        trace.append(dict(step=len(history), first=m.ids[picked[0]][0],second=m.ids[picked[0]][1],
                          support=picked[1], pad_left=condition[0],pad_right=condition[1],
                          actual_g=truth[:2].max(),actual_r=truth[2:].max(),
                          feasible_here=truth[2:].max()<=CAP+FEASIBILITY_TOL,
                          deviated_from_updated=(picked!=state.mechanical('score_updated')),
                          certified_gain=State(m,history).best))
    result=State(m,history)
    retained=m.ids[result.best_i] if result.best_i>=0 else (0,0)
    assert len(set(history))==len(history)<=budget
    if result.best_i>=0:
        assert result.obs[result.best_i].all() and not result.failed[result.best_i]
    return dict(gain=result.best,checks=len(history),found_improvement=result.best>.0001,
                first=retained[0],second=retained[1],menu_ceiling=m.truth.max(),
                seen_layouts=len({a[0] for a in history}), rejected=int(result.failed.sum()),
                passed=int(((result.missing==0)&(~result.failed)).sum())),trace


def candidate_diagnostics(menus,tag):
    measurements=[]
    for m in menus:
        for i,(first,second) in enumerate(m.ids):
            c=m.c[i]
            f=m.f[i]
            cr=c[:,2:].max(axis=1)
            fr=f[:,2:].max(axis=1)
            failed=fr>CAP+FEASIBILITY_TOL
            order=np.argsort(-cr,kind="stable")
            speed=[next((i+1 for i,j in enumerate(policy) if failed[j]),3)
                   for policy in (range(3),order)]

            measurements.append(dict(case=m.case,geometry=m.geometry,family=m.family,material=m.material,
                                     first=first,second=second,coarse_g=c[:,:2].max(),fine_g=f[:,:2].max(),
                                     coarse_max_r=cr.max(),fine_max_r=fr.max(),
                                     coarse_safe=cr.max()<=CAP+FEASIBILITY_TOL,
                                     supported_nominal=fr[0]<=CAP+FEASIBILITY_TOL,
                                     fine_safe=fr.max()<=CAP+FEASIBILITY_TOL,critical_support=int(np.argmax(fr)),
                                     fine_r_balanced=fr[0],fine_r_left=fr[1],fine_r_right=fr[2],
                                     checks_nominal_first=speed[0],checks_coarse_risk_first=speed[1]))
    out=pd.DataFrame(measurements)
    out.to_csv(path(tag+"_candidate_diagnostics"),index=False)
    print("Candidate diagnoses",tag,len(out),"only nominal passes",
          int((out.supported_nominal & ~out.fine_safe).sum()),
          "false coarse pass",int((out.coarse_safe & ~out.fine_safe).sum()),
          "robust candidates",int(out.fine_safe.sum()),flush=True)
    print(out[~out.fine_safe][["checks_nominal_first","checks_coarse_risk_first"]].mean().round(5).to_string())


def evaluate(menus,models,tag):
    summary, schedules=[],[]
    for m in menus:
        for budget in BUDGETS:
            for method in METHODS:
                values,check=replay(m,method,budget,models)
                base=dict(case=m.case,geometry=m.geometry,family=m.family,material=m.material,warm=m.warm,
                          budget=budget,policy=method)
                summary.append(dict(base,full_ceiling=m.full_bound,menu_size=m.n,**values))
                schedules.extend(dict(base,**s) for s in check)
    table=pd.DataFrame(summary)
    table.to_csv(path(tag),index=False)
    pd.DataFrame(schedules).to_csv(path(tag+"_queries"),index=False)
    key=["case","budget","policy"]
    assert not table.duplicated(key).any()
    report=table[table.budget.eq(MAIN)]
    print(tag,flush=True)
    print(report.groupby("policy")[["gain","checks","found_improvement","passed","rejected","menu_ceiling"]]
          .mean().round(6).to_string())
    matched(table,tag)
    candidate_diagnostics(menus,tag)


def matched(table,tag):
    rng=np.random.default_rng(480)
    results=[]
    for budget,g in table.groupby("budget"):
        best=g.pivot_table(index="geometry",columns="policy",values="gain")
        for learner in ("learn_horizon","learn_advantage","score_updated"):
            references = ("score_updated","learn_completion","ordered") if learner!="score_updated" else ("nominal_first",)
            for ref in references:
                value=(best[learner]-best[ref]).to_numpy()*100
                lo,hi=np.quantile(rng.choice(value,(20000,len(value))).mean(axis=1),[.025,.975])
                results.append(dict(budget=budget,policy=learner,comparison=ref,mean_pp=value.mean(),lower=lo,upper=hi,
                                    wins=int((value>1e-7).sum()),losses=int((value<-1e-7).sum()),geometries=len(value)))
    d=pd.DataFrame(results)
    d.to_csv(path(tag+"_pairs"),index=False)
    print(d[d.budget.eq(MAIN)].round(4).to_string(index=False),flush=True)


def select():
    result=[]
    for m in fresh(2):
        result.append(dict(case=m.case,first=0,second=0,rank=-1))
        result.extend(dict(case=m.case,first=a,second=b,rank=i) for i,(a,b) in enumerate(m.ids))
    table=pd.DataFrame(result)
    table.to_csv(path("fresh_4x_selection"),index=False)
    print("Frozen fresh 4x verification cases",len(table),"layouts and roots across all supports",len(table)*3,flush=True)


def main(source):
    models=train(archive("train",2))
    if source=="archive":
        for scale in (2,4):
            evaluate(archive("external",scale),models,f"archive_{scale}x")
    elif source=="fresh":
        frozen=pd.read_csv(path("fresh_4x_selection"))
        evaluate(fresh(2,frozen),models,"fresh_2x")
        evaluate(fresh(4,frozen),models,"fresh_4x")


def selection_eight():
    decision=pd.read_csv(path("fresh_4x"))
    frozen=decision[decision.budget.eq(MAIN)]
    assert len(frozen)==len(CASES)*len(METHODS)
    wanted=frozen[["case","first","second"]].drop_duplicates()
    roots=wanted[["case"]].drop_duplicates().assign(first=0,second=0)
    unique=pd.concat([wanted,roots]).drop_duplicates()
    unique.to_csv(path("fresh_8x_selection"),index=False)
    print("8x certification layouts including roots",len(unique),"factorizations",3*len(unique),flush=True)


def audit_eight():
    decision=pd.read_csv(path("fresh_4x"))
    tested=decision[decision.budget.eq(MAIN)].copy()
    audit=[]
    for case in CASES:
        table=pd.read_csv(fresh_path(case,8))
        manifest=pd.read_csv(path("fresh_8x_selection"))
        scheduled=manifest[manifest.case.eq(case)]
        assert len(table)==3*len(scheduled)
        assert table.fine_factorizations.eq(len(table)).all()
        source=table[table["first"].eq(0)&table.second.eq(0)].sort_values("scenario")
        root=source[list(FINE)].to_numpy()
        d=table.groupby(["first","second"])
        for r in tested[tested.case.eq(case)].itertuples(index=False):
            point=d.get_group((r.first,r.second)).sort_values("scenario")
            assert point.scenario.tolist()==[0,1,2]
            final=point[list(FINE)].to_numpy()/root
            g=float(final[...,:2].max())
            s=float(final[...,2:].max())
            audit.append(dict(case=case,policy=r.policy,gain_8x=float(gains(final)),
                              r_8x=s,g_8x=g,feasible_8x=(s<=CAP+FEASIBILITY_TOL)))
    output=tested.merge(pd.DataFrame(audit),on=["case","policy"],validate="one_to_one")
    output.to_csv(path("fresh_8x"),index=False)
    matched(output.drop(columns="gain").rename(columns={"gain_8x":"gain"}),"fresh_8x")
    print(output.groupby("policy")[["gain","gain_8x","feasible_8x"]].mean().round(6).to_string())
    print(output[~output.feasible_8x][["case","policy","first","second","r_8x"]].to_string(index=False))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices=("archive","select","fresh","select_eight","audit_eight"))
    arg=cli.parse_args().stage
    if arg in ("archive","fresh"):
        main(arg)
    else:
        {"select":select,"select_eight":selection_eight,"audit_eight":audit_eight}[arg]()

