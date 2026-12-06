"""Two-step material topology policies with elastic-modulus perturbation probes."""
import argparse
from itertools import product
from time import process_time

import joblib
import numpy as np
import pandas as pd

from buckling_consistent_service import TRAIN
from buckling_interface_policy import ALLOWANCE, FIRST, pick
from buckling_joint_estimator_policy import ROOT, normalized_bank, raw_data
from buckling_joint_prospective import BraceCase, path as previous
from buckling_material_branch import MID, MID_E, MID_NU, path, tape
from buckling_service_cohort import FORECASTS
from buckling_service_policy import model_fit
from buckling_single_rail import Layout, ZERO, children, decode, encode, level
from buckling_joint_prospective import PREVIEWS
from credit_control import MATERIALS_FRESH


MATERIALS={"l":(9.,.46),"h":(27.5,.46)}
PERTURB=np.sqrt(2.)
ETA=1.25
GEOMS=(
    (21,.39,2,.057,.61,.26,.71,8,6,0.,0),
    (24,.65,3,-.072,.42,.70,.31,7,8,0.,0),
    (27,.47,2,.082,.55,.48,.68,6,8,0.,0),
    (30,.33,2,-.049,.67,.32,.52,8,7,0.,0),
    (33,.60,4,.034,.37,.74,.25,6,7,0.,0),
    (36,.48,1,-.063,.51,.22,.65,7,6,0.,0),
    (39,.66,3,.088,.46,.64,.43,8,8,0.,0),
    (42,.37,2,-.028,.57,.38,.63,6,8,0.,0),
    (27,.33,2,-.056,.47,.21,.77,8,6,.72,2),
    (30,.40,2,.049,.61,.59,.25,6,8,.66,2),
    (36,.30,3,-.077,.57,.34,.70,7,6,.66,3),
    (39,.37,1,.065,.43,.73,.31,8,8,.71,2),
)
CASES={}
for i,(length,p,w,bias,*geo) in enumerate(GEOMS,1):
    for k in MATERIALS:
        n=f"Z{i:02d}{k}"
        CASES[n]=BraceCase(n,"single" if i<=8 else "dual",length,p,w,bias,"Shore95",*geo)
METHODS=("mechanics","perturbed_mechanics","previous_return","more_return",
         "probe_immediate","probe_return")
CMP=(("probe_return","mechanics"),("probe_return","probe_immediate"),
     ("probe_return","more_return"),("probe_return","perturbed_mechanics"),
     ("more_return","previous_return"),("previous_return","mechanics"))
TRAIN_INPUT={**TRAIN,**MID}
WEIGHTS=path("weights").with_suffix(".joblib")


def constants(n):
    return (MID_E,MID_NU) if n in MID else MATERIALS_FRESH[f"VeroWhite–{TRAIN[n].tag}"][1]


def prepare(family):
    for name in family:
        c=CASES[name] if name in CASES else TRAIN_INPUT[name]
        e,nu=MATERIALS[name[-1]] if name in CASES else constants(name)
        if isinstance(c,BraceCase) and c.second_width:
            assert c.tie_start+c.link_width<c.second_start<c.second_start+c.second_width<c.length
        Layout(c).design(ZERO)
        if not path(f"{name}_linear_probes").is_file():
            tick=process_time()
            parts=[]
            for factor in (1./PERTURB,PERTURB):
                solver=tape(c,1,e*factor,nu)
                solver.prepare(ROOT)
                # A unit placeholder separates the linear demands from an allowable.
                solver.reference=np.ones(2)
                rows=pd.DataFrame([solver.preview(s) for s in PREVIEWS])
                parts.append(rows.assign(factor=factor))
            data=pd.concat(parts,ignore_index=True).assign(cpu_seconds=process_time()-tick)
            assert set(data.groupby("factor").size())=={73}
            data.to_csv(path(f"{name}_linear_probes"),index=False)


def sensitivity(raw,center,k):
    eta=ALLOWANCE[k]
    base=center.loc[center.state.eq(ROOT)].iloc[0]
    col=f"capacity_1_{k}"
    scale=max(base[col],base[col+"_face"])
    q=eta*base.limit_bond1/base[col]
    f=eta*base.limit_bond1_face/base[col+"_face"]
    out=[]
    for _,g in raw.groupby("factor"):
        data=g.set_index("state")
        four=np.column_stack((data[list(FORECASTS)].to_numpy()/scale,
                           np.minimum(data.pred_bond1*q,data.pred_bond1_face*f)))
        root=np.where(data.index==ROOT)[0].item()
        nominal=four.min(axis=1)/four[root].min()
        allowed=data.initial_c.to_numpy()<=data.initial_c.iloc[root]*1.05
        gain=np.maximum(nominal-1.,0.)*allowed
        bykey={name:i for i,name in enumerate(data.index)}
        feats=[]
        for s in FIRST:
            i=bykey[encode(s)]
            child=[bykey[encode(j)] for j in children(s)]
            cap=np.r_[gain[i],gain[child]]
            feats.append(np.r_[cap[0],cap.max(),gain[child].mean(),
                               min(nominal[i],2.),allowed[child].mean(),
                               np.sum(four[child].argmin(axis=1)==3),
                               four[i].argmin(),four[([i]+child)[cap.argmax()]].argmin()])
        out.append(np.asarray(feats))
    return np.concatenate(out,axis=1)


def inputs(b,probes,raw,k):
    x,p1,p2=map(np.asarray,zip(*(b.head(s) for s in FIRST)))
    f=sensitivity(probes,raw,k)
    return x,np.column_stack((x,f)),p1,p2,f[:,[1,9]]


def fit():
    names=list(TRAIN_INPUT)
    prepare(names)
    x,extra,yi,yr,audit=[],[],[],[],[]
    for n,k in product(names,range(len(ALLOWANCE))):
        source=raw_data(n,1) if n in TRAIN else pd.read_csv(path(f"{n}_1x"))
        probe=pd.read_csv(path(f"{n}_linear_probes"))
        b=normalized_bank(n,1,k,source)
        u,v,p1,p2,_=inputs(b,probe,source,k)
        y0=np.asarray([b.truth(s) for s in FIRST])
        nxt=[b.successor(s) for s in FIRST]
        y1=np.maximum(y0,[b.truth(s) for s in nxt])
        x.extend(u)
        extra.extend(v)
        yi.extend(y0-p1)
        yr.extend(y1-p2)
        for j,s in enumerate(FIRST):
            audit.append(dict(case=n,eta=ALLOWANCE[k],state=encode(s),next=encode(nxt[j]),
                              immediate=y0[j],given_mechanics_next=y1[j],
                              nominal_immediate=p1[j],nominal_two=p2[j],
                              e=constants(n)[0],nu=constants(n)[1]))
    old=joblib.load(previous("weights").with_suffix(".joblib"))[0][1]
    models=(old,model_fit(x,yr),model_fit(extra,yi),model_fit(extra,yr))
    pd.DataFrame(audit).to_csv(path("learning_data"),index=False)
    joblib.dump(models,WEIGHTS)
    print("trained",len(audit),"root-action labels",flush=True)


def freeze():
    rows=[]
    for name,c in CASES.items():
        e,nu=MATERIALS[name[-1]]
        rows.append(dict(vars(c),modulus_mpa=e,nu=nu))
    tab=pd.DataFrame(rows)
    p=path("prospective_cohorts")
    if p.exists():
        pd.testing.assert_frame_equal(tab,pd.read_csv(p),check_dtype=False)
    else:
        tab.to_csv(p,index=False)


def coarse(n,c,e,nu,models):
    prepare((n,))
    k=ALLOWANCE.index(ETA)
    solver=tape(c,1,e,nu)
    solver.observe(ROOT)
    started=process_time()
    current={s:solver.preview(s) for s in PREVIEWS}
    central_seconds=process_time()-started
    probes=pd.read_csv(path(f"{n}_linear_probes"))
    unobserved=pd.DataFrame([solver.observed[ROOT] if s==ROOT else row for s,row in current.items()])
    ref_col=f"capacity_1_{k}"
    assert unobserved[ref_col].notna().sum()==1
    b=normalized_bank(n,1,k,unobserved,partial=True)
    x,f,p1,p2,alternatives=inputs(b,probes,unobserved,k)
    old,multi,now,both=models
    envelope=.5*p2+.5*np.minimum.reduce((p2,*alternatives.T))
    scores=(p2,envelope,p2+old.predict(x),p2+multi.predict(x),
            p1+now.predict(f),p2+both.predict(f))
    choices={m:FIRST[pick(b,v)] for m,v in zip(METHODS,scores)}
    for s in sorted({encode(s) for s in choices.values()}):
        solver.observe(s)
    second={}
    for m,a in choices.items():
        available={ROOT,encode(a)}
        view=pd.DataFrame([solver.observed[s] if s in available else row for s,row in current.items()])
        assert set(view[view[ref_col].notna()].state)==available
        second[m]=normalized_bank(n,1,k,view,partial=True).successor(a)
    for s in sorted({encode(s) for s in second.values()}):
        solver.observe(s)
    rows=[]
    for m,a in choices.items():
        s=second[m]
        assert level(a)==1 and s in list(children(a))
        for j,key in enumerate((ROOT,encode(a),encode(s))):
            rows.append(dict(case=n,geometry=n[:-1],policy=m,step=j,state=key))
    actual=pd.DataFrame(solver.observed.values()).assign(
        central_linear_seconds=central_seconds,probe_linear_seconds=probes.cpu_seconds.iloc[0])
    return pd.DataFrame(rows),actual


def fine(n,c,e,nu,d,previous):
    solver=tape(c,d,e,nu)
    keys=sorted(set(previous.state)|{ROOT},key=lambda x:(x!=ROOT,x))
    for s in keys:
        solver.observe(s)
    raw=pd.DataFrame(solver.observed.values())
    k=ALLOWANCE.index(ETA)
    b=normalized_bank(n,d,k,raw)
    rows=[]
    for method,v in previous.groupby("policy"):
        h=max(map(decode,v.state),key=lambda s:(b.truth(s),-level(s)))
        key=encode(h)
        o=solver.observed
        col=f"capacity_1_{k}"
        ratios=[o[key][col+s]/o[ROOT][col+s] for s in ("","_face")]
        p=dict(case=n,geometry=n[:-1],group=c.split,material=n[-1],policy=method,
               state=key,gain=b.truth(h),eligible=b.allowed(h),
               c_ratio=o[key]["initial_c"]/o[ROOT]["initial_c"],young=e,
               ratio_projected=ratios[0],ratio_face=ratios[1])
        if d==4:
            alt=o[key][col+"_linear_edge"]/o[ROOT][col+"_linear_edge"]
            p.update(gain3=max(0.,min(alt-1.,p["gain"])),ratio_edge=alt)
        rows.append(p)
    return pd.DataFrame(rows),raw


def run(names,divisions):
    models=joblib.load(WEIGHTS) if 1 in divisions else ()
    for n in names:
        e,nu=MATERIALS[n[-1]]
        c=CASES[n]
        for d in divisions:
            if path(f"{n}_{d}x").is_file():
                continue
            if d==1:
                planned,raw=coarse(n,c,e,nu,models)
            else:
                planned,raw=fine(n,c,e,nu,d,pd.read_csv(path(f"{n}_decisions_{d//2}x")))
            planned.to_csv(path(f"{n}_decisions_{d}x"),index=False)
            raw.to_csv(path(f"{n}_{d}x"),index=False)
            print("Z",n,d,len(raw),round(raw.process_seconds.sum(),1),flush=True)


def summarize():
    tbl=[]
    diagnostics=[]
    rng=np.random.default_rng(471)
    for d in (1,2,4):
        raw=pd.concat([pd.read_csv(path(f"{n}_{d}x")) for n in CASES],ignore_index=True)
        data=pd.concat([pd.read_csv(path(f"{n}_decisions_{d}x")) for n in CASES],ignore_index=True)
        assert not raw.duplicated(["case","state"]).any()
        if d==1:
            assert len(data)==len(CASES)*len(METHODS)*3
            assert data.groupby(["case","policy"]).state.nunique().eq(3).all()
        else:
            assert len(data)==len(CASES)*len(METHODS)
        plan=data if d==1 else pd.read_csv(path("decisions_1x" if d==2 else "decisions_2x"))
        for key,rows in raw.groupby("case"):
            assert set(rows.state)==set(plan.loc[plan.case.eq(key),"state"])|{ROOT}
        raw.to_csv(path(f"Z_observed_{d}x"),index=False)
        data.to_csv(path(f"decisions_{d}x"),index=False)
        if d==4:
            k=["case","policy"]
            merged=data.merge(plan[[*k,"state","gain"]],on=k,suffixes=("","_2x"),
                              validate="one_to_one")
            assert merged.state.eq(merged.state_2x).all()
            data.to_csv(path("Z_verified_endpoints"),index=False)
            derived=[]
            for (group,mat),g in data.groupby(["group","material"]):
                w=g.pivot(index="case",columns="policy",values="gain")
                for a,b in CMP:
                    t=100.*(w[a]-w[b])
                    derived.append(dict(group=group,material=mat,model=a,baseline=b,
                                        mean_pp=t.mean(),wins=sum(t>1.e-7),losses=sum(t<-1.e-7)))
            pd.DataFrame(derived).to_csv(path("Z_by_modulus"),index=False)
            opp=data.pivot(index=["group","case","material"],columns="policy",values="gain")
            opp["selected_union_best"]=opp.max(axis=1)
            opp.reset_index().to_csv(path("Z_selected_union"),index=False)
        figures=dict(grid=d,layouts=len(raw),max_residual=raw.max_residual.max(),
                     min_det=raw.min_det.min(),traction_residual=raw.max_equilibrium_residual.max())
        if d==1:
            per_case=raw.drop_duplicates("case")
            figures.update(central_linear_seconds=per_case.central_linear_seconds.sum(),
                           probe_linear_seconds=per_case.probe_linear_seconds.sum(),
                           nonlinear_seconds=raw.process_seconds.sum())
        diagnostics.append(figures)
        if d==1:
            continue
        for label,s in data.groupby("group"):
            for column in ("gain",) if d==2 else ("gain","gain3"):
                w=s.pivot_table(index="geometry",columns="policy",values=column)
                for a,b in CMP:
                    diff=100.*(w[a]-w[b]).to_numpy()
                    lo,hi=np.quantile(rng.choice(diff,(20000,len(w))).mean(axis=1),[.025,.975])
                    tbl.append(dict(grid=d,group=label,score=column,model=a,baseline=b,
                                    mean_pp=diff.mean(),model_pct=100.*w[a].mean(),
                                    baseline_pct=100.*w[b].mean(),low=lo,high=hi,
                                    wins=sum(diff>1.e-7),losses=sum(diff<-1.e-7)))
    pd.DataFrame(diagnostics).to_csv(path("Z_solver_audit"),index=False)
    out=pd.DataFrame(tbl)
    out.to_csv(path("Z_paired"),index=False)
    print(out.round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("freeze","fit","run","summary"))
    p.add_argument("--cases",default="all")
    p.add_argument("--divisions",default="1,2,4")
    a=p.parse_args()
    if a.stage=="freeze":
        freeze()
    elif a.stage=="fit":
        fit()
    elif a.stage=="run":
        run(list(CASES) if a.cases=="all" else a.cases.split(","),tuple(map(int,a.divisions.split(","))))
    else:
        summarize()