"""Prospective sequential queries for joint interface/material topology returns."""
import argparse
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from buckling_consistent_service import ResponseTape, TEST, TRAIN, path as archive
from buckling_interface_policy import ALLOWANCE, FIRST, GEOMETRY, pick, train
from buckling_joint_estimator_policy import ROOT, bank, normalized_bank, raw_data
from buckling_single_rail import Case, Layout, ZERO, decode, encode, level, states


@dataclass(frozen=True)
class BraceCase(Case):
    second_position: float = 0.
    second_width: int = 0

    @property
    def second_start(self):
        return round(self.second_position*self.length)-self.second_width//2

    def region(self,x,y,nx,ny):
        base=super().region(x,y,nx,ny)
        d=nx//self.length
        return base|((x>=self.second_start*d)&(x<(self.second_start+self.second_width)*d))


SINGLE=(
    (21,.50,1,-.071,.63,.35,.66,7,7),
    (27,.40,3,.043,.46,.65,.25,8,6),
    (30,.67,2,-.088,.58,.30,.47,6,8),
    (36,.32,2,.066,.36,.69,.21,6,7),
    (39,.52,4,-.028,.64,.45,.56,8,7),
    (42,.63,2,.047,.53,.25,.73,7,8),
    (45,.36,4,-.058,.43,.70,.32,7,6),
    (48,.55,3,.077,.59,.40,.61,8,8),
)
DUAL=(
    (24,.31,2,-.051,.62,.34,.66,8,6,.68,1),
    (27,.36,1,.054,.44,.62,.26,6,7,.72,2),
    (30,.39,3,-.038,.57,.22,.74,7,8,.68,3),
    (33,.33,1,.081,.40,.70,.31,8,7,.64,2),
    (36,.42,2,.032,.65,.37,.60,7,6,.74,4),
    (39,.28,3,-.078,.52,.68,.19,6,8,.58,2),
    (42,.40,4,.061,.38,.29,.67,8,8,.73,1),
    (45,.34,2,-.045,.56,.62,.43,7,7,.61,4),
)
CASES={}
for i,v in enumerate(SINGLE+DUAL,1):
    length,p,w,bias,*geo=v
    for tag,phase in (("a","Shore95"),("b","Shore70")):
        n=f"Y{i:02d}{tag}"
        CASES[n]=BraceCase(n,"single" if i<=len(SINGLE) else "dual",length,p,w,bias,phase,*geo)
CAPS=(1.,1.25)
PREVIEWS=tuple(encode(s) for s in states() if level(s)<=2)
CONTROLS=(
    ("bond_two",0,False,False),
    ("learn_return",1,False,False),
    ("learn_immediate",2,False,False),
    ("learn_full",3,True,False),
    ("immediate_first_learn_last",2,True,False),
    ("learn_first_physics_last",3,False,False),
    ("physics_first_learn_last",0,True,False),
    ("legacy_full",4,True,True),
    ("legacy_matched_immediate",5,True,True),
)
COMPARISONS=(
    ("learn_full","bond_two"),
    ("learn_full","immediate_first_learn_last"),
    ("learn_full","learn_first_physics_last"),
    ("learn_full","physics_first_learn_last"),
    ("legacy_full","bond_two"),
    ("legacy_full","legacy_matched_immediate"),
    ("learn_full","legacy_full"),
    ("learn_return","bond_two"),
    ("learn_immediate","bond_two"),
)


def path(label):
    return Path("results")/f"buckling_joint_prospective_{label}.csv"


def first_choices(b,models,legacy):
    x,p1,p2=map(np.asarray,zip(*(b.head(s) for s in FIRST)))
    return (
        pick(b,p2),
        pick(b,p2+models[1].predict(x)),
        pick(b,p1+models[0].predict(x)),
        pick(b,p2+models[2].predict(x)),
        pick(b,p2+legacy[2].predict(x)),
        pick(b,p1+legacy[0].predict(x)),
    )


def fit():
    cases=[]
    for n,c in CASES.items():
        if c.second_width:
            assert c.tie_start+c.link_width<c.second_start<c.second_start+c.second_width<c.length
        Layout(c).design(ZERO)
        cases.append(vars(c))
    manifest=pd.DataFrame(cases)
    if path("cohorts").exists():
        pd.testing.assert_frame_equal(manifest,pd.read_csv(path("cohorts")),check_dtype=False)
    else:
        manifest.to_csv(path("cohorts"),index=False)
    legacy,old_end=train(training=TRAIN,label_path=path("legacy_labels"))
    joint,end=train(bank=bank,training=TRAIN,label_path=path("corrected_labels"))
    old=pd.read_csv(path("legacy_labels"))
    original=pd.read_csv(archive("joint_learning_labels"))
    pd.testing.assert_frame_equal(old,original)
    new=pd.read_csv(path("corrected_labels"))
    pd.testing.assert_frame_equal(old[["case","allowance","state"]],new[["case","allowance","state"]])
    labels=[k for k in new if k not in ("case","allowance","state")]
    counts={field:int((old[field]!=new[field]).sum()) for field in labels}
    assert all(counts[field]>0 for field in labels)
    pd.DataFrame([counts]).to_csv(path("label_changes"),index=False)

    original=pd.read_csv(archive("joint_paths")).set_index(["case","allowance","policy","step"]).state
    ablation=pd.read_csv(archive("joint_ablation_paths")).set_index(
        ["case","allowance","policy","step"]).state
    replay=[]
    for n,eta in product(TEST,CAPS):
        k=ALLOWANCE.index(eta)
        b=bank(n,1,k)
        for method,i,last in (("bond_two",0,None),("learn_return",1,None),
                              ("learn_immediate",2,None),("learn_full",3,old_end),
                              ("immediate_first_learn_last",2,old_end)):
            a=FIRST[first_choices(b,legacy,legacy)[i]]
            s=b.successor(a,model=last)
            registry=ablation if method=="immediate_first_learn_last" else original
            if (n,eta,method,2) in registry.index:
                assert encode(a)==registry.loc[(n,eta,method,1)]
                assert encode(s)==registry.loc[(n,eta,method,2)]
                replay.append(dict(case=n,allowance=eta,policy=method,first=encode(a),last=encode(s)))
    pd.DataFrame(replay).to_csv(path("legacy_replay"),index=False)

    # Check that the on-demand evaluator reproduces the original two resolutions.
    checks=[]
    for d in (1,4):
        n=next(iter(TEST))
        original=raw_data(n,d).set_index("state")
        candidate=next(s for s in original.index if s!=ROOT)
        tape=ResponseTape(TEST[n],d)
        for key in (ROOT,candidate):
            tape.observe(key)
        columns=[k for k in original if k.startswith(("capacity_","pred_bond"))]
        for key in (ROOT,candidate):
            expected=original.loc[key,columns].to_numpy(dtype=float)
            actual=np.asarray([tape.observed[key][col] for col in columns])
            np.testing.assert_allclose(expected,actual,rtol=1.e-9,atol=1.e-12)
            checks.append(dict(division=d,case=n,state=key,fields=len(columns),
                               max_difference=np.max(np.abs(expected-actual))))
    pd.DataFrame(checks).to_csv(path("tape_replay"),index=False)
    joblib.dump((joint,end,legacy,old_end),path("weights").with_suffix(".joblib"))
    print("corrected labels",counts,"exact historical action replay",len(replay),flush=True)


def online(n,weights):
    c=CASES[n]
    joint,end,legacy,old_end=weights
    tape=ResponseTape(c,1)
    tape.observe(ROOT)
    forecasts={s:tape.preview(s) for s in PREVIEWS}
    assert len(tape.observed)==1 and len(forecasts)==73

    def view(eta,first=None):
        allowed={ROOT} if first is None else {ROOT,encode(first)}
        raw=pd.DataFrame([tape.observed[s] if s in allowed else row for s,row in forecasts.items()])
        k=ALLOWANCE.index(eta)
        key=f"capacity_1_{k}"
        assert set(raw.loc[raw[key].notna(),"state"])==allowed
        return normalized_bank(n,1,k,raw,partial=True)

    first={}
    for eta in CAPS:
        choices=first_choices(view(eta),joint,legacy)
        for method,i,last,old in CONTROLS:
            first[eta,method]=(FIRST[choices[i]],(old_end if old else end) if last else None)
    for s in sorted({encode(a) for a,_ in first.values()}):
        tape.observe(s)
    second={}
    for key,(a,model) in first.items():
        second[key]=view(key[0],a).successor(a,model=model)
    for s in sorted({encode(a) for a in second.values()}):
        tape.observe(s)

    out=[]
    for (eta,method),(a,_) in first.items():
        s=second[eta,method]
        for i,key in enumerate((ROOT,encode(a),encode(s))):
            out.append(dict(case=n,geometry=n[:-1],phase=c.tag,allowance=eta,policy=method,
                            step=i,state=key,prior_nonlinear_rows=(0,1,2)[i]))
    record=pd.DataFrame(out)
    assert len(record)==3*len(CONTROLS)*len(CAPS)
    record.to_csv(path(f"{n}_paths"),index=False)
    return tape.observed


def fine(n,d):
    if d==2:
        prior=pd.read_csv(path(f"{n}_paths"))
    else:
        prior=pd.read_csv(path(f"{n}_selection_2x"))
    keys=sorted(set(prior.state)|{ROOT},key=lambda s:(s!=ROOT,s))
    tape=ResponseTape(CASES[n],d)
    for s in keys:
        tape.observe(s)
    raw=pd.DataFrame(tape.observed.values())
    selection=[]
    for key,group in prior.groupby(GEOMETRY):
        k=ALLOWANCE.index(key[3])
        b=normalized_bank(n,d,k,raw)
        s=max(map(decode,group.state),key=lambda q:(b.truth(q),-level(q)))
        state=encode(s)
        values=dict(zip(GEOMETRY,key),state=state,eligible=b.allowed(s),gain=b.truth(s),
                    split=CASES[n].split)
        column=f"capacity_1_{k}"
        r=tape.observed[state]
        ref=tape.observed[ROOT]
        for label in ("","_face") if d==2 else ("","_face","_linear_edge"):
            values["ratio"+label]=r[column+label]/ref[column+label]
        if d==4:
            values["gain3"]=max(0.,min(values["ratio_linear_edge"]-1.,values["gain"]))
        selection.append(values)
    pd.DataFrame(selection).to_csv(path(f"{n}_selection_{d}x"),index=False)
    return tape.observed


def run(names,divisions):
    weights=joblib.load(path("weights").with_suffix(".joblib")) if 1 in divisions else None
    for n in names:
        for d in divisions:
            out=path(f"{n}_{d}x")
            if out.exists():
                continue
            observed=online(n,weights) if d==1 else fine(n,d)
            raw=pd.DataFrame(observed.values())
            raw.to_csv(out,index=False)
            print(n,d,len(raw),round(raw.process_seconds.sum(),2),
                  f"balance={raw.max_equilibrium_residual.max():.3%}",flush=True)


def summarize():
    plans=pd.concat([pd.read_csv(path(f"{n}_paths")) for n in CASES],ignore_index=True)
    plans.to_csv(path("paths"),index=False)
    log=[]
    for d in (1,2,4):
        raw=pd.concat([pd.read_csv(path(f"{n}_{d}x")) for n in CASES],ignore_index=True)
        assert not raw.duplicated(["case","state"]).any()
        raw.to_csv(path(f"observed_{d}x"),index=False)
        for label,sub in raw.groupby(raw.case.map(lambda n:CASES[n].split)):
            log.append(dict(division=d,split=label,layouts=len(sub),min_det=sub.min_det.min(),
                            total_solver_seconds=sub.process_seconds.sum(),
                            max_residual=sub.max_residual.max(),
                            max_equilibrium_residual=sub.max_equilibrium_residual.max()))
    pd.DataFrame(log).to_csv(path("solver_audit"),index=False)
    for d in (2,4):
        data=pd.concat([pd.read_csv(path(f"{n}_selection_{d}x")) for n in CASES],
                       ignore_index=True)
        data.to_csv(path(f"selected_{d}x"),index=False)
        results=[]
        rng=np.random.default_rng(419)
        for key,g in data.groupby(["split","allowance"]):
            for value in ("gain",) if d==2 else ("gain","gain3"):
                w=g.pivot_table(index="geometry",columns="policy",values=value)
                assert len(w)==8
                for a,b in COMPARISONS:
                    t=100.*(w[a]-w[b]).to_numpy()
                    ci=np.quantile(rng.choice(t,(20000,len(t))).mean(axis=1),[.025,.975])
                    results.append(dict(split=key[0],allowance=key[1],score=value,policy=a,
                                        baseline=b,mean_pp=t.mean(),policy_pct=100.*w[a].mean(),
                                        baseline_pct=100.*w[b].mean(),low=ci[0],high=ci[1],
                                        wins=sum(t>1.e-7),losses=sum(t<-1.e-7)))
        q=pd.DataFrame(results)
        q.to_csv(path(f"paired_{d}x"),index=False)
        print(d,q[q.allowance.eq(1.25)&q.score.eq("gain")].round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("fit","run","summary"))
    parser.add_argument("--cases",default="all")
    parser.add_argument("--divisions",default="1,2,4")
    a=parser.parse_args()
    if a.stage=="fit":
        fit()
    elif a.stage=="run":
        run(list(CASES) if a.cases=="all" else a.cases.split(","),list(map(int,a.divisions.split(","))))
    else:
        summarize()