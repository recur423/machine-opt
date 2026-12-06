"""Separate the contribution of the first decision from the learned continuation."""
import argparse

import numpy as np
import pandas as pd

from buckling_consistent_service import TEST,TRAIN,path
from buckling_interface_policy import GEOMETRY,train
from buckling_joint_estimator_policy import bank,raw_data
from buckling_single_rail import ZERO,decode,encode,level


BASE=("bond_two","learn_return","learn_immediate","learn_full")
VAR=("learn_first_physics_last","physics_first_learn_last","immediate_first_learn_last")


def missing(selected,d):
    entries=[]
    for n,g in selected.groupby("case"):
        known=set(raw_data(n,d,extra=("_joint_abl",)).state)
        additions=sorted(set(g.state)-known)
        if additions:
            entries.extend(dict(case=n,state=s) for s in [encode(ZERO),*additions])
    p=pd.DataFrame(entries,columns=["case","state"])
    p.to_csv(path(f"joint_abl_missing_{d}x"),index=False)
    print("ablation supplemental",d,len(p),flush=True)


def freeze():
    _,terminal=train(training=TRAIN,label_path=path("joint_ablation_training_labels"))
    frozen=pd.read_csv(path("joint_paths"))
    original=frozen[frozen.allowance.eq(1.25)&frozen.policy.isin(BASE)].drop(columns="gain")
    records=[]
    for n in TEST:
        b=bank(n,1,2)
        group=original[(original.case.eq(n))&original.step.eq(1)]
        first={r.policy:decode(r.state) for r in group.itertuples(index=False)}
        for j,p in enumerate(VAR):
            a=first[("learn_full","bond_two","learn_immediate")[j]]
            h=b.successor(a,model=terminal if j else None)
            records.extend(dict(case=n,geometry=n[:-1],phase=b.phase,allowance=1.25,
                                policy=p,step=k,state=encode(s)) for k,s in enumerate((ZERO,a,h)))
    out=pd.concat([original,pd.DataFrame(records)],ignore_index=True)
    assert len(out)==len(TEST)*len(BASE+VAR)*3
    out.to_csv(path("joint_ablation_paths"),index=False)
    missing(out,2)


def audit(d):
    file="joint_ablation_paths" if d==2 else "joint_ablation_selected_2x"
    p=pd.read_csv(path(file))
    banks={n:bank(n,d,2,extra=("_joint_abl",)) for n in TEST}
    out=[]
    for key,g in p.groupby(GEOMETRY):
        b=banks[key[0]]
        observed=raw_data(key[0],d,extra=("_joint_abl",)).set_index("state")
        choice=max(map(decode,g.state),key=lambda s:(b.truth(s),-level(s)))
        chosen=encode(choice)
        row=dict(zip(GEOMETRY,key),gain=b.truth(choice),state=chosen)
        if d==4:
            column="capacity_1_2_linear_edge"
            alt=max(0.,observed.loc[chosen,column]/observed.loc[encode(ZERO),column]-1.)
            row["gain3"]=min(row["gain"],alt)
        out.append(row)
    df=pd.DataFrame(out)
    df.to_csv(path(f"joint_ablation_selected_{d}x"),index=False)
    if d==2:
        missing(df,4)
    else:
        stats=[]
        rng=np.random.default_rng(419)
        for name in ("gain","gain3"):
            w=df.pivot_table(index="geometry",columns="policy",values=name)
            for baseline in ("bond_two",*VAR):
                d=100.*(w.learn_full-w[baseline]).to_numpy()
                a,b=np.quantile(rng.choice(d,(20000,len(d))).mean(axis=1),[.025,.975])
                stats.append(dict(estimators=2 if name=="gain" else 3,baseline=baseline,mean_pp=d.mean(),
                                  low=a,high=b,wins=int(sum(d>1.e-7)),losses=int(sum(d<-1.e-7))))
        tab=pd.DataFrame(stats)
        tab.to_csv(path("joint_ablation_paired_4x"),index=False)
        print(tab.round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--stage",required=True,choices=("freeze","2","4"))
    a=cli.parse_args()
    if a.stage=="freeze":
        freeze()
    else:
        audit(int(a.stage))
