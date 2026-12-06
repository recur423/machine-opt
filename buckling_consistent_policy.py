"""Prospective comparison of two matched finite element interface estimators."""
import argparse
from itertools import product

import numpy as np
import pandas as pd

from buckling_consistent_service import TEST, TRAIN, path
from buckling_interface_policy import ALLOWANCE, FIRST, METHODS, Bank, choose, pick, train
from buckling_single_rail import ZERO, decode, encode, level


ESTIMATORS=("projected","face")
PROTOCOL=(1.,1.25)
KEY=["training_measure","allowance","case","geometry","phase","policy"]
TIE=1.e-7


def bank(name,division,k,measure):
    d=pd.read_csv(path(f"{name}_{division}x"))
    if measure=="face":
        for field in ["pred_bond1",*(f"capacity_1_{i}" for i in range(len(ALLOWANCE)))]:
            d[field]=d[field+"_face"]
    return Bank(name,division,k,raw=d)


def agrees(banks,models):
    # Both estimates use the same first-step family and no held-out nonlinear labels.
    def root_q(b,trees):
        view=[b.head(a) for a in FIRST]
        x,_,p2=zip(*view)
        forecast=np.asarray(p2)
        return forecast,forecast+trees[1].predict(x)
    eq,fa=banks
    p,q=root_q(eq,models[0])
    _,r=root_q(fa,models[1])
    i=pick(eq,p)
    lower=np.minimum(q-q[i],r-r[i])
    best=pick(eq,lower)
    if lower[best]<=.01:
        best=i
    return FIRST[best],eq.successor(FIRST[best]),float(lower[best])


def freeze():
    # Reproduce the archived experiment, which used the historical face labels.
    fitted=train(training=TRAIN,label_path=path("face_learning_labels"))
    fits=[fitted for _ in ESTIMATORS]
    rows,ceilings=[],[]
    for name,cap in product(TEST,PROTOCOL):
        k=ALLOWANCE.index(cap)
        variants=[bank(name,1,k,m) for m in ESTIMATORS]
        guarded_a,guarded_b,guard=agrees(variants,[pair[0] for pair in fits])
        for measure,b,(trees,terminal) in zip(ESTIMATORS,variants,fits):
            decisions,bounds=choose(b,trees,terminal)
            spec=dict(training_measure=measure,case=name,geometry=name[:-1],phase=b.phase,allowance=cap)
            ceilings.append(dict(spec,**bounds))
            pairs=list(decisions)
            if measure=="projected":
                pairs.append(("consensus_return",(guarded_a,guarded_b)))
            for method,actions in pairs:
                for j,s in enumerate((ZERO,*actions)):
                    rows.append(dict(spec,policy=method,state=encode(s),step=j,
                                     score_1x=b.truth(s),mode=b.active(s),
                                     predicted_consensus_margin=guard if method=="consensus_return" else 0.))
    data=pd.DataFrame(rows)
    assert len(data)==len(TEST)*len(PROTOCOL)*(2*len(METHODS)+1)*3
    data.to_csv(path("paths"),index=False)
    pd.DataFrame(ceilings).to_csv(path("ceilings"),index=False)
    selected=data[["case","state"]].drop_duplicates()
    selected.to_csv(path("fine_selection"),index=False)
    paired=data.groupby(["training_measure","allowance","policy","case"]).score_1x.max()
    print(paired.groupby(level=[0,1,2]).mean().mul(100).round(5).to_string())
    print("fine layouts",len(selected),flush=True)


def audit(d):
    prior=pd.read_csv(path("paths" if d==2 else "selected_2x"))
    cache={(n,c,m):bank(n,d,ALLOWANCE.index(c),m) for n,c,m in product(TEST,PROTOCOL,ESTIMATORS)}
    out=[]
    final=[]
    for group,part in prior.groupby(KEY,sort=True):
        training,cap,name=group[:3]
        b=cache[name,cap,training]
        s=[decode(c) for c in part.state]
        if d==2:
            assert len(s)==3
            chosen=max(s,key=lambda state:(b.truth(state),-level(state)))
        else:
            assert len(s)==1
            chosen=s[0]
        row=dict(zip(KEY,group),state=encode(chosen))
        final.append(row)
        for measure in ESTIMATORS:
            evalb=cache[name,cap,measure]
            out.append(dict(row,evaluation_measure=measure,gain=evalb.truth(chosen),
                            raw_ratio=evalb.measured(chosen)/evalb.reference,
                            bulk_ratio=evalb.rows[chosen].service_load/evalb.bulk0,
                            eligible=evalb.allowed(chosen),governing=evalb.active(chosen)))
    final=pd.DataFrame(final)
    df=pd.DataFrame(out)
    assert len(df)==len(TEST)*len(PROTOCOL)*(2*len(METHODS)+1)*len(ESTIMATORS)
    df.to_csv(path(f"audit_{d}x"),index=False)
    if d==2:
        final.to_csv(path("selected_2x"),index=False)
        states=final[["case","state"]]
        group=pd.concat([states,states[["case"]].assign(state=encode(ZERO))]).drop_duplicates()
        group.to_csv(path("final_selection"),index=False)
        print("final layouts",len(group),flush=True)
    stats=[]
    rng=np.random.default_rng(419)
    for (t,e,c),p in df.groupby(["training_measure","evaluation_measure","allowance"]):
        for phase in ("both","Shore95","Shore70"):
            g=p if phase=="both" else p[p.phase.eq(phase)]
            w=g.pivot_table(index="geometry",columns="policy",values="gain")
            assert len(w)==len(TEST)//2
            for a in ("learn_return","guarded_return","learn_full","consensus_return"):
                if a not in w.columns:
                    continue
                for b in ("bond_two","learn_immediate","bulk_only"):
                    change=100*(w[a]-w[b]).to_numpy()
                    boot=rng.choice(change,(20000,len(change))).mean(axis=1)
                    left,right=np.quantile(boot,[.025,.975])
                    stats.append(dict(training_measure=t,evaluation_measure=e,allowance=c,
                                      phase=phase,policy=a,baseline=b,mean_pp=change.mean(),
                                      low=left,high=right,wins=sum(change>TIE),losses=sum(change<-TIE)))
    summary=pd.DataFrame(stats)
    summary.to_csv(path(f"paired_{d}x"),index=False)
    a=summary[(summary.phase.eq("both"))&(summary.baseline.eq("bond_two"))&
              summary.policy.isin(("learn_return","consensus_return"))]
    print(a.round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--stage",choices=("freeze","2","4"),required=True)
    a=cli.parse_args()
    if a.stage=="freeze":
        freeze()
    else:
        audit(int(a.stage))
