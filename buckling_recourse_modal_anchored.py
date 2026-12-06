"""Exploratory action advantages relative to the same modal rule."""
from pathlib import Path

import numpy as np
import pandas as pd

from buckling_recourse_cohort import GROUPS
from buckling_recourse_cohort_policy import Recourse, regressor
from buckling_single_rail import ZERO, encode
from buckling_single_rail_adaptive import FIRST
from buckling_single_rail_policy import CAPS


MARGINS = (0., .01, .025, .05, .10, np.inf)


def training_rows(context,cap,instant):
    x,_,_=context.features(cap)
    i=int(context.problem.modal().argmax())
    target=context.stats[cap][1 if instant else 2]
    xx=np.c_[x,np.broadcast_to(x[i],x.shape),x-x[i]]
    return xx,target-target[i],i


def fit(banks,instant):
    d=[training_rows(b,cap,instant) for b in banks for cap in CAPS]
    return regressor(np.vstack([i[0] for i in d]),np.concatenate([i[1] for i in d]))


def choice(model,context,cap,instant,margin):
    x,_,baseline=training_rows(context,cap,instant)
    q=model.predict(x)
    proposed=int(q.argmax())
    gain=q[proposed]-q[baseline]
    return (proposed if gain>margin else baseline),gain


def calibrate(train,instant):
    lengths=sorted({d.problem.case.length for d in train})
    value={m:[] for m in MARGINS}
    for name in lengths:
        ref=[c for c in train if c.problem.case.length!=name]
        hold=[c for c in train if c.problem.case.length==name]
        model=fit(ref,instant)
        for data in hold:
            for cap in CAPS:
                for m in MARGINS:
                    k,_=choice(model,data,cap,instant,m)
                    value[m].append(data.stats[cap][2][k])
    return max(MARGINS,key=lambda m:(np.mean(value[m]),m))


def main():
    p=Path("results")
    train=[Recourse(p,c,v) for c,v in GROUPS.values() if c.split=="train"]
    test=[Recourse(p,c,v) for c,v in GROUPS.values() if c.split=="external"]
    records,paths=[],[]
    for immediate in (True,False):
        margin=calibrate(train,immediate)
        model=fit(train,immediate)
        name="modal_anchored_immediate" if immediate else "modal_anchored_return"
        for data in test:
            for cap in CAPS:
                k,est=choice(model,data,cap,immediate,margin)
                base=int(data.problem.modal().argmax())
                *_,verified,finalists=data.stats[cap]
                records.append(dict(case=data.name,cap=cap,policy=name,first=encode(FIRST[k]),
                    baseline_first=encode(FIRST[base]),gain_2x=verified[k],modal_gain_2x=verified[base],
                    margin=margin,estimated_extra_gain=est))
                for scenario,(route,_) in enumerate(finalists[k]):
                    paths.extend(dict(case=data.name,cap=cap,policy=name,scenario=scenario,
                                      state=encode(t)) for t in (ZERO,*route))
    t=pd.DataFrame(records)
    t.to_csv(p/"buckling_recourse_modal_anchored.csv",index=False)
    pd.DataFrame(paths).to_csv(p/"buckling_recourse_modal_anchored_paths.csv",index=False)
    print(t.assign(difference=t.gain_2x-t.modal_gain_2x,changed=t["first"]!=t.baseline_first)
          .groupby(["cap","policy"]).agg(gain=("gain_2x","mean"),over_modal=("difference","mean"),
               changed=("changed","sum"),margin=("margin","first")).round(6).to_string())


if __name__=="__main__":
    main()

