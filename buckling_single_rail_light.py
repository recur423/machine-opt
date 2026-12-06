"""Compare direct material decisions without evaluating the unchosen actions."""
from pathlib import Path

import pandas as pd

from buckling_single_rail import CASES, ZERO, children, encode
from buckling_single_rail_policy import Bank, CAPS, best, coherent_rank, fit


def unprobed_action(b,current,model,cap):
    available=list(children(current))
    values=model.predict(b.features(current,available,cap,observe_targets=False))
    ranked=zip(available,values)
    return max(ranked,key=lambda row:(row[1],coherent_rank(row[0])))[0]


def traced(b,cap,model):
    s=ZERO
    path=[]
    seen=set()
    for _ in range(3):
        if s!=ZERO:
            seen.add(s)
        if model is not None:
            s=unprobed_action(b,s,model,cap)
        elif not path:
            up=b.low[ZERO].mode1_upper_share > .5
            arm=3*int(up)
            s=s[:arm]+(2,)+s[arm+1:]
        else:
            already=next(i for i,x in enumerate(s) if x)
            arm=already//3
            s=next(s[:i]+(2,)+s[i+1:] for i in range(3*arm,3*arm+3) if s[i]==0)
        path.append(s)
    return path,len(seen)


def main():
    p=Path("results")
    train,external=([Bank(c,p) for c in CASES.values() if c.split==tag] for tag in ("train","external"))
    learned,_=fit(train,observe_targets=False)
    paths,outputs=[],[]
    for b in external:
        for cap in CAPS:
            picks = [
                ("dominant_arm",*traced(b,cap,None)),
                ("light_immediate",*traced(b,cap,learned[0])),
                ("light_return",*traced(b,cap,learned[1])),
                ("inward_templates", [(2,2,2,0,0,0),(0,0,0,2,2,2)],2),
            ]
            for name,queries,calls in picks:
                final=best(b.truth,[ZERO,*queries],cap)
                row=b.truth[final]
                outputs.append(dict(case=b.case.name,cap=cap,policy=name,state=encode(final),
                                    critical_ratio=row.critical_ratio,compliance_ratio=row.compliance_ratio,
                                    coarse_evaluations=calls,fine_evaluations=len(queries)))
                paths.extend(dict(case=b.case.name,cap=cap,policy=name,selection_order=i,state=encode(s))
                             for i,s in enumerate(queries,start=1))
    records=pd.DataFrame(outputs)
    records.to_csv(p/"buckling_single_rail_light_policies.csv",index=False)
    pd.DataFrame(paths).to_csv(p/"buckling_single_rail_light_paths.csv",index=False)
    print(records.groupby(["cap","policy"])[["critical_ratio","compliance_ratio","coarse_evaluations",
                                            "fine_evaluations"]].mean().round(5).to_string())


if __name__=="__main__":
    main()

