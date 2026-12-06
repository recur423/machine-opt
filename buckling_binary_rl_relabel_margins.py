"""Compare physical safety-margin ordering on common coarse and refined labels."""
from itertools import combinations

import numpy as np
import pandas as pd

from buckling_binary_rl_relabel import STEM,path,save,training


def margin(axial,lateral,buckling):
    limits=np.array([(1.05-axial)/.02,(1.05-lateral)/.02,(buckling-.95)/.05])
    return float(limits.min()),int(limits.argmin())


def audit():
    cases=pd.read_csv(path("binary_search_rl_training_summary")).case
    reports=[]
    transitions=[]
    for name in cases:
        parents,children,legal,features,width,use,_,_=training(name)
        frame=pd.read_csv(path(STEM+"mesh2_"+name))
        refined={(int(x.removed),int(x.added)):x for x in frame.itertuples(index=False)}
        measured={}
        for above,row in zip(parents,features):
            current=tuple(map(float,row[12:15]))
            previous=measured.setdefault(above,current)
            assert current==previous
        pool={}
        for par,child,allow,retain in zip(parents,children,legal,use):
            if retain and allow and child in measured and refined[par].passed and refined[child].passed:
                fine=refined[child]
                low,which=margin(*measured[child])
                high,one=margin(fine.axial,fine.lateral,fine.buckling)
                pool.setdefault(par,{})[child]=(low,high,which,one)
        pairs=0
        reversals=0
        altered_constraints=set()
        for parent,options in pool.items():
            for k,(lo,hi,lo_constraint,hi_constraint) in options.items():
                transitions.append(dict(case=name,parent_removed=parent[0],parent_added=parent[1],
                                        removed=k[0],added=k[1],coarse_margin=lo,refined_margin=hi,
                                        coarse_active=lo_constraint,refined_active=hi_constraint))
                if lo_constraint!=hi_constraint:
                    altered_constraints.add(k)
            for left,right in combinations(options.values(),2):
                width_2=left[1]-right[1]
                if abs(width_2)>.10:
                    pairs+=1
                    reversals+=(left[0]-right[0])*width_2<0
        reports.append(dict(case=name,parents=len(pool),compared=pairs,reversed=reversals,
                            fraction=reversals/pairs if pairs else np.nan,changed_active_layouts=len(altered_constraints)))
    df=pd.DataFrame(reports)
    save(df,"margin_order")
    save(pd.DataFrame(transitions),"margin_order_actions")
    print(df.round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    audit()
