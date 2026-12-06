"""Offline first-action values with pressure allocation revealed after one move."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from buckling_single_rail import CASES, ZERO, children, encode
from buckling_single_rail_load_reveal import reflect
from buckling_single_rail_policy import Bank, CAPS, best, merit, utility


FIRST = tuple(children(ZERO))


def extends(s,t):
    return all(x==0 or x==y for x,y in zip(s,t))


def template_probes(small=False):
    selected=set(FIRST) if not small else {(0,0,2,0,0,0),(0,0,0,0,0,2)}
    for arm,direction in product((0,1),(1,2)):
        s=[0]*6
        s[arm*3:arm*3+3]=[direction]*3
        selected.add(tuple(s))
    for i,a,b in product(range(3),(1,2),(1,2)):
        s=[0]*6
        s[i]=a
        s[i+3]=b
        if not small or a==b:
            selected.add(tuple(s))
    assert len(selected)==(12 if small else 28)
    return selected


class Experiment:
    def __init__(self,bank):
        self.case=bank.case
        self.bank=bank
        self.coarse=(bank.low,{s:bank.low[reflect(s)] for s in bank.low})
        self.truth=(bank.truth,{s:bank.truth[reflect(s)] for s in bank.truth})
        self.descendants={s:[t for t in bank.low if extends(s,t)] for s in FIRST}

    def features(self,cap,observe_targets=True):
        seen=self.bank.features(ZERO,FIRST,cap,observe_targets=observe_targets)
        mirror=self.bank.features(ZERO,[reflect(s) for s in FIRST],cap,observe_targets=observe_targets)
        return np.c_[(seen+mirror)/2,np.abs(seen-mirror)]

    def records(self,cap):
        paths=np.empty((len(FIRST),2),dtype=object)
        expected=np.zeros(len(FIRST))
        score=np.zeros(len(FIRST))
        first_score=np.zeros(len(FIRST))
        for i,s in enumerate(FIRST):
            for j,(coarse,truth) in enumerate(zip(self.coarse,self.truth)):
                follow=self.descendants[s]
                coarse_shortlist=sorted(follow,key=lambda k:merit(coarse[k],cap),reverse=True)[:3]
                selected=best(truth,[ZERO,*coarse_shortlist],cap)
                paths[i,j]=tuple(coarse_shortlist)
                expected[i] += utility(truth[selected],cap)/2
                score[i] += max(utility(coarse[t],cap) for t in coarse_shortlist)/2
                first_score[i] += utility(truth[s],cap)/2
        return paths,expected,score,first_score

    def prior(self,cap,probes):
        out=[]
        for s in FIRST:
            candidates=[t for t in probes if extends(s,t)]
            out.append(sum(max(utility(rows[t],cap) for t in candidates) for rows in self.coarse)/2)
        return np.asarray(out)

    def tie(self,s):
        return -sum(row[s].compliance_ratio for row in self.coarse)


def main():
    path=Path("results")
    train,external=([Experiment(Bank(c,path)) for c in CASES.values() if c.split==name and c.bias!=0.]
                    for name in ("train","external"))
    x,plain,y=[],[],[]
    train_returns={cap:[] for cap in CAPS}
    for e in train:
        for cap in CAPS:
            _,expect,_,one=e.records(cap)
            x.extend(e.features(cap))
            plain.extend(e.features(cap,False))
            y.extend(zip(one,expect))
            train_returns[cap].append(expect)
    y=np.asarray(y)
    models=[ExtraTreesRegressor(n_estimators=100,max_depth=7,min_samples_leaf=5,random_state=170,
                                n_jobs=1).fit(x,y[:,i]) for i in range(2)]
    light=ExtraTreesRegressor(n_estimators=100,max_depth=7,min_samples_leaf=5,random_state=170,
                              n_jobs=1).fit(plain,y[:,1])
    result,picks=[],[]
    template=template_probes()
    reduced=template_probes(True)
    def properties(e):
        c=e.case
        root=e.bank.low[ZERO]
        return [c.length,c.link_position if c.link_width else .5,c.link_width,abs(c.bias),
                int(c.tag=="Shore70"),root.mode2/root.mode1]
    physical=np.asarray([properties(e) for e in train])
    scale=np.maximum(physical.std(axis=0),1e-6)
    for e in external:
        nearest=np.linalg.norm((physical-properties(e))/scale,axis=1).argmin()
        for cap in CAPS:
            trajectories,expect,coarse_lookahead,_=e.records(cap)
            myopic=e.prior(cap,set(FIRST))
            small=e.prior(cap,template)
            feature=e.features(cap)
            policies=(
                ("coarse_immediate",myopic,set(FIRST)),
                ("mixed_templates_12",e.prior(cap,reduced),reduced),
                ("coarse_templates",small,template),
                ("coarse_all",coarse_lookahead,set(e.bank.low)-{ZERO}),
                ("learned_immediate",models[0].predict(feature),set(FIRST)),
                ("learned_return",models[1].predict(feature),set(FIRST)),
                                ("light_return",light.predict(e.features(cap,False)),set()),
                ("fixed_from_training",np.mean(train_returns[cap],axis=0),set()),
                ("nearest_training",train_returns[cap][nearest],set()),
                ("link_first",np.eye(len(FIRST))[list(FIRST).index(tuple(
                    2 if k==int(np.clip(3*(e.case.link_position if e.case.link_width else .5),0,2))
                    else 0 for k in range(6)
                ))],set()),
                ("truth_best_first_same_continuation",expect,set(e.bank.low)-{ZERO}),
            )
            for method,scores,probes in policies:
                i=max(range(len(FIRST)),key=lambda i:(scores[i],e.tie(FIRST[i])
                      if FIRST[i] in probes else 0.))
                s=FIRST[i]
                result.append(dict(case=e.case.name,cap=cap,policy=method,first=encode(s),
                                   expected_improvement=expect[i],coarse_before=len(probes),
                                   candidate_continuation=len(e.descendants[s])-1,
                                   coarse_new_after=len(set(e.descendants[s])-probes),
                                   total_coarse=len(set(e.descendants[s])|probes)))
                for j in range(2):
                    for t in trajectories[i,j]:
                        picks.append(dict(case=e.case.name,cap=cap,policy=method,
                                          reveal=j,physical_state=encode(t),
                                          simulation_state=encode(t if j==0 else reflect(t))))
    r=pd.DataFrame(result)
    r.to_csv(path/"buckling_single_rail_adaptive_policies.csv",index=False)
    pd.DataFrame(picks).to_csv(path/"buckling_single_rail_adaptive_paths.csv",index=False)
    print("training",len(train),"heldout",len(external),"labels",len(x))
    print(r.groupby(["cap","policy"])[["expected_improvement","coarse_before",
                                     "candidate_continuation","total_coarse"]].mean().round(5).to_string())


if __name__=="__main__":
    main()



