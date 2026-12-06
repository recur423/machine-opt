"""Exploratory leave-one-geometry-out first actions for asymmetric twin arms."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from buckling_asymmetric_rail import TRIALS
from buckling_single_rail import CASES, ZERO, decode, encode
from buckling_single_rail_adaptive import FIRST, extends, reflect, template_probes
from buckling_single_rail_policy import Bank, CAPS, best, merit, utility


def read(path,name,scale,mode):
    frame=pd.read_csv(path/f"buckling_asymmetric_rail_{scale}x_{name}_load{mode}.csv")
    assert len(frame)==233 and frame.state.is_unique
    return {decode(r.state):r for r in frame.itertuples(index=False)}


class Problem:
    def __init__(self,case,coarse,truth,biases):
        self.case=case
        self.coarse=coarse
        self.truth=truth
        self.biases=np.array(biases)
        self.descendants={s:tuple(t for t in coarse[0] if extends(s,t)) for s in FIRST}
        assert len(coarse[0])==233 and all(set(r)==set(coarse[0]) for r in (*coarse,*truth))

    @classmethod
    def symmetric(cls,bank):
        sym=lambda rows: {state:rows[reflect(state)] for state in rows}
        return cls(bank.case,(bank.low,sym(bank.low)),(bank.truth,sym(bank.truth)),(bank.case.bias,-bank.case.bias))

    @classmethod
    def direct(cls,case,minus,path):
        cells = [[read(path,case.name,level,k) for k in range(2)] for level in (1,2)]
        return cls(case,*cells,(case.bias,minus))

    def arm_share(self,j,state):
        q=self.coarse[j][state]
        shares=[q.mode1_upper_share,q.mode2_upper_share]
        if self.case.name.startswith("T") and j==1:
            shares=[1-t for t in shares]
        return shares

    def features(self,cap,full):
        c=self.case
        state=(c.length,c.tie_start/c.length,c.link_width,cap,c.reserve_lower,
               c.reserve_x_lower,c.reserve_x_upper,int(c.tag=="Shore70"))
        root=[self.coarse[j][ZERO] for j in (0,1)]
        x=[]
        for action in FIRST:
            idx=next(i for i,q in enumerate(action) if q)
            arm,site=divmod(idx,3)
            vector=[]
            for j,u in enumerate(root):
                shares=self.arm_share(j,ZERO)
                arm_risk=shares[0] if arm else 1-shares[0]
                part=(shares[1] if arm else 1-shares[1])
                vector.append([(.5+self.biases[j] if arm else .5-self.biases[j]),
                               np.log(u.mode1),np.log(u.compliance),u.mode2/u.mode1,arm_risk,part])
                if full:
                    w=self.coarse[j][action]
                    sw=self.arm_share(j,action)[0]
                    vector[-1].extend((w.critical_ratio,w.compliance_ratio,w.mode2/w.mode1,
                                       sw if arm else 1-sw,w.spanning_arms,w.spanning_cells/u.hard_cells))
            value=np.asarray(vector)
            x.append(np.r_[state,arm,site,action[idx],value.mean(axis=0),abs(value[0]-value[1])])
        return np.asarray(x)

    def response(self,cap):
        instant,actual,forecast,paths=[],[],[],[]
        for s in FIRST:
            first,chosen,reported=0.,0.,0.
            queried=[]
            for shadow,truth in zip(self.coarse,self.truth):
                possible=self.descendants[s]
                terminals=sorted(possible,key=lambda t:merit(shadow[t],cap),reverse=True)[:3]
                keep=best(truth,[ZERO,*terminals],cap)
                first+=utility(truth[s],cap)/2
                chosen+=utility(truth[keep],cap)/2
                reported+=max(utility(shadow[t],cap) for t in terminals)/2
                queried.append(encode(keep))
            instant.append(first)
            actual.append(chosen)
            forecast.append(reported)
            paths.append(queried)
        return np.asarray(instant),np.asarray(actual),np.asarray(forecast),paths

    def physics(self,cap,evaluated):
        result=[]
        for s in FIRST:
            options=[x for x in evaluated if extends(s,x)]
            result.append(sum(max(utility(y[t],cap) for t in options) for y in self.coarse)/2)
        return np.asarray(result)

    def modal(self):
        shares=[self.arm_share(j,ZERO)[0] for j in (0,1)]
        val=np.mean([shares[j]/self.coarse[j][ZERO].mode1 for j in (0,1)])
        total=np.mean([1/self.coarse[j][ZERO].mode1 for j in (0,1)])
        arm=int(val>total*.5)
        c=self.case
        part=int(np.clip(3*(c.link_position if c.link_width else .5),0,2))
        return np.asarray([int(first[arm*3+part]==2) for first in FIRST])


def long_fit(banks):
    x,full_x,y0,y1=[],[],[],[]
    for b in banks:
        for cap in CAPS:
            a,v,_,_=b.response(cap)
            x.extend(b.features(cap,False))
            full_x.extend(b.features(cap,True))
            y0.extend(a)
            y1.extend(v)
    def tree(mat,labels):
        return ExtraTreesRegressor(n_estimators=100,max_depth=7,min_samples_leaf=5,
                                    random_state=341,n_jobs=1).fit(mat,labels)
    return (tree(x,y0),tree(x,y1),tree(full_x,y1),
            {cap:np.asarray(y1).reshape(len(banks),len(CAPS),-1)[:,j].mean(axis=0)
             for j,cap in enumerate(CAPS)})


def main():
    p=Path("results")
    stable=[Problem.symmetric(Bank(c,p)) for c in CASES.values() if c.split=="train" and c.bias!=0.]
    cases=[Problem.direct(c,other,p) for c,other in TRIALS.values()]
    records=[]
    for test in cases:
        folds=stable+[c for c in cases if c.case.name!=test.case.name]
        immediate,learned,full,votes=long_fit(folds)
        for cap in CAPS:
            _,score,coarse,paths=test.response(cap)
            sample=test.features(cap,False)
            methods=(
                ("modal_rule",test.modal(),0),
                ("fixed_training",votes[cap],0),
                ("light_immediate",immediate.predict(sample),0),
                ("light_return",learned.predict(sample),0),
                ("full_return",full.predict(test.features(cap,True)),24),
                ("template_12",test.physics(cap,template_probes(True)),24),
                ("template_28",test.physics(cap,template_probes()),56),
                ("coarse_all",coarse,464),
                ("ideal_first_same_continuation",score,0)
            )
            for name,rank,cost in methods:
                i=int(rank.argmax())
                records.append(dict(case=test.case.name,cap=cap,policy=name,coarse_before=cost,
                                    first=encode(FIRST[i]),expected_gain=score[i],
                                    retained0=paths[i][0],retained1=paths[i][1]))
    data=pd.DataFrame(records)
    data.to_csv(p/"buckling_asymmetric_rail_loocv.csv",index=False)
    print(data.groupby(["cap","policy"]).expected_gain.mean().round(6).to_string())
    print(data.query("cap == 1.05").pivot(index="case",columns="policy",values="expected_gain")
          .round(6).to_string())


if __name__=="__main__":
    main()

