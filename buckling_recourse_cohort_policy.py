"""Compare physics baselines and offline first-action values on the frozen split."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from buckling_asymmetric_rail_loocv import Problem
from buckling_recourse_cohort import GROUPS, file
from buckling_single_rail import ZERO, decode, encode
from buckling_single_rail_adaptive import FIRST, template_probes
from buckling_single_rail_policy import CAPS, best, merit, utility


def rows(path):
    table=pd.read_csv(path)
    assert table.state.is_unique
    return {decode(r.state):r for r in table.itertuples(index=False)}


class Recourse:
    def __init__(self,path,c,other):
        raw=[[rows(file(path,c.name,division,j)) for j in (0,1)] for division in (1,2)]
        self.problem=Problem(c,*raw,(c.bias,other))
        self.projection={}
        for rich in (False,True):
            suffix="_enriched" if rich else ""
            preview=pd.read_csv(path/f"buckling_recourse_projection_{c.name}{suffix}.csv")
            self.projection[rich]=[{decode(r.state):r for r in preview[preview.scenario.eq(j)].itertuples(index=False)}
                                   for j in (0,1)]
            assert all(set(m)==set(self.problem.coarse[0]) for m in self.projection[rich])
        self.name=c.name
        self.stats={cap:self.targets(cap) for cap in CAPS}

    def features(self,cap,rich=False):
        p=self.problem
        root=p.features(cap,False)
        shape=[]
        preview=[]
        for s in FIRST:
            access=p.descendants[s]
            scenarios=[]
            for basis in self.projection[rich]:
                trial=basis[s]
                candidate=best(basis,[ZERO,*access],cap)
                terminal=basis[candidate]
                scenarios.append([trial.critical_ratio,trial.compliance_ratio,
                                  trial.mode2/trial.mode1,trial.mode1_upper_share,
                                  terminal.critical_ratio,terminal.compliance_ratio,
                                  utility(terminal,cap),sum(basis[z].compliance_ratio<=cap for z in access)])
            pair=np.asarray(scenarios)
            shape.append(np.r_[pair.mean(axis=0),abs(pair[0]-pair[1])])
            preview.append(pair[:,6].mean())
        return root,np.c_[root,shape],np.asarray(preview)

    def targets(self,cap):
        forecasts,immediate,actual,picks=[],[],[],[]
        for s in FIRST:
            data=np.zeros((2,3))
            finalists=[]
            for j,(coarse,truth) in enumerate(zip(self.problem.coarse,self.problem.truth)):
                route=sorted(self.problem.descendants[s],key=lambda t:merit(coarse[t],cap),reverse=True)[:3]
                delivered=best(truth,[ZERO,*route],cap)
                data[j]=[max(utility(coarse[t],cap) for t in route),utility(truth[s],cap),
                         utility(truth[delivered],cap)]
                finalists.append((route,delivered))
            f,i,t=data.mean(axis=0)
            forecasts.append(f)
            immediate.append(i)
            actual.append(t)
            picks.append(finalists)
        return [np.asarray(x) for x in (forecasts,immediate,actual)]+[picks]


def regressor(x,y):
    return ExtraTreesRegressor(n_estimators=140,max_depth=8,min_samples_leaf=6,
                                random_state=381,n_jobs=1).fit(x,y)


def train(contexts):
    root,physical,instant,end,low,rich_x,rich_q=[],[],[],[],[],[],[]
    fixed={cap:[] for cap in CAPS}
    for data in contexts:
        for cap in CAPS:
            x,z,q=data.features(cap)
            _,zr,qr=data.features(cap,True)
            rich_x.extend(zr)
            rich_q.extend(qr)
            _,y,v,_=data.stats[cap]
            root.extend(x)
            physical.extend(z)
            instant.extend(y)
            end.extend(v)
            low.extend(q)
            fixed[cap].append(v)
    roots=[regressor(root,y) for y in (instant,end)]
    models=[regressor(physical,y) for y in (instant,end,np.asarray(end)-np.asarray(low))]
    enhanced=regressor(rich_x,np.asarray(end)-np.asarray(rich_q))
    return roots,models,enhanced,{cap:np.asarray(v).mean(axis=0) for cap,v in fixed.items()}


def evaluate(context,roots,models,enhanced,fixed):
    reported=[]
    check=[]
    p=context.problem
    all_states=set(p.coarse[0])-{ZERO}
    reduced=template_probes(True)
    wide=template_probes()
    for cap in CAPS:
        root,shape,preview=context.features(cap)
        _,rich_x,rich_q=context.features(cap,True)
        prior,_,known,finalists=context.stats[cap]
        policies=(
            ("fixed_training",fixed[cap],set()),
            ("modal_rule",p.modal(),set()),
            ("root_immediate",roots[0].predict(root),set()),
            ("root_return",roots[1].predict(root),set()),
            ("modal_projection",preview,set()),
            ("projection_immediate",models[0].predict(shape),set()),
            ("projection_return",models[1].predict(shape),set()),
            ("projection_residual",preview+models[2].predict(shape),set()),
            ("enriched_projection",rich_q,set()),
            ("enriched_residual",rich_q+enhanced.predict(rich_x),set()),
            ("template_12",p.physics(cap,reduced),reduced),
            ("template_28",p.physics(cap,wide),wide),
            ("full_coarse",prior,all_states),
            ("conditional_truth",known,all_states),
        )
        for key,scores,visited in policies:
            i=int(scores.argmax())
            s=FIRST[i]
            after=set(p.descendants[s])-visited
            reported.append(dict(case=context.name,cap=cap,policy=key,first=encode(s),
                                 verification_gain_2x=known[i],candidate_fe_before=2*len(visited),
                                 new_fe_after=len(after),total_candidate_fe=2*len(visited)+len(after),
                                 projection_used="projection" in key or "residual" in key,
                                 static_before=12 if key.startswith("enriched") else 0))
            for j,(route,chosen) in enumerate(finalists[i]):
                check.extend(dict(case=context.name,cap=cap,policy=key,scenario=j,
                                  state=encode(t),accepted_2x=chosen==t) for t in (ZERO,*route))
    return reported,check


def main():
    root=Path("results")
    cohorts={role:[Recourse(root,c,bias) for c,bias in GROUPS.values() if c.split==role]
             for role in ("train","external")}
    assert {c.problem.case.length for c in cohorts["train"]}.isdisjoint(
        {c.problem.case.length for c in cohorts["external"]}
    )
    roots,models,enhanced,fixed=train(cohorts["train"])
    data,checks=[],[]
    for test in cohorts["external"]:
        evaluated,picked=evaluate(test,roots,models,enhanced,fixed)
        data.extend(evaluated)
        checks.extend(picked)
    d=pd.DataFrame(data)
    out=pd.DataFrame(checks)
    d.to_csv(root/"buckling_recourse_cohort_predicted.csv",index=False)
    out.to_csv(root/"buckling_recourse_cohort_paths.csv",index=False)
    out[["case","scenario","state"]].drop_duplicates().to_csv(
        root/"buckling_recourse_cohort_4x_selection.csv",index=False
    )
    print(len(cohorts["train"]),len(cohorts["external"]),
          out[["case","scenario","state"]].drop_duplicates().shape[0],flush=True)
    print(d.groupby(["cap","policy"])[["verification_gain_2x","candidate_fe_before","total_candidate_fe"]]
          .mean().round(5).to_string())


if __name__=="__main__":
    main()


