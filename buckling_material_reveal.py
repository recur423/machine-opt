"""Finite-horizon first-action policy with the material state revealed after commitment."""
import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from buckling_allocation_confirmation_cohort import TEST as M
from buckling_bellman_cohort import TEST as K
from buckling_branch_allocation import ROOT
from buckling_branch_cohort import TEST as L
from buckling_budget_policy import geometry, reduced_table, route
from buckling_material_reveal_cohort import TEST
from buckling_recourse_cohort import file
from buckling_recourse_cohort_policy import rows
from buckling_recourse_postreveal import response
from buckling_single_rail import ZERO, decode, encode, level
from buckling_single_rail_adaptive import FIRST
from buckling_single_rail_policy import CAPS, EPS, best, utility


TRAIN = {**K, **L, **M}
CAP = 1.05
P = .5
PRIORS = (.25, .5, .75)
PRIMARY = ("learn_return", "learn_immediate")
SITE = ["case", "scenario", "state"]
KEY = ["group", "scenario", "cap", "prior95", "policy", "case"]
FINE_TAG = "_material_reveal"


def path(tag):
    return ROOT / f"buckling_material_reveal_{tag}.csv"


def make_groups(cases):
    for group in sorted({name[:-1] for name in cases}):
        yield tuple(geometry(ROOT,*cases[group+suffix]) for suffix in ("a","b"))


class Episode:
    def __init__(self, banks, scenario):
        self.banks = banks
        self.scenario = scenario
        self.geometry = banks[0].problem.case
        self.group = self.geometry.name[:-1]
        c = self.geometry
        # Four first actions at the same longitudinal section, one direction per option.
        section = min(int(3*(c.link_position if c.link_width else .5)),2)
        self.actions = [z for z in FIRST if any(z[i] for i in (section,section+3))]
        assert len(self.actions) == 4
        self.names = [b.problem.case.name for b in banks]
        self.low = [b.problem.coarse[scenario] for b in banks]

    def trajectories(self, cap):
        result = {}
        for i, action in enumerate(self.actions):
            for phase, bank in enumerate(self.banks):
                sequence, probed = route(bank,self.scenario,action,cap,3,"physical",None,None)
                states = [ZERO,*sequence]
                assert len(probed)==7 and states[1]==action
                result[i,phase] = states, probed
        return result

    def variables(self, cap):
        c = self.geometry
        info = (c.length,c.lower_height,c.upper_height,c.tie_start/c.length,c.link_width,cap,
                c.reserve_lower,c.reserve_x_lower,c.reserve_x_upper,self.banks[0].problem.biases[self.scenario])
        design = []
        for first in self.actions:
            slot = next(i for i,v in enumerate(first) if v)
            data = []
            for low in self.low:
                r = low[ZERO]
                survival = r.mode1_upper_share if slot>=3 else 1-r.mode1_upper_share
                data.extend([np.log(r.mode1),np.log(r.compliance),*response(r)[2:],survival])
            design.append(np.r_[info,slot//3,slot%3,first[slot],data])
        return np.asarray(design)

    def modal(self, weights):
        r = [low[ZERO] for low in self.low]
        risk = sum(w*(2*row.mode1_upper_share-1)/row.mode1 for w,row in zip(weights,r))
        return next(i for i,z in enumerate(self.actions) if (sum(z[:3])==0)==(risk>0)
                    and sum(z)==2)


def support():
    records = []
    for cohort, cases in (("train",TRAIN),("independent",TEST)):
        for banks in make_groups(cases):
            for j in (0,1):
                e = Episode(banks,j)
                for cap in CAPS:
                    trajectories = e.trajectories(cap)
                    for (index,phase),(states,queries) in trajectories.items():
                        code=encode(e.actions[index])
                        records.extend(dict(cohort=cohort, group=e.group, case=e.names[phase],
                                            scenario=j, cap=cap, first=code, stage=level(z),state=encode(z),
                                            queried=" ".join(map(encode,sorted(queries)))) for z in states)
    frame = pd.DataFrame(records)
    assert len(frame)==40*2*3*4*2*4
    frame.to_csv(path("potential_paths"),index=False)
    train = frame[frame.cohort.eq("train")][SITE].drop_duplicates()
    train.to_csv(path("train_2x_selection"),index=False)
    test = frame[frame.cohort.eq("independent")].copy()
    counterpart = test[test.cap.eq(CAP)][SITE].copy()
    counterpart["case"] = counterpart.case.map(lambda name: name[:-1]+("b" if name.endswith("a") else "a"))
    both = pd.concat([test[SITE],counterpart]).drop_duplicates()
    both.to_csv(path("test_2x_selection"),index=False)
    print("training 2x responses",len(train),"independent/crossed 2x responses",len(both),flush=True)


def medium(cases):
    return {(n,j): rows(file(ROOT,n,2,j,FINE_TAG)) for n in cases for j in (0,1)}


def fine_values(e, trajectories, cap, truth):
    one = np.empty((4,2))
    future = np.empty((4,2))
    chosen = {}
    for (i,k),(states,_) in trajectories.items():
        bank = truth[e.names[k],e.scenario]
        one[i,k] = utility(bank[states[1]],cap)
        final = best(bank,states,cap)
        future[i,k] = utility(bank[final],cap)
        chosen[i,k] = final
    return one,future,chosen


def fit(x, one, q):
    models = {}
    for label, target in (("learn_immediate", one), ("learn_return", q)):
        model = ExtraTreesRegressor(n_estimators=180,max_depth=8,min_samples_leaf=6,
                                    n_jobs=2,random_state=213).fit(x,target)
        model.n_jobs = 1
        models[label] = model
    return models


def choose(scores, fallback):
    tied = np.flatnonzero(np.isclose(scores,np.max(scores),atol=1e-9,rtol=0.))
    return fallback if fallback in tied else int(tied[0])


def validate_training(x, one, q, labels):
    x, one, q = map(np.asarray,(x,one,q))
    cohort = labels.group.str[0].to_numpy()
    entries = []
    for held in sorted(set(cohort)):
        train = cohort != held
        validation = ~train
        models = fit(x[train],one[train],q[train])
        test = labels.loc[validation].copy()
        for label,model in models.items():
            test[label] = model.predict(x[validation]).mean(axis=1)
        for key,rows in test.groupby(["group","scenario","cap"]):
            available=rows[["return_95","return_70"]].mean(axis=1)
            for label in models:
                picked=rows[label].idxmax()
                entries.append(dict(group=key[0],scenario=key[1],cap=key[2],policy=label,
                                    first=rows.loc[picked,"first"],gain=available.loc[picked]))
    result = pd.DataFrame(entries)
    assert len(result)==336
    result.to_csv(path("leave_family_out"),index=False)
    print("training leave-one-cohort-out")
    print(result[result.cap.eq(CAP)].groupby("policy").gain.mean().mul(100).round(5).to_string())


def train():
    truth = medium(TRAIN)
    control, future, x, detail = [], [], [], []
    for banks in make_groups(TRAIN):
        for j in (0,1):
            e = Episode(banks,j)
            for cap in CAPS:
                one,q,_ = fine_values(e,e.trajectories(cap),cap,truth)
                x.extend(e.variables(cap))
                control.extend(one-one.mean(axis=0))
                future.extend(q-q.mean(axis=0))
                for i,a in enumerate(e.actions):
                    detail.append(dict(group=e.group,scenario=j,cap=cap,first=encode(a),
                                       immediate_95=one[i,0],immediate_70=one[i,1],
                                       return_95=q[i,0],return_70=q[i,1]))
    assert len(x)==28*2*3*4
    labels = pd.DataFrame(detail)
    labels.to_csv(path("train_labels"),index=False)
    validate_training(x,control,future,labels)
    return fit(x,control,future)


def projection(banks):
    return [reduced_table(b.problem.case, b.problem.biases[1]) for b in banks]


def decisions(e, cap, weights, models, return_paths, previews):
    features = e.variables(cap)
    modal = e.modal(weights)
    selected = {policy:choose(model.predict(features)@weights,modal) for policy,model in models.items()}
    selected["modal"] = modal
    instant = [sum(w*utility(low[action],cap) for w,low in zip(weights,e.low)) for action in e.actions]
    selected["coarse_immediate"] = choose(instant,modal)
    rank_projection, rank_full = [], []
    for i,action in enumerate(e.actions):
        engineering = 0.
        simulation = 0.
        for phase, w in enumerate(weights):
            descendants = e.banks[phase].problem.descendants[action]
            view = previews[phase][e.scenario]
            engineering += w*max(utility(view[s],cap) for s in [ZERO,*descendants])
            counterfactual_states, _ = return_paths[i,phase]
            simulation += w*max(utility(e.low[phase][s],cap) for s in counterfactual_states)
        rank_projection.append(engineering)
        rank_full.append(simulation)
    selected["projected_recourse"] = choose(rank_projection,modal)
    selected["coarse_recourse"] = choose(rank_full,modal)
    return selected


def freeze():
    models = train()
    result, info, queried = [], [], []
    for banks in make_groups(TEST):
        projected = projection(banks)
        for j in (0,1):
            e = Episode(banks,j)
            for cap in CAPS:
                ret = e.trajectories(cap)
                offline_full_counts = sum(len(set().union(*(ret[i,k][1] for i in range(4)))) for k in (0,1))
                for p in PRIORS:
                    selection = decisions(e,cap,np.asarray([p,1-p]),models,ret,projected)
                    for policy,index in selection.items():
                        protocol = dict(group=e.group,scenario=j,cap=cap,prior95=p,policy=policy,
                                        first=encode(e.actions[index]))
                        before={"coarse_immediate":8,"coarse_recourse":offline_full_counts}.get(policy,0)
                        if policy=="coarse_recourse":
                            counts=(before,before)
                        else:
                            counts=(before+7,before+7) if before==0 else (before+6,before+6)
                        info.append(dict(protocol,additional_coarse_before_reveal=before,
                                         total_unique_coarse95=counts[0],total_unique_coarse70=counts[1]))
                        for k,name in enumerate(e.names):
                            states,probes = ret[index,k]
                            result.extend(dict(protocol,case=name,state=encode(s),stage=level(s)) for s in states)
                            queried.append(dict(protocol,case=name,after_probes=" ".join(map(encode,sorted(probes)))))
        print("frozen",banks[0].problem.case.name[:-1],flush=True)
    paths,meta,queries=map(pd.DataFrame,(result,info,queried))
    assert paths.groupby(KEY).state.nunique().eq(4).all() and not queries.duplicated(KEY).any()
    assert paths.groupby(KEY[:-1])["first"].nunique().eq(1).all()
    paths.to_csv(path("paths"),index=False)
    meta.to_csv(path("costs"),index=False)
    queries.to_csv(path("after_reveal_queries"),index=False)
    selected=paths[SITE].drop_duplicates()
    selected.to_csv(path("4x_selection"),index=False)
    print("4x compared layout responses",len(selected),flush=True)


def selection(truth, plans):
    output=[]
    for key,g in plans.groupby(KEY):
        h=dict(zip(KEY,key))
        vals=truth[h["case"],h["scenario"]]
        choice=best(vals,list(map(decode,g.state)),h["cap"])
        r=vals[choice]
        output.append(dict(h,first=g["first"].iloc[0],state=encode(choice),
                           gain=utility(r,h["cap"]),compliance=r.compliance_ratio))
    return pd.DataFrame(output)


def knowledge():
    truth = medium(TEST)
    results=[]
    per_action=[]
    for banks in make_groups(TEST):
        for j in (0,1):
            e=Episode(banks,j)
            ret=e.trajectories(CAP)
            one,r,_ = fine_values(e,ret,CAP,truth)
            revealing,blind=[],[]
            for i,a in enumerate(e.actions):
                union=set(ret[i,0][0]+ret[i,1][0])
                z = [{s:utility(truth[n,j][s],CAP) for s in union} for n in e.names]
                adaptive=.5*(max(z[0].values())+max(z[1].values()))
                fixed=max(.5*(z[0][s]+z[1][s]) for s in union)
                assert adaptive+1e-10>=fixed
                revealing.append(adaptive)
                blind.append(fixed)
                per_action.append(dict(group=e.group,scenario=j,first=encode(a),
                                       recourse95=r[i,0],recourse70=r[i,1],known_late=adaptive,unchanged=fixed))
            baseline=r.mean(axis=1)
            incident=one.mean(axis=1)
            results.append(dict(group=e.group,scenario=j,
                                realized_greedy=baseline[choose(incident,e.modal([.5,.5]))],best_shared_first=baseline.max(),
                                material_known_before=r.max(axis=0).mean(),best_material_reveal=max(revealing),
                                best_frozen_future=max(blind),value_of_reveal=max(revealing)-max(blind),
                                value_of_early_knowledge=r.max(axis=0).mean()-baseline.max()))
    d=pd.DataFrame(results)
    d.to_csv(path("2x_information_bounds"),index=False)
    pd.DataFrame(per_action).to_csv(path("2x_information_action"),index=False)
    print(d.select_dtypes("number").drop(columns="scenario").mean().mul(100).round(5).to_string())


def prior_effect(result):
    trial = result.copy()
    trial["weighted_gain"] = trial.gain * np.where(trial.case.str.endswith("a"),trial.prior95,1-trial.prior95)
    cols = ["cap","prior95","policy","group","scenario"]
    expected = trial.groupby(cols,as_index=False).weighted_gain.sum()
    expected.to_csv(path("4x_expected_by_prior"),index=False)
    primary = expected[expected.cap.eq(CAP)].groupby(["policy","prior95"]).weighted_gain.mean().unstack()
    print("Fourfold expected gain by prior")
    print(primary.mul(100).round(5).to_string())
    only = result[result.cap.eq(CAP)]
    choices = only.groupby(["group","scenario","policy","prior95"],as_index=False).first()
    changes = (choices.groupby(["group","scenario","policy"])["first"].nunique().reset_index(name="choices"))
    changes.to_csv(path("4x_prior_responses"),index=False)


def fixed_first_counterfactual(plans):
    decided = plans[plans.cap.eq(CAP) & plans.prior95.eq(P) & plans.policy.eq(PRIMARY[0])]
    root = decided.groupby(["group","scenario"])["first"].first()
    support = pd.read_csv(path("potential_paths"))
    truth = medium(TEST)
    rows = []
    for (group,j),code in root.items():
        available = support[support.group.eq(group)&support.scenario.eq(j)&support.cap.eq(CAP)&support["first"].eq(code)]
        options = sorted(set(map(decode,available.state)),key=lambda z:(level(z),z))
        cases = [group+"a",group+"b"]
        data = [truth[n,j] for n in cases]
        fixed = max(options,key=lambda z:.5*sum(utility(bank[z],CAP) for bank in data))
        for n,bank in zip(cases,data):
            conditional = best(bank,options,CAP)
            rows.append(dict(group=group,scenario=j,case=n,first=code,adaptive=encode(conditional),fixed=encode(fixed),
                             adaptive_gain_2x=utility(bank[conditional],CAP),fixed_gain_2x=utility(bank[fixed],CAP)))
    out=pd.DataFrame(rows)
    assert len(out)==48
    out.to_csv(path("8x_information_manifest"),index=False)
    return pd.concat([out.rename(columns={k:"state"})[SITE] for k in ("adaptive","fixed")]).drop_duplicates()


def check_counterfactual(fine):
    source=pd.read_csv(path("8x_information_manifest"))
    review=[]
    for r in source.itertuples(index=False):
        bank=fine[r.case,r.scenario]
        separate=bank[decode(r.adaptive)]
        common=bank[decode(r.fixed)]
        review.append(dict(adaptive_gain_8x=utility(separate,CAP),fixed_gain_8x=utility(common,CAP),
                           adaptive_compliance_8x=separate.compliance_ratio,fixed_compliance_8x=common.compliance_ratio))
    table=source.join(pd.DataFrame(review))
    table.to_csv(path("8x_fixed_first_information"),index=False)
    d=table.groupby(["group","scenario"])[["adaptive_gain_8x","fixed_gain_8x"]].mean()
    effect=d.adaptive_gain_8x-d.fixed_gain_8x
    print("Fixed first information payoff",effect.mean()*100,
          "positive",int((effect>1e-7).sum()),"negative",int((effect<-1e-7).sum()))


def four():
    plans=pd.read_csv(path("paths"))
    truth = {(n,j):rows(file(ROOT,n,4,j,FINE_TAG)) for n in TEST for j in (0,1)}
    out=selection(truth,plans)
    out.to_csv(path("4x"),index=False)
    prior_effect(out)
    a=out[out.cap.eq(CAP)&out.prior95.eq(P)]
    assert len(a)==288
    a.to_csv(path("8x_manifest"),index=False)
    baseline=a[SITE].drop_duplicates().assign(state=encode(ZERO))
    base=pd.concat([a[SITE],baseline]).drop_duplicates()
    selected=pd.concat([base,fixed_first_counterfactual(plans)]).drop_duplicates()
    print("Additional fixed first comparison responses",len(selected)-len(base))
    selected.to_csv(path("8x_selection"),index=False)
    print("8x verification layouts",len(selected),flush=True)
    print(a.groupby("policy").gain.mean().mul(100).round(5).to_string())


def eight():
    a=pd.read_csv(path("8x_manifest"))
    truth={(n,j):rows(file(ROOT,n,8,j,FINE_TAG)) for n in TEST for j in (0,1)}
    estimates=[]
    for r in a.itertuples(index=False):
        actual=truth[r.case,r.scenario][decode(r.state)]
        keys={k:getattr(r,k) for k in KEY}
        estimates.append(dict(keys,gain_8x=utility(actual,r.cap),
                              comp_8x=actual.compliance_ratio,feasible_8x=actual.compliance_ratio<=r.cap+EPS))
    combined=a.merge(pd.DataFrame(estimates),on=KEY,validate="one_to_one")
    combined.to_csv(path("8x"),index=False)
    check_counterfactual(truth)
    print(combined.groupby("policy")[["gain","gain_8x","feasible_8x"]].mean().mul(100).round(5).to_string())
    rng=np.random.default_rng(222)
    effects=[]
    for scale,k in ((4,"gain"),(8,"gain_8x")):
        t=combined.pivot_table(index="group",columns="policy",values=k)
        assert len(t)==12
        for ref in t.columns:
            if ref==PRIMARY[0]:
                continue
            df=100*(t[PRIMARY[0]]-t[ref]).to_numpy()
            lo,hi=np.quantile(rng.choice(df,(25000,len(df))).mean(axis=1),[.025,.975])
            effects.append(dict(scale=scale,other=ref,delta_pp=df.mean(),lower=lo,upper=hi,
                                wins=int((df>1e-7).sum()),losses=int((df<-1e-7).sum()),
                                ties=int((abs(df)<=1e-7).sum())))
    p=pd.DataFrame(effects)
    p.to_csv(path("paired"),index=False)
    print(p[p["scale"].eq(8)].round(5).to_string(index=False))


def verify():
    for label, cases, scale, manifest in (
        ("coarse",TEST,1,None),("train",TRAIN,2,"train_2x_selection"),("test",TEST,2,"test_2x_selection"),
        ("4x",TEST,4,"4x_selection"),("8x",TEST,8,"8x_selection"),
    ):
        f = pd.concat([pd.read_csv(file(ROOT,n,scale,j,"" if scale==1 else FINE_TAG))
                       for n in cases for j in (0,1)],ignore_index=True)
        assert not f.duplicated(SITE).any()
        assert f.assign(group=f.case.str[:-1]).groupby("group").hard_cells.nunique().eq(1).all()
        assert f.force_residual.lt(1e-7).all() and f.eigen_residual.lt(1e-6).all()
        if manifest:
            s=pd.read_csv(path(manifest))
            assert len(f)==len(s)==len(s.merge(f[SITE],on=SITE,validate="one_to_one"))
        else:
            assert len(f)==11184
        print(label,len(f),f.force_residual.max(),f.eigen_residual.max(),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices=("support","freeze","knowledge","four","eight","verify"))
    args=cli.parse_args()
    {"support":support,"freeze":freeze,"knowledge":knowledge,"four":four,"eight":eight,"verify":verify}[args.stage]()

