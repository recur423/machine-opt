"""Finite-horizon reinforcement learning with equal-cost single and paired edits."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product

import joblib
import numpy as np
import pandas as pd
from scipy.special import ndtr

from buckling_direct_stage_policy import CHILDREN, CODES, ROOT, LAYOUTS, Tape, State, MASKS, FIT, path, calc
from buckling_paired_service_data import CASES
from buckling_service_policy import model_fit


LIMITS=(1.025,1.05)
BUDGET=3
METHODS=("single_physics","paired_physics","paired_immediate","paired_rollout","paired_q")
MANIFEST="paired_service_verified"


@lru_cache
def edits(source,maximum,pairs):
    singles={i:(i,) for i in CHILDREN[source]}
    if maximum>=2 and pairs:
        for i in CHILDREN[source]:
            for j in CHILDREN[i]:
                singles[j]=tuple(sorted(set(singles.get(j,())+(i,))))
    return tuple(singles.items())


class PairedTape(Tape):
    def __init__(self,n,cap,*,floor=None):
        super().__init__(n)
        self.cap=cap
        self.floor=floor
        self.safe&=(self.real[:,:,:2]<=cap*(1.+1.e-10)).all(axis=(1,2))
        if floor is not None:
            self.safe&=(self.real[:,:,2]>=floor).all(axis=1)
        self.excluded=(self.lower>cap*(1.+1.e-10)).any(axis=(1,2))
        assert not (self.safe&self.excluded).any()
        self._contexts={}

    def attempt(self,state,dst,cost):
        assert (dst,dict(edits(state.current,cost,True))[dst]) in edits(state.current,cost,True)
        assert dst not in state.rejected and not self.excluded[dst]
        if not self.safe[dst]:
            return State(state.current,tuple(sorted((*state.rejected,dst)))),0.
        return State(dst),self.merit[dst]-self.merit[state.current]

    def options(self,state,remaining,pairs):
        s=state.current
        found=edits(s,remaining,pairs)
        if not found:
            return ()
        if s not in self._contexts:
            plan=self.cheap*(self.real[s]/self.cheap[s])
            safe=ndtr((self.cap-plan[:,:,:2])/.016).prod(axis=(1,2))
            if self.floor is not None:
                safe*=ndtr((plan[:,:,2]-self.floor)/.025).prod(axis=1)
            safe[self.excluded]=0.
            gain=plan[:,:,2].min(axis=1)-1.-self.merit[s]
            self._contexts[s]=plan,safe,gain
        plan,safe,gain=self._contexts[s]
        @lru_cache
        def future(j,left):
            score=max(0.,gain[j])
            ahead=[safe[k]*future(k,left-len(a)) for k,a in edits(j,left,pairs)
                   if 0<len(a)<=left and safe[k]>0.] if left else []
            return max([score,*ahead])
        out=[]
        for j,a in found:
            c=len(a)
            if self.excluded[j] or j in state.rejected or c>remaining:
                continue
            intermediate=plan[np.asarray(a),:,:]
            synergy=(plan[j,:,2]-plan[s,:,2])-(intermediate[:,:,2]-plan[s,:,2]).sum(axis=0)
            worst=intermediate[:,:,:2].max(axis=(0,1))
            best=intermediate[:,:,:2].min(axis=(0,1))
            current=safe[j]*max(0.,gain[j])
            forecast=safe[j]*future(j,remaining-c)
            x=np.r_[self.geo,LAYOUTS[s],LAYOUTS[j],self.real[s].ravel(),self.cheap[j].ravel(),plan[j].ravel(),
                    (self.cap-self.lower[j]).ravel(),self.cap-worst,self.cap-best,synergy,
                    current,forecast,gain[j],self.cap,remaining,c,len(state.rejected)]
            assert np.isfinite(x).all()
            out.append((j,c,a,forecast,x))
        return tuple(out)

    def ceiling(self,pairs):
        best={ROOT}
        for i in range(len(CODES)):
            if i not in best:
                continue
            best.update(j for j,a in edits(i,3,pairs) if self.safe[j])
        return max(self.merit[j] for j in best)


def decide(options,mode,model,left):
    if not options:
        return None
    if mode.endswith("physics"):
        scores=[r[3] for r in options]
    else:
        scores=model[mode][left].predict([r[-1] for r in options])
    i=max(range(len(options)),key=lambda j:(scores[j],options[j][3],-options[j][1],-j))
    return options[i] if scores[i]>1.e-8 else None


def train(*,floor=None,suffix=""):
    rng=np.random.default_rng(71719)
    by_stage={k:[] for k in range(1,BUDGET+1)}
    for n,cap in product(FIT,LIMITS):
        t=PairedTape(n,cap,floor=floor)
        @lru_cache
        def moves(s,left):
            return t.options(s,left,True)
        @lru_cache
        def tail(s,left):
            if not left:
                return t.merit[s.current]
            action=decide(moves(s,left),"paired_physics",None,left)
            if action is None:
                return t.merit[s.current]
            i,c,*_=action
            ne,_=t.attempt(s,i,c)
            return tail(ne,left-c)
        seen=set()
        for replay in range(22):
            s=State()
            left=BUDGET
            while left:
                possible=moves(s,left)
                if not possible:
                    break
                if (s,left) not in seen:
                    seen.add((s,left))
                    first=np.argsort([-r[3] for r in possible],kind="stable")
                    query=set(first[:min(10,len(first))])
                    query.update(rng.choice(len(possible),min(8,len(possible)),replace=False))
                    for a in sorted(query):
                        i,c,_,_,x=possible[a]
                        ne,r=t.attempt(s,i,c)
                        support=moves(ne,left-c) if left>c else ()
                        xnext=np.asarray([o[-1] for o in support],dtype=np.float32)
                        by_stage[left].append((n,x,r,tail(ne,left-c)-t.merit[s.current],left-c,xnext))
                if replay==0:
                    command=decide(possible,"paired_physics",None,left)
                else:
                    command=possible[int(rng.integers(len(possible)))]
                if command is None:
                    break
                i,c,*_=command
                s,_=t.attempt(s,i,c)
                left-=c
    model={k:{} for k in METHODS if not k.endswith("physics")}
    summaries=[]
    for stage in range(1,BUDGET+1):
        geom,x,r,d,rest,next_=zip(*by_stage[stage])
        x=np.asarray(x)
        result=np.asarray(r).copy()
        for left in range(1,stage):
            index=[i for i,s in enumerate(rest) if s==left and len(next_[i])]
            if index:
                segments=[next_[i] for i in index]
                scores=model["paired_q"][left].predict(np.concatenate(segments))
                starts=np.r_[0,np.cumsum([len(q) for q in segments])[:-1]]
                result[index]+=np.maximum(0.,np.maximum.reduceat(scores,starts))
        for key,truth in zip(model,(r,d,result)):
            model[key][stage]=model_fit(x,truth)
        summaries.append(dict(remaining=stage,geometries=len(set(geom)),transitions=len(x),
                              instantaneous=np.mean(r),rollout=np.mean(d),q_target=np.mean(result)))
    out=pd.DataFrame(summaries)
    out.to_csv(path("paired_service_training"+suffix),index=False)
    print(out.round(5).to_string(index=False),flush=True)
    return model


def evaluate(model,*,floor=None,suffix=""):
    rows=[]
    states=[]
    for n,cap in product(CASES,LIMITS):
        t=PairedTape(n,cap,floor=floor)
        upper_single=t.ceiling(False)
        upper_pair=t.ceiling(True)
        for policy in METHODS:
            s=State()
            left=BUDGET
            used=0
            accepted=0
            pairs=0
            trials=0
            while left:
                options=t.options(s,left,policy!="single_physics")
                action=decide(options,policy,model,left)
                if action is None:
                    break
                j,c,a,_,_=action
                ne,r=t.attempt(s,j,c)
                trials+=1
                okay=ne.current==j
                rows.append(dict(case=n,cap=cap,policy=policy,attempt=trials,weight=c,source=CODES[s.current],
                                 target=CODES[j],constituents="|".join(CODES[x] for x in a),
                                 accepted=okay,delta_gain=r))
                used+=c
                left-=c
                accepted+=c if okay else 0
                pairs+=okay and c==2
                s=ne
            assert used<=BUDGET and t.merit[s.current]<=upper_pair+1.e-9
            states.append(dict(case=n,cap=cap,policy=policy,used=used,accepted=accepted,
                               trials=trials,paired_moves=pairs,final_2x=CODES[s.current],
                               gain_2x=t.merit[s.current],ceiling_single=upper_single,ceiling_pair=upper_pair))
    steps,res=pd.DataFrame(rows),pd.DataFrame(states)
    steps.to_csv(path("paired_service_paths"+suffix),index=False)
    res.to_csv(path("paired_service_2x"+suffix),index=False)
    print(res.groupby(["cap","policy"])[["gain_2x","used","paired_moves","ceiling_single","ceiling_pair"]]
          .mean().round(5).to_string(),flush=True)
    return steps,res


def verify(steps,res,*,suffix=""):
    manifest=MANIFEST+suffix
    jobs=[]
    for n in CASES:
        group=steps[steps.case.eq(n)&steps.accepted]
        layouts={CODES[ROOT],*group.target,*group.source}
        for answer in group.loc[group.weight.eq(2),"constituents"]:
            layouts.update(answer.split("|"))
        jobs.extend((n,h,4,sorted(layouts),manifest) for h in MASKS)
    with ProcessPoolExecutor(max_workers=5) as pool:
        list(pool.map(calc,jobs))
    outcome=[]
    audit=[]
    for n in CASES:
        tables=[pd.read_csv(path(f"{n}_{h}_4x_{manifest}")).set_index("state") for h in MASKS]
        cols=["compliance","lateral_c","exact"]
        responses=np.stack([a[cols].div(a.loc[CODES[ROOT],cols]).to_numpy() for a in tables],axis=1)
        lookup={key:responses[i] for i,key in enumerate(tables[0].index)}
        for task in res[res.case.eq(n)].itertuples():
            final=CODES[ROOT]
            stopped=False
            barrier=0
            traces=steps[steps.case.eq(n)&steps.cap.eq(task.cap)&steps.policy.eq(task.policy)&steps.accepted]
            for move in traces.itertuples():
                div=lookup[move.target]
                passed=bool(np.max(div[:,:2])<=task.cap*(1.+1.e-10))
                pair_necessary=False
                if move.weight==2:
                    parts=move.constituents.split("|")
                    pair_necessary=all(np.max(lookup[k][:,:2])>task.cap*(1.+1.e-10) for k in parts)
                if not stopped and passed:
                    final=move.target
                    barrier+=pair_necessary
                audit.append(dict(case=n,cap=task.cap,policy=task.policy,source=move.source,
                                  target=move.target,weight=move.weight,max_axial=div[:,0].max(),
                                  max_lateral=div[:,1].max(),passed=passed,pair_necessary=pair_necessary))
                stopped|=not passed
            outcome.append(dict(case=n,cap=task.cap,policy=task.policy,final_4x=final,
                                gain_4x=lookup[final][:,2].min()-1.,stopped_4x=stopped,
                                needed_compound=barrier))
    raw=pd.DataFrame(outcome).merge(res,validate="one_to_one")
    raw.to_csv(path("paired_service_4x"+suffix),index=False)
    pd.DataFrame(audit).to_csv(path("paired_service_endpoint_audit_4x"+suffix),index=False)
    comparisons=[]
    rng=np.random.default_rng(1415)
    pairs=(("paired_physics","single_physics"),("paired_q","paired_physics"),
           ("paired_rollout","paired_physics"),("paired_q","paired_immediate"))
    for cap,a in raw.groupby("cap"):
        gain=a.pivot(index="case",columns="policy",values="gain_4x")
        for x,y in pairs:
            d=100.*(gain[x]-gain[y]).to_numpy()
            low,high=np.quantile(rng.choice(d,(20000,len(d))).mean(axis=1),[.025,.975])
            comparisons.append(dict(cap=cap,policy=x,baseline=y,delta_pp=d.mean(),low=low,high=high))
    table=pd.DataFrame(comparisons)
    table.to_csv(path("paired_service_paired_4x"+suffix),index=False)
    print(raw.groupby(["cap","policy"])[["gain_4x","stopped_4x","needed_compound","used"]].mean().round(5),flush=True)
    print(table.round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("train","evaluate"))
    parser.add_argument("--stable",action="store_true")
    args=parser.parse_args()
    suffix="_stable" if args.stable else ""
    floor=.95 if args.stable else None
    f=path("paired_service_weights"+suffix).with_suffix(".joblib")
    if f.exists():
        learned=joblib.load(f)
    else:
        learned=train(floor=floor,suffix=suffix)
        joblib.dump(learned,f)
    if args.stage=="evaluate":
        steps,res=evaluate(learned,floor=floor,suffix=suffix)
        verify(steps,res,suffix=suffix)
