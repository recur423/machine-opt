"""Direct staged topology changes, with counted rejection and an explicit stop action."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import joblib
import numpy as np
import pandas as pd
from scipy.special import ndtr

from buckling_single_rail import children, decode, encode
from buckling_service_policy import model_fit
from buckling_direct_stage_data import CAP_AXIAL, CAP_LATERAL, CODES, FIT, HOLDOUT, MASKS, CONFIG, REF, VERSION, calc, path


BUDGETS=(3,5)
COLUMNS=("compliance","lateral_c","exact","second")
CAPS=np.array([CAP_AXIAL,CAP_LATERAL])
ROOT=CODES.index(REF)
INDEX={s:i for i,s in enumerate(CODES)}
CHILDREN=tuple(tuple(INDEX[encode(k)] for k in children(decode(s))) for s in CODES)
LAYOUTS=np.asarray([decode(s) for s in CODES])


@dataclass(frozen=True)
class State:
    current: int=ROOT
    rejected: tuple=()


class Tape:
    def __init__(self,name,*,coarse_bank=True):
        case=CONFIG[name]
        self.name=name
        self.geo=np.asarray([case.length,case.link_position,case.link_width,case.bias,case.reserve_lower,
                             case.reserve_x_lower,case.reserve_x_upper,case.lower_height,case.upper_height,
                             case.tag=="Shore95"])
        arrays=[]
        for resolution in ((1,2) if coarse_bank else (2,)):
            matrices=[pd.read_csv(path(f"{name}_{h}_{resolution}x_{VERSION}")).set_index("state").loc[list(CODES),list(COLUMNS)]
                      for h in MASKS]
            arrays.append(np.stack([a.to_numpy() for a in matrices],axis=1))
        two=arrays[-1]
        self.safe=(two[:,:,:2]/two[ROOT,:,:2]<=CAPS*(1.+1.e-10)).all(axis=(1,2))
        if coarse_bank:
            one=arrays[0]
            self.lower=one[:,:,:2]/two[ROOT,:,:2]
            self.excluded=(self.lower>CAPS*(1.+1.e-10)).any(axis=(1,2))
            assert not (self.excluded&self.safe).any()
            assert np.max(one[:,:,:2]/two[:,:,:2])<=1.+1.e-7
            self.cheap=one/one[ROOT]
            self.gap=np.log(one[:,:,3]/one[:,:,2])
        else:
            self.excluded=np.zeros(len(CODES),dtype=bool)
        self.reference=two[ROOT]
        self.real=two/self.reference
        assert np.isfinite(self.real[self.safe]).all()
        self.merit=np.full(len(CODES),np.nan)
        self.merit[self.safe]=self.real[self.safe,:,2].min(axis=1)-1.
        self._context_cache={}

    def advance(self,state,choice):
        """Read the finite-element result of this attempt; reject before committing."""
        assert choice in CHILDREN[state.current] and choice not in state.rejected
        assert not self.excluded[choice]
        if self.safe[choice]:
            return State(choice),float(self.merit[choice]-self.merit[state.current])
        return State(state.current,tuple(sorted((*state.rejected,choice)))),0.

    def context(self,current):
        if current not in self._context_cache:
            scale=self.real[current]/self.cheap[current]
            prediction=self.cheap*scale
            confidence=ndtr((CAPS-prediction[:,:,:2])/.016).prod(axis=(1,2))
            confidence[self.excluded]=0.
            improvement=prediction[:,:,2].min(axis=1)-1.-self.merit[current]
            self._context_cache[current]=prediction,confidence,improvement,self.cheap,self.gap,self.lower,self.excluded
        return self._context_cache[current]

    def actions(self,state,left):
        current=state.current
        if not CHILDREN[current]:
            return []
        prediction,p,improvement,initial,gap,lower,excluded=self.context(current)
        results=[]
        def continuation(k,turns,preceding):
            score=preceding*max(0.,improvement[k])
            if turns>1:
                score=max(score,max((continuation(m,turns-1,preceding*p[m])
                                     for m in CHILDREN[k] if p[m]>0.),default=0.))
            return score
        for i in CHILDREN[current]:
            if excluded[i] or i in state.rejected:
                continue
            greedy=p[i]*max(0.,improvement[i])
            compound=continuation(i,left,p[i])
            feature=np.r_[self.geo,LAYOUTS[current],LAYOUTS[i],self.real[current].ravel(),
                          initial[i].ravel(),prediction[i].ravel(),gap[i],
                          (CAPS-lower[i]).ravel(),self.merit[current],p[i],greedy,compound,
                          improvement[i],left,len(state.rejected)]
            assert np.isfinite(feature).all()
            results.append((i,greedy,compound,feature))
        return results

    def ceilings(self):
        reachable={ROOT}
        for q in range(3):
            reachable.update(j for i in tuple(reachable) for j in CHILDREN[i] if self.safe[j])
        return float(np.nanmax(self.merit)),float(np.max(self.merit[list(reachable)])),len(reachable)


def physics(actions,name):
    if not actions:
        return None
    field=1 if name=="local" else 2
    j=max(range(len(actions)),key=lambda i:(actions[i][field],actions[i][1],-i))
    return j if actions[j][field]>1.e-8 else None


def pick(actions,mode,left,learned):
    if mode in ("local","coarse_path"):
        return physics(actions,mode)
    if not actions:
        return None
    model=learned[mode][left]
    values=model.predict([a[-1] for a in actions])
    j=max(range(len(actions)),key=lambda i:(values[i],actions[i][2],-i))
    return j if values[j]>1.e-8 else None


def prepare_transitions(tape_type):
    rng=np.random.default_rng(2771)
    samples={i:[] for i in range(1,max(BUDGETS)+1)}
    for name in FIT:
        t=tape_type(name)
        @lru_cache
        def choices(state,left):
            return t.actions(state,left)
        @lru_cache
        def tail(state,left):
            if left<=0:
                return float(t.merit[state.current])
            actions=choices(state,left)
            choice=physics(actions,"coarse_path")
            if choice is None:
                return float(t.merit[state.current])
            updated,_=t.advance(state,actions[choice][0])
            return tail(updated,left-1)
        labeled=set()
        for b,policy in product(BUDGETS,range(12)):
            state=State()
            for left in range(b,0,-1):
                q=choices(state,left)
                if not q:
                    break
                if (state,left) not in labeled:
                    labeled.add((state,left))
                    for j,one,two,x in q:
                        ne,reward=t.advance(state,j)
                        next_=choices(ne,left-1) if left>1 else []
                        follow=np.asarray([p[-1] for p in next_],dtype=np.float32)
                        final=tail(ne,left-1)
                        samples[left].append((name,x,reward,final-t.merit[state.current],follow))
                if policy<=1:
                    select=physics(q,("local","coarse_path")[policy])
                    if select is None:
                        break
                else:
                    select=int(rng.integers(len(q)))
                state,_=t.advance(state,q[select][0])
    return samples


def fit(*,tape_type=Tape,suffix=""):
    offline=prepare_transitions(tape_type)
    models={p:{} for p in ("immediate","rollout","fitted_q")}
    counts=[]
    for left,items in sorted(offline.items()):
        groups,x,reward,roll,next_=zip(*items)
        x=np.asarray(x)
        r=np.asarray(reward)
        backup=r.copy()
        if left>1:
            sizes=np.array([len(a) for a in next_])
            valid=sizes>0
            if valid.any():
                v=models["fitted_q"][left-1].predict(np.concatenate([a for a in next_ if len(a)]))
                value=np.maximum.reduceat(v,np.r_[0,np.cumsum(sizes[valid])[:-1]])
                backup[valid]+=np.maximum(0.,value)
        for mode,y in zip(models,(r,np.asarray(roll),backup)):
            models[mode][left]=model_fit(x,y)
        counts.append(dict(remaining=left,geometries=len(set(groups)),transitions=len(items),
                           transitions_delta_zero=int((abs(r)<1.e-12).sum()),immediate=r.mean(),
                           rollout=np.mean(roll),bellman=backup.mean()))
    pd.DataFrame(counts).to_csv(path("direct_stage_training"+suffix),index=False)
    print(pd.DataFrame(counts).round(5).to_string(index=False),flush=True)
    return models


def freeze(learned,*,tape_type=Tape,suffix=""):
    trace=[]
    report=[]
    for name in HOLDOUT:
        t=tape_type(name)
        terminal_ceiling,route_ceiling,reached=t.ceilings()
        for b,p in product(BUDGETS,("local","coarse_path",*learned)):
            state=State()
            attempts=committed=0
            for remaining in range(b,0,-1):
                options=t.actions(state,remaining)
                i=pick(options,p,remaining,learned)
                if i is None:
                    break
                new=options[i][0]
                update,reward=t.advance(state,new)
                attempts+=1
                ok=update.current==new
                committed+=ok
                trace.append(dict(case=name,budget=b,policy=p,attempt=attempts,source=CODES[state.current],
                                  candidate=CODES[new],committed=ok,next=CODES[update.current],reward=reward,
                                  max_axial=t.real[new,:,0].max(),max_lateral=t.real[new,:,1].max()))
                state=update
            gain=t.merit[state.current]
            assert gain<=route_ceiling+1.e-9 and attempts<=b and committed<=3
            report.append(dict(case=name,budget=b,policy=p,attempts=attempts,committed=committed,
                               final=CODES[state.current],gain_2x=gain,terminal_ceiling=terminal_ceiling,
                               route_ceiling=route_ceiling,reachable=reached,certified_mask=int(t.excluded.sum())))
    traces=pd.DataFrame(trace)
    raw=pd.DataFrame(report)
    traces.to_csv(path("direct_stage_paths"+suffix),index=False)
    raw.to_csv(path("direct_stage_2x"+suffix),index=False)
    print(raw.drop(columns=["case","final"]).groupby(["budget","policy"]).mean().round(5).to_string(),flush=True)
    return traces,raw


def verify(traces,rough,*,suffix="",cases=HOLDOUT,comparisons=None):
    jobs=[]
    for n in cases:
        candidates=traces.loc[traces.case.eq(n)&traces.committed,"candidate"]
        layout_codes=sorted({REF,*candidates})
        jobs.extend((n,h,4,layout_codes,VERSION+suffix) for h in MASKS)
    with ProcessPoolExecutor(max_workers=5) as pool:
        list(pool.map(calc,jobs))
    final=[]
    checks=[]
    for n in cases:
        spans=[pd.read_csv(path(f"{n}_{h}_4x_{VERSION}{suffix}")).set_index("state") for h in MASKS]
        assert all(d.index.is_unique for d in spans)
        fields=["compliance","lateral_c","exact"]
        packed=np.stack([(d[fields]/d.loc[REF,fields]).to_numpy(dtype=float) for d in spans],axis=1)
        key=list(spans[0].index)
        m={s:(packed[i,:,:2].max(axis=0),(packed[i,:,2].min()-1.)) for i,s in enumerate(key)}
        this=rough[rough.case.eq(n)]
        for row in this.itertuples():
            done=traces[traces.case.eq(n)&traces.policy.eq(row.policy)&traces.budget.eq(row.budget)&traces.committed]
            endpoint=REF
            breach=False
            fine_visits=0
            for edit in done.itertuples():
                ratios,g=m[edit.candidate]
                okay=np.all(ratios<=CAPS*(1.+1.e-10))
                checks.append(dict(case=n,budget=row.budget,policy=row.policy,state=edit.candidate,
                                   axial=ratios[0],lateral=ratios[1],safe_4x=okay,reachable_before_trial=not breach))
                fine_visits+=not breach
                if okay and not breach:
                    endpoint=edit.candidate
                if not okay:
                    breach=True
            ratios,gain=m[endpoint]
            final.append(dict(case=n,budget=row.budget,policy=row.policy,gain_4x=gain,blocked_on_4x=breach,
                              final_4x=endpoint,axial_4x=ratios[0],lateral_4x=ratios[1],fine_visits=fine_visits))
    raw=pd.DataFrame(final).merge(rough,on=["case","budget","policy"],validate="one_to_one")
    raw.to_csv(path("direct_stage_4x"+suffix),index=False)
    pd.DataFrame(checks).to_csv(path("direct_stage_stage_checks_4x"+suffix),index=False)
    pairs=[]
    if comparisons is None:
        comparisons=tuple(product(("fitted_q","rollout"),("immediate","coarse_path","local")))
    rng=np.random.default_rng(127)
    for b,g in raw.groupby("budget"):
        values=g.pivot(index="case",columns="policy",values="gain_4x")
        for winner,other in comparisons:
            effect=100.*(values[winner]-values[other]).to_numpy()
            low,high=np.quantile(rng.choice(effect,(20000,len(effect))).mean(axis=1),[.025,.975])
            pairs.append(dict(budget=b,policy=winner,baseline=other,difference_pp=effect.mean(),low=low,high=high))
    paired=pd.DataFrame(pairs)
    paired.to_csv(path("direct_stage_paired_4x"+suffix),index=False)
    print(raw.groupby(["budget","policy"])[["gain_4x","blocked_on_4x","attempts","committed"]].mean().round(5).to_string(),flush=True)
    print(paired.round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    weights=path("direct_stage_weights").with_suffix(".joblib")
    if weights.exists():
        fitted=joblib.load(weights)
    else:
        fitted=fit()
        joblib.dump(fitted,weights)
    frozen,results=freeze(fitted)
    verify(frozen,results)
