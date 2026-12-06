"""Ablate order-aware two-arm buckling state at a fixed exact FE budget."""

import argparse
from dataclasses import dataclass
from functools import lru_cache
from os import environ

import joblib
import numpy as np
import pandas as pd

import buckling_spectral_shortlist_policy as framework
from buckling_arm_factorial import corners
from buckling_single_rail import decode
from buckling_spectral_fitted_q import ByDepth, collect, fit_bellman
from buckling_service_policy import model_fit
from buckling_spectral_shortlist_data import MASKS


if environ.get("BUCKLING_ARM_VALIDATION")=="1":
    from buckling_arm_validation import CASES as VALIDATION_CASES


METHODS=("path_expected","path_per_cost","learn_return","fitted_immediate","fitted_q",
         "arm_immediate","arm_q","exhaustive")
# For each arm group include the best known/unknown route descriptors and extrema.
EXTRA_PER_ROUTE=15
EXTRA=4*EXTRA_PER_ROUTE+3


@lru_cache
def signatures(case,codes):
    small=[pd.read_csv(framework.path(f"{case}_{h}_arm_modes")).set_index("state").loc[list(codes)] for h in MASKS]
    exact=[pd.read_csv(framework.path(f"{case}_{h}_2x_full")).set_index("state").loc[list(codes)] for h in MASKS]
    estimated=np.stack([x[["arm_upper","arm_gap"]].to_numpy() for x in small],axis=1)
    actual=np.stack([np.c_[d.mode_upper,np.log(d.second/d.exact)] for d in exact],axis=1)
    np.testing.assert_array_less(estimated[:,:,0],1.00001)
    return estimated,actual


class ArmEpisode(framework.Episode):
    def __init__(self,n,p):
        super().__init__(n,p)
        self.arm_prior,self.arm_observed=signatures(n,tuple(self.codes))
        mapping={s:i for i,s in enumerate(self.codes)}
        first=decode(self.f)
        self.opposite=np.full(len(self.mid),self.first,dtype=int)
        self.cross=np.zeros(len(self.mid),dtype=bool)
        self.target_upper=np.zeros(len(self.mid),dtype=bool)
        self.second_exchange=(self.mid!=self.end)&(self.mid!=self.first)
        for j,(i,k) in enumerate(zip(self.mid,self.end)):
            if i==k or i==self.first:
                continue
            a,b,cross=corners(self.f,self.codes[k])
            self.opposite[j]=mapping[b if self.codes[i]==a else a]
            self.cross[j]=cross
            added=[x for x,(v,w) in enumerate(zip(decode(self.codes[i]),decode(self.codes[k]))) if v!=w]
            assert len(added)==1 and first[added[0]]==0
            self.target_upper[j]=added[0]>=3
        self.related=[np.flatnonzero(self.second_exchange&((self.mid==i)|(self.end==i)))
                      for i in range(len(self.codes))]

    def read_modes(self,seen):
        signatures=self.arm_prior.copy()
        signatures[seen]=self.arm_observed[seen]
        return signatures

    def enrich_actions(self,actions,seen,left):
        if not actions:
            return actions
        modes=self.read_modes(seen)
        known,eigen=self.assessed(seen)
        load=np.log(np.maximum(self.e_center,.02))
        load[seen]=np.log(eigen[seen])
        mid,end,other=self.mid,self.end,self.opposite
        target=self.target_upper[:,None]
        candidate=(~seen[mid]).astype(int)+(~seen[end]).astype(int)
        active=(candidate>0)&(candidate<=left)&(~seen[mid]|known[mid].all(axis=1))
        gain=load[end]-load[mid]
        interaction=gain-load[other]+load[self.first]
        follows=np.where(target,modes[mid,:,0],1.-modes[mid,:,0])
        final=np.where(target,modes[end,:,0],1.-modes[end,:,0])
        row=np.column_stack((gain,interaction,follows,final,modes[mid,:,1],modes[end,:,1],
                             seen[mid],seen[other],seen[end]))
        assert row.shape[1]==EXTRA_PER_ROUTE
        # Rank each type by worst-hypothesis potential and keep route-shape information.
        priority=gain.min(axis=1)+.25*interaction.min(axis=1)
        enhanced=[]
        for i,v,d,f in actions:
            routes=self.related[i]
            routes=routes[active[routes]]
            profiles=[]
            for cross in (False,True):
                k=routes[self.cross[routes]==cross]
                if len(k):
                    j=k[np.argmax(priority[k])]
                    profiles.extend((row[j],row[k].mean(axis=0)))
                else:
                    profiles.extend((np.zeros(EXTRA_PER_ROUTE),np.zeros(EXTRA_PER_ROUTE)))
            core=np.r_[f,*profiles, np.sum(~self.cross[routes]),np.sum(self.cross[routes]),len(routes)]
            assert np.isfinite(core).all() and len(core)==len(f)+EXTRA
            enhanced.append((i,v,d,core))
        return enhanced


@dataclass
class BaselineAdapter:
    model: object
    depth: bool=True

    def predict(self,x,*,left=None):
        original=np.asarray(x)[:,:-EXTRA]
        return self.model.predict(original,left=left) if self.depth else self.model.predict(original)


def baseline():
    p=framework.path("shortlist_weights_global24").with_suffix(".joblib")
    prior,older=joblib.load(p)
    q=framework.path("shortlist_bellman_weights_bellman_global24").with_suffix(".joblib")
    immediate,bellman=joblib.load(q)
    return prior, (None,BaselineAdapter(older[1],depth=False),BaselineAdapter(immediate),BaselineAdapter(bellman))


def fit_rollouts(prior):
    dest=framework.path("arm_rollout_weights").with_suffix(".joblib")
    if dest.exists():
        plain,full=joblib.load(dest)
        return BaselineAdapter(ByDepth(plain)),ByDepth(full)
    samples=collect(prior,episode_type=ArmEpisode,tail_policy="path_per_cost")
    full={}
    restricted={}
    summaries=[]
    for length,tickets in sorted(samples.items()):
        cases,x,reward,tail=zip(*tickets)
        x=np.asarray(x)
        reward=np.asarray(reward)
        tail=np.asarray(tail)
        value=reward+tail
        summaries.append(dict(remaining=length,transitions=len(x),geometries=len(set(cases)),
                              mean_reward=reward.mean(),mean_continuation=tail.mean(),target=value.mean()))
        restricted[length]=model_fit(x[:,:-EXTRA],value)
        full[length]=model_fit(x,value)
    joblib.dump((restricted,full),dest)
    pd.DataFrame(summaries).to_csv(framework.path("arm_rollout_training"),index=False)
    return BaselineAdapter(ByDepth(restricted)),ByDepth(full)


def study(cohort,*,policy_rollouts=False):
    assert framework.VARIANT=="_global24"
    prior,controls=baseline()
    weights=framework.path("arm_q_weights").with_suffix(".joblib")
    if not weights.exists():
        immediate,bellman=fit_bellman(prior,episode_type=ArmEpisode)
        joblib.dump((immediate.estimators,bellman.estimators),weights)
    arms=tuple(ByDepth(x) for x in joblib.load(weights))
    extra=fit_rollouts(prior) if policy_rollouts else ()
    if cohort=="train":
        return
    if cohort=="transfer":
        from buckling_spectral_transfer import CASES
        selected=tuple(CASES)
    else:
        assert environ.get("BUCKLING_ARM_VALIDATION")=="1"
        eligible=pd.read_csv(framework.path("arm_validation_eligibility")).set_index("case")
        selected=tuple(n for n in VALIDATION_CASES if eligible.loc[n,"first"]!=framework.REF)
    comparison=(*METHODS,"rollout_plain","rollout_arm") if policy_rollouts else METHODS
    plans,stats=framework.freeze(prior,(*controls,*arms,*extra),cases=selected,methods=comparison,episode_type=ArmEpisode)
    framework.fine(plans,stats)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("cohort",choices=("train","transfer","validation"))
    parser.add_argument("--policy-rollouts",action="store_true")
    args=parser.parse_args()
    study(args.cohort,policy_rollouts=args.policy_rollouts)
