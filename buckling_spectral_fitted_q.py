"""Fit short-horizon Bellman backups using only observed acquisition transitions."""

from functools import lru_cache
from itertools import product

import joblib
import numpy as np
import pandas as pd

import buckling_spectral_shortlist_policy as framework
from buckling_service_policy import model_fit


SUPPORTED = (*framework.METHODS,"fitted_immediate","fitted_q")


def collect(prior, *, episode_type=framework.Episode, tail_policy=None):
    """Collect state/action/reward/next-state tuples on the training geometries."""
    by_depth = {d:[] for d in range(1,max(framework.BUDGETS)+1)}
    rng = np.random.default_rng(20271203)
    for name in framework.TRAIN:
        t = episode_type(name,prior)
        stored = {}

        def inspect(seen,left):
            index = (left,seen.tobytes())
            if index not in stored:
                actions,best = t.options(seen,left)
                x = np.asarray([a[-1] for a in actions],dtype=np.float32)
                stored[index] = actions,float(best.sum()),x
            return stored[index]

        @lru_cache
        def rollout(history,left):
            purchased=np.frombuffer(history,dtype=bool).copy()
            if left:
                proposals,_=t.options(purchased,left,features=False)
                if proposals:
                    j=t.first_unseen_on_best(purchased,left,tail_policy,proposals)
                    purchased[proposals[j][0]]=True
                    return rollout(purchased.tobytes(),left-1)
            return t.observe(purchased).max(axis=0).sum()

        visited = set()
        for budget,run in product(framework.BUDGETS,range(8)):
            seen = t.initial()
            for left in range(budget,0,-1):
                index = (left,seen.tobytes())
                actions,score,_ = inspect(seen,left)
                if not actions:
                    break
                best = t.first_unseen_on_best(seen,left,"path_expected",actions)
                best_cost = t.first_unseen_on_best(seen,left,"path_per_cost",actions)
                order = np.argsort([-a[1] for a in actions],kind="stable")
                if index not in visited:
                    visited.add(index)
                    random = rng.choice(len(actions),min(9,len(actions)),replace=False)
                    sampled = sorted({best,best_cost,*order[:10],*random})
                    for j in sampled:
                        action = actions[j]
                        updated = seen.copy()
                        updated[action[0]] = True
                        if tail_policy is not None:
                            after=t.observe(updated).max(axis=0).sum()
                            successor=float(rollout(updated.tobytes(),left-1)-after)
                            assert successor>=-1.e-9
                        elif left>1:
                            _,after,successor = inspect(updated,left-1)
                        else:
                            after = t.observe(updated).max(axis=0).sum()
                            successor = np.empty((0,len(action[-1])),dtype=np.float32)
                        reward = float(after-score)
                        assert reward>=-1.e-9
                        by_depth[left].append((name,np.asarray(action[-1],dtype=np.float32),max(0.,reward),successor))
                if run==0:
                    move = best
                elif run==1:
                    move = best_cost
                else:
                    move = rng.choice(order[:min(len(order),5+run)])
                seen[actions[move][0]] = True
    return by_depth


class ByDepth:
    def __init__(self, estimators):
        self.estimators = estimators

    def predict(self, x, *, left):
        return self.estimators[left].predict(x)


def fit_bellman(prior, *, episode_type=framework.Episode):
    transitions = collect(prior,episode_type=episode_type)
    immediate,values,rows = {},{},[]
    for left,items in sorted(transitions.items()):
        cases,x,reward,successors=zip(*items)
        x=np.asarray(x)
        reward=np.asarray(reward)
        future=np.zeros_like(reward)
        if left>1:
            counts=np.array([len(s) for s in successors])
            positive=counts>0
            all_next=np.concatenate([s for s in successors if len(s)],axis=0)
            predictions=values[left-1].predict(all_next)
            future[positive]=np.maximum.reduceat(predictions,np.r_[0,np.cumsum(counts[positive])[:-1]])
        immediate[left]=model_fit(x,reward)
        values[left]=immediate[left] if left==1 else model_fit(x,reward+future)
        rows.append(dict(remaining=left,geometries=len(set(cases)),transitions=len(items),
                         immediate_zero=int((reward<1.e-12).sum()),
                         positive_continuation=int((future>1.e-12).sum()),
                         mean_reward=reward.mean(),mean_continuation=future.mean(),
                         mean_target=(reward+future).mean()))
    pd.DataFrame(rows).to_csv(framework.output("shortlist_bellman_transitions"),index=False)
    print(pd.DataFrame(rows).round(5).to_string(index=False),flush=True)
    return ByDepth(immediate),ByDepth(values)


def run():
    variant=framework.VARIANT
    archive=framework.path("shortlist_weights"+variant).with_suffix(".joblib")
    if archive.exists():
        prior,oracle_models=joblib.load(archive)
    else:
        prior,oracle_models=framework.fit()
        joblib.dump((prior,oracle_models),archive)
    weights=framework.output("shortlist_bellman_weights").with_suffix(".joblib")
    if weights.exists():
        fitted=joblib.load(weights)
    else:
        fitted=fit_bellman(prior)
        joblib.dump(fitted,weights)
    models=(*oracle_models,*fitted)
    plans,stats=framework.freeze(prior,models,methods=SUPPORTED)
    framework.fine(plans,stats)
    print("Bellman evaluation",variant or "base",flush=True)


if __name__=="__main__":
    run()
