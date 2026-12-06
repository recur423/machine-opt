"""Controlled RL comparison only after verifying the common coarse-grid leader."""
import csv
from collections import deque
from pathlib import Path
from time import perf_counter

import numpy as np

import rl_priority as study

HORIZON=3
MAX_COARSE_MARGIN=.01

DEVELOPMENT={k:v[:4] for k,v in study.PROBLEMS.items() if k!="threepoint"}
NEW_CASES={
    "cantilever": ((.30,-.16),(.68,.18)),
    "mbb": ((.15,-.15),(.26,.18)),
    "bracket": ((.64,-.18),(.80,.10)),
    "threepoint": ((.42,0.),(.47,0.),(.53,0.),(.58,0.))
}


class NearTie:
    def __init__(self,base):
        self.base=base
        _,actions,features=base.observe(())
        lead=() if not len(actions) else (int(actions[np.argmin(features[:,0])]),)
        self.seed=lead
        self.truth=base.truth
        self.initial=base.incumbent(lead)
        self.tag=base.tag

    def incumbent(self,done):
        return self.base.incumbent((*self.seed,*done))

    def observe(self,done):
        current,actions,x=self.base.observe((*self.seed,*done))
        if not self.seed or not len(actions):
            return current,actions,x
        scale=1+self.base.features[current,self.seed[0],0]
        permitted=(1+x[:,0]) <= (1+MAX_COARSE_MARGIN)*scale
        actions,x=actions[permitted],x[permitted]
        if len(actions):
            x[:,1]=x[:,0]-x[:,0].min()
            x[:,2]=len(actions)/10
            x[:,11]=len(done)/HORIZON
        return current,actions,x


def transitions(episodes):
    all_x=[]; all_rewards=[]; following=[]
    for episode in episodes:
        path=deque([()])
        while path:
            state=path.popleft()
            a,actions,x=episode.observe(state)
            for j,b in enumerate(actions):
                new=(*state,int(b))
                _,_,future=episode.observe(new)
                scale=episode.truth[episode.initial]
                reward=100*(episode.truth[a]-min(episode.truth[a],episode.truth[b]))/scale
                all_x.append(x[j]); all_rewards.append(reward); following.append(future)
                if len(new)<HORIZON:
                    path.append(new)
    return np.stack(all_x),np.asarray(all_rewards),following


def train(episodes,dimensions):
    features,rewards,futures=transitions(episodes)
    sizes=np.array([len(values) for values in futures])
    ids=np.repeat(np.arange(len(sizes)),sizes)
    next_x=np.concatenate([x[:,dimensions] for x in futures],axis=0)
    models=[]
    targets=rewards
    for _ in range(HORIZON):
        model=study.regressor().fit(features[:,dimensions],targets)
        models.append(model)
        next_reward=np.zeros(len(features))
        if len(next_x):
            np.maximum.at(next_reward,ids,model.predict(next_x))
        targets=rewards+next_reward
    return models,len(features)


def generate():
    training=[]; held=[]
    study.PROBLEMS={**DEVELOPMENT}
    for family,loads in DEVELOPMENT.items():
        for i in range(len(loads)):
            for material in study.MATERIALS:
                tasks=study.task(family,i,material,"train",2)
                training.extend(NearTie(task) for task in tasks)
    study.PROBLEMS={**NEW_CASES}
    for family,loads in NEW_CASES.items():
        for i in range(len(loads)):
            for material in study.MATERIALS:
                split="unseen-family" if family=="threepoint" else "unseen-load"
                tasks=study.task(family,i,material,split,4)
                held.extend(NearTie(task) for task in tasks)
            print(family,i,"complete",flush=True)
    return training,held


def run():
    start=perf_counter()
    training,held=generate()
    data_s=perf_counter()-start
    start=perf_counter()
    models,n=train(training,np.arange(12))
    with_coarse,_=train(training,study.COARSE_FEATURES)
    fit_s=perf_counter()-start
    results=[]
    for task in held:
        _,actions,_=task.observe(())
        attainable=min(task.truth[[task.initial,*actions]])
        for k in (0,1,2,3):
            for mode in ("coarse","lower","upper","greedy","fitted-q","greedy-coarse","fitted-q-coarse"):
                row=study.test(task,k,mode,models,with_coarse)
                incumbent=task.truth[task.initial]
                row["near_candidates"]=len(actions)
                row["near_gain"]=max(0,1-attainable/incumbent)
                row["coarse_seed_calls"]=len(task.seed)
                results.append(row)
    output=Path("results")
    with (output/"rl_guarded.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=results[0])
        writer.writeheader(); writer.writerows(results)
    with (output/"rl_guarded_training.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(("train_episodes","held_episodes","transitions","mixed_generation_s","fit_s","coarse_margin"))
        writer.writerow((len(training),len(held),n,data_s,fit_s,MAX_COARSE_MARGIN))
    print(len(training),len(held),n,data_s,fit_s,flush=True)


if __name__=="__main__":
    run()

