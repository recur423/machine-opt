"""Fit one-step and sequential values on matched support repairs."""
import joblib
import numpy as np
import pandas as pd

from buckling_binary_rl_policy import BACKUPS,DISCOUNT
from buckling_binary_rl_relabel import STEM,path,save
from buckling_binary_rl_relabel_fit import assemble
from buckling_binary_rl_relabel_replay import CASES,archive,sample
from buckling_service_policy import model_fit


WEIGHTS=path(STEM+"repair_weights").with_suffix(".joblib")


def original():
    X,base,n=assemble()
    fine={case:archive(case) for case in CASES}
    ids={}
    edges=[]
    for case,a,b,coarse,legal,end,p2,c2 in base[["case","parent","child","safe_1x","safe_joint",
                                                 "ends","parent_2x","child_2x"]].itertuples(index=False,name=None):
        merged=fine.get(case,{})
        online=bool(coarse and merged.get(a,{"passed":p2})["passed"] and merged.get(b,{"passed":c2})["passed"])
        src=(case,*a)
        dst=(case,*b)
        ids.setdefault(src,len(ids))
        ids.setdefault(dst,len(ids))
        edges.append((case,src,dst,online,bool(end),True))
    return X,edges,ids


def extra(pool,k,ids):
    x=pool.loc[k]
    a=(x.case,int(x.parent_removed),int(x.parent_added))
    b=(x.case,int(x.removed),int(x.added))
    ids.setdefault(a,len(ids))
    ids.setdefault(b,len(ids))
    return (x.case,a,b,True,bool(x.ends),False)


def coverage(edges):
    starts={c:(c,0,0) for c in CASES}
    accessible=set(starts.values())
    goals=set()
    for case,p,q,ok,end,prior in sorted(edges,key=lambda x:x[1][1].bit_count()):
        if p in accessible and ok:
            accessible.add(q)
            if end and case in CASES:
                goals.add(case)
    return goals


def values(X,edges,ids,label):
    legal=np.array([x[3] for x in edges])
    goal=np.array([x[4] for x in edges])&legal
    reward=.08*legal+.35*goal
    src=np.array([ids[x[1]] for x in edges])
    dst=np.array([ids[x[2]] for x in edges])
    m=model_fit(X,legal.astype(float))
    approximation=np.where(legal,.08*m.predict(X),0.)
    for step in range(BACKUPS):
        state=np.zeros(len(ids))
        np.maximum.at(state,src[legal],approximation[legal])
        target=reward+DISCOUNT*np.where(legal&~goal,state[dst],0.)
        f=model_fit(X,target)
        approximation=np.where(legal,np.maximum(0.,f.predict(X)),0.)
    # The backward dynamic program uses only verified arcs and does not infer safety of absent arcs.
    state=np.zeros(len(ids))
    back=np.zeros(len(edges))
    depth=np.array([x[1][1].bit_count() for x in edges])
    for k in range(int(depth.max()),-1,-1):
        i=np.flatnonzero(legal&(depth==k))
        back[i]=reward[i]+DISCOUNT*np.where(goal[i],0.,state[dst[i]])
        np.maximum.at(state,src[i],back[i])
    exact_graph=model_fit(X,back)
    print(label,len(edges),int(legal.sum()),"paths",sorted(coverage(edges)),flush=True)
    return {label+"_immediate":m,label+"_q":f,label+"_graph_q":exact_graph},dict(
        name=label,edges=len(edges),valid=int(legal.sum()),target_examples=int(goal.sum()),
        ds05_connected="DS05" in coverage(edges),ef06_connected="EF06" in coverage(edges),
        mean_bellman_target=float(target.mean()),mean_graph_target=float(back.mean()))


def train():
    X,base,ids=original()
    pool=pd.read_csv(path(STEM+"repair_training_selection"))
    features=np.load(path(STEM+"repair_training_features").with_suffix(".npy"))
    model={}
    report=[]
    test=[("archive",[]),("matched",pool.index[pool.matched].tolist()),("repair",pool.index[pool.connected].tolist())]
    for tag,selected in test:
        order=ids.copy()
        joined=[*base,*(extra(pool,k,order) for k in selected)]
        x=np.concatenate((X,features[selected]),axis=0)
        w,s=values(x,joined,order,tag)
        report.append(s)
        model.update(w)
    joblib.dump(model,WEIGHTS)
    save(pd.DataFrame(report),"repair_policy_summary")
    outcomes=[]
    for rep in range(128):
        keys=sample(pool,random_seed(rep),False)
        order=ids.copy()
        reachable=coverage([*base,*(extra(pool,k,order) for k in keys)])
        outcomes.append(dict(draw=rep,added=len(keys),ds05_connected="DS05" in reachable,ef06_connected="EF06" in reachable))
    save(pd.DataFrame(outcomes),"repair_random_connectivity")
    frame=pd.DataFrame(outcomes)
    print(frame[["ds05_connected","ef06_connected"]].sum().to_string(),flush=True)


def random_seed(rep):
    return 85097+rep


if __name__=="__main__":
    train()
