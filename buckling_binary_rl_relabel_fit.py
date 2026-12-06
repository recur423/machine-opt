"""Fit matched one-step and Bellman policies with onefold versus relabeled transitions."""
import joblib
import numpy as np
import pandas as pd

from buckling_binary_rl_policy import BACKUPS,DISCOUNT
from buckling_binary_rl_relabel import STEM,save,training,path
from buckling_service_policy import model_fit


WEIGHT_FILE = path(STEM+"weights").with_suffix(".joblib")


def reachable(edges,legal,width):
    known={(0,0)}
    for step in range(width):
        for p,q in edges[step]:
            if (p,q) in legal and p in known:
                known.add(q)
    terminal=((1<<width)-1,)*2
    return max(x.bit_count() for x,y in known),terminal in known


def assemble():
    cases=pd.read_csv(path("binary_search_rl_training_summary")).case
    dimensions=[]
    examples=[]
    audit=[]
    vertices={}
    for case in cases:
        before,after,orig,X,width,used,flags,_=training(case)
        measured=pd.read_csv(path(STEM+"mesh2_"+case))
        fine={(int(x.removed),int(x.added)):x for x in measured.itertuples(index=False)}
        full=((1<<width)-1,)*2
        edges=[[] for _ in range(width)]
        coarse_valid=set()
        joint_valid=set()
        for i in np.flatnonzero(used):
            a,b=before[i],after[i]
            label=bool(orig[i])
            parent_valid=bool(fine[a].passed)
            child_valid=bool(fine[b].passed)
            safe=label and parent_valid and child_valid
            p=(case,*a)
            q=(case,*b)
            parent=vertices.setdefault(p,len(vertices))
            child=vertices.setdefault(q,len(vertices))
            examples.append(dict(case=case,parent=a,child=b,parent_idx=parent,child_idx=child,
                                 safe_1x=label,safe_joint=safe,ends=b==full,parent_2x=parent_valid,child_2x=child_valid,
                                 axial_2x=fine[b].axial,lateral_2x=fine[b].lateral,buckling_2x=fine[b].buckling))
            edges[a[0].bit_count()].append((a,b))
            if label:
                coarse_valid.add((a,b))
            if safe:
                joint_valid.add((a,b))
        coarse_depth,coarse_end=reachable(edges,coarse_valid,width)
        joint_depth,joint_end=reachable(edges,joint_valid,width)
        audit.append(dict(case=case,steps=width,transitions=int(used.sum()),coarse_edges=len(coarse_valid),
                          joint_edges=len(joint_valid),orig_depth=coarse_depth,refined_depth=joint_depth,
                          orig_completed=coarse_end,refined_completed=joint_end))
        dimensions.append(X[used])
    diag=pd.DataFrame(audit)
    save(diag,"connected_support")
    print(diag.to_string(index=False),flush=True)
    table=pd.DataFrame(examples)
    X=np.concatenate(dimensions)
    assert len(X)==8478 and len(table)==len(X)
    save(table,"matched_edges")
    return X,table,len(vertices)


def learn():
    X,y,n=assemble()
    weights={}
    reports=[]
    src=y.parent_idx.to_numpy()
    dst=y.child_idx.to_numpy()
    finish=y.ends.to_numpy()
    mechanical_margin=np.minimum.reduce([(1.05-y.axial_2x.to_numpy())/.02,
                                         (1.05-y.lateral_2x.to_numpy())/.02,
                                         (y.buckling_2x.to_numpy()-.95)/.05])
    safe_score=.5+.5*np.clip(mechanical_margin,0.,1.)
    for name,source,score in (("coarse","safe_1x",np.ones(len(y))),
                              ("relabel","safe_joint",np.ones(len(y))),
                              ("margin","safe_joint",safe_score)):
        legal=y[source].to_numpy()
        goal=finish&legal
        reward=.08*legal*score+.35*goal
        immediate=model_fit(X,legal*score)
        estimate=np.where(legal,.08*immediate.predict(X),0.)
        for k in range(1,BACKUPS+1):
            state=np.zeros(n)
            np.maximum.at(state,src[legal],estimate[legal])
            target=reward+DISCOUNT*np.where(legal&~goal,state[dst],0.)
            q=model_fit(X,target)
            estimate=np.where(legal,np.maximum(q.predict(X),0.),0.)
            reports.append(dict(mode=name,backup=k,measured=len(y),accepted=int(legal.sum()),
                                goals=int(goal.sum()),mean_target=float(target.mean())))
        weights[name+"_immediate"]=immediate
        weights[name+"_q"]=q
    joblib.dump(weights,WEIGHT_FILE)
    save(pd.DataFrame(reports),"policy_training")
    print(y[["safe_1x","safe_joint","ends","parent_2x","child_2x"]].sum().to_string(),flush=True)


if __name__=="__main__":
    learn()
