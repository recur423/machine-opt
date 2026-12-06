"""Re-evaluate the retained binary transition graph on twofold and sampled fourfold meshes."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from hashlib import blake2s

import numpy as np
import pandas as pd
from scipy.sparse.linalg import splu

import buckling_q4
from buckling_binary_rl_data import REF, path
from buckling_binary_rl_features import Model


STEM = "binary_search_rl_relabel_"
FIELDS = ("axial","lateral","buckling","force","eigen","passed")


def save(table,tag):
    dest=path(STEM+tag)
    tmp=dest.with_suffix(".tmp")
    table.to_csv(tmp,index=False)
    tmp.replace(dest)


def training(case):
    with np.load(path(f"{case}_binary_rl_transitions").with_suffix(".npz")) as doc:
        before=tuple(tuple(map(int,v)) for v in doc["parent"])
        after=tuple(tuple(map(int,v)) for v in doc["child"])
        y=doc["y"].copy()
        x=doc["x"].copy()
        width=int(doc["required"])
    parents=set(before)
    final=((1<<width)-1,)*2
    retained=np.array([not ok or child in parents or child==final for child,ok in zip(after,y)])
    flags={v:True for v in parents}
    for z,ok in zip(after,y):
        if z in flags:
            assert flags[z]==ok
        flags[z]=bool(ok)
    vertices=sorted({b for b,m in zip(after,retained) if m}|parents,key=lambda b:(b[0].bit_count(),b))
    return before,after,y,x,width,retained,flags,vertices


def select_four(t):
    ident=t.case.iloc[0]
    rng=np.random.default_rng(int.from_bytes(blake2s(ident.encode(),digest_size=4).digest(),"big"))
    choices={}
    def pick(index,count,label):
        u=list(i for i in index if i not in choices)
        for k in rng.choice(u,size=min(len(u),count),replace=False):
            choices[k]=label
    changed=t.index[t.passed.ne(t.coarse_passed)]
    pick(changed,12,"one_two_disagree")
    risk=np.minimum((1.05-t[["axial","lateral"]].max(axis=1)).abs(),(t.buckling-.95).abs())
    pick(risk.sort_values().index[:40],12,"threshold")
    pick(t.index,12,"uniform_remainder")
    choices[0]="reference"
    marked=t.loc[list(choices)].copy()
    marked["sampling"]=marked.index.map(choices)
    return marked.sort_values(["step","removed","added"])


def measure(task):
    case,target,division=task
    buckling_q4.splu=partial(splu,permc_spec="MMD_AT_PLUS_A")
    if division==2:
        *_, flags,vertices=training(case)
        todo=[(v,flags[v],"retained") for v in vertices]
    else:
        t=select_four(pd.read_csv(path(STEM+"mesh2_"+case)))
        todo=[((int(x.removed),int(x.added)),bool(x.coarse_passed),x.sampling) for x in t.itertuples(index=False)]
        save(t,"mesh4_selection_"+case)
    dest=path(STEM+f"mesh{division}_"+case)
    old=pd.read_csv(dest) if dest.exists() else pd.DataFrame()
    stored=old.to_dict("records")
    known={(int(x["removed"]),int(x["added"])) for x in stored}
    expected={s for s,_,_ in todo}
    assert known<=expected and len(known)==len(stored)
    if known==expected:
        return old
    model=Model(case,REF,target,division)
    for state,coarse_passed,label in todo:
        if state in known:
            continue
        response=model.measure(state,full=True)
        assert response["force"]<1.e-7 and response["eigen"]<1.e-6
        stored.append(dict(case=case,target=target,step=state[0].bit_count(),removed=state[0],added=state[1],
                           coarse_passed=coarse_passed,sampling=label,**response))
        if len(stored)%48==0:
            save(pd.DataFrame(stored),f"mesh{division}_"+case)
    frame=pd.DataFrame(stored).sort_values(["step","removed","added"]).reset_index(drop=True)
    save(frame,f"mesh{division}_"+case)
    print(f"{case} {division}x",len(frame),"label changes",int(frame.passed.ne(frame.coarse_passed).sum()),flush=True)
    return frame


def dataset(division,workers):
    t=pd.read_csv(path("binary_search_rl_fit_targets"))
    ids=pd.read_csv(path("binary_search_rl_training_summary")).case
    t=t[t.case.isin(ids)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(measure,(d.case,d.target,division)) for d in t.itertuples(index=False)]
        frames=[f.result() for f in as_completed(futures)]
    out=pd.concat(frames,ignore_index=True).sort_values(["case","step","removed","added"])
    save(out,f"mesh{division}")
    q=out.assign(lost=out.coarse_passed&~out.passed,gained=~out.coarse_passed&out.passed)
    print(q.groupby("case")[["lost","gained"]].sum().to_string(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mesh",type=int,choices=(2,4))
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    dataset(a.mesh,a.workers)
