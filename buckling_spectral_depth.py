"""Three-exchange design graphs with localized softening and limited spectrum queries."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from time import process_time

import numpy as np
import pandas as pd

from buckling_latent_sensing import CASES, FIRST, REF, calibrate, model, patches, probe_load
from buckling_single_rail import Case, Layout, ZERO, children, decode, encode, force, level
from buckling_spectral_budget import MASKS, ritz


FAMILIES=(
    (21,.54,2,.046,.59,.31,.73,8,6,"Shore95"),
    (24,.45,3,-.084,.37,.68,.23,6,8,"Shore70"),
    (27,.63,2,.058,.63,.27,.72,7,6,"Shore95"),
    (30,.36,1,-.043,.53,.71,.25,8,7,"Shore70"),
    (33,.49,4,.079,.43,.32,.74,7,8,"Shore95"),
    (36,.65,3,-.063,.61,.65,.36,6,7,"Shore70"),
    (39,.34,3,.034,.49,.29,.67,8,8,"Shore95"),
    (42,.56,2,-.071,.42,.73,.28,7,6,"Shore70"),
)
TRAIN=tuple(n for n in CASES if CASES[n].split=="train")
TEST={}
for i,(length,tie,width,bias,r,x0,x1,l,u,tag) in enumerate(FAMILIES,1):
    n=f"EF{i:02d}"
    TEST[n]=Case(n,"external",length,tie,width,bias,tag,r,x0,x1,l,u)
CONFIG={**{n:CASES[n] for n in TRAIN},**TEST}
CAP=1.05


def path(label):
    return Path("results")/f"buckling_spectral_depth_{label}.csv"


def freeze():
    f=path("cohorts")
    data=pd.DataFrame(calibrate(c) for c in CONFIG.values())
    if f.is_file():
        pd.testing.assert_frame_equal(data,pd.read_csv(f),check_dtype=False)
    else:
        data.to_csv(f,index=False)


def build(n,h,d):
    c=CONFIG[n]
    e=model(c,d)
    lay=Layout(c)
    registry={"joint":"joint_cohorts","shortlist":"shortlist_cohorts",
              "shortlist_transfer":"shortlist_transfer_cohorts",
              "arm_validation":"arm_validation_cohorts","direct_stage":"direct_stage_cohorts",
              "direct_sparse":"direct_sparse_cohorts",
              "paired_service":"paired_service_cohorts",
              "binary_search_rl":"binary_search_rl_cohorts", "paired_binary_rl":"paired_binary_rl_cohorts", "binary_relabel_test":"binary_search_rl_relabel_holdout_cohorts", "binary_replay_test":"binary_search_rl_relabel_repair_holdout_cohorts", "binary_radius_pair":"binary_search_rl_relabel_radius_pair_cohorts", "binary_radius_live":"binary_search_rl_relabel_radius_live_cohorts", "binary_frontier":"binary_search_rl_relabel_frontier_cohorts"}
    manifest=registry.get(c.split,"cohorts")
    tab=pd.read_csv(path(manifest)).set_index("name").loc[n]
    weak=np.where(patches(c,e)[MASKS.index(h)],tab[f"scale_{h}"],1.)
    return c,e,lay,force(e,c.bias,c.heights),weak


def root_arm(case,e,mode):
    z=np.zeros(e.mesh.n)
    z[e.free]=mode
    y=z[1::2].reshape(e.mesh.ny+1,-1)
    width=e.division
    lo=np.sum(y[:case.lower_height*width+1]**2)
    hi=np.sum(y[-case.upper_height*width-1:]**2)
    return hi/(lo+hi)


def choose_first(n):
    fitted=[]
    for h in MASKS:
        c,e,l,f,w=build(n,h,2)
        z=l.design(ZERO).ravel()
        K,G,L,u,r,_=e.assemble(z,f,soft_scale=w)
        loads,_,v=e.spectrum(K,G,L,2)
        fitted.append((root_arm(c,e,v[:,0]),f@u,c,e,l,f,w,loads[0]))
    risk=np.mean([x[0] for x in fitted])
    favored=int(risk>=.5)
    c=CONFIG[n]
    place=min(int(3*c.link_position),2)
    def order(code):
        arr=decode(code)
        spot=next(i for i,v in enumerate(arr) if v)
        return (spot//3!=favored,abs(spot%3-place),arr[spot]!=1,spot)
    for s in sorted((x for x in FIRST if x!=REF),key=order):
        good=True
        for _,base,c,e,l,f,w,_ in fitted:
            z=l.design(decode(s)).ravel()
            _,_,_,u,_,_=e.assemble(z,f,soft_scale=w)
            good=good and f@u/base<=CAP*(1.+1.e-10)
        if good:
            return n,s,risk
    return n,REF,risk


def graph(first):
    a=decode(first)
    mids=list(children(a))
    leaves={encode(t) for q in mids for t in children(q)}
    codes=list(dict.fromkeys([REF,first,*[encode(q) for q in mids],*sorted(leaves)]))
    return codes


def calc(job):
    n,h,d,codes,kind=job
    target=path(f"{n}_{h}_{d}x_{kind}")
    if target.exists():
        p=pd.read_csv(target)
        assert set(p.state)==set(codes)
        return len(p)
    c,e,l,f,w=build(n,h,d)
    if kind=="full":
        tick=process_time()
        exact,_,_,_,_,basis=e.solve(l.design(ZERO).ravel(),f,4,soft_scale=w)
        root_cpu=process_time()-tick
    g=probe_load(e,c)[e.free]
    rows=[]
    for s in codes:
        design=l.design(decode(s)).ravel()
        tick=process_time()
        K,G,L,u,r,_=e.assemble(design,f,soft_scale=w)
        static_cpu=process_time()-tick
        lateral=g@L.solve(g)
        tick=process_time()
        if kind=="full":
            U,_,_=np.linalg.svd(np.column_stack((basis,L.solve(G@basis))),full_matrices=False)
            estimate,res=ritz(K,G,U,L)
            estimate_old,res_old=ritz(K,G,basis,L)
            proxy=dict(ritz=estimate,residual=res,old=estimate_old,old_residual=res_old,
                       root_cpu=root_cpu,proxy_cpu=process_time()-tick)
        else:
            proxy={}
        tick=process_time()
        spec,rr,V=e.spectrum(K,G,L,2)
        eigen_cpu=process_time()-tick
        if kind=="full":
            assert spec[0]<=estimate*(1.+1.e-7)
        rows.append(dict(case=n,h=h,state=s,d=d,compliance=f@u,lateral_c=lateral,
                         exact=spec[0],second=spec[1],mode_upper=root_arm(c,e,V[:,0]),
                         force_error=r,eigen_error=rr[0],static_cpu=static_cpu,eigen_cpu=eigen_cpu,
                         hard_count=int(design.sum()),**proxy))
    raw=pd.DataFrame(rows)
    raw.to_csv(target,index=False)
    print(n,h,d,len(raw),flush=True)
    return len(raw)


def prepare(workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        sites=pd.DataFrame(list(pool.map(choose_first,CONFIG)),columns=["case","first","mode_upper"])
        p=path("common_first")
        if p.is_file():
            pd.testing.assert_frame_equal(sites,pd.read_csv(p),check_dtype=False)
        else:
            sites.to_csv(p,index=False)
        tasks=[(n,h,2,graph(s),"full") for n,s,_ in sites.itertuples(index=False,name=None) for h in MASKS]
        list(pool.map(calc,tasks))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices=("freeze","prepare"))
    cli.add_argument("--workers",type=int,default=6)
    a=cli.parse_args()
    freeze() if a.stage=="freeze" else prepare(a.workers)