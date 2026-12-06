"""Re-expand physically verified actions from the same prefix in each cut training graph."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import pandas as pd

from buckling_binary_rl_features import Model
from buckling_binary_rl_multifidelity_witness import search
from buckling_binary_rl_paired_material import set_solver
from buckling_binary_rl_policy import REF
from buckling_binary_rl_relabel import STEM,path,save,training
from buckling_binary_rl_relabel_bridge import best_route
from buckling_binary_rl_relabel_fit import WEIGHT_FILE


METHODS=("energy","relabel_immediate","relabel_q")
BASE_PREFIX_CANDIDATES=48


def freeze(item):
    n,t,cut_step=item
    set_solver()
    p,c,y,_,width,use,_,_=training(n)
    checkpoint=pd.read_csv(path(STEM+"mesh2_"+n))
    physical={(int(x.removed),int(x.added)):x._asdict() for x in checkpoint.itertuples(index=False)}
    labelled=pd.read_csv(path(STEM+"mesh4_"+n))
    fine={(int(x.removed),int(x.added)):x._asdict() for x in labelled.itertuples(index=False)}
    blocked={v for v,row in fine.items() if not row["passed"]}
    edges={(a,b) for a,b,ok,include in zip(p,c,y,use) if ok and include
           and physical[a]["passed"] and physical[b]["passed"]}
    model=Model(n,REF,t,4)
    # A synthetic sink lets the same DAG routine select the safest prefix of fixed depth.
    goals=sorted({b for _,b in edges if b[0].bit_count()==cut_step-3})
    root=(0,0)
    state=((1<<width)-1,)*2
    artificial=dict(axial=.8,lateral=.8,buckling=1.4)
    score={**physical,**fine,state:artificial}
    prefixgraph={e for e in edges if e[1][0].bit_count()<=cut_step-3}|{(g,state) for g in goals}
    count=0
    while count<BASE_PREFIX_CANDIDATES:
        proposal=best_route(prefixgraph,state,score,blocked)[:-1]
        if not proposal:
            break
        failed=False
        for k in proposal:
            if k not in fine:
                if count>=BASE_PREFIX_CANDIDATES:
                    failed=True
                    break
                fine[k]=model.measure(k,full=True)
                count+=1
            if not fine[k]["passed"]:
                blocked.add(k)
                failed=True
                break
        if not failed:
            print(n,"prefix",len(proposal)-1,"cut",cut_step,"new fourfold checks",count,flush=True)
            return n,t,cut_step,proposal,count
    return n,t,cut_step,(root,),count


def trial(args):
    (case,target,cut,prefix,shared),method=args
    set_solver()
    r,q,a=search(method,case=case,target=target,weights=WEIGHT_FILE,prefix=prefix,
                 coarse_quota=12,fine_quota=3,width=2)
    r.update(prefix_steps=len(prefix)-1,recorded_cut_step=cut,crossed_cut=r["verified_steps"]>cut,
             prefix_new_4x=shared)
    print(case,method,r["verified_steps"],"/",r["steps"],r["fine_checks"],flush=True)
    return r,q,a


if __name__=="__main__":
    rows=pd.read_csv(path(STEM+"graph_cut_layouts_4x")).query("in_verified_cut")
    with ProcessPoolExecutor(max_workers=3) as pool:
        prefixes=list(pool.map(freeze,rows[["case","target","step"]].itertuples(index=False,name=None)))
    save(pd.DataFrame([dict(case=n,target=t,step=i,removed=q[0],added=q[1],cut=c)
                       for n,t,c,a,_ in prefixes for i,q in enumerate(a)]),"graph_online_prefixes_4x")
    with ProcessPoolExecutor(max_workers=3) as pool:
        trials=list(pool.map(trial,product(prefixes,METHODS)))
    save(pd.DataFrame([r for r,q,a in trials]),"graph_online")
    save(pd.DataFrame([x for r,q,a in trials for x in q]),"graph_online_paths_4x")
    save(pd.DataFrame([x for r,q,a in trials for x in a]),"graph_online_queries")
