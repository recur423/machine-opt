"""A projected-coarse certificate baseline with measured preparation and query costs."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from time import perf_counter

import numpy as np
import pandas as pd


from buckling_binary_rl_paired_material import set_solver
from buckling_binary_rl_policy import REF
from buckling_binary_rl_radius_exact8 import Checker
from buckling_binary_rl_radius_learn_verify import EPS
from buckling_binary_rl_radius_live_scheduler import CASES,TAG,LazyBound
from buckling_binary_rl_relabel import STEM,path,save


from buckling_binary_rl_radius_projected_bound import ProjectionCertificate

def measure(cert,checker,node,policy):
    start=perf_counter()
    if policy=="projection_direct_reference":
        checker.exact.visited.pop(node,None)
        ok=checker.exact.measure(node,full=False)["passed"]
        return dict(method=policy,passed=bool(ok),type="full",wall=perf_counter()-start,
                    lower_axial=np.nan,lower_lateral=np.nan,last_bound=np.nan,iterations=-1)
    shape=checker.exact.layout(node)
    axial,lateral=cert.preview(shape)
    initial=max(axial,lateral)
    max_bound=initial
    level=0
    if policy=="project_then_two" and 1.03<=initial<=1.05+EPS:
        active=LazyBound(checker.pairs,shape)
        pre=active.step(0)
        np.testing.assert_allclose(pre,[axial,lateral],rtol=1.e-9,atol=2.e-10)
        max_bound=max(active.step(2))
        level=2
    if max_bound>1.05+EPS:
        valid=False
        check="proved"
    else:
        checker.exact.visited.pop(node,None)
        valid=checker.exact.measure(node,full=False)["passed"]
        check="full"
    return dict(method=policy,passed=bool(valid),type=check,wall=perf_counter()-start,
                lower_axial=axial,lower_lateral=lateral,last_bound=max_bound,iterations=level)


def compare(job):
    case,target,group,truth=job
    marker=path(STEM+TAG+"projection_preparation_"+case)
    if marker.exists():
        report=pd.read_csv(marker).iloc[0].to_dict()
        known=pd.read_csv(path(STEM+TAG+"projection_methods_"+case))
        return report,known.to_dict("records")
    set_solver()
    m=Checker(case,target,"arbitrary_nested_"+case)
    nested=ProjectionCertificate(m)
    rng=np.random.default_rng(59101)
    policies=("project_only","project_then_two","projection_direct_reference")
    records=[]
    for r in truth.itertuples(index=False):
        node=int(r.removed),int(r.added)
        for policy in rng.permutation(policies):
            v=measure(nested,m,node,policy)
            assert v["passed"]==r.passed
            records.append(dict(geometry=group,case=case,target=target,stage=r.stage,removed=node[0],added=node[1],**v))
    report=dict(case=case,projection_setup_seconds=nested.seconds,
                maximum_coarse_galerkin_difference=nested.max_galerkin_error,maximum_rhs_difference=nested.max_load_error)
    save(pd.DataFrame(records),TAG+"projection_methods_"+case)
    save(pd.DataFrame([report]),TAG+"projection_preparation_"+case)
    print(case,"projection timing",pd.DataFrame(records).groupby("method").wall.sum().round(5).to_dict(),flush=True)
    return report,records


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--ready",action="store_true")
    args=parser.parse_args()
    if args.ready:
        folder=path(STEM+TAG+"verified").parent
        prefix=path(STEM+TAG+"verified_BZ").name.removesuffix(".csv")
        data=pd.concat([pd.read_csv(f) for f in sorted(folder.glob(prefix+"*.csv"))],ignore_index=True)
    else:
        data=pd.read_csv(path(STEM+TAG+"verified"))
    direct=data[data.method.eq("direct")]
    tasks=[(case,g.target.unique().item(),g.geometry.unique().item(),g) for case,g in direct.groupby("case")]
    with ProcessPoolExecutor(max_workers=2) as pool:
        checked=[f.result() for f in as_completed(pool.submit(compare,t) for t in tasks)]
    cost=pd.DataFrame([s for s,r in checked])
    save(cost,TAG+"projection_preparation")
    points=pd.DataFrame([z for s,r in checked for z in r])
    save(points,TAG+"projection_methods")
    summary=points.groupby("method",as_index=False).agg(query_seconds=("wall","sum"),
                  raw_full_calls=("type",lambda x:int(x.eq("full").sum())),
                  refused_by_certificate=("type",lambda x:int(x.eq("proved").sum())))
    summary["setup_seconds"]=np.where(summary.method.eq("projection_direct_reference"),0.,cost.projection_setup_seconds.sum())
    summary["total_seconds"]=summary.query_seconds+summary.setup_seconds
    save(summary,TAG+"projection_summary")
    print(cost.round(8).to_string(index=False),flush=True)
    print(summary.round(6).to_string(index=False),flush=True)
