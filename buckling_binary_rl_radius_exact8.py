"""Certified eightfold reachability for column-limited binary material replacement."""
import argparse
from time import perf_counter

import buckling_q4
import numpy as np
import pandas as pd

from buckling_binary_rl_compliance_bound import estimates,prolongation,static_matrix,symmetric_cycle
from buckling_binary_rl_features import Model
from buckling_binary_rl_paired_material import set_solver
from buckling_binary_rl_policy import REF
from buckling_binary_rl_relabel import STEM,path,save
from buckling_binary_rl_relabel_replay_locality import displacement
from buckling_binary_rl_relabel_radius_matching import reaches_geometric_target


COUNTS=(0,2,4,8,16)
FIELDS=("axial","lateral","buckling","force","eigen","passed")


class Checker:
    def __init__(self,case,target,group,division=8,projected=False):
        self.case=case
        self.target=target
        self.group=group
        self.exact=Model(case,REF,target,division)
        approximate=Model(case,REF,target,division//4)
        self.pairs=[]
        for low,high in zip(approximate.models,self.exact.models):
            self.pairs.append((low,high,prolongation(low[0],high[0])))
        self.raw={}
        checkpoint=path(STEM+group+"_layouts")
        if checkpoint.exists() and checkpoint.stat().st_size > 2:
            for x in pd.read_csv(checkpoint).to_dict("records"):
                self.raw[(int(x["removed"]),int(x["added"]))]=x
        if case=="LM01" and target=="s020000" and division==8:
            for key in ("repair_LM01_radius_path_8x","repair_LM01_mesh8_local_attempts",
                        "repair_LM01_local_matching_paths_8x"):
                if path(STEM+key).exists():
                    for x in pd.read_csv(path(STEM+key)).to_dict("records"):
                        node=(int(x["removed"]),int(x["added"]))
                        if node not in self.raw:
                            self.raw[node]=self.row(node,"archived",**{k:x[k] for k in FIELDS})
        self.saved=len(self.raw)
        self.fast=None
        if projected:
            from buckling_binary_rl_radius_projected_bound import ProjectionCertificate
            self.fast=ProjectionCertificate(self)

    def row(self,node,source,**fields):
        return dict(case=self.case,target=self.target,step=node[0].bit_count(),
                    removed=node[0],added=node[1],source=source,**fields)

    def compute_bounds(self,node):
        shape=self.exact.layout(node)
        observed=[]
        setup=0.
        elapsed=[]
        for low,high,P in self.pairs:
            lo,f0,w0,q0,ref0=low
            hi,f,w,q,ref=high
            begin=perf_counter()
            start_k=static_matrix(lo,shape,w0)
            factor=buckling_q4.splu(start_k)
            K=static_matrix(hi,shape,w)
            trial=factor.solve(np.column_stack([f0[lo.free],q0]))
            precondition=symmetric_cycle(K,P,factor)
            setup+=perf_counter()-begin
            a=[]
            costs=[]
            for j,F in enumerate((f[hi.free],q)):
                data=list(estimates(K,F,P@trial[:,j],COUNTS,precondition))
                a.append([x[1]/ref[j] for x in data])
                costs.append([x[-1] for x in data])
            observed.append(a)
            elapsed.append(np.sum(costs,axis=0))
        axes=np.max(observed,axis=0)
        timers=setup+np.sum(elapsed,axis=0)
        return dict(setup=setup,**{f"ax_{j}":float(v) for j,v in zip(COUNTS,axes[0])},
                    **{f"lat_{j}":float(v) for j,v in zip(COUNTS,axes[1])},
                    **{f"wall_{j}":float(v) for j,v in zip(COUNTS,timers)})

    def measure(self,s):
        if s in self.raw:
            return self.raw[s]
        started=perf_counter()
        if self.fast is not None:
            probe=self.fast.preview(self.exact.layout(s))
        else:
            probe=None
        early=probe is not None and max(probe)>1.05+2.e-8
        if early:
            out=self.row(s,"lower_bound",passed=False,axial=np.nan,lateral=np.nan,buckling=np.nan,
                         ax_0=probe[0],lat_0=probe[1],wall_0=perf_counter()-started,certificate_iteration=0)
        else:
            top=self.compute_bounds(s)
            if max(top["ax_8"],top["lat_8"])>1.05+2.e-8:
                out=self.row(s,"lower_bound",passed=False,axial=np.nan,lateral=np.nan,buckling=np.nan,
                             certificate_iteration=8,**top)
            else:
                start=perf_counter()
                x=self.exact.measure(s,full=True)
                assert x["force"]<1.e-7 and x["eigen"]<1.e-6
                assert x["axial"]+2.e-8>=top["ax_16"] and x["lateral"]+2.e-8>=top["lat_16"]
                out=self.row(s,"complete",solver_seconds=perf_counter()-start,**x,**top)
        self.raw[s]=out
        if len(self.raw)-self.saved>=16:
            self.flush()
        return out

    def flush(self):
        save(pd.DataFrame(self.raw.values()),self.group+"_layouts")
        self.saved=len(self.raw)

    def audit(self):
        bound=[]
        for x in self.raw.values():
            if x["source"]=="lower_bound":
                selected=x.get("certificate_iteration",np.nan)
                k=int(selected) if np.isfinite(selected) else 8
                bound.append((x,x[f"ax_{k}"],x[f"lat_{k}"]))
        rows=[]
        for x,ax,lat in sorted(bound,key=lambda pair:max(pair[1:]))[:8]:
            node=int(x["removed"]),int(x["added"])
            y=self.exact.measure(node,full=True)
            assert not y["passed"] and max(y["axial"],y["lateral"])>1.05
            assert y["axial"]+2.e-8>=ax and y["lateral"]+2.e-8>=lat
            rows.append(self.row(node,"checked_lower_bound",predicted_axial=ax,predicted_lateral=lat,**y))
        save(pd.DataFrame(rows),self.group+"_bound_audit")


def search(checker,radius):
    e=checker.exact
    root=(0,0)
    goal=(e.required,e.required)
    retrieved=[]
    seen=set()
    reached=set()
    no_route=set()
    geometry_cut=0
    candidate_edges=0

    def traverse(state):
        nonlocal candidate_edges,geometry_cut
        reached.add(state)
        if state==goal:
            return (state,)
        if state in no_route:
            return ()
        tentative=[]
        for i in range(e.width):
            if state[0]&(1<<i):
                continue
            for j in range(e.width):
                if state[1]&(1<<j):
                    continue
                successor=state[0]|(1<<i),state[1]|(1<<j)
                dx,dy=displacement(e,state,successor)
                if dx>radius:
                    continue
                candidate_edges+=1
                if reaches_geometric_target(e,successor,radius):
                    tentative.append((dx,dy,successor))
                else:
                    geometry_cut+=1
        for dx,dy,t in sorted(tentative):
            known=t in checker.raw
            child=checker.measure(t)
            if t not in seen:
                retrieved.append(dict(step=t[0].bit_count(),removed=t[0],added=t[1],
                                      passed=child["passed"],source=child["source"],reused=known))
                seen.add(t)
            if child["passed"]:
                continuation=traverse(t)
                if continuation:
                    return (state,*continuation)
        no_route.add(state)
        return ()
    assert checker.measure(root)["passed"]
    chosen=traverse(root)
    summary=dict(radius=radius,found=bool(chosen),complete_search=not chosen,
                 reached_states=len(reached),max_depth=max(n[0].bit_count() for n in reached),
                 candidate_edges=candidate_edges,geometrically_pruned_edges=geometry_cut,
                 checked_states=len(retrieved),new_bound=sum(not x["reused"] and x["source"]=="lower_bound" for x in retrieved),
                 new_complete=sum(not x["reused"] and x["source"]=="complete" for x in retrieved))
    return chosen,summary,retrieved


def run(case,target,limit,division=8,projected=False):
    set_solver()
    group=f"radius{division}_{case}_{target}"
    prior=path(STEM+group+"_certificate")
    stats=pd.read_csv(prior).to_dict("records") if prior.exists() else []
    if stats and ((stats[-1]["found"] and path(STEM+group+"_path").exists()) or
                  (stats[-1]["radius"]>=limit and not stats[-1]["found"])):
        return stats[-1]
    if stats and stats[-1]["found"]:
        stats.pop()
    begin=int(stats[-1]["radius"])+1 if stats else 0
    checked=Checker(case,target,group,division,projected)
    for radius in range(begin,limit+1):
        t=perf_counter()
        chosen,summary,retrieved=search(checked,radius)
        checked.flush()
        stats.append(dict(case=case,target=target,seconds=perf_counter()-t,**summary))
        save(pd.DataFrame(stats),group+"_certificate")
        save(pd.DataFrame(retrieved),group+"_query_r"+str(radius))
        print(stats[-1],flush=True)
        if chosen:
            rows=[{"radius":radius,**checked.raw[v]} for v in chosen]
            assert len(rows)==checked.exact.width+1 and all(x["passed"] for x in rows)
            save(pd.DataFrame(rows),group+"_path")
            break
    checked.audit()
    return stats[-1]


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("case")
    p.add_argument("target")
    p.add_argument("--limit",type=int,default=3)
    a=p.parse_args()
    run(a.case,a.target,a.limit)
