"""Search cell-level, equal-material paths for the selected two-zone exchanges."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

from buckling_latent_sensing import probe_load
from buckling_single_rail import decode
from buckling_paired_exchange_transitions import GEOMETRIES, CAP, BUCKLING_FLOOR, MASKS, REF, decomposition, build, path


WIDTH=8


class Transition:
    def __init__(self,name,source,target,division,*,maximum=2):
        self.models=[]
        for h in MASKS:
            c,e,l,f,w=build(name,h,division)
            q=probe_load(e,c)[e.free]
            z=l.design(decode(REF)).ravel()
            self.models.append((e,f,w,q))
            K,G,F,u,*_=e.assemble(z,f,soft_scale=w)
            c0=f@u
            l0=q@F.solve(q)
            lam=e.spectrum(K,G,F,1)[0][0]
            self.models[-1]=(*self.models[-1],np.array([c0,l0,lam]))
        self.base,final,groups,_=decomposition(l,source,target,maximum=maximum)
        self.operations=[(region,int(k),remove,add) for region,g in enumerate(groups)
                         for k,(remove,add) in sorted(g.items())]
        self.required=(1<<len(self.operations))-1
        np.testing.assert_array_equal(self.layout(self.required),final)
        self.visited={}
        self.static_solves=0
        self.spectrum_solves=0

    def layout(self,mask):
        z=self.base.copy()
        for j,(_,_,remove,add) in enumerate(self.operations):
            if mask&(1<<j):
                z[remove]=False
                z[add]=True
        assert z.sum()==self.base.sum()
        return z

    def measure(self,mask,full=False,*,spectrum_solver=None):
        if not full and mask in self.visited:
            return self.visited[mask]
        z=self.layout(mask)
        rows=[]
        normalized=[]
        for e,f,w,q,ref in self.models:
            K,G,F,u,er,_=e.assemble(z,f,soft_scale=w)
            c,l=(np.array([f@u,q@F.solve(q)])/ref[:2])
            normalized.append((c,l,er))
            rows.append((e,K,G,F,ref[2]))
        self.static_solves+=len(rows)
        aligned=np.asarray(normalized)
        structural=np.max(aligned[:,:2],axis=0)
        if full or max(structural)<=CAP*(1.+1.e-10):
            lags=[];errors=[]
            for patch,(e,K,G,F,baseline) in enumerate(rows):
                if spectrum_solver is None:
                    vals,rr,_=e.spectrum(K,G,F,1)
                else:
                    vals,rr,_=spectrum_solver(mask,patch,baseline,e,K,G,F)
                lags.append(vals[0]/baseline)
                errors.append(rr[0])
            self.spectrum_solves+=len(rows)
            lower=min(lags)
            eigen=max(errors)
        else:
            lower=np.nan
            eigen=np.nan
        passed=bool(max(structural)<=CAP*(1.+1.e-10) and lower>=BUCKLING_FLOOR)
        verdict=dict(axial=structural[0],lateral=structural[1],buckling=lower,force=aligned[:,2].max(),
                     eigen=eigen,passed=passed)
        self.visited[mask]=verdict
        return verdict


def search(job):
    n,s,t=job
    engine=Transition(n,s,t,1)
    history={0:(0,)}
    frontier=[0] if engine.measure(0)["passed"] else []
    last=0
    failed=False
    for level in range(1,len(engine.operations)+1):
        children={}
        for mask in frontier:
            for j,item in enumerate(engine.operations):
                if mask&(1<<j):
                    continue
                child=mask|(1<<j)
                if child in children:
                    continue
                value=engine.measure(child)
                if value["passed"]:
                    children[child]=mask
        if not children:
            failed=True
            break
        def scores(key):
            q=engine.visited[key]
            slack=CAP-max(q["axial"],q["lateral"])
            eigen=q["buckling"]-BUCKLING_FLOOR
            return slack,eigen
        candidates=list(children)
        orders=[sorted(candidates,key=lambda k:(-scores(k)[0],-scores(k)[1],k)),
                sorted(candidates,key=lambda k:(-scores(k)[1],-scores(k)[0],k))]
        selected=list(dict.fromkeys(orders[0][:WIDTH//2]+orders[1][:WIDTH//2]))
        frontier=selected
        for k in frontier:
            history[k]=(*history[children[k]],k)
        last=frontier[0]
    chosen=history[last]
    result=dict(case=n,source=s,target=t,coarse_width=WIDTH,total_steps=len(engine.operations),
                achieved_steps=len(chosen)-1,complete=last==engine.required,
                checked_states=len(engine.visited),static_solves=engine.static_solves,
                spectrum_solves=engine.spectrum_solves)
    print("binary schedule",n,s,t,result["achieved_steps"],"/",result["total_steps"],
          result["checked_states"],flush=True)
    return result,chosen,engine.visited


def fine(job):
    n,s,t,masks,d=job
    geometry=Transition(n,s,t,d)
    return [dict(case=n,source=s,target=t,step=i,d=d,mask=mask,
                 **geometry.measure(mask,full=True)) for i,mask in enumerate(masks)]


def main():
    t=pd.read_csv(path("paired_exchange_screen"))
    t=t[t.case.isin(GEOMETRIES)&t.cap.eq(CAP)&t.target.eq("robust")].set_index("case")
    jobs=[(n,*edge.split(">")) for n in GEOMETRIES for edge in t.loc[n,"paired_path"].split("|")]
    with ProcessPoolExecutor(max_workers=5) as pool:
        result=list(pool.map(search,jobs))
    s=pd.DataFrame([record for record,_,_ in result])
    s.to_csv(path("paired_exchange_binary_beam_summary"),index=False)
    raw=pd.DataFrame(dict(case=out["case"],source=out["source"],target=out["target"],mask=k,
                          count=k.bit_count(),**vals)
                     for out,paths,seen in result for k,vals in seen.items())
    raw.to_csv(path("paired_exchange_binary_beam_states_1x"),index=False)
    layouts=[(out["case"],out["source"],out["target"],p,4) for out,p,v in result]
    with ProcessPoolExecutor(max_workers=5) as pool:
        trace=pd.DataFrame([r for a in pool.map(fine,layouts) for r in a])
    trace.to_csv(path("paired_exchange_binary_beam_trace_4x"),index=False)
    outcome=trace.groupby(["case","source","target"],as_index=False).agg(
         max_axial=("axial","max"),max_lateral=("lateral","max"),min_buckling=("buckling","min"),
         whole_prefix_passed=("passed","all"))
    both=s.merge(outcome,validate="one_to_one")
    both.to_csv(path("paired_exchange_binary_beam_4x"),index=False)
    print(both.round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    main()
