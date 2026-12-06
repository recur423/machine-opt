"""Test perfectly volume-balanced cross-column binary material moves."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from buckling_paired_exchange_binary_search import Transition
from buckling_paired_exchange_transitions import CAP, BUCKLING_FLOOR, path

CASES=(("EF04","s002000","s112000"),("LM03","s000000","s000220"),
       ("LM01","s000000","s020000"),("LM05","s000020","s220020"),
       ("LM07","s000001","s000221"))
BEAM=8
SHORTLIST=20


class Mixed(Transition):
    def layout(self,mask):
        if isinstance(mask,int):
            return super().layout(mask)
        removed,installed=mask
        assert removed.bit_count()==installed.bit_count()
        z=self.base.copy()
        for j,(_,_,drop,add) in enumerate(self.operations):
            if removed&(1<<j):
                z[drop]=False
            if installed&(1<<j):
                z[add]=True
        assert z.sum()==self.base.sum()
        return z

    def estimates(self,mask):
        drop,install=mask
        left=[j for j in range(len(self.operations)) if not (drop&(1<<j))]
        right=[j for j in range(len(self.operations)) if not (install&(1<<j))]
        if not left:
            return {},0
        rho=self.layout(mask)
        effective=[]
        for engine,f,weak,q,reference in self.models:
            _,_,factor,u,*_=engine.assemble(rho,f,soft_scale=weak)
            v=np.zeros_like(u)
            v[engine.free]=factor.solve(q)
            values=np.column_stack((u,v))
            load=np.array([f@u,q@v[engine.free]])
            local=values[engine.mesh.dof]
            difference=engine.k1-engine.k0*weak[:,None,None]
            power=np.einsum("eia,eij,eja->ea",local,difference,local,optimize=True)
            cells=np.column_stack([np.bincount(engine.parent,weights=power[:,j],minlength=len(rho)) for j in range(2)])
            debit=cells[[self.operations[j][2] for j in left]]
            credit=cells[[self.operations[j][3] for j in right]]
            den=load[None,None,:]+credit[None,:,:]-debit[:,None,:]
            assert np.isfinite(den).all() and (den>0.).all()
            effective.append(load**2/den/reference[None,None,:2])
        bounds=np.max(effective,axis=(0,3))
        available={}
        certificates=0
        for i,k in enumerate(left):
            for j,m in enumerate(right):
                if bounds[i,j]>CAP*(1.+1.e-10):
                    certificates+=1
                    continue
                candidate=drop|(1<<k),install|(1<<m)
                available[candidate]=float(bounds[i,j])
        ranked=sorted(available,key=lambda key:(available[key],key))
        # Keep both best overall stiffness estimates and some different source columns.
        works={}
        priority=[]
        for key in ranked:
            removed=key[0]^drop
            if removed not in works:
                works[removed]=True
                priority.append(key)
        return {k:available[k] for k in dict.fromkeys(ranked[:SHORTLIST//2]+priority[:SHORTLIST//2])},certificates


def search(job):
    n,s,t,*extra=job
    maximum=extra[0] if extra else 2
    env=Mixed(n,s,t,1,maximum=maximum)
    start=(0,0)
    edge=env.required,env.required
    beam=[start] if env.measure(start)["passed"] else []
    history={start:(start,)}
    last=start
    certs=0
    for stage in range(len(env.operations)):
        accept={}
        for state in beam:
            options,blocked=env.estimates(state)
            certs+=blocked
            for k,bound in options.items():
                if k in accept:
                    continue
                actual=env.measure(k)
                assert max(actual["axial"],actual["lateral"])>=bound-2.e-8
                if actual["passed"]:
                    accept[k]=state
        if not accept:
            break
        def cost(state):
            a=env.visited[state]
            return max(a["axial"],a["lateral"]),-a["buckling"],state
        candidates=sorted(accept,key=cost)
        beam=candidates[:BEAM]
        for k in beam:
            history[k]=(*history[accept[k]],k)
        last=beam[0]
    selected=history[last]
    info=dict(case=n,source=s,target=t,completed=last==edge,total=len(env.operations),
              reached=len(selected)-1,checked=len(env.visited),certified_pruning_instances=certs)
    print("cross-column material swaps",info,flush=True)
    return info,selected


def verify(job):
    n,s,t,record,*extra=job
    maximum=extra[0] if extra else 2
    fine=Mixed(n,s,t,4,maximum=maximum)
    return [dict(case=n,source=s,target=t,step=k,removed=bits[0],installed=bits[1],
                 **fine.measure(bits,full=True)) for k,bits in enumerate(record)]


if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=5) as pool:
        outcomes=list(pool.map(search,CASES))
    overall=pd.DataFrame([x for x,r in outcomes])
    overall.to_csv(path("paired_exchange_cross_column_1x"),index=False)
    tasks=[(h["case"],h["source"],h["target"],p) for h,p in outcomes]
    with ProcessPoolExecutor(max_workers=5) as pool:
        samples=pd.DataFrame([r for rows in pool.map(verify,tasks) for r in rows])
    samples.to_csv(path("paired_exchange_cross_column_path_4x"),index=False)
    summary=samples.groupby(["case","source","target"],as_index=False).agg(
        max_axial=("axial","max"),max_lateral=("lateral","max"),
        min_buckling=("buckling","min"),passed_fourfold=("passed","all"))
    checked=overall.merge(summary,validate="one_to_one")
    checked.to_csv(path("paired_exchange_cross_column_4x"),index=False)
    print(checked.round(5).to_string(index=False),flush=True)
