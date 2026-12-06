"""After-the-fact attainable value over completed and verified material routes."""


import joblib
import numpy as np
import pandas as pd

from buckling_spectral_joint_policy import BUDGETS, HOLDOUT, STATIC, WEIGHTS, Tape
from buckling_spectral_joint_data import CAP, path


class Ceiling:
    def __init__(self,t):
        self.t=t
        self.known_c,self.known_e=t.start()
        complete=t.evaluate(t.C4,t.eig)[0]
        start=t.evaluate(self.known_c,self.known_e)[0].max(axis=0)
        self.base=start
        records=[]
        costs={}
        for r in range(t.nr):
            v=np.maximum(complete[r]-start,0.)
            if v.max()<=1.e-12:
                continue
            i,j=t.mid[r],t.end[r]
            q=set((0,s,h) for s in {i,j} for h in range(2) if np.isnan(self.known_c[s,h]))
            q.update((1,j,h) for h in range(2) if np.isnan(self.known_e[j,h]) and t.C4[j,h]<=CAP)
            records.append((q,v,r))
            costs.update({a:2 if a[0]==STATIC else 1 for a in q})
        self.actions=sorted(costs)
        ids={x:i for i,x in enumerate(self.actions)}
        self.two=sum(1<<ids[a] for a,k in costs.items() if k==2)
        self.lookup=ids
        self.masks=[sum(1<<ids[a] for a in q) for q,_,_ in records]
        self.ids=np.asarray([r for _,_,r in records])
        self.gain=np.asarray([v for _,v,_ in records]).reshape(len(records),len(start))
        if len(records):
            # Drop a route if another verifies with a subset of the exact same calls
            # and always produces at least as good an option after observation.
            keep=np.ones(len(records),dtype=bool)
            for j in range(len(records)):
                for k in range(len(records)):
                    if j==k or not keep[k]:
                        continue
                    m,p=self.masks[j],self.masks[k]
                    if p&m==p and np.all(self.gain[k]>=self.gain[j]-1.e-12):
                        exact_tie=p==m and np.all(abs(self.gain[k]-self.gain[j])<=1.e-12)
                        if not exact_tie or k<j:
                            keep[j]=False
                            break
            rank=np.argsort(-self.gain[keep].sum(axis=1),kind="stable")
            self.masks=np.asarray(self.masks,dtype=object)[keep][rank].tolist()
            self.ids=self.ids[keep][rank]
            self.gain=self.gain[keep][rank]
        self.suffix=np.zeros((len(self.gain)+1,len(start)))
        for j in range(len(self.gain)-1,-1,-1):
            self.suffix[j]=np.maximum(self.suffix[j+1],self.gain[j])

    def cost(self,bits):
        return bits.bit_count()+(bits&self.two).bit_count()

    def paid_mask(self,queries):
        return sum(1<<self.lookup[a] for a in queries if a in self.lookup)

    def solve(self,budget,seen=0):
        best=0.
        route=[]
        def visit(begin,k,work,utility,chosen):
            nonlocal best,route
            value=utility.sum()
            if value>best+1.e-12:
                best=value
                route=chosen.copy()
            if np.maximum(utility,self.suffix[begin]).sum()<=best+1.e-12:
                return
            for j in range(begin,len(self.gain)):
                nxt=work|self.masks[j]
                if self.cost(nxt&~seen)>budget:
                    continue
                z=np.maximum(utility,self.gain[j])
                if z.sum()<=value+1.e-12:
                    continue
                visit(j+1,k+1,nxt,z,chosen+[int(self.ids[j])])
        visit(0,0,seen,np.zeros_like(self.base),[])
        return best+self.base.sum(),route


def audit():
    regs,_=joblib.load(WEIGHTS)
    rows=[]
    traces=pd.read_csv(path("joint_queries"))
    for n in HOLDOUT:
        t=Tape(n,regs)
        m=Ceiling(t)
        stats=pd.read_csv(path("joint_plans_2x")).query("case==@n")
        for budget in BUDGETS:
            ceiling,route=m.solve(budget)
            for r in stats[stats.budget.eq(budget)].itertuples(index=False):
                if r.method!="exhaustive":
                    assert r.coarse_gain<=ceiling+1.e-9,(n,r.method,budget,r.coarse_gain,ceiling)
                rows.append(dict(case=n,budget=budget,method=r.method,ceiling=ceiling,realized=r.coarse_gain,
                                 gap=ceiling-r.coarse_gain,oracle_alternatives=len(route),
                                 oracle_routes="|".join(t.codes[t.end[k]] for k in route)))
    frame=pd.DataFrame(rows)
    frame.to_csv(path("joint_budget_ceilings"),index=False)
    print(frame[frame.method.ne("exhaustive")].groupby(["budget","method"])[["ceiling","realized","gap"]].mean(),
          flush=True)


if __name__=="__main__":
    audit()