"""Belief-grid bounds for choosing when to probe and when to change material."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd
from scipy.special import ndtr

from buckling_direct_sparse_data import VALIDATION
from buckling_direct_stage_data import HOLDOUT, FIT, MASKS, VERSION, path
from buckling_direct_stage_policy import CAPS, CHILDREN, CODES, LAYOUTS, ROOT


RISK=.05
HORIZON=4
SIGMAS=(.012,.04)
DEPTH=np.count_nonzero(LAYOUTS,axis=1)
BITS=np.array([1,2])
CUTS=np.array([(m&BITS)==0 for m in range(4)])
RULES={"blind":(0,()),"early":(1,(0,)),"after_one":(1,(1,)),
       "after_two":(1,(2,)),"any_one":(1,(0,1,2)),"adaptive":(2,(0,1,2))}
STOP=-3
AXIAL=-2
LATERAL=-1


def raw_bank(name,d,label=VERSION,codes=CODES):
    frame=[pd.read_csv(path(f"{name}_{h}_{d}x_{label}")).set_index("state").loc[list(codes)]
           for h in MASKS]
    vals=[x[["compliance","lateral_c","exact"]].to_numpy() for x in frame]
    stack=np.stack(vals,axis=1)
    assert np.isfinite(stack[:,:,:2]).all()
    return stack


class Domain:
    def __init__(self,raw,sigma,edges=None):
        self.raw=raw
        self.sigma=sigma
        normalized=raw/raw[ROOT]
        self.safe=(normalized[:,:,:2]<=CAPS*(1.+1.e-10)).all(axis=2)
        assert np.isfinite(normalized[:,:,2][self.safe]).all()
        self.mask=(self.safe*BITS).sum(axis=1)
        self.gain=np.where(self.safe,normalized[:,:,2]-1.,-1.)
        center=np.log(raw[ROOT,:,:2]).mean(axis=0)
        self.signal=np.log(raw[:,:,:2])-center
        if edges is not None:
            self.edges=edges
        else:
            low=self.signal.min(axis=1)-4.*sigma
            high=self.signal.max(axis=1)+4.*sigma
            internal=low[:,:,None]+(high-low)[:,:,None]*np.linspace(0.,1.,17)
            self.edges=np.concatenate([np.full((*low.shape,1),-np.inf),internal,
                                       np.full((*low.shape,1),np.inf)],axis=2)
        self.law=np.diff(ndtr((self.edges[:,None,:,:]-self.signal[:,:,:,None])/sigma),axis=-1)
        np.testing.assert_allclose(self.law.sum(axis=3),1.,atol=1.e-12)

    def stop(self,i,mask,p):
        scores=np.where(CUTS[mask],-1.,self.gain[i])
        return (1.-p)*scores[0]+p*scores[1]

    def outcomes(self,i,channel,p):
        joint=self.law[i,:,channel,:]*np.array([1.-p,p])[:,None]
        mass=joint.sum(axis=0)
        posterior=np.divide(joint[1],mass,out=np.full_like(mass,p),where=mass>0.)
        return mass,posterior


class BeliefDP:
    def __init__(self,domain,points=151,horizon=HORIZON):
        self.domain=domain
        self.horizon=horizon
        self.p=np.linspace(0.,1.,points)
        self.prob=np.stack([1.-self.p,self.p])
        self.failure=CUTS@self.prob
        self.reward=np.where(CUTS[None,:,:],-1.,domain.gain[:,None,:])@self.prob
        like=domain.law
        stacked=like[...,None]*self.prob[None,:,None,None,:]
        weight=stacked.sum(axis=1)
        post=np.divide(stacked[:,1],weight,out=np.zeros_like(weight),where=weight>0.)
        loc=post*(points-1)
        lo=loc.astype(np.int32)
        hi=np.minimum(lo+1,points-1)
        self.weight=weight
        self.lo=lo
        self.hi=hi
        self.frac=loc-lo

    def solve(self,max_probes,probe_depths):
        dp=np.broadcast_to(self.reward,(self.horizon+1,max_probes+1,*self.reward.shape)).copy()
        for remaining in range(1,self.horizon+1):
            for probes in range(max_probes+1):
                previous=dp[remaining-1,probes]
                val=dp[remaining,probes]
                for i,children in enumerate(CHILDREN):
                    for j in children:
                        use=np.arange(4)&self.domain.mask[j]
                        benefit=np.where(self.failure[use]<=RISK+1.e-11,previous[j,use],-np.inf)
                        val[i]=np.maximum(val[i],benefit)
                if probes:
                    prior=dp[remaining-1,probes-1]
                    candidates=np.flatnonzero(np.isin(DEPTH,probe_depths))
                    for s in candidates:
                        p0=prior[s,:,self.lo[s]].transpose(3,0,1,2)
                        p1=prior[s,:,self.hi[s]].transpose(3,0,1,2)
                        get=(p0+(p1-p0)*self.frac[s][None])*self.weight[s][None]
                        val[s]=np.maximum(val[s],get.sum(axis=2).max(axis=1))
        return dp

    def value(self,table,i,mask,p,remaining,probes):
        return float(np.interp(p,self.p,table[remaining,probes,i,mask]))

    def action_values(self,table,i,mask,p,remaining,probes,probe_depths):
        yield STOP,self.domain.stop(i,mask,p)
        if not remaining:
            return
        for j in CHILDREN[i]:
            allowed=mask&self.domain.mask[j]
            risk=(1.-p)*CUTS[allowed,0]+p*CUTS[allowed,1]
            if risk<=RISK+1.e-11:
                yield j,self.value(table,j,allowed,p,remaining-1,probes)
        if probes and DEPTH[i] in probe_depths:
            for channel in range(2):
                w,post=self.domain.outcomes(i,channel,p)
                future=np.interp(post,self.p,table[remaining-1,probes-1,i,mask])
                yield AXIAL+channel,float(w@future)


def bounds(job):
    n,sigma,points,horizon=job
    model=BeliefDP(Domain(raw_bank(n,2),sigma),points,horizon)
    result={"case":n,"noise":sigma,"points":points,"horizon":horizon}
    rules=RULES.copy()
    if horizon>HORIZON:
        rules.update({f"fixed_{a}{b}":(2,tuple(sorted({a,b}))) for a in range(3) for b in range(a,3)})
    for key,(probes,depths) in rules.items():
        s=model.solve(probes,depths)
        choices=list(model.action_values(s,ROOT,3,.5,horizon,probes,depths))
        a,start=max(choices,key=lambda v:(v[1],v[0]==STOP))
        result[key]=start
        result[key+"_first"]=a
        if key=="blind":
            result["known_h_ceiling"]=.5*(model.value(s,ROOT,3,0.,horizon,0)+model.value(s,ROOT,3,1.,horizon,0))
    fixed=["blind","early","after_one","after_two",*[r for r in rules if r.startswith("fixed_")]]
    best_fixed=max(result[name] for name in fixed)
    result["vs_best_fixed"]=result["adaptive"]-best_fixed
    result["vs_blind"]=result["adaptive"]-result["blind"]
    assert result["adaptive"]>=best_fixed-1.e-9
    assert result["adaptive"]<=result["known_h_ceiling"]+1.e-7
    return result


def main(points,workers,horizon):
    cases=(*FIT,*HOLDOUT,*VALIDATION)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        out=pd.DataFrame(pool.map(bounds,product(cases,SIGMAS,(points,),(horizon,))))
    out.to_csv(path(f"joint_sensing_bounds_{points}"+("" if horizon==HORIZON else f"_h{horizon}")),index=False)
    print(out.groupby("noise")[["blind","adaptive","vs_blind","vs_best_fixed","known_h_ceiling"]]
          .mean().round(5).to_string(),flush=True)
    print(out.loc[out.vs_blind>1.e-5,["case","noise","blind","early","after_one","after_two",
               "adaptive","vs_blind","vs_best_fixed","known_h_ceiling"]].round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--points",type=int,default=151)
    p.add_argument("--workers",type=int,default=5)
    p.add_argument("--horizon",type=int,choices=(4,5),default=4)
    a=p.parse_args()
    main(a.points,a.workers,a.horizon)
