"""Check a primal and adjoint strain interval with a reused tangent stiffness."""
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.sparse.linalg import splu

from credit_control import save_rows
from fixed_patch_rollout import ready
from patch_adjoint import distortion_metric
from patch_strain_bounds import Bound,stiffness
from patch_uncertainty import EXTERNAL_STARTS
from patch_verification import Menu,edits
from strain_exchange import ID


CHECKPOINTS=(0,1,2,4,8,12,20,32)


def status(lo,hi):
    if np.max(hi)<=1.:
        return "feasible"
    if np.max(lo)>1.:
        return "infeasible"
    return "unresolved"


class RefinedBound(Bound):
    def __init__(self,coarse,fine,patch,phase,scenario,bank,division,root):
        super().__init__(coarse,fine,patch,phase,scenario,bank,division)
        start=perf_counter()
        self.hot=splu(stiffness(self.mesh,root[self.parent],self.pf))
        self.v0=self.hot.solve(self.forces)
        self.hot_setup_seconds=perf_counter()-start
        self.W=distortion_metric(phase[1][1])
        self.pad_ids=self.mesh.dof[self.active_elements]
        self.cellsizes=np.bincount(self.partition)

    def patch_and_gradient(self,v):
        displacement=np.zeros((self.mesh.n,2))
        displacement[self.free]=v
        strains=np.einsum("gkd,edl->egkl",self.derivatives,displacement[self.pad_ids],optimize=True)
        squared=np.einsum("egdl,dk,egkl->egl",strains,self.W,strains,optimize=True).mean(axis=1)
        means=np.stack([np.bincount(self.partition,weights=squared[:,i])/self.cellsizes
                        for i in range(2)],axis=1)
        cell=np.sqrt(np.maximum(0.,means))
        mean_strain=cell.mean(axis=0)
        min_strain=cell.min(axis=0)
        weight=4*self.count*self.cellsizes[self.partition,None]*cell[self.partition]
        local=np.einsum("gkd,kh,eghl->edl",self.derivatives,self.W,strains,optimize=True)
        local=np.divide(local,weight[:,None,:],out=np.zeros_like(local),where=weight[:,None,:]>1e-15)
        g=np.zeros_like(displacement)
        np.add.at(g,self.pad_ids.ravel(),local.reshape(-1,2))
        return mean_strain,min_strain,g[self.free]

    def intervals(self,K,v,r,reference,truth):
        primal_start=perf_counter()
        eta=np.maximum(0.,np.sum(r*self.inverse.solve(r),axis=0))
        mean=self.patch_response(v)
        err=self.beta*np.sqrt(eta)
        J=np.sum(v*(2*self.forces-K@v),axis=0)
        lo=np.r_[J,mean-err]/reference
        hi=np.r_[J+eta,mean+err]/reference
        assert np.all(lo<=truth+3e-8) and np.all(hi>=truth-3e-8)
        primal_time=perf_counter()-primal_start

        dual_start=perf_counter()
        mean_strain,min_cell,g=self.patch_and_gradient(v)
        np.testing.assert_allclose(mean,mean_strain,atol=1e-8,rtol=1e-9)
        d=self.hot.solve(g)
        image=K@d
        denom=np.sum(d*image,axis=0)
        alpha=np.divide(np.sum(g*d,axis=0),denom,out=np.zeros(2),where=denom>1e-24)
        w=d*alpha
        dual_r=g-image*alpha
        eta_dual=np.maximum(0.,np.sum(dual_r*self.inverse.solve(dual_r),axis=0))
        e=np.sqrt(eta*eta_dual)
        shift=np.sum(w*r,axis=0)
        curvature=np.divide(self.beta**2*eta,2*min_cell,out=np.full(2,np.inf),where=min_cell>1e-12)
        refined_lo=np.where(min_cell>1e-12,(mean+shift-e)/reference[2:],lo[2:])
        refined_hi=(mean+shift+e+curvature)/reference[2:]
        new_lo=np.maximum(lo[2:],refined_lo)
        new_hi=np.minimum(hi[2:],refined_hi)
        assert np.all(new_lo<=truth[2:]+3e-8) and np.all(new_hi>=truth[2:]-3e-8)
        return dict(strip_primal=status(lo[2:],hi[2:]),strip_dual=status(new_lo,new_hi),
                    lo_G=lo[:2].max(),hi_G=hi[:2].max(),primal_lo_R=lo[2:].max(),
                    primal_hi_R=hi[2:].max(),dual_lo_R=new_lo.max(),dual_hi_R=new_hi.max(),
                    energy_upper=eta.max(),energy_checked=np.maximum(truth[:2]*reference[:2]-J,0.).max(),
                    primal_seconds=primal_time,dual_added_seconds=perf_counter()-dual_start)

    def run(self,z,reference,truth):
        begin=perf_counter()
        K=stiffness(self.mesh,z[self.parent],self.pf)
        v=self.v0.copy()
        r=self.forces-K@v
        hat=self.hot.solve(r)
        P=hat.copy()
        inner=np.sum(r*hat,axis=0)
        output=[]
        certificate_seconds=0.
        for k in range(CHECKPOINTS[-1]+1):
            if k in CHECKPOINTS:
                marker=perf_counter()
                stats=self.intervals(K,v,r,reference,truth)
                elapsed=marker-begin-certificate_seconds
                certificate_seconds+=perf_counter()-marker
                output.append(dict(iteration=k,material_update_seconds=elapsed,
                                   reference_solves_rhs=2*(k+1),**stats))
            if k==CHECKPOINTS[-1]:
                break
            image=K@P
            active=inner>1e-24
            alpha=np.divide(inner,np.sum(P*image,axis=0),out=np.zeros(2),where=active)
            v+=P*alpha
            r=self.forces-K@v
            hat=self.hot.solve(r)
            new=np.sum(r*hat,axis=0)
            beta=np.divide(new,inner,out=np.zeros(2),where=active)
            P=hat+P*beta
            inner=new
        return output


def task(raw,mesh):
    h=raw.iloc[0]
    family,material,warm,scenario=h.family,h.material,int(h.warm),int(h.scenario)
    start,_,phase,patch,coarse,fine=ready(family,material,warm,dict(EXTERNAL_STARTS)[warm],mesh)
    menu=Menu(raw)
    bank=[]
    for _,row in menu.rows.iterrows():
        a,b=edits(row)
        z=start.copy()
        z[list(a)]=True
        z[list(b)]=False
        bank.append(z)
    cap=h[["nominal_c_a","nominal_c_b","nominal_s_a","nominal_s_b"]].to_numpy(dtype=float)
    sim=RefinedBound(coarse,fine,patch,phase,scenario,bank,mesh,start)
    result=[]
    for layout,truth,row in zip(bank,menu.f,menu.rows.itertuples(index=False)):
        rows=sim.run(layout,cap,truth)
        for one in rows:
            result.append(dict(**menu.id,mesh=mesh,first=row.first,second=row.second,
                               exact_R=truth[2:].max(),exact_G=truth[:2].max(),
                               shared_L_factor_seconds=sim.setup_seconds,
                               shared_root_factor_seconds=sim.hot_setup_seconds,**one))
    return result


def main():
    root=Path("results")
    rows=pd.read_csv(root/"patch_uncertainty_external_4x_pads.csv")
    pilot=rows[(rows.material=="VeroWhite–Shore70")&(rows.warm==35)]
    data=[]
    for key,group in pilot.groupby([*ID,"scenario"],sort=False):
        data.extend(task(group,4))
        print(key,"checked",len(data),flush=True)
    save_rows(root/"patch_strain_accelerated_4x_pilot.csv",data)
    out=pd.DataFrame(data)
    for column in ("strip_primal","strip_dual"):
        print(out.groupby(["iteration",column]).size().unstack(fill_value=0))
    print(out.groupby("iteration")[["material_update_seconds","primal_seconds","dual_added_seconds"]].median().round(6))


if __name__=="__main__":
    main()

