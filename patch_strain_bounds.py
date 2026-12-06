"""Bound patch strain and compliance with one shared fine-grid stiffness factor."""
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.linalg import eigvalsh
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from credit_control import save_rows
from fixed_patch_rollout import ready
from patch_adjoint import distortion_metric
from patch_uncertainty import EXTERNAL_STARTS,PADS,pad_operator
from patch_verification import Menu,edits
from strain_exchange import ID,distortional_squared,gauss_gradients


LEVELS=(0,1,2,4,8,12)


def stiffness(mesh, phases, pads):
    local=np.where(phases[:,None,None],mesh.k1,mesh.k0)
    full=coo_matrix((local.ravel(),(mesh.rows,mesh.cols)),shape=(mesh.n,mesh.n)).tocsc()+pads
    return full[mesh.free,:][:,mesh.free].tocsc()


class Bound:
    def __init__(self,coarse,fine,patch,phase,scenario,layout_bank,division):
        self.mesh=fine[0].fine
        self.mesh_c=coarse[0].fine
        self.free=self.mesh.free
        self.coarse_free=self.mesh_c.free
        self.forces=np.column_stack([e.fine.f[self.free] for e in fine])
        self.coarse_forces=np.column_stack([e.fine.f[self.coarse_free] for e in coarse])
        self.pf=pad_operator(self.mesh,division,PADS[scenario])
        self.pc=pad_operator(self.mesh_c,1,PADS[scenario])
        self.parent=fine[0].parent
        self.P=fine[0].prolong
        mask=patch[self.parent]
        self.active_elements=np.flatnonzero(mask)
        self.partition=np.searchsorted(np.flatnonzero(patch),self.parent[mask])
        self.count=int(patch.sum())
        assert np.bincount(self.partition).tolist()==[division**2]*self.count
        (hard,_),(soft,nu)=phase
        self.nu=np.full(sum(mask),nu)
        modulus=soft/hard
        D=modulus*np.array([[1,nu,0],[nu,1,0],[0,0,(1-nu)/2]])/(1-nu**2)
        self.beta=np.sqrt(eigvalsh(distortion_metric(nu),D).max()/self.count)
        self.derivatives=gauss_gradients(division)
        assert np.linalg.eigvalsh(self.mesh.k1-self.mesh.k0).min()>-1e-12
        self.common=np.logical_and.reduce(np.stack(layout_bank,axis=0),axis=0)
        start=perf_counter()
        self.inverse=splu(stiffness(self.mesh,self.common[self.parent],self.pf))
        self.setup_seconds=perf_counter()-start

    def patch_response(self,v):
        displacement=np.zeros((self.mesh.n,2))
        displacement[self.free]=v
        local=displacement[self.mesh.dof[self.active_elements]]
        strains=np.einsum("gkd,edl->egkl",self.derivatives,local,optimize=True)
        squared=distortional_squared(strains,self.nu).mean(axis=1)
        size=np.bincount(self.partition)
        return np.sqrt(np.stack([np.bincount(self.partition,weights=squared[:,k])/size
                                for k in range(2)])).mean(axis=1)

    def compute(self,z,reference,truth):
        assert np.all(z[self.common])
        started=perf_counter()
        K=stiffness(self.mesh,z[self.parent],self.pf)
        kc=stiffness(self.mesh_c,z,self.pc)
        u=np.zeros((self.mesh_c.n,2))
        u[self.coarse_free]=splu(kc).solve(self.coarse_forces)
        v=(self.P@u)[self.free]
        assembly=perf_counter()-started
        r=self.forces-K@v
        hat=self.inverse.solve(r)
        direction=hat.copy()
        numerator=np.sum(r*hat,axis=0)
        iterations=[]
        for step in range(LEVELS[-1]+1):
            if step in LEVELS:
                radius=np.sqrt(np.maximum(numerator,0.))
                strain=self.patch_response(v)
                J=np.sum(v*(2*self.forces-K@v),axis=0)
                lo=np.r_[J,strain-self.beta*radius]/reference
                hi=np.r_[J+radius**2,strain+self.beta*radius]/reference
                assert np.all(lo<=truth+3e-8) and np.all(truth<=hi+3e-8),(step,lo,truth,hi)
                if hi[2:].max()<=1:
                    label="feasible"
                elif lo[2:].max()>1:
                    label="infeasible"
                else:
                    label="unresolved"
                iterations.append(dict(iteration=step,status=label,strain_radius=np.max((hi-lo)[2:]/2),
                                       compliance_width=np.max((hi-lo)[:2]),lower_G=lo[:2].max(),
                                       upper_G=hi[:2].max(),lower_R=lo[2:].max(),upper_R=hi[2:].max(),
                                       coarse_and_assembly_seconds=assembly,total_seconds=perf_counter()-started,
                                       checked_R=truth[2:].max(),checked_G=truth[:2].max()))
            if step==LEVELS[-1]:
                break
            image=K@direction
            denominator=np.sum(direction*image,axis=0)
            mask=numerator>1e-24
            alpha=np.divide(numerator,denominator,out=np.zeros(2),where=mask)
            v+=direction*alpha
            r=self.forces-K@v
            hat=self.inverse.solve(r)
            following=np.sum(r*hat,axis=0)
            beta=np.divide(following,numerator,out=np.zeros(2),where=mask)
            direction=hat+direction*beta
            numerator=following
        return iterations


def study(raw,mesh):
    h=raw.iloc[0]
    family,material,warm,scenario=h.family,h.material,int(h.warm),int(h.scenario)
    start,_,phase,patch,coarse,fine=ready(family,material,warm,dict(EXTERNAL_STARTS)[warm],mesh)
    menu=Menu(raw)
    layouts=[]
    for _,row in menu.rows.iterrows():
        a,b=edits(row)
        z=start.copy()
        z[list(a)]=True
        z[list(b)]=False
        assert z.sum()==start.sum() and not z[patch].any()
        layouts.append(z)
    reference=h[["nominal_c_a","nominal_c_b","nominal_s_a","nominal_s_b"]].to_numpy(dtype=float)
    sup=Bound(coarse,fine,patch,phase,scenario,layouts,mesh)
    result=[]
    for layout,metrics,row in zip(layouts,menu.f,menu.rows.itertuples(index=False)):
        for outcome in sup.compute(layout,reference,metrics):
            result.append(dict(**menu.id,mesh=mesh,first=row.first,second=row.second,
                               common_hard=sup.common.sum(),energy_to_strain=sup.beta,
                               preconditioner_factorizations=1,shared_setup_seconds=sup.setup_seconds,**outcome))
    return result


def main():
    root=Path("results")
    mesh=4
    rows=pd.read_csv(root/f"patch_uncertainty_external_{mesh}x_pads.csv")
    picked=rows[(rows.material=="VeroWhite–Shore70")&(rows.warm==35)]
    records=[]
    for key,group in picked.groupby([*ID,"scenario"],sort=False):
        records.extend(study(group,mesh))
        print(key,"bounded",len(records),flush=True)
    save_rows(root/f"patch_strain_bounds_{mesh}x_pilot.csv",records)
    report=pd.DataFrame(records)
    print(report.groupby(["iteration","status"]).size().unstack(fill_value=0))
    print(report.groupby("iteration")[["strain_radius","compliance_width","total_seconds"]].median().round(7))


if __name__=="__main__":
    main()

