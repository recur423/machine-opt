"""Recover interface traction on complete edges from material-wise equilibrium."""
import argparse

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu

from buckling_interface_service import ALL, Bond, ROOT, build, faces, first_bond, forecast, path
from buckling_nonlinear import Nonlinear, coordinates
from buckling_q4 import Buckling
from buckling_service_cohort import Service
from buckling_service_stability import guarded_curve
from buckling_single_rail import Layout, decode


class Projection:
    def __init__(self,model,layout,force,ignore=None):
        self.model=model
        eng=model.engine
        hard=layout[eng.parent]
        self.hard=hard
        self.nodes=model.node[hard].ravel()
        vertices,normal,tangent,weights=[],[],[],[]
        for axis,ij in faces(eng,hard):
            a,b=(1,2) if axis==0 else (3,2)
            paired=model.node[ij[:,0]][:,[a,b]]
            disp=model.reference[paired[:,1]]-model.reference[paired[:,0]]
            length=np.linalg.norm(disp,axis=-1)
            unit=disp/length[:,None]
            outward=np.c_[unit[:,1],-unit[:,0]]
            outward*=1 if axis==0 else -1
            outward*=np.where(hard[ij[:,0]],1.,-1.)[:,None]
            vertices.extend(paired)
            normal.extend(outward)
            tangent.extend(disp)
            weights.extend(length)
        self.weights=np.asarray(weights)
        self.total=self.weights.sum()
        self.ends=np.asarray(vertices)
        self.normal=np.asarray(normal)
        self.tangent=np.asarray(tangent)
        total_nodes=model.m.n//2
        prescribed=np.linalg.norm(force.reshape(-1,2),axis=1)>1.e-14
        active=model.free.reshape(-1,2).all(axis=1)&~prescribed
        if ignore is not None:
            active&=~ignore
        rows=self.ends.ravel()
        cols=np.repeat(np.arange(len(self.weights)),2)
        use=active[rows]
        b=coo_matrix((np.repeat(self.weights/2.,2)[use],(rows[use],cols[use])),
                     shape=(total_nodes,len(self.weights))).tocsc()
        self.use=np.unique(rows[use])
        self.operator=b
        self.solve=splu((b.T@b+diags(self.weights**2*1.e-7)).tocsc()).solve

    def values(self,u,tail,*,linear=False):
        m=self.model
        nodal=u[m.m.dof].reshape(-1,4,2)
        g=np.einsum("eai,eqaj->eqij",nodal,m.grad,optimize=True)[self.hard]
        e=(g+g.swapaxes(-1,-2))/2.
        if not linear:
            e+=(g.swapaxes(-1,-2)@g)/2.
        s=np.einsum("eij,eqj->eqi",m.phase[self.hard],
                    np.stack([e[...,0,0],e[...,1,1],2.*e[...,0,1]],axis=-1),optimize=True)
        q=s[...,[0,2,2,1]].reshape(*s.shape[:-1],2,2)
        p=q if linear else (g+np.eye(2))@q
        force=np.einsum("eqij,eqaj,eq->eai",p,m.grad[self.hard],m.weights[self.hard],optimize=True)
        assembled=np.column_stack([np.bincount(self.nodes,weights=f.ravel(),minlength=m.m.n//2)
                                   for f in force.transpose(2,0,1)])
        tr=self.solve(self.operator.T@assembled)
        residual=self.operator@tr-assembled
        err=np.linalg.norm(residual[self.use])/max(np.linalg.norm(assembled[self.use]),1.e-30)
        xy=u.reshape(-1,2)
        tangent=self.tangent.copy() if linear else self.tangent+xy[self.ends[:,1]]-xy[self.ends[:,0]]
        tangent/=np.linalg.norm(tangent,axis=1,keepdims=True)
        n=np.c_[tangent[:,1],-tangent[:,0]]
        n*=np.sign(np.sum(n*self.normal,axis=-1))[:,None]
        peel=np.maximum(np.sum(tr*n,axis=-1),0.)
        shear=np.sum(tr*tangent,axis=-1)
        demand=np.hypot(peel,shear/2.)
        tail=min(tail,self.total)
        ind=np.argsort(-demand,kind="stable")
        w=self.weights[ind]
        k=np.clip(tail-(np.cumsum(w)-w),0.,w)
        return float(k@demand[ind]/tail),float(err)


def validate():
    rows=[]
    for d in (2,4):
        eng=Buckling(8,6,d,((200.,.3),(200.,.3)))
        z=np.indices((6,8))[1].ravel()>=4
        xy=coordinates(eng.mesh,d)
        xy[:,0]+=.19*xy[:,1]
        e=np.array([[.037,.022],[-.016,.051]])
        u=(xy@e.T).ravel()
        m=Nonlinear(eng,z,xy)
        stress=Bond(m,z)
        recovery=Projection(m,z,np.zeros(eng.mesh.n),ignore=(xy[:,1]==0)|(xy[:,1]==6))
        ex=stress.values(u,.1*stress.total)[0][1]
        y,err=recovery.values(u,.1*recovery.total)
        np.testing.assert_allclose(y,ex,rtol=8.e-5)
        assert err<8.e-5
        rows.append(dict(division=d,error=abs(y-ex),relative_residual=err))
    pd.DataFrame(rows).to_csv(path("projection_affine"),index=False)


def run(name,d,selection=None):
    c=ALL[name]
    sel=pd.read_csv(path("witness") if selection is None else selection)
    states=sorted(sel.loc[sel.case.eq(name),"state"],key=lambda s:(s!=ROOT,s))
    layout=Layout(c)
    eng,xy,f,measure,h=build(c,d,1.,1.)
    records=[]
    for state in states:
        z=layout.design(decode(state)).ravel()
        service=Service(eng,z,xy,f,measure,h)
        stress=Bond(service.model,z)
        projection=Projection(service.model,z,f)
        if state==ROOT:
            l=.10*projection.total
            face_length=.10*stress.total
        p0,c0,_=forecast(service,stress,face_length)
        forces,demands,residuals=[0.],[0.],[0.]
        def accept(row,u):
            a,r=projection.values(u,l)
            forces.append(row["load"])
            demands.append(a)
            residuals.append(r)
        raw,_=guarded_curve(service,p0,c0,.0875,accept=accept)
        bulk=raw["service_load"]
        assert np.isfinite(bulk)
        if forces[-1]>bulk>=forces[-2]:
            t=(bulk-forces[-2])/(forces[-1]-forces[-2])
            demands[-1]=demands[-2]+t*(demands[-1]-demands[-2])
            forces[-1]=bulk
        if state==ROOT:
            bound=max(demands)
        value=first_bond(np.asarray(forces),np.asarray(demands),bound,bulk)
        records.append(dict(case=name,state=state,division=d,capacity=value,
                            bulk=bulk,limit=bound,max_equilibrium_residual=max(residuals),
                            capacity125=first_bond(np.asarray(forces),np.asarray(demands),1.25*bound,bulk)))
    q=pd.DataFrame(records)
    suffix="_projected" if selection is None else "_projected_final"
    q.to_csv(path(f"{name}_{d}x"+suffix),index=False)
    if selection is None:
        print(q.round(8).to_string(index=False),flush=True)
    else:
        print(name,d,len(q),q.max_equilibrium_residual.max(),flush=True)


if __name__=="__main__":
    cmd=argparse.ArgumentParser()
    cmd.add_argument("--case")
    cmd.add_argument("--division",type=int,choices=(2,4),default=4)
    cmd.add_argument("--validate",action="store_true")
    cmd.add_argument("--selection")
    a=cmd.parse_args()
    if a.validate:
        validate()
    if a.case:
        for n in a.case.split(","):
            run(n,a.division,a.selection)
