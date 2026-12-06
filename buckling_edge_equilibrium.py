"""Linear edge traction with nodal force balance and minimum correction from edge stresses."""
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu

from buckling_interface_service import Bond, faces
from buckling_nonlinear import Nonlinear, coordinates
from buckling_q4 import Buckling


def piola(g,law,linear):
    e=(g+g.swapaxes(-1,-2))/2.
    if not linear:
        e+=(g.swapaxes(-1,-2)@g)/2.
    strain=np.stack([e[...,0,0],e[...,1,1],2.*e[...,0,1]],axis=-1)
    s=np.einsum("...ij,...qj->...qi",law,strain,optimize=True)
    q=s[...,[0,2,2,1]].reshape(*s.shape[:-1],2,2)
    return q if linear else (g+np.eye(2))@q


class EdgeEquilibrium:
    def __init__(self,model,layout,force,bond,ignore=None):
        self.model=model
        eng=model.engine
        self.hard=layout[eng.parent]
        self.nodes=model.node[self.hard].ravel()
        vertices,normal,tangent,weights=[],[],[],[]
        self.face_parts=[]
        j=0
        for axis,ij in faces(eng,self.hard):
            if len(ij)==0:
                continue
            dof,grad,tensor,a,b,delta,_,positive=bond.edges[j]
            j+=1
            sign=np.where(self.hard[ij[:,0]],1.,-1.)
            length=np.linalg.norm(delta,axis=1)
            vertices.extend(model.node[ij[:,0]][:,[a,b]])
            normal.extend(positive*sign[:,None])
            tangent.extend(delta)
            weights.extend(length)
            self.face_parts.append((dof,grad,tensor,positive,sign))
        self.length=np.asarray(weights)
        self.weights=np.repeat(self.length/2.,2)
        self.total=self.length.sum()
        self.ends=np.asarray(vertices)
        self.normal=np.asarray(normal)
        self.tangent=np.asarray(tangent)
        count=model.m.n//2
        active=model.free.reshape(-1,2).all(axis=1) & (
            np.linalg.norm(force.reshape(-1,2),axis=1)<1.e-14)
        if ignore is not None:
            active&=~ignore
        i=2*np.arange(len(self.length))
        cols=np.c_[i,i+1,i,i+1].ravel()
        rows=np.repeat(self.ends,2,axis=1).ravel()
        data=(self.length[:,None]*np.array([2,1,1,2])/6.).ravel()
        mask=active[rows]
        self.use=np.unique(rows[mask])
        b=coo_matrix((data[mask],(rows[mask],cols[mask])),
                     shape=(count,2*len(self.length))).tocsr()[self.use].tocsc()
        mass_inv=coo_matrix(((np.array([4,-2,-2,4])/self.length[:,None]).ravel(),
                              (np.c_[i,i,i+1,i+1].ravel(),cols)),
                             shape=(2*len(self.length),2*len(self.length))).tocsc()
        self.op=b
        self.lift=(mass_inv@b.T).tocsc()
        schur=(b@self.lift).tocsc()
        self.solve=splu((schur+diags(schur.diagonal()*1.e-10)).tocsc()).solve

    def values(self,u,tail,*,linear=False):
        m=self.model
        prior=[]
        for dof,grad,law,normal,sgn in self.face_parts:
            local=u[dof].reshape(*dof.shape[:2],4,2)
            g=np.einsum("fsai,fsqaj->fsqij",local,grad,optimize=True)
            traction=np.einsum("fsqij,fj->fsqi",piola(g,law,linear),normal,optimize=True)
            prior.append(traction.mean(axis=(1,2))*sgn[:,None])
        x0=np.repeat(np.concatenate(prior),2,axis=0)
        nodal=u[m.m.dof[self.hard]].reshape(-1,4,2)
        grad=m.grad[self.hard]
        g=np.einsum("eai,eqaj->eqij",nodal,grad,optimize=True)
        f=np.einsum("eqij,eqaj,eq->eai",piola(g,m.phase[self.hard],linear),grad,
                    m.weights[self.hard],optimize=True)
        loads=np.column_stack([np.bincount(self.nodes,weights=t.ravel(),minlength=m.m.n//2)[self.use]
                               for t in f.transpose(2,0,1)])
        force=loads-self.op@x0
        sol=x0+self.lift@self.solve(force)
        misfit=np.linalg.norm(self.op@sol-loads)/max(np.linalg.norm(loads),1.e-30)
        tangent=self.tangent.copy()
        if not linear:
            xy=u.reshape(-1,2)
            tangent+=xy[self.ends[:,1]]-xy[self.ends[:,0]]
        tangent/=np.linalg.norm(tangent,axis=1,keepdims=True)
        n=np.c_[tangent[:,1],-tangent[:,0]]
        n*=np.sign(np.sum(n*self.normal,axis=-1))[:,None]
        t=(1.+np.array([-1.,1.])/np.sqrt(3.))/2.
        tr=(1.-t[None,:,None])*sol[::2,None,:]+t[None,:,None]*sol[1::2,None,:]
        peel=np.maximum(np.sum(tr*n[:,None],axis=-1),0.)
        shear=np.sum(tr*tangent[:,None],axis=-1)
        demand=np.hypot(peel,shear/2.).ravel()
        l=min(tail,self.total)
        ind=np.argsort(-demand,kind="stable")
        w=self.weights[ind]
        share=np.clip(l-(np.cumsum(w)-w),0.,w)
        return float(share@demand[ind]/l),float(misfit)


def validate():
    for d in (1,2,4):
        eng=Buckling(8,6,d,((200.,.3),(200.,.3)))
        z=np.indices((6,8))[1].ravel()>=4
        xy=coordinates(eng.mesh,d)
        xy[:,0]+=.19*xy[:,1]
        u=(xy@np.array([[.037,.022],[-.016,.051]]).T).ravel()
        model=Nonlinear(eng,z,xy)
        edge=Bond(model,z)
        affine=EdgeEquilibrium(model,z,np.zeros(model.m.n),edge,
                               ignore=(xy[:,1]==0)|(xy[:,1]==6))
        for small in (False,True):
            r,e=affine.values(u,.1*affine.total,linear=small)
            s,_=edge.values(u,.1*edge.total,linear=small)
            np.testing.assert_allclose(r,s[1],atol=1.e-11,rtol=1.e-10)
            assert e<1.e-9
            print(d,small,r,e)


if __name__=="__main__":
    validate()
