"""Independent equilibrated nodal-force check at inside nodes of material edges."""
import argparse

import numpy as np
import pandas as pd

from buckling_interface_service import ALL, ROOT, Bond, build, faces, first_bond, forecast, path
from buckling_nonlinear import Nonlinear, coordinates
from buckling_q4 import Buckling
from buckling_service_cohort import Service
from buckling_service_stability import guarded_curve
from buckling_single_rail import Layout, decode


class Equilibrated:
    def __init__(self,model,layout):
        self.model=model
        eng=model.engine
        m=model.m
        d=eng.division
        assert d>=2
        traces,weights=[],[]
        hard=layout[eng.parent]
        for axis,ij in faces(eng,hard):
            if len(ij)==0:
                continue
            pos=m.y[ij[:,0]] if axis==0 else m.x[ij[:,0]]
            group=eng.parent[ij[:,0]]
            order=np.lexsort((pos,group))
            cells=ij[order].reshape(-1,d,2)
            parents=group[order].reshape(-1,d)
            assert (parents==parents[:,0,None]).all()
            i,j=(1,2) if axis==0 else (3,2)
            a,b=(0,3) if axis==0 else (0,1)
            left,right=cells[...,0],cells[...,1]
            n0=model.node[left[:,:-1],i]
            n1=model.node[left[:,1:],j]
            ends=model.reference[model.node[left[:,1:],i]]-model.reference[model.node[left[:,:-1],j]]
            assert np.max(np.abs(ends))<1.e-12
            xy=model.reference[model.node[left]]
            length=np.linalg.norm(xy[:,:,j]-xy[:,:,i],axis=-1)
            delta=model.reference[n1]-model.reference[n0]
            w=(length[:,1:]+length[:,:-1])/2.
            normal=np.stack([delta[...,1],-delta[...,0]],axis=-1)
            normal*=1 if axis==0 else -1
            traces.append((left,right,i,j,a,b,n0,n1,delta,w,normal))
            weights.extend(w.ravel())
        self.weights=np.asarray(weights)
        self.total=self.weights.sum()
        self.traces=traces
        assert self.total>0

    def values(self,u,tail):
        m=self.model
        nodal=u[m.m.dof].reshape(-1,4,2)
        g=np.einsum("eai,eqaj->eqij",nodal,m.grad,optimize=True)
        e=(g+g.swapaxes(-1,-2)+g.swapaxes(-1,-2)@g)/2.
        s=np.einsum("eij,eqj->eqi",m.phase,np.stack([e[...,0,0],e[...,1,1],2.*e[...,0,1]],axis=-1),
                    optimize=True)
        q=s[...,[0,2,2,1]].reshape(*s.shape[:-1],2,2)
        p=(g+np.eye(2))@q
        force=np.einsum("eqij,eqaj,eq->eai",p,m.grad,m.weights,optimize=True)
        xy=u.reshape(-1,2)
        demands,jumps=[],[]
        for l,r,i,j,a,b,n0,n1,delta,w,ref in self.traces:
            t1=force[l[:,:-1],j]+force[l[:,1:],i]
            t2=force[r[:,:-1],b]+force[r[:,1:],a]
            q=(t1-t2)/(2.*w[...,None])
            tangent=delta+xy[n1]-xy[n0]
            tangent/=np.linalg.norm(tangent,axis=-1,keepdims=True)
            n=np.stack([tangent[...,1],-tangent[...,0]],axis=-1)
            n*=np.sign(np.sum(n*ref,axis=-1))[...,None]
            peel=np.maximum(np.sum(q*n,axis=-1),0.)
            shear=np.sum(q*tangent,axis=-1)
            demands.extend(np.hypot(peel,shear/2.).ravel())
            jumps.extend(np.linalg.norm(t1+t2,axis=-1).ravel())
        demand=np.asarray(demands)
        tail=min(tail,self.total)
        ind=np.argsort(-demand,kind="stable")
        w=self.weights[ind]
        use=np.clip(tail-(np.cumsum(w)-w),0.,w)
        return float(use@demand[ind]/tail),max(jumps)


def check_affine():
    errs=[]
    for d in (2,4):
        eng=Buckling(8,6,d,((200.,.3),(200.,.3)))
        z=np.indices((6,8))[1].ravel()>=4
        xy=coordinates(eng.mesh,d)
        xy[:,0]+=.19*xy[:,1]
        e=np.array([[.037,.022],[-.016,.051]])
        u=(xy@e.T).ravel()
        m=Nonlinear(eng,z,xy)
        regular=Bond(m,z)
        a=Equilibrated(m,z)
        measured,residual=a.values(u,.10*a.total)
        expected,_=regular.values(u,.10*regular.total)
        np.testing.assert_allclose(measured,expected[1],rtol=1.e-12,atol=1.e-12)
        assert residual<5.e-13
        errs.append(dict(division=d,agreement=abs(measured-expected[1]),max_nodal_imbalance=residual))
    pd.DataFrame(errs).to_csv(path("nodal_affine"),index=False)


def run(name,division):
    case=ALL[name]
    choose=pd.read_csv(path("witness"))
    zlist=sorted(choose.loc[choose.case.eq(name),"state"],key=lambda s:(s!=ROOT,s))
    assert zlist[0]==ROOT
    layout=Layout(case)
    eng,xy,f,measure,h=build(case,division,1.,1.)
    out=[]
    for state in zlist:
        z=layout.design(decode(state)).ravel()
        service=Service(eng,z,xy,f,measure,h)
        q=Equilibrated(service.model,z)
        edge=Bond(service.model,z)
        if state==ROOT:
            length=.10*q.total
            facelen=.10*edge.total
        bulk,c,_=forecast(service,edge,facelen)
        loads,demands,jump=[0.],[0.],[0.]
        def accept(row,u):
            a,b=q.values(u,length)
            loads.append(row["load"])
            demands.append(a)
            jump.append(b)
        original,_=guarded_curve(service,bulk,c,.0875,accept=accept)
        old=original["service_load"]
        assert np.isfinite(old)
        if loads[-1]>old>=loads[-2]:
            f0=(old-loads[-2])/(loads[-1]-loads[-2])
            demands[-1]=demands[-2]+f0*(demands[-1]-demands[-2])
            loads[-1]=old
        if state==ROOT:
            ref=max(demands)
            assert ref>1.e-12
        actual=first_bond(np.asarray(loads),np.asarray(demands),ref,old)
        out.append(dict(case=name,division=division,state=state,capacity=actual,bulk=old,limit=ref,
                        max_nodal_imbalance=max(jump),tail_length=length))
    s=pd.DataFrame(out)
    s.to_csv(path(f"{name}_{division}x_nodal"),index=False)
    print(s.round(9).to_string(index=False),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--case",choices=tuple(ALL))
    cli.add_argument("--division",type=int,choices=(2,4),default=2)
    cli.add_argument("--validate",action="store_true")
    a=cli.parse_args()
    if a.validate:
        check_affine()
    if a.case:
        run(a.case,a.division)
