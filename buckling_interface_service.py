"""Nominal mixed-mode interface traction, averaged over fixed material length."""
import argparse
from pathlib import Path
from time import process_time

import numpy as np
import pandas as pd
from scipy.sparse.linalg import splu

from buckling_nonlinear import NATURAL_SIGN, coordinates
from buckling_q4 import Buckling
from buckling_robust_service_bank import TRAIN, build
from buckling_service_cohort import FORECASTS, LIMITS, Service, principal
from buckling_service_stability import guarded_curve
from buckling_single_rail import HEIGHT, ZERO, Case, Layout, decode, encode, level, states


MIX = (1.,2.,4.)
ALLOWANCE = (.8,1.,1.25)
PRIMARY = 1
ROOT = encode(ZERO)
TEST = {}
for number,(length,tie,width,bias,reserve,xl,xu,lower,upper) in enumerate((
    (21,.40,2,-.044,.56,.50,.27,6,7),
    (24,.63,3,.062,.53,.29,.57,7,6),
    (27,.46,1,-.074,.37,.72,.24,6,8),
    (30,.36,3,.082,.67,.33,.69,8,6),
    (33,.57,2,.031,.41,.24,.74,7,8),
    (36,.50,3,-.067,.58,.64,.43,8,7),
    (39,.43,4,.053,.44,.27,.66,7,6),
    (42,.60,2,-.038,.63,.61,.33,6,8),
),1):
    for suffix,phase in (("a","Shore95"),("b","Shore70")):
        key=f"W{number:02d}{suffix}"
        TEST[key]=Case(key,"holdout",length,tie,width,bias,phase,reserve,xl,xu,lower,upper)
ALL={**TRAIN,**TEST}


def path(name):
    return Path("results")/f"buckling_interface_service_{name}.csv"


def faces(engine,hard):
    m=engine.mesh
    index=np.full((m.ny,m.nx),-1,dtype=int)
    index[m.y,m.x]=np.arange(len(m.x))
    for axis,(dx,dy) in enumerate(((1,0),(0,1))):
        a=np.flatnonzero((m.x+dx<m.nx)&(m.y+dy<m.ny))
        b=index[m.y[a]+dy,m.x[a]+dx]
        live=b>=0
        a,b=a[live],b[live]
        edge=hard[a]!=hard[b]
        yield axis,np.c_[a[edge],b[edge]]


def edge_gradients(axis):
    natural=[]
    for side in (1.,-1.):
        q=np.zeros((2,2))
        q[:,axis]=side
        q[:,1-axis]=np.array([-1.,1.])/np.sqrt(3.)
        sx,sy=NATURAL_SIGN.T
        natural.append(np.stack([sx[None,:]*(1.+q[:,1,None]*sy)/4.,
                                 sy[None,:]*(1.+q[:,0,None]*sx)/4.],axis=-1))
    return np.asarray(natural)


def shear_and_peel(gradient,tensor,side_normal,tangent,linear):
    f=gradient+np.eye(2)
    e=(gradient+gradient.swapaxes(-1,-2))/2.
    if not linear:
        e+=(gradient.swapaxes(-1,-2)@gradient)/2.
    strain=np.stack([e[...,0,0],e[...,1,1],2.*e[...,0,1]],axis=-1)
    stress=np.einsum("fsij,fsqj->fsqi",tensor,strain,optimize=True)
    second=stress[...,[0,2,2,1]].reshape(*stress.shape[:-1],2,2)
    first=second if linear else f@second
    traction=np.einsum("fsqij,fj->fsqi",first,side_normal,optimize=True)
    mean=traction.mean(axis=1)
    normal=np.c_[tangent[:,1],-tangent[:,0]]
    normal*=np.sign(np.sum(normal*side_normal,axis=1))[:,None]
    tn=np.sum(mean*normal[:,None,:],axis=-1)
    ts=np.sum(mean*tangent[:,None,:],axis=-1)
    jump=np.linalg.norm(traction[:,0]-traction[:,1],axis=-1)
    return np.maximum(tn,0.),np.abs(ts),jump


class Bond:
    def __init__(self, model, layout):
        eng=model.engine
        hard=layout[eng.parent]
        self.edges=[]
        weights=[]
        for axis,ij in faces(eng,hard):
            if not len(ij):
                continue
            dof=model.m.dof[ij]
            xy=model.reference[dof[...,::2]//2]
            basis=edge_gradients(axis)
            jac=np.einsum("fsai,sqaj->fsqij",xy,basis,optimize=True)
            grad=np.einsum("sqaj,fsqji->fsqai",basis,np.linalg.inv(jac),optimize=True)
            a,b=(1,2) if axis==0 else (3,2)
            delta=xy[:,0,b]-xy[:,0,a]
            length=np.linalg.norm(delta,axis=1)
            tangent=delta/length[:,None]
            normal=np.c_[tangent[:,1],-tangent[:,0]]*(1 if axis==0 else -1)
            self.edges.append((dof,grad,model.phase[ij],a,b,delta,tangent,normal))
            weights.extend(np.repeat(length/2.,2))
        self.weights=np.asarray(weights)
        self.total=self.weights.sum()
        assert len(self.weights) and self.total>0.

    def fields(self,u,linear=False):
        parts=[]
        for dof,grad,tensor,a,b,delta,tangent,normal in self.edges:
            local=u[dof].reshape(*dof.shape[:2],4,2)
            deformation=np.einsum("fsai,fsqaj->fsqij",local,grad,optimize=True)
            direction=tangent
            if not linear:
                direction=delta+local[:,0,b]-local[:,0,a]
                direction/=np.linalg.norm(direction,axis=1,keepdims=True)
            parts.append(shear_and_peel(deformation,tensor,normal,direction,linear))
        return tuple(np.concatenate([x[k].ravel() for x in parts]) for k in range(3))

    def values(self,u,tail,linear=False):
        peel,shear,jump=self.fields(u,linear)
        tail=min(tail,self.total)
        values=[]
        for scale in MIX:
            demand=np.hypot(peel,shear/scale)
            order=np.argsort(-demand,kind="stable")
            w=self.weights[order]
            share=np.clip(tail-(np.cumsum(w)-w),0.,w)
            values.append(float(share@demand[order]/tail))
        return np.asarray(values),float(np.average(jump,weights=self.weights))


def forecast(service,bond,tail,*,return_displacement=False):
    m=service.model
    u=np.zeros(m.m.n)
    k=m.compute(u).tangent
    u[m.free]=splu(k).solve(service.force[m.free])
    g=service.gradient(u)
    q=principal((g+g.swapaxes(-2,-1))/2.)
    numbers=[service.shape(u)/service.height,service.average_highest(q),q.max()]
    bulk=np.divide(list(LIMITS.values()),np.maximum(numbers,1.e-12))
    demand,_=bond.values(u,tail,True)
    out=bulk,float(service.force@u),demand
    return (*out,u) if return_displacement else out


def first_bond(load,demand,threshold,bulk):
    # All loads are on the same stable branch up to the original service limit.
    hits=demand[1:]>=threshold
    if hits.any():
        j=int(np.flatnonzero(hits)[0])+1
        a,b=demand[j-1:j+1]
        f=np.clip((threshold-a)/max(b-a,1.e-30),0.,1.)
        q=(1.-f)*load[j-1]+f*load[j]
        return min(float(q),bulk)
    return bulk


def timesteps(case,division,chosen,step):
    model=Layout(case)
    eng,xy,f,measure,h=build(case,division,1.,1.)
    base=None
    records=[]
    chosen=sorted(set(chosen),key=lambda s:(s!=ROOT,s))
    for i,state in enumerate(chosen):
        z=model.design(decode(state)).ravel()
        service=Service(eng,z,xy,f,measure,h)
        monitor=Bond(service.model,z)
        if state==ROOT:
            length=.10*monitor.total
        bulk,c,linear=forecast(service,monitor,length)
        loads=[0.]
        demands=[np.zeros(len(MIX))]
        jumps=[0.]

        def accept(row,u):
            value,jump=monitor.values(u,length)
            loads.append(row["load"])
            demands.append(value)
            jumps.append(jump)

        clock=process_time()
        original,_=guarded_curve(service,bulk,c,step,accept=accept)
        old=original["service_load"]
        if not np.isfinite(old):
            raise RuntimeError((case.name,state,original["status"]))
        load=np.asarray(loads)
        q=np.asarray(demands)
        # Clip the last quadrature reading to the original threshold within its load bracket.
        if len(load)>=2 and load[-1]>old and old>=load[-2]:
            t=(old-load[-2])/max(load[-1]-load[-2],1.e-30)
            q[-1]=q[-2]+t*(q[-1]-q[-2])
            load[-1]=old
        if state==ROOT:
            base=q.max(axis=0)
            assert (base>1.e-12).all()
        result=dict(case=case.name,geometry=case.name[:-1],phase=case.tag,
                    state=state,division=division,step_scale=step,initial_c=c,length=case.length,
                    lower_height=case.lower_height,upper_height=case.upper_height,bias=case.bias,
                    reserve_lower=case.reserve_lower,reserve_x_lower=case.reserve_x_lower,
                    reserve_x_upper=case.reserve_x_upper,ties=case.link_width,
                    tie_position=case.tie_start/case.length,hard_cells=int(z.sum()),
                    interface_length=monitor.total,tail_length=length,
                    max_jump=max(jumps),process_seconds=process_time()-clock,
                    **original,**dict(zip(FORECASTS,bulk)))
        for j in range(len(MIX)):
            result[f"limit_bond{j}"]=base[j]
            result[f"final_bond{j}"]=q[-1,j]
            result[f"pred_bond{j}"]=base[j]/max(linear[j],1.e-12)
            for k,factor in enumerate(ALLOWANCE):
                val=first_bond(load,q[:,j],base[j]*factor,old)
                result[f"capacity_{j}_{k}"]=val
        records.append(result)
        if i and (i+1)%24==0:
            print(case.name,division,i+1,"/",len(chosen),flush=True)
    return pd.DataFrame(records)


def affine_witness():
    from buckling_nonlinear import Nonlinear
    e=np.array([[.037,.022],[-.016,.051]])
    reports=[]
    for scale in (1,2,4):
        eng=Buckling(8,6,scale,((200.,.3),(200.,.3)))
        z=np.indices((6,8))[1].ravel()>=4
        xy=coordinates(eng.mesh,scale)
        xy[:,0]+=.19*xy[:,1]
        u=(xy@e.T).ravel()
        model=Nonlinear(eng,z,xy)
        bond=Bond(model,z)
        normal=np.array([1.,-.19])
        normal/=np.linalg.norm(normal)
        tangent=np.array([.19,1.])/np.hypot(.19,1.)
        m=eng.material_law[0]
        for small in (True,False):
            green=(e+e.T+(0. if small else e.T@e))/2.
            sb=m@np.array([green[0,0],green[1,1],2.*green[0,1]])
            second=np.array([[sb[0],sb[2]],[sb[2],sb[1]]])
            first=second if small else (np.eye(2)+e)@second
            now=tangent if small else (np.eye(2)+e)@tangent
            now/=np.linalg.norm(now)
            nnow=np.array([now[1],-now[0]])
            p=first@normal
            q=np.hypot(max(0.,p@nnow),abs(p@now)/np.array(MIX))
            value,jump=bond.values(u,.33*bond.total,linear=small)
            np.testing.assert_allclose(value,q,atol=1.e-12,rtol=1.e-12)
            assert jump<5.e-13
            reports.append(dict(division=scale,linear=small,error=float(max(abs(value-q))),jump=jump))
    pd.DataFrame(reports).to_csv(path("affine_validation"),index=False)


if __name__=="__main__":
    cmd=argparse.ArgumentParser()
    cmd.add_argument("--cases")
    cmd.add_argument("--division",type=int,choices=(1,2,4),default=1)
    cmd.add_argument("--selection",type=Path)
    cmd.add_argument("--step",default=.0875,type=float)
    cmd.add_argument("--suffix",default="")
    cmd.add_argument("--pilot",action="store_true")
    cmd.add_argument("--validate",action="store_true")
    args=cmd.parse_args()
    if args.validate:
        affine_witness()
    shortlist=pd.read_csv(args.selection) if args.selection else None
    for name in args.cases.split(",") if args.cases else []:
        chosen=[encode(s) for s in states() if level(s)<=2] if shortlist is None else shortlist.loc[
            shortlist.case.eq(name),"state"].unique().tolist()
        if args.pilot:
            chosen=[ROOT,"s200000","s022000","s202000","s000022"]
        assert ROOT in chosen
        table=timesteps(ALL[name],args.division,chosen,args.step)
        table.to_csv(path(f"{name}_{args.division}x{args.suffix}"),index=False)
        count=int((table.capacity_1_1<table.service_load-1.e-12).sum())
        print(name,args.division,len(table),"bond limited",count,flush=True)
