"""Length sensitivity with a finite-width material transition in linear buckling."""
from itertools import product

import numpy as np
import pandas as pd
from scipy.sparse.linalg import LinearOperator, eigsh, splu

from buckling_interface_service import ALL, ROOT, build, path
from buckling_nonlinear import NATURAL_SIGN
from buckling_single_rail import Layout, decode, force


def strip_quadrature(engine,layout,width):
    """Integrate thin strips to either side of each internal hard–soft cell face."""
    m=engine.mesh
    d=engine.division
    n=len(m.x)
    marker=layout[engine.parent]
    index=np.full((m.ny,m.nx),-1,dtype=int)
    index[m.y,m.x]=np.arange(n)
    cross=[]
    for dx,dy in ((-1,0),(1,0),(0,-1),(0,1)):
        within=(m.x+dx>=0)&(m.x+dx<m.nx)&(m.y+dy>=0)&(m.y+dy<m.ny)
        lookup=np.full(n,-1,dtype=int)
        lookup[within]=index[m.y[within]+dy,m.x[within]+dx]
        live=lookup>=0
        q=np.zeros(n,dtype=bool)
        q[live]=marker[live]!=marker[lookup[live]]
        cross.append(q)
    cross=np.asarray(cross).T
    half=width*d/2.
    assert half<=.5
    xbounds=np.c_[np.zeros(n),half*cross[:,0],1.-half*cross[:,1],np.ones(n)]
    ybounds=np.c_[np.zeros(n),half*cross[:,2],1.-half*cross[:,3],np.ones(n)]
    xi,eta,wt=[],[],[]
    # Include zero-length subdivisions so every element has the same tensor layout.
    for ix,iy,a,b in product(range(3),range(3),(-1.,1.),(-1.,1.)):
        x0,x1=xbounds[:,ix],xbounds[:,ix+1]
        y0,y1=ybounds[:,iy],ybounds[:,iy+1]
        xi.append((x0+x1)/2.+a*(x1-x0)/(2.*np.sqrt(3.)))
        eta.append((y0+y1)/2.+b*(y1-y0)/(2.*np.sqrt(3.)))
        wt.append((x1-x0)*(y1-y0)/(4.*d*d))
    x,y,w=tuple(np.asarray(q).T for q in (xi,eta,wt))
    if width>0.:
        edges=np.stack([x,1.-x,y,1.-y],axis=-1)
        distance=np.min(np.where(cross[:,None],edges,np.inf),axis=-1)/(width*d)
        fraction=np.clip(.5+np.where(marker[:,None],distance,-distance),0.,1.)
    else:
        fraction=np.broadcast_to(marker[:,None],w.shape)
    hard,soft=engine.phase
    modulus=(soft[0]/hard[0])*np.exp(fraction*np.log(hard[0]/soft[0]))
    nu=(1.-fraction)*soft[1]+fraction*hard[1]
    material=np.zeros((*w.shape,3,3))
    material[...,0,0]=material[...,1,1]=modulus/(1.-nu**2)
    material[...,0,1]=material[...,1,0]=nu*material[...,0,0]
    material[...,2,2]=modulus/(2.*(1.+nu))
    sx,sy=NATURAL_SIGN.T
    dx=sx*(1.+(2.*y[...,None]-1.)*sy)*d/2.
    dy=sy*(1.+(2.*x[...,None]-1.)*sx)*d/2.
    b=np.zeros((*w.shape,3,8))
    b[...,0,::2]=dx
    b[...,1,1::2]=dy
    b[...,2,::2]=dy
    b[...,2,1::2]=dx
    gp=np.stack((dx,dy),axis=2)
    return b,material,gp,w


def linear_buckling(engine,layout,force,width):
    b,c,grad,xw=strip_quadrature(engine,layout,width)
    local=np.einsum("eqki,eqkl,eqlj,eq->eij",b,c,b,xw,optimize=True)
    stiff=engine.matrix(local)
    fac=splu(stiff)
    v=np.zeros(engine.mesh.n)
    v[engine.free]=fac.solve(force[engine.free])
    eps=np.einsum("eqki,ei->eqk",b,v[engine.mesh.dof],optimize=True)
    s=np.einsum("eqki,eqi->eqk",c,eps,optimize=True)
    stress=s[...,[0,2,2,1]].reshape(*s.shape[:-1],2,2)
    g=np.einsum("eqka,eqkl,eqlb,eq->eab",grad,stress,grad,xw,optimize=True)
    kg=np.zeros_like(local)
    kg[:,::2,::2]=g
    kg[:,1::2,1::2]=g
    comp=-engine.matrix(kg)
    inverse=LinearOperator(stiff.shape,matvec=fac.solve,dtype=float)
    mu,shape=eigsh(comp,M=stiff,Minv=inverse,k=1,which="LA",tol=1.e-9,
                   v0=np.random.default_rng(1841).normal(size=stiff.shape[0]))
    r=comp@shape-(stiff@shape)*mu
    assert np.linalg.norm(r)/np.linalg.norm(comp@shape)<1.e-6 and mu[0]>0.
    return float(1./mu[0]),float(force@v)


def main():
    tests={"W01b":("s000000","s000010","s002002"),"W02b":("s000000","s002001"),
           "W03a":("s000000","s002010","s000022"),"W06a":("s000000","s220000","s000022")}
    rows=[]
    for name,d in product(tests,(2,4)):
        case=ALL[name]
        engine,*_=build(case,d,1.,1.)
        load=force(engine,case.bias,case.heights)
        design=Layout(case)
        values={}
        for state,width in product(tests[name],(0.,.02,.15)):
            z=design.design(decode(state)).ravel()
            lam,c=linear_buckling(engine,z,load,width)
            values[state,width]=(lam,c)
            if width==0.:
                ref=engine.solve(z,load,modes=1)
                np.testing.assert_allclose([lam,c],[ref[0][0],ref[1]],rtol=1.e-8)
        for (s,w),(p,c) in values.items():
            x,y=values[ROOT,w]
            rows.append(dict(case=name,division=d,state=s,width_cells=w,
                             eigenload=p,initial_compliance=c,relative_gain_pp=100*(p/x-1.),
                             compliance_ratio=c/y))
        print(name,d,flush=True)
    tab=pd.DataFrame(rows)
    tab.to_csv(path("finite_width_linear_sensitivity"),index=False)
    view=tab[tab.division.eq(4)].pivot_table(index=["case","state"],columns="width_cells",
                                            values="relative_gain_pp")
    print(view.round(5).to_string(),flush=True)


if __name__=="__main__":
    main()
