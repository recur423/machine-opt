"""Geometrically nonlinear plane-stress Q4, with displacement control under dead load."""
from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigsh, splu


NATURAL_SIGN = np.asarray([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])


def natural_gradients():
    q = np.asarray([-1., 1.]) / np.sqrt(3.)
    values = []
    for eta in q:
        for xi in q:
            sx, sy = NATURAL_SIGN.T
            values.append(np.c_[sx * (1 + sy*eta), sy * (1 + sx*xi)]/4.)
    return np.asarray(values)


def coordinates(mesh, division):
    iy, ix = np.divmod(np.arange(mesh.n//2), mesh.nx+1)
    return np.c_[ix,iy] / division


def imperfect(engine, amount, pivot, height, sign=1., skew=.25):
    actual = coordinates(engine.mesh,engine.division)
    x, y = actual.T
    length = engine.mesh.nx/engine.division
    s = np.maximum(x-pivot,0.)/(length-pivot)
    phi = 1-np.cos(.5*np.pi*s)
    actual[:,1] += sign*amount*height*phi*(1-skew+skew*y/(engine.mesh.ny/engine.division))
    return actual


@dataclass
class Evaluation:
    force: np.ndarray
    tangent: object
    energy: float
    max_strain: float
    min_det: float


class Nonlinear:
    def __init__(self, engine, layout, reference):
        self.engine=engine
        self.m=engine.mesh
        self.free=engine.free
        self.reference=np.asarray(reference)
        self.phase=engine.material_law[layout[engine.parent].astype(int)]
        self.node=self.m.dof[:,0::2]//2
        xy=self.reference[self.node]
        natural=natural_gradients()
        jac=np.einsum("eai,qaj->eqij",xy,natural,optimize=True)
        self.weights=np.linalg.det(jac)
        assert self.weights.min()>0
        self.grad=np.einsum("qaj,eqji->eqai",natural,np.linalg.inv(jac),optimize=True)

    def compute(self, displacement, *, tangent=True):
        u=displacement[self.m.dof].reshape(-1,4,2)
        F=np.einsum("eai,eqaj->eqij",u,self.grad,optimize=True)+np.eye(2)
        a=F[...,0]
        b=F[...,1]
        s=np.stack(((np.sum(a*a,axis=2)-1)/2.,
                    (np.sum(b*b,axis=2)-1)/2.,
                    np.sum(a*b,axis=2)),axis=2)
        stress=np.einsum("eij,eqj->eqi",self.phase,s,optimize=True)
        dx,dy=self.grad[...,0],self.grad[...,1]
        B=np.stack((dx[...,None]*a[:,:,None,:],dy[...,None]*b[:,:,None,:],
                    dx[...,None]*b[:,:,None,:]+dy[...,None]*a[:,:,None,:]),axis=2)
        B=B.reshape(*B.shape[:3],8)
        local=np.einsum("eqi,eqij,eq->ej",stress,B,self.weights,optimize=True)
        global_force=np.bincount(self.m.dof.ravel(),weights=local.ravel(),minlength=self.m.n)[self.free]
        energy=.5*np.einsum("eqi,eqi,eq->",s,stress,self.weights,optimize=True)
        centre=(s[...,0]+s[...,1])/2.
        half=np.sqrt((s[...,0]-s[...,1])**2+s[...,2]**2)/2.
        maximum=float(np.max(np.abs(centre)+half))
        determinant=float(np.min(F[...,0,0]*F[...,1,1]-F[...,0,1]*F[...,1,0]))
        if not tangent:
            return Evaluation(global_force,None,energy,maximum,determinant)
        DB=np.einsum("eij,eqjk->eqik",self.phase,B,optimize=True)
        k=np.einsum("eqki,eqkj,eq->eij",B,DB,self.weights,optimize=True)
        tensor=stress[:,:,[0,2,2,1]].reshape(*stress.shape[:2],2,2)
        g=np.einsum("eqai,eqij,eqbj,eq->eab",self.grad,tensor,self.grad,self.weights,optimize=True)
        k[:,0::2,0::2]+=g
        k[:,1::2,1::2]+=g
        return Evaluation(global_force,self.engine.matrix(k),energy,maximum,determinant)

    def solve(self,target,force,u0,lam0,*,maxiter=16):
        f=force[self.free]
        u=u0.copy()
        lam=float(lam0)
        f_norm=np.linalg.norm(f)
        for n in range(maxiter):
            e=self.compute(u)
            if e.min_det<=0:
                return None
            r=lam*f-e.force
            h=target-f@u[self.free]
            residual=np.linalg.norm(r)/max(abs(lam)*f_norm,1.e-5)
            if residual<5.e-8 and abs(h)<2.e-10*max(1.,abs(target)):
                return u,lam,e,n,residual
            try:
                active=splu(e.tangent).solve(np.column_stack((r,f)))
            except RuntimeError:
                return None
            p,q=active.T
            den=f@q
            if not np.isfinite(den) or abs(den)<1.e-16:
                return None
            change=(h-f@p)/den
            u[self.free]+=p+change*q
            lam+=change
            if not np.isfinite(lam) or not np.isfinite(u).all():
                return None
        return None


def section_sensor(engine, pivot, heights):
    d=engine.division
    nx,ny=engine.mesh.nx,engine.mesh.ny
    cuts=(slice(0,heights[0]*d+1),slice(ny-heights[1]*d,None))
    def measure(u):
        field=u[1::2].reshape(ny+1,nx+1)[:,round(pivot*d):]
        averages=[np.trapezoid(field[cut],axis=0)/(d*height)
                  for cut,height in zip(cuts,heights)]
        return float(np.max(np.abs(averages)))
    return measure


def track(model,force,locked_linear_load,locked_linear_c,height,*,step_scale=.08,stability=False,measure=None,record_extra=None,stop_when=None,stability_when=None):
    reference_d=locked_linear_load*locked_linear_c
    assert reference_d>0 and step_scale>0
    u=np.zeros(model.m.n)
    f=force[model.free]
    k=model.compute(u).tangent
    du=np.zeros_like(u)
    factor=splu(k)
    du[model.free]=factor.solve(f)
    inverse=LinearOperator(k.shape,matvec=factor.solve,dtype=float)
    compliance=f@du[model.free]
    slope=du/compliance
    lambda_slope=1./compliance
    x0=0.
    lam=0.
    vertical=model.free.copy()
    vertical[0::2]=False
    h=step_scale*reference_d
    results=[dict(step=0,shortening=0.,shortening_over_linear=0.,load=0.,
                  peak_lateral=0.,lateral_over_height=0.,max_green_strain=0.,min_det=1.,
                  energy=0.,newton_iterations=0,residual=0.,attempts=0,tangent_ratio=np.nan)]
    if record_extra is not None:
        results[-1].update(record_extra(u))
    for step in range(1,110):
        attempt=0
        accepted=None
        while h>=reference_d/1600.:
            trial=x0+h
            accepted=model.solve(trial,force,u+slope*h,lam+lambda_slope*h)
            if accepted is not None and accepted[1]>0.:
                break
            accepted=None
            h/=2.
            attempt+=1
        if accepted is None:
            return results,"newton_failed"
        after,new_lam,e,n,r=accepted
        lateral=float(np.max(np.abs(after[vertical]))) if measure is None else measure(after)
        ratio=np.nan
        crosses_target=results[-1]["lateral_over_height"]<.03<=lateral/height
        if stability and (stability_when(trial/reference_d,lateral/height) if stability_when else crosses_target):
            try:
                ratio=float(eigsh(e.tangent,k=1,M=k,Minv=inverse,which="SA",
                                  tol=2e-6,maxiter=350,return_eigenvectors=False,
                                  v0=np.random.default_rng(150).normal(size=k.shape[0]))[0])
            except ArpackNoConvergence:
                pass
        results.append(dict(step=step,shortening=trial,shortening_over_linear=trial/reference_d,
                            load=new_lam,peak_lateral=lateral,lateral_over_height=lateral/height,
                            max_green_strain=e.max_strain,min_det=e.min_det,energy=e.energy,
                            newton_iterations=n,residual=r,attempts=attempt+1,tangent_ratio=ratio))
        if record_extra is not None:
            results[-1].update(record_extra(after))
        if stop_when is not None and stop_when(results[-1]):
            return results,"service_event"
        slope=(after-u)/h
        lambda_slope=(new_lam-lam)/h
        u,lam,x0=after,new_lam,trial
        if lateral/height>=.055:
            return results,"covering_threshold"
        if e.max_strain>.15:
            return results,"strain_limit"
        if trial/reference_d>7.:
            return results,"shortening_limit"
        if n<=5:
            h=min(h*1.35,step_scale*reference_d)
    return results,"step_limit"


def threshold(rows,target):
    for l,r in zip(rows,rows[1:]):
        a,b=l["lateral_over_height"],r["lateral_over_height"]
        if a<target<=b and b>a:
            t=(target-a)/(b-a)
            metric=lambda key: (1-t)*l[key]+t*r[key]
            return dict(threshold=target,response_load=metric("load"),response_strain=metric("max_green_strain"),
                        low_step=l["step"],high_step=r["step"],
                        load_bracket_lower=min(l["load"],r["load"]),load_bracket_upper=max(l["load"],r["load"]),
                        shortening_at_threshold=metric("shortening"),tangent_ratio_upper_step=r.get("tangent_ratio",np.nan))
    return dict(threshold=target,response_load=np.nan,response_strain=np.nan,
                low_step=-1,high_step=-1,load_bracket_lower=np.nan,load_bracket_upper=np.nan,
                shortening_at_threshold=np.nan,tangent_ratio_upper_step=np.nan)

