"""Lower-bound fine-grid compliances using lifted coarse displacement and residual correction."""
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix

from buckling_binary_rl_paired_material import STEM,save,set_solver
from buckling_direct_stage_data import MASKS,build
from buckling_latent_sensing import probe_load
from buckling_binary_rl_features import Model
from buckling_binary_rl_policy import REF,path


def lift(coarse,fine,values):
    height,width = fine.mesh.ny+1,fine.mesh.nx+1
    iy,ix = np.indices((height,width))
    scale = coarse.division/fine.division
    x,y = ix*scale,iy*scale
    x0 = np.minimum(np.floor(x).astype(int),coarse.mesh.nx-1)
    y0 = np.minimum(np.floor(y).astype(int),coarse.mesh.ny-1)
    a,b = (x-x0)[...,None],(y-y0)[...,None]
    z = values.reshape(coarse.mesh.ny+1,coarse.mesh.nx+1,2)
    interpolated = (1-b)*((1-a)*z[y0,x0]+a*z[y0,x0+1])+b*((1-a)*z[y0+1,x0]+a*z[y0+1,x0+1])
    return interpolated.ravel()[fine.free]


def prolongation(coarse,fine):
    height,width=fine.mesh.ny+1,fine.mesh.nx+1
    ix,iy=np.tile(np.arange(width),height),np.repeat(np.arange(height),width)
    scale=coarse.division/fine.division
    x,y=ix*scale,iy*scale
    x0=np.minimum(np.floor(x).astype(int),coarse.mesh.nx-1)
    y0=np.minimum(np.floor(y).astype(int),coarse.mesh.ny-1)
    a,b=x-x0,y-y0
    origin=y0*(coarse.mesh.nx+1)+x0
    number=height*width*2
    rows=np.tile(np.arange(number),4)
    corners=(origin,origin+1,origin+coarse.mesh.nx+1,origin+coarse.mesh.nx+2)
    columns=np.concatenate([np.column_stack((2*i,2*i+1)).ravel() for i in corners])
    v=np.concatenate([np.repeat(w,2) for w in ((1-a)*(1-b),a*(1-b),(1-a)*b,a*b)])
    complete=coo_matrix((v,(rows,columns)),shape=(fine.mesh.n,coarse.mesh.n)).tocsc()
    return complete[fine.free,:][:,coarse.free].tocsr()


def symmetric_cycle(k, P, coarse_factor):
    smooth=.5/k.diagonal()
    def apply(r):
        vector=smooth*r
        vector+=P@coarse_factor.solve(P.T@(r-k@vector))
        vector+=smooth*(r-k@vector)
        return vector
    return apply


def static_matrix(engine,phase,weak):
    hard = phase[engine.parent]
    local = np.where(hard[:,None,None],engine.k1,weak[:,None,None]*engine.k0)
    return engine.matrix(local)


def estimates(k, f, guess, counts, precondition=None):
    start = perf_counter()
    diagonal = k.diagonal()
    if precondition is None:
        precondition = lambda r:r/diagonal
    r = f-k@guess
    scaled = precondition(r)
    p = scaled.copy()
    last = r@scaled
    rhs2 = f@f
    old = -np.inf
    for j in range(max(counts)+1):
        if j in counts:
            lower = float(guess@(f+r))
            assert lower>=old-1e-11*abs(lower)
            yield j,lower,float(np.sqrt((r@r)/rhs2)),perf_counter()-start
            old=lower
        if j==max(counts):
            break
        action=k@p
        if last<=1.e-30:
            continue
        alpha=last/(p@action)
        guess=guess+alpha*p
        r=r-alpha*action
        scaled=precondition(r)
        current=r@scaled
        p=scaled+(current/last)*p
        last=current


def run():
    set_solver()
    case="BV02_Shore70"
    p=pd.read_csv(path(STEM+"route_"+case+"_fitted_q")).query("step in [15,16,17,18]")
    target=p.target.unique().item()
    layout=Model(case,REF,target)
    samples=[]
    for n in (case,"BV02_Shore95"):
        for patch in MASKS:
            c,coarse,_,f0,w0=build(n,patch,1)
            _,fine,_,f,w=build(n,patch,4)
            q0=probe_load(coarse,c)
            q=probe_load(fine,c)
            _,_,base,v,_,_=fine.assemble(layout.layout((0,0)),f,soft_scale=w)
            P=prolongation(coarse,fine)
            norms=np.array([f@v,q[fine.free]@base.solve(q[fine.free])])
            for row in p.itertuples():
                phase=layout.layout((int(row.removed),int(row.added)))
                stamp=perf_counter()
                K0,_,factor,u,_,_=coarse.assemble(phase,f0,soft_scale=w0)
                lateral=np.zeros(coarse.mesh.n)
                lateral[coarse.free]=factor.solve(q0[coarse.free])
                k=static_matrix(fine,phase,w)
                smoother=symmetric_cycle(k,P,factor)
                setup=perf_counter()-stamp
                np.testing.assert_allclose((P.T@k@P-K0).data,0.,atol=2.e-12)
                stamp=perf_counter()
                k_true,_,f_true,v,_,_=fine.assemble(phase,f,soft_scale=w)
                terminal_time=perf_counter()-stamp
                np.testing.assert_allclose((k-k_true).data,0,atol=2e-13)
                actual=(f@v,q[fine.free]@f_true.solve(q[fine.free]))
                for dof, (load,guess,denom,truth) in enumerate(zip((f,q),(u,lateral),norms,actual)):
                    for itr,low,residual,spent in estimates(k,load[fine.free],lift(coarse,fine,guess),(0,2,4,8,16,32),precondition=smoother):
                        assert low<=truth*(1.+1.e-10)
                        samples.append(dict(case=n,patch=patch,step=int(row.step),category=("axial","lateral")[dof],
                                            iterations=itr,ratio_lower=low/denom,ratio_actual=truth/denom,
                                            residual=residual,setup_seconds=setup,residual_seconds=spent,
                                            exact_static_seconds=terminal_time))
    v=pd.DataFrame(samples)
    save(v,"BV02_compliance_two_level")
    q=v.query("category=='axial'").groupby(["case","step","iterations"],as_index=False).agg(
        lower=("ratio_lower","max"),actual=("ratio_actual","max"))
    print(q[q.iterations.isin([0,8,32])].round(7).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
