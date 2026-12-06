"""Adjoint derivative of the mean RMS strain of a fixed soft region."""
from hashlib import blake2b

import numpy as np


def distortion_metric(nu):
    z = -nu/(1-nu)
    strain_map = np.array([[1.,0.,0.],[0.,1.,0.],[z,z,0.],[0.,0.,1/np.sqrt(2)]])
    strain_map[:3] -= strain_map[:3].mean(axis=0)
    return (2/3)*strain_map.T @ strain_map


def zone_gradient(mesh, force_factor, gradient, protected, rms, strain, displacement, nu, soft_scale=None):
    """Differentiate at the design mesh, where each patch cell is one Q4 element."""
    b = gradient
    metric = distortion_metric(nu)
    local = np.einsum("gkd,kh,eghl->edl",b,metric,strain[protected],optimize=True)
    local /= 4*int(protected.sum())*rms[protected,None,:]
    rhs = np.zeros_like(displacement)
    np.add.at(rhs,mesh.dof[protected].ravel(),local.reshape(-1,displacement.shape[1]))
    free=mesh.free
    adjoint = np.zeros_like(displacement)
    adjoint[free] = force_factor.solve(rhs[free])
    u,lam=displacement[mesh.dof],adjoint[mesh.dof]
    if soft_scale is None:
        return -np.einsum("edl,di,eil->el",lam,mesh.k1-mesh.k0,u,optimize=True)
    hard=np.einsum("edl,di,eil->el",lam,mesh.k1,u,optimize=True)
    soft=np.einsum("edl,di,eil->el",lam,mesh.k0,u,optimize=True)
    return soft*soft_scale[:,None]-hard


def interface_blocks(env, protected, layout):
    blocks=env.blocks[1]
    hard=layout[blocks]
    n_h=np.r_[layout,False][env.neighbors].sum(axis=1)
    n_s=np.r_[~layout,False][env.neighbors].sum(axis=1)
    adds=blocks[(~hard).all(axis=1)&(~protected[blocks]).all(axis=1)&(n_h[blocks].sum(axis=1)>0)]
    drops=blocks[hard.all(axis=1)&(n_s[blocks].sum(axis=1)>0)]
    return adds,drops


def moves(env, protected, layout, tangent, actual, reference):
    adds,drops=interface_blocks(env,protected,layout)
    if not len(adds) or not len(drops):
        return []
    gain_add=tangent[adds].sum(axis=1)/reference
    gain_drop=-tangent[drops].sum(axis=1)/reference
    available=[]
    for signs in (gain_add,gain_drop):
        by_measure=np.column_stack((signs,signs[:,:2].max(axis=1),signs[:,2:].max(axis=1)))
        available.append(np.unique(np.argsort(by_measure,axis=0,kind="stable")[:5]))
    a_idx, r_idx=available
    estimate=(actual/reference)[None,None,:]+gain_add[a_idx,None,:]+gain_drop[None,r_idx,:]
    g=estimate[:,:,:2].max(axis=2)
    s=estimate[:,:,2:].max(axis=2)
    violation=np.maximum(s-1.,0.)
    orders=[estimate[:,:,2],estimate[:,:,3],s,g+.25*s,g+s,g+4*violation]
    actions={}
    for ranking in orders:
        for k in np.argsort(ranking.ravel(),kind="stable")[:3]:
            i,j=np.unravel_index(k,ranking.shape)
            a,r=adds[a_idx[i]],drops[r_idx[j]]
            actions.setdefault((tuple(a),tuple(r)),(a,r,None))
    return list(actions.values())


def random_moves(env, protected, layout, original, count):
    adds,drops=interface_blocks(env,protected,layout)
    total=len(adds)*len(drops)
    seed=int.from_bytes(blake2b(np.packbits(layout).tobytes(),digest_size=8).digest(),"little")
    rng=np.random.default_rng(seed)
    if not count:
        return []
    sampled=[]
    for k in rng.permutation(total):
        ia,ir=divmod(int(k),len(drops))
        a,r=adds[ia],drops[ir]
        if (tuple(a),tuple(r)) in original:
            continue
        sampled.append((a,r,None))
        if len(sampled)==count:
            return sampled
    raise AssertionError("too few distinct interface moves for the matched control")


def validate_derivative(model, layout, initial, action, linear):
    """Compare each derivative with a centered perturbation of both material blocks."""
    (add,drop,_)=action
    delta=np.zeros(len(layout))
    delta[add],delta[drop]=1.,-1.
    epsilon=1e-7
    protected=model.protected
    metric=distortion_metric(model.laws[1][1])
    values=[]
    for h in (-epsilon,epsilon):
        fractional=layout.astype(float)+h*delta
        compliance,risk=[],[]
        for env in model.envs:
            mesh=env.fine
            c,u,_=mesh.solve(fractional)
            strain=np.einsum("gkd,ed->egk",model.gradients,u[mesh.dof[protected]],optimize=True)
            per_cell=np.sqrt(np.einsum("egk,kh,egh->eg",strain,metric,strain).mean(axis=1))
            compliance.append(c)
            risk.append(per_cell.mean())
        values.append(np.r_[compliance,risk])
    numerical=(values[1]-values[0])/(2*epsilon)/initial
    expected=(linear-initial)/initial
    scaled=np.abs(expected-numerical)/(1+np.abs(numerical))
    assert scaled.max()<2e-5,(expected,numerical)
    return float(scaled.max())


