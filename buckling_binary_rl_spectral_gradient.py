"""Adjoint derivative of the first elastic buckling load for binary material exchanges."""
from time import perf_counter

import numpy as np


def local_buckling_gradient(engine, force, layout, soft_scale):
    """Return lambda and the derivative of log(lambda) for each design cell."""
    stiffness, compression, factor, displacement, _, _ = engine.assemble(layout,force,soft_scale=soft_scale)
    loads, residuals, vectors = engine.spectrum(stiffness,compression,factor,2)
    buckling = loads[0]
    assert residuals[0] < 1e-6
    mode = np.zeros(engine.mesh.n)
    mode[engine.free] = vectors[:,0]
    dof = engine.mesh.dof
    phase = layout[engine.parent]
    local_u = displacement[dof]
    local_mode = mode[dof]
    strain = np.einsum("gki,ei->egk",engine.gradient,local_u,optimize=True)
    mode_grad = np.einsum("gdi,eic->egdc",engine.dn,local_mode.reshape(len(dof),4,2),optimize=True)
    x_grad,y_grad = mode_grad[:,:,0,:],mode_grad[:,:,1,:]
    weights = -np.stack((np.sum(x_grad*x_grad,axis=-1),np.sum(y_grad*y_grad,axis=-1),
                         2.*np.sum(x_grad*y_grad,axis=-1)),axis=-1)/(4.*engine.division**2)
    law_soft,law_hard = engine.material_law
    law = np.where(phase[:,None,None],law_hard,soft_scale[:,None,None]*law_soft)
    derivative_law = law_hard-soft_scale[:,None,None]*law_soft
    nodal = np.einsum("gki,ekl,egl->ei",engine.gradient,law,weights,optimize=True)
    adjoint_load = np.bincount(dof.ravel(),weights=nodal.ravel(),minlength=engine.mesh.n)
    adjoint = np.zeros(engine.mesh.n)
    adjoint[engine.free] = factor.solve(adjoint_load[engine.free])
    direct = np.einsum("egk,ekl,egl->e",weights,derivative_law,strain,optimize=True)
    kp = engine.k1-soft_scale[:,None,None]*engine.k0
    stiffness_mode = np.einsum("ei,eij,ej->e",local_mode,kp,local_mode,optimize=True)
    prestress = np.einsum("ei,eij,ej->e",adjoint[dof],kp,local_u,optimize=True)
    gradient_element = stiffness_mode-buckling*(direct-prestress)
    gradient = np.bincount(engine.parent,weights=gradient_element,minlength=len(layout))
    assert np.isfinite(gradient).all()
    relative_gap = loads[1]/loads[0]-1.
    return buckling,gradient,relative_gap


def action_prediction(env,state):
    start = perf_counter()
    rho = env.layout(state)
    spectra = [local_buckling_gradient(engine,f,rho,weak) for engine,f,weak,q,ref in env.models]
    removed = [j for j in range(env.width) if not state[0]&(1<<j)]
    added = [j for j in range(env.width) if not state[1]&(1<<j)]
    records = {}
    for i in removed:
        for j in added:
            old = env.operations[i][2]
            new = env.operations[j][3]
            log_changes = np.array([v[new]-v[old] for _,v,_ in spectra])
            reference = np.array([item[-1][2] for item in env.models])
            current = np.array([lam for lam,_,_ in spectra])/reference
            gaps = np.array([g for _,_,g in spectra])
            records[(state[0]|(1<<i),state[1]|(1<<j))] = (current,log_changes,gaps)
    return records,perf_counter()-start
