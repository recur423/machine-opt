"""Plane-stress Q4 prebuckling and generalized elastic bifurcation eigenanalysis."""
import argparse
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh, splu

from credit_control import MATERIALS_FRESH, save_rows
from material import phase_matrices
from patch_interface_pilot import plane_stress
from pilot import Mesh
from strain_exchange import gauss_gradients


class Buckling:
    def __init__(self, nx, ny, division, phase, *, domain=None):
        self.mesh = Mesh(nx, ny, "cantilever", (.5, 0.), division)
        if domain is not None:
            m = self.mesh
            active = domain(m.x,m.y,m.nx,m.ny)
            m.x, m.y, m.dof = m.x[active], m.y[active], m.dof[active]
            used = np.zeros(m.n,dtype=bool)
            used[m.dof.ravel()] = True
            m.free = m.free & used
            m.rows = np.repeat(m.dof,8,axis=1).ravel()
            m.cols = np.tile(m.dof,(1,8)).ravel()
        self.division = division
        self.phase = phase
        self.k0, self.k1, *_ = phase_matrices(phase)
        self.material_law = np.asarray([plane_stress(p,phase[0][0]) for p in phase[::-1]])
        self.gradient = gauss_gradients(division)
        b = self.gradient
        self.dn = np.stack([b[:,0,0::2], b[:,1,1::2]],axis=1)
        self.free = self.mesh.free
        self.parent = (self.mesh.y//division)*nx + self.mesh.x//division

    def force(self, offset=0., lateral=0.):
        mesh = self.mesh
        force = np.zeros((mesh.n//2,2))
        edge = np.arange(mesh.ny+1)*(mesh.nx+1)+mesh.nx
        y = np.arange(mesh.ny+1)/mesh.ny
        traction = 1 + 6*offset*(y-.5)
        assert (traction>=0).all()
        h = 1. / mesh.ny
        force[edge[:-1],0] -= h * (2*traction[:-1] + traction[1:]) / 6.
        force[edge[1:],0] -= h * (traction[:-1] + 2*traction[1:]) / 6.
        force[edge[:-1],1] += lateral*h/2.
        force[edge[1:],1] += lateral*h/2.
        np.testing.assert_allclose((y-.5) @ force[edge,0], -offset/2., atol=1e-14)
        np.testing.assert_allclose(force.sum(axis=0),[-1.,lateral],atol=1e-14)
        return force.ravel()

    def matrix(self, local):
        m = self.mesh
        global_matrix=coo_matrix((local.ravel(),(m.rows,m.cols)),shape=(m.n,m.n)).tocsc()
        return global_matrix[self.free,:][:,self.free]

    def assemble(self, layout, force, *, soft_scale=None):
        m = self.mesh
        phase = layout[self.parent]
        if phase.dtype == np.bool_:
            constitutive = self.material_law[phase.astype(int)]
            local_stiffness = np.where(phase[:,None,None],self.k1,self.k0)
        else:
            density = phase[:,None,None]
            constitutive = self.material_law[0] + density*(self.material_law[1]-self.material_law[0])
            local_stiffness = self.k0 + density*(self.k1-self.k0)
        if soft_scale is not None:
            if soft_scale.shape != phase.shape or np.any(~np.isfinite(soft_scale)) or np.any(soft_scale<=0.):
                raise ValueError("Soft-phase scales require one finite positive value per element")
            soft=soft_scale[:,None,None]
            if phase.dtype == np.bool_:
                scale=np.where(phase,1.,soft_scale)[:,None,None]
                constitutive=constitutive*scale
                local_stiffness=local_stiffness*scale
            else:
                if np.any(~np.isfinite(phase)) or np.any((phase<0.)|(phase>1.)):
                    raise ValueError("Local hard fractions must be finite and between zero and one")
                constitutive=(1.-density)*soft*self.material_law[0]+density*self.material_law[1]
                local_stiffness=(1.-density)*soft*self.k0+density*self.k1
        stiffness = self.matrix(local_stiffness)
        f = force[self.free]
        factor = splu(stiffness)
        u = np.zeros(m.n)
        u[self.free] = factor.solve(f)
        relative_residual = np.linalg.norm(stiffness @ u[self.free] - f)/np.linalg.norm(f)
        assert relative_residual < 1e-7
        strain = np.einsum("gki,ei->egk",self.gradient,u[m.dof],optimize=True)
        stress = np.einsum("ekl,egl->egk",constitutive,strain,optimize=True)
        tensors = np.empty((*stress.shape[:2],2,2))
        tensors[:,:,0,0] = stress[:,:,0]
        tensors[:,:,1,1] = stress[:,:,1]
        tensors[:,:,0,1] = tensors[:,:,1,0] = stress[:,:,2]
        gg = np.einsum("gki,egkl,glj->eij",self.dn,tensors,self.dn,optimize=True)/(4*self.division**2)
        local = np.zeros((len(gg),8,8))
        local[:,0::2,0::2] = gg
        local[:,1::2,1::2] = gg
        compression = -self.matrix(local)
        return stiffness, compression, factor, u, relative_residual, stress

    def solve(self, layout, force, modes=3, *, return_displacement=False, return_factor=False, soft_scale=None):
        stiffness,compression,factor,u,relative_residual,stress=self.assemble(layout,force,soft_scale=soft_scale)
        load,error,mode=self.spectrum(stiffness,compression,factor,modes)
        result = (load, force @ u, relative_residual, error, stress, mode)
        if return_displacement:
            result=(*result,u)
        return (*result,factor) if return_factor else result

    @staticmethod
    def spectrum(stiffness,compression,factor,modes=2):
        from scipy.sparse.linalg import LinearOperator
        inv = LinearOperator(stiffness.shape, matvec=factor.solve, dtype=float)
        mu, modes_vector = eigsh(compression, M=stiffness, Minv=inv, k=modes, which="LA", tol=1e-9,
                                 v0=np.random.default_rng(1841).normal(size=stiffness.shape[0]))
        assert (mu > 0).all()
        mu, modes_vector = mu[::-1], modes_vector[:,::-1]
        kv = stiffness @ modes_vector
        residual = np.linalg.norm((compression @ modes_vector) - kv * mu,axis=0)
        residual /= np.linalg.norm(kv*mu,axis=0)
        assert residual.max() < 1e-6
        np.testing.assert_allclose(modes_vector.T @ kv,np.eye(modes),atol=4e-7)
        return 1/mu, residual, modes_vector



def layouts(nx, ny):
    y,x = np.indices((ny,nx))
    n_hard = round(.42*nx*ny)
    branches = ((abs(y-(ny-1)/2), "outer"),
                (-abs(y-(ny-1)/2), "center"),
                (y+0.001*x, "one_side"))
    for priority, name in branches:
        z = np.zeros(nx*ny,dtype=bool)
        z[np.argsort(-priority.ravel(),kind="stable")[:n_hard]] = True
        yield name,z


def validation(phase, divisions):
    rows = []
    for nx,ny in ((40,4),(64,8),(64,4)):
        analytical = np.pi**2*ny**3/(48*nx**2)
        for d in divisions:
            engine = Buckling(nx,ny,d,phase)
            axial = engine.force()
            z = np.ones(nx*ny,dtype=bool)
            lam,c,force,error,_,_ = engine.solve(z,axial)
            assert abs(lam[0]/analytical-1.) < .12
            scaled = engine.solve(z,2.5*axial)[0]
            np.testing.assert_allclose(scaled*2.5,lam,rtol=2e-7)
            rows.append(dict(nx=nx,ny=ny,division=d,mode1=lam[0],mode2=lam[1],mode3=lam[2],euler=analytical,
                             relative_error=lam[0]/analytical-1,compliance=c,force_residual=force,
                             eigen_residual=error.max()))
    return rows


def laminates(nx,ny,divisions):
    rows = []
    for material,parameters in MATERIALS_FRESH.items():
        for d in divisions:
            engine = Buckling(nx,ny,d,parameters)
            for name,z in layouts(nx,ny):
                for offset in (0., .18, -.18):
                    lam,c,force,res,stress,vector = engine.solve(z,engine.force(offset))
                    mags = np.zeros(engine.mesh.n)
                    mags[engine.free] = vector[:,0]
                    dofs = mags[engine.mesh.dof][:,1::2]
                    at_mid = engine.mesh.y >= engine.mesh.ny/2
                    upper = np.sum(dofs[at_mid]**2)/np.sum(dofs**2)
                    rows.append(dict(material=material,nx=nx,ny=ny,division=d,layout=name,
                                     offset=offset,fraction=z.mean(),mode1=lam[0],mode2=lam[1],mode3=lam[2],
                                     mode2_over_mode1=lam[1]/lam[0],compliance=c,
                                     force_residual=force,eigen_residual=res.max(),upper_transverse_share=upper,
                                     min_axial_stress=stress[:,:,0].min()))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only-homogeneous",action="store_true")
    args=parser.parse_args()
    path=Path("results")
    homogeneous=validation(MATERIALS_FRESH["VeroWhite–Shore70"],(1,2,4))
    save_rows(path/"buckling_homogeneous_euler.csv",homogeneous)
    print("Euler:",len(homogeneous),"max relative error",max(abs(r["relative_error"]) for r in homogeneous),flush=True)
    if not args.only_homogeneous:
        data=laminates(38,8,(1,2,4))
        save_rows(path/"buckling_equal_volume_plates.csv",data)
        print("Equal volume:",len(data),"min gap",min(r["mode2_over_mode1"] for r in data),flush=True)


if __name__ == "__main__":
    main()





