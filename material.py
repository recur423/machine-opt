"""Two measured material pairs, distinct Poisson ratios and refinement checks."""
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from batch import LocalBounds, select
from multistart import STARTS
from pilot import Mesh, ROOT, density_filter, nested, q4, update


MATERIALS = {"VeroWhite–Shore95": ((2085.,.340),(46.,.440)),
             "VeroWhite–TangoPlus": ((2085.,.340),(.63,.495))}
ROOT_INV = np.linalg.pinv(ROOT)


def phase_matrices(materials):
    (e1,nu1),(e0,nu0) = materials
    k1, k0 = q4(nu1), (e0/e1)*q4(nu0)
    h0, h1 = [ROOT_INV @ k @ ROOT_INV.T for k in (k0,k1)]
    for h,k in ((h0,k0),(h1,k1)):
        assert np.all(np.linalg.eigvalsh(h)>0)
        assert np.allclose(ROOT @ h @ ROOT.T,k,rtol=1e-9,atol=1e-11)
    return k0,k1,h0,h1


class TensorMesh(Mesh):
    def __init__(self,nx,ny,family,load,ratio,phases):
        super().__init__(nx,ny,family,load,ratio)
        self.k0,self.k1,self.h0,self.h1 = phases

    def solve(self, material):
        k = self.k0 + material[:,None,None]*(self.k1-self.k0)
        mat = coo_matrix((k.ravel(),(self.rows,self.cols)),
                          shape=(self.n,self.n)).tocsc()
        free = self.free
        m = mat[free,:][:,free]
        u = np.zeros(self.n)
        u[free] = spsolve(m,self.f[free])
        assert np.linalg.norm(m @ u[free]-self.f[free]) < 1e-7
        return self.f @ u, u, u[self.dof] @ ROOT


def generate(mesh, fine, factor, radius, move, seed):
    parents, prolong = nested(mesh,fine,factor)
    h = density_filter(mesh,radius)
    dv = np.asarray(h.mean(axis=0)).ravel()
    vol = .42
    x = np.full(h.shape[0],vol)
    if seed is not None:
        x += np.random.default_rng(seed).normal(0,.06,len(x))
        x += vol-dv @ x
    candidates=[]
    for i in range(61):
        rho=h @ x
        c,u,g=mesh.solve(rho**3)
        d=-3*rho**2*np.einsum("bi,ij,bj->b",g,mesh.h1-mesh.h0,g)
        x=update(x,rho,h.T @ d,dv,vol,move)
        if i%12:
            continue
        phase=np.zeros(len(rho),dtype=bool)
        phase[np.argsort(rho,kind="stable")[-round(len(rho)*vol):]]=True
        c,u,_=mesh.solve(phase.astype(float))
        gc=(prolong @ u)[fine.dof] @ ROOT
        candidates.append(dict(i=i,c=c,e=phase[parents],gc=gc,phase=phase))
    return candidates


class TensorBounds:
    def __init__(self,fine):
        self.mesh=fine
        self.patch=LocalBounds(fine)
        self.d=(fine.h0,fine.h1)
        self.inv=tuple(np.linalg.inv(d) for d in self.d)

    def product(self, material, g):
        return np.einsum("bij,bj->bi",np.where(material[:,None,None],self.d[1],self.d[0]),g)

    def complementary(self, material, stress):
        w=np.where(material[:,None,None],self.inv[1],self.inv[0])
        return np.einsum("bi,bij,bj->",stress,w,stress)

    def interval(self,a,b,phase,mode):
        ga=a["gf"]
        sta=self.product(a["e"],ga)
        dga=self.product(phase,ga)
        lower=2*a["cf"]-np.sum(ga*dga)
        upper=self.complementary(phase,sta)
        if mode=="global":
            return max(lower,b["c"]),upper
        direction=b["gc"]-a["gc"]
        metric=self.product(phase,direction)
        energy=np.sum(direction*metric)
        slope=b["c"]-a["c"]-np.sum(direction*dga)
        scale=slope/energy if energy>1e-23 else 0.
        g=ga+scale*direction
        # Fine-node force imbalance and the exact two-DOF diagonal block.
        internal=self.product(phase,g) @ ROOT.T
        f=self.mesh
        defect=f.f-np.bincount(f.dof.ravel(),weights=internal.ravel(),minlength=f.n)
        rx,ry=(defect.reshape(-1,2)[self.patch.kept]*self.patch.free).T
        diagonal=[]
        for i,j in ((0,0),(1,1),(0,1)):
            v0=np.array([f.k0[s+i,s+j] for s in (0,2,4,6)])
            v1=np.array([f.k1[s+i,s+j] for s in (0,2,4,6)])
            v=np.where(phase[:,None],v1,v0)
            diagonal.append(np.bincount(self.patch.nodes.ravel(),weights=v.ravel(),
                                         minlength=self.patch.node_count)[self.patch.kept])
        xx,yy,xy=diagonal
        xy=xy*self.patch.free.all(axis=1)
        delta=(yy*rx**2-2*xy*rx*ry+xx*ry**2)/(xx*yy-xy**2)
        gain=np.bincount(self.patch.color,weights=delta,minlength=4).max()
        lower=max(b["c"],lower+scale*slope+gain)
        if mode=="primal":
            return lower,upper
        z=self.patch.z.reshape(4,ROOT.shape[1],-1)
        inv = np.where(phase[:,None,None],self.inv[1],self.inv[0])
        for blocks in self.patch.patches:
            if not len(blocks):
                continue
            grams=np.einsum("eip,beij,ejq->bpq",z,inv[blocks],z,optimize=True)
            vector=np.einsum("eip,beij,bej->bp",z,inv[blocks],sta[blocks],optimize=True)
            coeff=np.linalg.solve(grams,vector[...,None])[...,0]
            sta[blocks]-=np.einsum("eip,bp->bei",z,coeff)
        return lower,min(upper,self.complementary(phase,sta))


def refinement(coarse, meshes, candidates, truth, pair, material, family):
    ia, ib=pair
    a,b=candidates[ia],candidates[ib]
    result=dict(pair=material,family=family,a=ia,b=ib,coarse_a=a["c"],coarse_b=b["c"],
                fine2_a=truth[ia],fine2_b=truth[ib])
    for factor,mesh in meshes.items():
        parent,_=nested(coarse,mesh,factor)
        for label,c in (("a",a),("b",b)):
            compliance,u,_=mesh.solve(c["phase"][parent])
            # Unit resultant in normalized analysis. In this model the
            # nominal force scale is 0.01 N and thickness is 2 mm.
            pforce,thickness=.01,2.
            result[f"fine{factor}_{label}"]=compliance
            result[f"physical{factor}_{label}_Nmm"]=pforce**2/(MATERIALS[material][0][0]*thickness)*compliance
            result[f"umax{factor}_{label}_mm"]=pforce/(MATERIALS[material][0][0]*thickness)*abs(u).max()
    return result


def main():
    measurements=[]
    refined=[]
    modes=(("all",0.),("coarse",0.),("global",0.),("primal",0.),("patch",0.),
           ("lazy-global",0.),("lazy-primal",0.),("lazy-primal",.005))
    for material,phases in MATERIALS.items():
        phase_matrices_=phase_matrices(phases)
        for family,load in (("cantilever",(.56,.12)),("mbb",(.23,-.12)),
                            ("bracket",(.76,-.12))):
            nx,ny=(26,14) if family!="bracket" else (22,18)
            coarse=TensorMesh(nx,ny,family,load,1,phase_matrices_)
            fine=TensorMesh(nx,ny,family,load,2,phase_matrices_)
            start=perf_counter()
            fields=[generate(coarse,fine,2,*parameters) for parameters in STARTS]
            candidates=[dict(fields[2][0],i=0)]
            for stage in range(1,6):
                candidates.extend(dict(f[stage],i=(stage-1)*5+j+1) for j,f in enumerate(fields))
            coarse_s=perf_counter()-start
            bounds=TensorBounds(fine)
            exacts=[fine.solve(b["e"].astype(float)) for b in candidates]
            truth=[sol[0] for sol in exacts]
            candidate_pairs=[]
            for i,a in enumerate(candidates[:-1]):
                ref=dict(a,cf=truth[i],gf=exacts[i][2])
                for j in range(i+1,len(candidates)):
                    b=candidates[j]
                    lf,uf=bounds.interval(ref,b,b["e"],"patch")
                    slack=5e-7*max(truth[i],truth[j])
                    assert lf <= truth[j]+slack and uf >= truth[j]-slack
                    eps=1e-5
                    if (a["c"]-b["c"])/min(a["c"],b["c"]) * (truth[i]-truth[j])/min(truth[i],truth[j]) < 0:
                        if abs(a["c"]-b["c"])/min(a["c"],b["c"])>eps and abs(truth[i]-truth[j])/min(truth[i],truth[j])>eps:
                            candidate_pairs.append((i,j))
            for mode,tol in modes:
                z=select(candidates,fine,bounds,mode,5,tol)
                regret=z["final"]/min(truth)-1
                assert mode=="coarse" or regret <= tol+1e-8
                measurements.append(dict(pair=material,family=family,contrast=phases[0][0]/phases[1][0],
                    reversals=len(candidate_pairs),pairs=len(candidates)*(len(candidates)-1)//2,
                    tolerance=tol,regret=regret,coarse_s=coarse_s,**z))
            if candidate_pairs:
                ranked=sorted(candidate_pairs,key=lambda ij:abs(truth[ij[0]]-truth[ij[1]])/min(truth[ij[0]],truth[ij[1]]),reverse=True)
                meshes={factor:TensorMesh(nx,ny,family,load,factor,phase_matrices_) for factor in (4,8)}
                for pair in ranked[:2]:
                    refined.append(refinement(coarse,meshes,candidates,truth,pair,material,family))
            print(material,family,len(candidate_pairs),"reversals",
                  [x["fine_calls"] for x in measurements[-len(modes):]],flush=True)
    output=Path("results")
    output.mkdir(exist_ok=True)
    for name,rows in (("material",measurements),("material_refinement",refined)):
        if rows:
            with (output/f"{name}.csv").open("w",encoding="utf-8",newline="") as f:
                writer=csv.DictWriter(f,fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)


if __name__=="__main__":
    main()

