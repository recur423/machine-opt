"""Separate prestress errors from missing modal directions on the same coarse mesh."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.sparse.linalg import splu

from buckling_recourse_cohort import GROUPS, file
from buckling_recourse_projection import Projection
from buckling_single_rail import ZERO, decode


def projected_with_exact_stress(projection,s):
    e=projection.engine
    m=e.mesh
    z=projection.layout.design(s).ravel()[e.parent]
    k=e.matrix(np.where(z[:,None,None],e.k1,e.k0))
    u=np.zeros_like(projection.loads)
    force=projection.loads[e.free]
    u[e.free]=splu(k).solve(force)
    np.testing.assert_allclose(k@u[e.free],force,atol=1e-8)
    ce=np.einsum("qki,eis->eqks",e.gradient,u[m.dof],optimize=True)
    ss=np.einsum("eij,eqjs->eqis",e.material_law[z.astype(int)],ce,optimize=True)
    tensors=ss[:,:,[[0,2],[2,1]],:]
    grad=projection.modal_gradient
    g=np.einsum("eqcja,eqjks,eqckb->sab",grad,tensors,grad,optimize=True)/4.
    phi=projection.modal_basis
    normal=phi.T@(k@phi)
    values = []
    for j in range(2):
        maxim=eigh(-(g[j]+g[j].T)/2,(normal+normal.T)/2,eigvals_only=True)[-1]
        assert maxim > 0.
        values.append((1./maxim,float(projection.loads[:,j]@u[:,j])))
    return values,k


def main():
    p=Path("results")
    out, detail=[],[]
    for name,(case,bias) in GROUPS.items():
        if case.split!="external":
            continue
        pro=Projection(case,bias)
        data=pd.concat([pd.read_csv(file(p,name,1,j)) for j in (0,1)])
        fe=[g.set_index("state") for _,g in data.groupby("scenario",sort=True)]
        lookup=pd.read_csv(p/f"buckling_recourse_projection_{name}_enriched.csv")
        aug=[g.set_index("state") for _,g in lookup.groupby("scenario",sort=True)]
        selected=[]
        for key,row in fe[0].iterrows():
            s=decode(key)
            result,k=projected_with_exact_stress(pro,s)
            for j,(mode,c) in enumerate(result):
                truth=fe[j].loc[key]
                np.testing.assert_allclose(c,truth.compliance,rtol=1e-8)
                assert mode/truth.mode1>=1.-1e-7
                error=mode/pro.root_lam[j,0]-truth.critical_ratio
                row=dict(case=name,scenario=j,state=key,depth=truth.depth,
                         exact_stress_critical_ratio=mode/pro.root_lam[j,0],true_critical_ratio=truth.critical_ratio,
                         enriched_critical_ratio=aug[j].loc[key].critical_ratio,
                         overestimate=error,compliance_ratio=truth.compliance_ratio)
                out.append(row)
                selected.append((error,j,s))
        heads=sorted(selected,key=lambda row:row[0],reverse=True)[:3]+[(0.,0,ZERO)]
        for _,j,s in heads:
            z=pro.layout.design(s).ravel()
            exact=pro.engine.solve(z,pro.loads[:,j],modes=2)
            _,elastic=projected_with_exact_stress(pro,s)
            phi=pro.modal_basis
            v=exact[5][:,0]
            r=phi.T@(elastic@v)
            fraction=float(r@np.linalg.solve(phi.T@(elastic@phi),r)/(v@(elastic@v)))
            assert -1e-8<=fraction<=1.+1e-8
            detail.append(dict(case=name,scenario=j,state="s"+"".join(map(str,s)),
                               modal_energy_fraction=fraction))
        print(name,len(out),flush=True)
    full=pd.DataFrame(out)
    full.to_csv(p/"buckling_recourse_exact_prestress.csv",index=False)
    bases=pd.DataFrame(detail)
    bases.to_csv(p/"buckling_recourse_modal_overlap.csv",index=False)
    print(full.groupby("depth").overestimate.agg(["mean","max"]).round(5).to_string())
    print(bases.assign(reference=bases.state.eq("s000000")).groupby("reference").modal_energy_fraction
          .agg(["min","median","max"]).round(5).to_string())


if __name__=="__main__":
    main()

