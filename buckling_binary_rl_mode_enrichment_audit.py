"""Diagnose missing buckling directions after an exact candidate prestress solve."""
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.linalg import eigvalsh
from scipy.stats import spearmanr

from buckling_binary_rl_features import Model
from buckling_binary_rl_policy import REF, path


def bound(k,g,subspace):
    vectors = np.empty_like(subspace)
    count = 0
    for v in subspace.T:
        norm = v@(k@v)
        work = v.copy()
        basis = vectors[:,:count]
        for _ in range(2):
            work -= basis@(basis.T@(k@work))
        effective = work@(k@work)
        if effective>1.e-12*norm:
            vectors[:,count] = work/np.sqrt(effective)
            count += 1
    independent = vectors[:,:count]
    vals = eigvalsh(independent.T@(g@independent),independent.T@(k@independent))
    return 1./vals[-1] if vals[-1]>0 else np.inf


def audit():
    cases = pd.read_csv(path("binary_search_rl_spectral_gradient_moves"))
    bt = pd.read_csv(path("binary_search_rl_paths_1x")).query("case=='BT09' and quota==12 and method=='fitted_q'")
    parents = {("DS03",0):(0,0),("EF04",0):(0,0)}
    for x in bt[bt.step.isin([0,17,19])].itertuples():
        parents[(x.case,int(x.step))] = int(x.removed),int(x.added)
    report = []
    for (case,step,target),s in cases.groupby(["case","step","target"],sort=False):
        env = Model(case,REF,target)
        parent = parents[(case,step)]
        old = env.layout(parent)
        modes = []
        for e,f,w,q,root in env.models:
            k,g,fac,*_ = e.assemble(old,f,soft_scale=w)
            modes.append(e.spectrum(k,g,fac,4)[2])
        for row in s.itertuples():
            child = int(row.removed),int(row.added)
            layout = env.layout(child)
            values = []
            measures = []
            overlaps = []
            for (e,f,w,q,root),basis in zip(env.models,modes):
                k,g,fac,*_ = e.assemble(layout,f,soft_scale=w)
                start = perf_counter()
                lam,_,real = e.spectrum(k,g,fac,1)
                exact = perf_counter()-start
                start = perf_counter()
                v1 = fac.solve(g@basis)
                v2 = fac.solve(g@v1)
                apply = perf_counter()-start
                d = e.mesh.dof[np.isin(e.parent,np.flatnonzero(layout!=old))]
                excitation = np.zeros((e.mesh.n,4))
                for j,element in enumerate(d):
                    excitation[element[::2],2*j] = [-1.,1.,1.,-1.]
                    excitation[element[1::2],2*j+1] = [-1.,1.,1.,-1.]
                local = fac.solve(excitation[e.free])
                z4=bound(k,g,basis)
                zk=bound(k,g,np.column_stack((basis,v1,v2)))
                zlocal=bound(k,g,np.column_stack((basis,v1,v2,local,fac.solve(g@local))))
                assert z4>=zk*(1.-1e-8) and zk>=zlocal*(1.-1e-8) and zlocal>=lam.item()*(1.-1e-8), (case,step,lam.item(),z4,zk,zlocal)
                gram=basis.T@(k@basis)
                vector=basis.T@(k@real)
                overlaps.append(float((vector.T@np.linalg.solve(gram,vector)).item()))
                values.append(np.array([lam.item(),z4,zk,zlocal])/root[2])
                measures.append((exact,apply,perf_counter()-start))
            exact,z4,zk,zlocal=np.min(values,axis=0)
            assert np.isclose(exact,row.z_measured,rtol=1.e-9,atol=1.e-11)
            full_s,apply_s,modal_s=np.sum(measures,axis=0)
            report.append(dict(case=case,step=step,target=target,removed=child[0],added=child[1],
                               z_exact=exact,z_parent=z4,z_krylov=zk,z_local=zlocal,
                               parent_mode_coverage=min(overlaps),eig_seconds=full_s,apply_s=apply_s,
                               modal_s=modal_s))
    d = pd.DataFrame(report)
    d.to_csv(path("binary_search_rl_mode_enrichment_moves"),index=False)
    rows = []
    for (case,step),g in d.groupby(["case","step"],sort=False):
        for score in ("z_parent","z_krylov","z_local"):
            rows.append(dict(case=case,step=step,mode=score,
                             spearman=spearmanr(g.z_exact,g[score]).statistic,
                             median_relative_error=np.median(abs(g[score]/g.z_exact-1.)),
                             invalid=(g.z_exact<.95).sum(),certified=(g[score]<.95).sum(),
                             median_parent_coverage=np.median(g.parent_mode_coverage),
                             eig_seconds=np.median(g.eig_seconds),modal_s=np.median(g.modal_s)))
    z=pd.DataFrame(rows)
    z.to_csv(path("binary_search_rl_mode_enrichment_audit"),index=False)
    print(z.round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    audit()
