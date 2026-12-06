"""Verify static reanalysis and Rayleigh--Ritz prediction under full material switches."""
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.linalg import eigvalsh
from scipy.stats import spearmanr

from buckling_binary_rl_features import Model
from buckling_binary_rl_policy import REF, path
from buckling_binary_rl_reanalysis import Projection


def audit():
    pilot = pd.read_csv(path("binary_search_rl_spectral_gradient_moves"))
    parent = {("DS03",0):(0,0),("EF04",0):(0,0)}
    bt = pd.read_csv(path("binary_search_rl_paths_1x")).query("case=='BT09' and quota==12 and method=='fitted_q'")
    for x in bt[bt.step.isin([0,17,19])].itertuples():
        parent[(x.case,int(x.step))] = int(x.removed),int(x.added)
    previous = pd.read_csv(path("binary_search_rl_mode_enrichment_moves")).set_index(["case","step","removed","added"])
    details = []
    timing = []
    for (case,step,target),g in pilot.groupby(["case","step","target"],sort=False):
        env = Model(case,REF,target)
        state = parent[(case,step)]
        origin = env.layout(state)
        inspected = []
        for x in g.itertuples():
            bits = int(x.removed),int(x.added)
            mask_a,mask_b = bits[0]^state[0],bits[1]^state[1]
            i,j = mask_a.bit_length()-1,mask_b.bit_length()-1
            inspected.append((env.operations[i][2],env.operations[j][3],bits))
        edits = sorted(set(h for x in inspected for h in x[:2]))
        before = perf_counter()
        projections = [Projection(e,f,q,w,origin,edits) for e,f,w,q,ref in env.models]
        projection_time = perf_counter()-before
        cheap = []
        full = []
        for left,right,bits in inspected:
            co = []
            worst_projection_error = 0.
            quick = 0.
            enriched_seconds = 0.
            slow = 0.
            target_layout = env.layout(bits)
            for (engine,f,w,q,ref),projection in zip(env.models,projections):
                start = perf_counter()
                flex,bound = projection.predict(left,right)
                quick += perf_counter()-start
                start = perf_counter()
                fine_flex,enriched = projection.enriched(left,right)
                enriched_seconds += perf_counter()-start
                start = perf_counter()
                k,g,factor,u,_,_=engine.assemble(target_layout,f,soft_scale=w)
                flex_actual = np.array([f@u,q@factor.solve(q)])
                exact = engine.spectrum(k,g,factor,1)[0][0]
                slow += perf_counter()-start
                vec = projection.mod[engine.free]
                kmat,gmat = vec.T@(k@vec),vec.T@(g@vec)
                benchmark = np.array([1./eigvalsh(gmat[:n,:n],kmat[:n,:n])[-1] for n in (2,4)])
                np.testing.assert_allclose(flex,flex_actual,rtol=2e-9,atol=1.e-10)
                np.testing.assert_allclose(fine_flex,flex_actual,rtol=2.e-9,atol=1.e-10)
                assert enriched>=exact*(1.-4.e-9)
                np.testing.assert_allclose(bound,benchmark,rtol=4e-9,atol=1.e-11)
                assert (bound >= exact*(1.-4e-9)).all()
                worst_projection_error = max(worst_projection_error,float(np.max(abs(bound/benchmark-1.))))
                co.append(np.r_[flex/ref[:2],bound/ref[2],exact/ref[2],enriched/ref[2]])
            v = np.array(co)
            ax,lat = v[:,:2].max(axis=0)
            z2,z4,exact,enriched = v[:,2:].min(axis=0)
            np.testing.assert_allclose(enriched,previous.loc[(case,step,*bits),"z_krylov"],rtol=2.e-7,atol=1.e-10)
            cheap.append(quick)
            full.append(slow)
            details.append(dict(case=case,step=step,target=target,removed=bits[0],added=bits[1],
                                exact_axial=ax,exact_lateral=lat,z_exact=exact,z_projected2=z2,z_projected4=z4,z_enriched=enriched,enriched_s=enriched_seconds,
                                projected_matrix_error=worst_projection_error,quick_s=quick,full_s=slow))
        d = pd.DataFrame(details)
        x = d[(d.case==case)&(d.step==step)]
        timing.append(dict(case=case,step=step,precompute_s=projection_time,n=len(inspected),
                           per_candidate_low_rank=np.median(cheap),per_candidate_full=np.median(full),
                           spearman_2=spearmanr(x.z_exact,x.z_projected2).statistic,
                           spearman_4=spearmanr(x.z_exact,x.z_projected4).statistic,
                           known_invalid_buckling=(x.z_exact<.95).sum(),
                           certified_invalid_2=(x.z_projected2<.95).sum(),
                           certified_invalid_4=(x.z_projected4<.95).sum(),
                           median_error_2=np.median(abs(x.z_projected2/x.z_exact-1.)),
                           median_error_4=np.median(abs(x.z_projected4/x.z_exact-1.)),
                           certified_invalid_enriched=(x.z_enriched<.95).sum(),
                           median_error_enriched=np.median(abs(x.z_enriched/x.z_exact-1.)),
                           per_candidate_enriched=float(np.median(x.enriched_s))))
    pd.DataFrame(details).to_csv(path("binary_search_rl_enriched_reanalysis_moves"),index=False)
    z = pd.DataFrame(timing)
    z.to_csv(path("binary_search_rl_enriched_reanalysis_audit"),index=False)
    print(z.round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    audit()
