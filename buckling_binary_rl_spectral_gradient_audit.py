"""Finite-difference and all-binary action checks for an adjoint buckling feature."""
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from buckling_binary_rl_features import Model
from buckling_binary_rl_policy import REF, path
from buckling_binary_rl_spectral_gradient import action_prediction


def audit():
    train = pd.read_csv(path("binary_search_rl_fit_targets")).set_index("case")
    bt = pd.read_csv(path("binary_search_rl_paths_1x")).query("case=='BT09' and quota==12 and method=='fitted_q'")
    cases = [("DS03",train.loc["DS03","target"],0,(0,0)),("EF04",train.loc["EF04","target"],0,(0,0))]
    for row in bt[bt.step.isin([0,17,19])].itertuples():
        cases.append((row.case,row.target,int(row.step),(int(row.removed),int(row.added))))
    checks = []
    original = []
    summary = []
    for case,target,step,state in cases:
        env = Model(case,REF,target)
        env.measure(state)
        candidates, _ = env.edges(state)
        expected,seconds = action_prediction(env,state)
        ranked = sorted(candidates,key=lambda x:float((expected[x[0]][0]*(1.+expected[x[0]][1])).min()))
        pick = np.unique(np.linspace(0,len(ranked)-1,num=min(23,len(ranked))).round().astype(int))
        for i in pick:
            child,energy,lateral,_ = ranked[i]
            lam0,delta,gaps = expected[child]
            start = perf_counter()
            phi = env.measure(child,full=True)
            pred = float((lam0*np.exp(np.clip(delta,-35.,35.))).min())
            pred_linear = float((lam0*(1.+delta)).min())
            original.append(dict(case=case,step=step,target=target,removed=child[0],added=child[1],
                                 candidates=len(candidates),z_measured=phi["buckling"],z0=float(lam0.min()),
                                 z_exp=pred,z_linear=pred_linear,max_flexibility_lb=energy,
                                 continuity=lateral,max_axial=phi["axial"],max_lateral=phi["lateral"],
                                 exact_seconds=perf_counter()-start,min_mode_gap=gaps.min(),
                                 delta_lower=delta[0],delta_upper=delta[1],passed=phi["passed"]))
            if i not in {pick[0],pick[len(pick)//2],pick[-1]}:
                continue
            origin = env.layout(state).astype(float)
            swap = env.layout(child).astype(float)-origin
            for j,(e,f,w,q,ref) in enumerate(env.models):
                y0 = lam0[j]*ref[2]
                for eps in (1.e-4,1.e-5,1.e-6,1.e-7):
                    rho = origin+eps*swap
                    K,G,F,u,_,_=e.assemble(rho,f,soft_scale=w)
                    y=e.spectrum(K,G,F,1)[0][0]
                    difference=np.log(y/y0)/eps
                    checks.append(dict(case=case,step=step,target=target,material=j,epsilon=eps,
                                       removed=child[0],added=child[1],relative_mode_gap=gaps[j],
                                       derivative=delta[j],difference=difference,
                                       absolute_error=abs(difference-delta[j]),
                                       scaled_error=abs(difference-delta[j])/max(1.,abs(delta[j]))))
        z=pd.DataFrame(original)
        x=z[(z.case==case)&(z.step==step)]
        comp=lambda key:float(spearmanr(x["z_measured"],x[key]).statistic)
        summary.append(dict(case=case,step=step,n=len(x),pred_seconds=seconds,
                            measured_gate=(x.z_measured>=.95).sum(),predicted_gate=(x.z_exp>=.95).sum(),
                            spearman_exp=comp("z_exp"),spearman_linear=comp("z_linear"),
                            spearman_flex=-comp("max_flexibility_lb"),spearman_continuity=-comp("continuity"),
                            relative_error_exp=float(np.median(abs(x.z_exp/x.z_measured-1.))),
                            relative_error_linear=float(np.median(abs(x.z_linear/x.z_measured-1.))),
                            minimum_gap=float(x.min_mode_gap.min())))
    a=pd.DataFrame(checks)
    print(a.groupby("epsilon")["scaled_error"].agg(["median","max"]).to_string(),flush=True)
    print(pd.DataFrame(summary).round(5).to_string(index=False),flush=True)
    pd.DataFrame(checks).to_csv(path("binary_search_rl_spectral_gradient_fd"),index=False)
    pd.DataFrame(original).to_csv(path("binary_search_rl_spectral_gradient_moves"),index=False)
    pd.DataFrame(summary).to_csv(path("binary_search_rl_spectral_gradient_audit"),index=False)
    comparison=a.query("epsilon==1.e-7")
    print(comparison.nlargest(5,"scaled_error").to_string(index=False),flush=True)
    assert comparison.scaled_error.max()<2.e-3


if __name__ == "__main__":
    audit()
