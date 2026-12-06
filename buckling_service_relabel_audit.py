"""Compare old and guarded nonlinear reward labels on the same designs."""
import numpy as np
import pandas as pd

from buckling_service_cohort import TEST, TRAIN, path
from buckling_single_rail import ZERO, encode


def compare_bank(name):
    old = pd.read_csv(path(f"{name}_1x_bank"))
    new = pd.read_csv(path(f"{name}_1x_bank_stable"))
    assert len(old) == len(new) == 73
    assert new.min_det.gt(0.).all() and new.max_residual.lt(5.e-8).all()
    extra = ["state", "service_load", "governing", "status", "elapsed_cpu", "tangent_calls",
             "rejected_unstable", "rejected_unresolved", "rejected_prediction", "eigen_fallbacks"]
    merged = old.merge(new[extra],on="state",suffixes=("_old","_new"),validate="one_to_one")
    reference = merged.loc[merged.state.eq(encode(ZERO))].iloc[0]
    assert len(merged) == 73
    merged["shift"] = merged.service_load_new/merged.service_load_old-1.
    merged["absolute_shift"] = merged["shift"].abs()
    merged["gain_old"] = merged.service_load_old/reference.service_load_old-1.
    merged["gain_new"] = merged.service_load_new/reference.service_load_new-1.
    return merged


def calculate():
    all_rows, summary = [], []
    for subset, group in (("train",TRAIN),("test",TEST)):
        for name in group:
            data=compare_bank(name)
            data["subset"]=subset
            all_rows.append(data)
            root=data.loc[data.state.eq(encode(ZERO))].iloc[0]
            feasible=data[data.initial_c.le(1.05*root.initial_c)]
            measured=feasible.dropna(subset=["gain_new"])
            best_old=measured.loc[measured.gain_old.idxmax()]
            best_new=measured.loc[measured.gain_new.idxmax()]
            high=measured.sort_values("gain_old",ascending=False).head(5)
            near=measured[measured.gain_new.ge(best_new.gain_new-.01)]
            old_rank=measured.sort_values("gain_old",ascending=False).state.tolist()
            summary.append(dict(case=name,phase=root.phase,subset=subset,known=len(measured),
                                max_absolute_shift=data.absolute_shift.max(),
                                best_old=best_old.state,best_new=best_new.state,
                                new_gain_at_original=best_old.gain_new,new_gain_of_best=best_new.gain_new,
                                regret_from_original=best_new.gain_new-best_old.gain_new,
                                near_best_in_old_top5=int(near.state.isin(high.state).sum()),
                                ranking_new_winner_old=old_rank.index(best_new.state)+1,
                                stability_stops=int(data.status_new.eq("stability_limit").sum()),
                                unsettled=int(data.service_load_new.isna().sum())))
    rows=pd.concat(all_rows,ignore_index=True)
    cases=pd.DataFrame(summary)
    rows.to_csv(path("stable_label_comparison"),index=False)
    cases.to_csv(path("stable_case_ranking"),index=False)
    print(rows.groupby(["subset","phase"]).absolute_shift.agg(
          median="median",above_one=lambda x:sum(x>.01),above_ten=lambda x:sum(x>.1)).round(6).to_string())
    print(cases[["case","best_old","best_new","regret_from_original","stability_stops","unsettled"]]
          .round(5).to_string(index=False))


def analyze_policies():
    tags = {"retrained":"_stable","old_training":"_stable_legacy_train","frozen_old":"_stable_old"}
    contrasts = (
        ("return_training","retrained","learn_two","old_training","learn_two"),
        ("full_training","retrained","learn_path","old_training","learn_path"),
        ("return_observations","old_training","learn_two","frozen_old","learn_two"),
        ("full_observations","old_training","learn_path","frozen_old","learn_path"),
        ("return_vs_physics","retrained","learn_two","retrained","physics_two"),
        ("full_vs_physics","retrained","learn_path","retrained","physics_two"),
        ("return_vs_immediate","retrained","learn_two","retrained","learn_first"),
        ("full_vs_immediate","retrained","learn_path","retrained","learn_first"),
    )
    rng=np.random.default_rng(7339)
    details,summary=[],[]
    for scale in (1,2,4):
        location = "gain_4x" if scale==4 else "gain"
        all_runs = []
        for run,tag in tags.items():
            reading=pd.read_csv(path(f"{scale}x{tag}")).query("cap==1.05").copy()
            assert len(reading)==96 and reading.case.nunique()==16
            value=reading[["case","geometry","phase","policy","state",location]].rename(
                columns={location:"gain"})
            all_runs.append(value.assign(run=run))
        rows=pd.concat(all_runs,ignore_index=True)
        choices=rows.set_index(["run","policy"]).sort_index()
        for effect,lgroup,lpolicy,rgroup,rpolicy in contrasts:
            a=choices.loc[(lgroup,lpolicy),:].reset_index(drop=True)
            b=choices.loc[(rgroup,rpolicy),:].reset_index(drop=True)
            result=a.merge(b,on=["case","geometry","phase"],suffixes=("_lhs","_rhs"),
                           validate="one_to_one")
            result["delta_pp"]=100*(result.gain_lhs-result.gain_rhs)
            details.append(result.assign(scale=scale,effect=effect))
            by_geometry=result.groupby("geometry").delta_pp.mean().to_numpy()
            assert len(by_geometry)==8
            a,b=np.quantile(rng.choice(by_geometry,(15000,8)).mean(axis=1),[.025,.975])
            summary.append(dict(scale=scale,effect=effect,mean_pp=by_geometry.mean(),low_pp=a,high_pp=b,
                                changed_states=int(result.state_lhs.ne(result.state_rhs).sum()),
                                wins=int(sum(by_geometry>1.e-8)),losses=int(sum(by_geometry<-1.e-8))))
    pd.concat(details,ignore_index=True).to_csv(path("stable_replay_case_effects"),index=False)
    table=pd.DataFrame(summary)
    table.to_csv(path("stable_replay_effects"),index=False)
    print(table.round(5).to_string(index=False))


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--policies",action="store_true")
    (analyze_policies if parser.parse_args().policies else calculate)()
