"""Check frozen topology decisions against a previously unseen refinement grid."""
from pathlib import Path

import numpy as np
import pandas as pd

from report_patch_interface import KEY, TOL


PAIRS = [*KEY, "first", "second"]
MATERIALS = ("Shore70", "Shore95", "TangoPlus")
METHODS = ("coarse_one", "coarse_additive", "fitted_one", "fitted_return", "two_x_full_tree")


def main():
    path = Path("results")
    choices = pd.read_csv(path/"patch_interface_value_external_continuation2x.csv")
    choices = pd.concat([choices[choices.policy.isin(METHODS)],
                         pd.read_csv(path/"patch_interface_load_baselines_4x.csv")], ignore_index=True)
    full = pd.concat([pd.read_csv(path/f"patch_interface_8x_{m}_balanced_valuechoices_equilibrated.csv")
                      for m in MATERIALS], ignore_index=True)
    extra = pd.read_csv(path/"patch_interface_8x_all_balanced_loadbaselinechoices_equilibrated.csv")
    full = pd.concat([full,extra], ignore_index=True)
    metrics = ["g_a", "g_b", "r_a", "r_b", "nodal_tension_ratio_a", "nodal_tension_ratio_b"]
    duplicates = full[full.duplicated(PAIRS, keep=False)]
    for _, group in duplicates.groupby(PAIRS):
        np.testing.assert_allclose(group[metrics].to_numpy(),
                                   np.broadcast_to(group[metrics].iloc[0], (len(group),len(metrics))),
                                   rtol=1e-10, atol=1e-10)
    full = full.drop_duplicates(PAIRS)
    assert full.max_nodal_imbalance.max() < 1e-7
    added = ["g_a", "g_b", "r_a", "r_b", "nodal_tension_ratio_a", "nodal_tension_ratio_b",
             "tension_ratio_a", "tension_ratio_b", "max_nodal_imbalance"]
    outcome = choices.merge(full[[*PAIRS, *added]], on=PAIRS, validate="many_to_one", how="left")
    assert not outcome[added].isna().any().any()
    outcome["g8"] = outcome[["g_a", "g_b"]].max(axis=1)
    outcome["s8"] = outcome[["r_a", "r_b"]].max(axis=1)
    outcome["t8"] = outcome[["nodal_tension_ratio_a", "nodal_tension_ratio_b"]].max(axis=1)
    outcome["t8_stress"] = outcome[["tension_ratio_a", "tension_ratio_b"]].max(axis=1)
    outcome["valid8"] = outcome[["s8", "t8"]].max(axis=1) <= 1. + TOL
    outcome["after_fine_gate_g8"] = outcome.g8.where(outcome.valid8, 1.)
    outcome["after_fine_gate_g4"] = outcome.g.where(outcome.valid, 1.)
    outcome.to_csv(path/"patch_interface_value_audit_8x.csv", index=False)
    cols = ["g", "g8", "valid", "valid8", "after_fine_gate_g4", "after_fine_gate_g8"]
    print("frozen path rows", len(outcome), "unique replayed layout records", len(full))
    print(outcome.groupby("policy")[cols].agg({
        c: ("sum" if c.startswith("valid") else "mean") for c in cols
    }).round(6).to_string())
    print("failures on 8x:")
    print(outcome[~outcome.valid8][[*KEY,"policy","g","g8","s8","t8","t8_stress"]].round(6).to_string(index=False))
    q = outcome.pivot(index=KEY, columns="policy", values="after_fine_gate_g8")
    print("gated difference from first-step baseline:")
    delta = q.coarse_one - q.fitted_return
    rng = np.random.default_rng(86617)
    means = delta.groupby(level=["family","material"]).mean().to_numpy()
    print(delta.round(6).to_string())
    print(delta.mean(), np.quantile(rng.choice(means,(10000,len(means)),replace=True).mean(axis=1),(.025,.975)))
    delta = q.one_load_gain - q.fitted_return
    means = delta.groupby(level=["family","material"]).mean().to_numpy()
    print("gated difference from load-wise baseline", delta.mean(),
          np.quantile(rng.choice(means,(10000,len(means)),replace=True).mean(axis=1),(.025,.975)))


if __name__ == "__main__":
    main()


