"""Compare load-wise physical first choices before the same refined continuation."""
from pathlib import Path

import numpy as np

from credit_control import save_rows
from patch_interface_value import KEY, TOL, contexts, loss


def main():
    path = Path("results")
    results = []
    for case in contexts(path, "external", 2):
        coarse_compliance = case.coarse[case.first_indices, :2]
        methods = {
            "mean_compliance": coarse_compliance.mean(axis=1),
            "one_load_gain": coarse_compliance.min(axis=1),
            "unconstrained_worst": coarse_compliance.max(axis=1),
        }
        for name, score in methods.items():
            action = int(score.argmin())
            idx = int(case.continuation[action])
            g = case.fine[idx,:2].max()
            sr = case.fine[idx,2:4].max()
            tr = case.fine[idx,4:].max()
            direct_tr = case.fine_direct[idx,4:].max()
            row = case.raw.iloc[idx]
            results.append(dict(zip(KEY,case.key), policy=name, first=int(row["first"]), second=int(row.second),
                                g=g, strain=sr, tension=tr, tension_direct=direct_tr,
                                valid=max(sr,tr)<=1+TOL, valid_direct=max(sr,direct_tr)<=1+TOL,
                                loss=loss(case.fine[idx:idx+1])[0],
                                evaluated_coarse_layouts=case.calls(case.first_indices),
                                tree_layouts_using_refined_mesh=case.calls(case.blocks[action])))
    save_rows(path/"patch_interface_load_baselines_4x.csv", results)


if __name__ == "__main__":
    main()

