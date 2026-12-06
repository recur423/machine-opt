"""Replay the BT09 online feedback protocol with two additional equal-budget controls."""
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from buckling_binary_rl_multifidelity_witness import path, search


def run(branch):
    method, margin = branch
    checkpoint=path("binary_search_rl_BT09_online_guard_checkpoint_"+method).with_suffix(".joblib")
    return search(method, beam_by_margin=margin, checkpoint=checkpoint)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=2) as pool:
        checked = list(pool.map(run, (("immediate", False), ("energy", True))))
    stem = "binary_search_rl_BT09_online_guard_controls"
    s = pd.DataFrame([result for result, _, _ in checked])
    s.to_csv(path(stem), index=False)
    pd.DataFrame([r for _, sequence, _ in checked for r in sequence]).to_csv(path(stem + "_path"), index=False)
    pd.DataFrame([r for _, _, attempts in checked for r in attempts]).to_csv(path(stem + "_attempts"), index=False)
    print(s.round(6).to_string(index=False), flush=True)
