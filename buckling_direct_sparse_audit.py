"""Separate missed valid paths from the final choice among revealed options."""
from functools import lru_cache
import argparse

import joblib

import numpy as np
import pandas as pd

from buckling_direct_sparse_data import VALIDATION
from buckling_direct_sparse_policy import State, TEMPLATES, ATTEMPTS, WIDTHS, ROOT, CODES, CHILDREN, SparseTape, INDEX, path, models, select


def audit(endpoint=False):
    learned,guide=models()
    tape_type=SparseTape
    suffix=""
    widths=WIDTHS
    if endpoint:
        from buckling_direct_sparse_endpoint import EndpointTape
        suffix="_endpoint"
        widths=(4,)
        tape_type=EndpointTape
        learned=joblib.load(path("direct_sparse_weights_endpoint").with_suffix(".joblib"))
    entries=[]
    for width in widths:
        moves=pd.read_csv(path(f"direct_stage_paths_sparse{width}"+suffix))
        probes=pd.read_csv(path(f"direct_sparse_coarse_log_{width}"+suffix))
        for n in VALIDATION:
            t=tape_type(n)
            @lru_cache
            def oracle(i,left):
                if not left:
                    return t.merit[i]
                visited=(oracle(j,left-1) for j in CHILDREN[i] if t.safe[j])
                return max(t.merit[i],max(visited,default=-np.inf))
            for mode in ("sparse_physics","sparse_immediate","sparse_rollout","guided_rollout"):
                rows=moves[moves.case.eq(n)&moves.policy.eq(mode)].set_index("attempt")
                revealed=probes[probes.case.eq(n)&probes.policy.eq(mode)&probes.left.le(ATTEMPTS)]
                state=State()
                seen=frozenset((ROOT,*TEMPLATES))
                loss=0.
                for left in range(ATTEMPTS,0,-1):
                    step=ATTEMPTS-left+1
                    possible,shortlist,added=t.select_preview(state,left,seen,width,guide if mode=="guided_rollout" else None)
                    expected=revealed[revealed.left.eq(left)].candidate.tolist()
                    assert [CODES[j] for j in added]==expected
                    choice=select(possible,mode,learned,left,width)
                    def post(k):
                        return oracle(k if t.safe[k] else state.current,left-1)
                    best=oracle(state.current,left)
                    covered=max(t.merit[state.current],max((post(v[0]) for v in possible),default=-np.inf))
                    chosen=t.merit[state.current] if choice is None else post(choice)
                    assert best>=covered-1.e-11 and covered>=chosen-1.e-11
                    loss+=best-chosen
                    entries.append(dict(case=n,width=width,policy=mode,attempt=step,
                                        optimal_gain=best,shortlist_gain=covered,chosen_gain=chosen,
                                        loss_preview=best-covered,loss_picker=covered-chosen,
                                        source=CODES[state.current],selected=CODES[choice] if choice is not None else CODES[state.current],
                                        n_selectable=len(possible)))
                    if choice is None:
                        assert step not in rows.index
                        break
                    assert rows.loc[step,"candidate"]==CODES[choice]
                    state,_=t.advance(state,choice)
                    seen=shortlist
                assert abs(oracle(ROOT,ATTEMPTS)-t.merit[state.current]-loss)<1.e-10
    raw=pd.DataFrame(entries)
    raw.to_csv(path("direct_sparse_decision_regret"+suffix),index=False)
    z=raw.groupby(["width","policy","case"])[["loss_preview","loss_picker"]].sum()
    print((100*z.groupby(["width","policy"]).mean()).round(3).to_string(),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--endpoint",action="store_true")
    audit(parser.parse_args().endpoint)
