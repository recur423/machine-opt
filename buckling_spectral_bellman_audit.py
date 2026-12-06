"""Audit realized reward and the attainable value lost at each actual acquisition."""

import argparse

import joblib
import numpy as np
import pandas as pd

from buckling_spectral_shortlist_policy import VARIANT, Completion, Episode, output, path


def audit():
    purchased=pd.read_csv(output("shortlist_purchased"))
    prior,_=joblib.load(path("shortlist_weights"+VARIANT).with_suffix(".joblib"))
    reports=[]
    for name,rows in purchased.groupby("case"):
        episode=Episode(name,prior)
        upper=Completion(episode)
        for (budget,policy),track in rows.groupby(["budget","policy"]):
            if policy not in ("path_expected","fitted_immediate","fitted_q"):
                continue
            seen=episode.initial()
            start=upper.base.sum()
            for position,query in enumerate(track.sort_values("step").itertuples(),1):
                i,=np.flatnonzero(episode.codes==query.layout)
                left=budget-position+1
                available=upper.max_value(seen,left)
                previous=episode.observe(seen).max(axis=0).sum()
                seen[i]=True
                attained=episode.observe(seen).max(axis=0).sum()
                remaining=upper.max_value(seen,left-1)
                gap=available-remaining
                assert attained>=previous-1.e-9 and gap>=-1.e-9
                reports.append(dict(case=name,budget=budget,policy=policy,step=position,layout=query.layout,
                                    f_safe_lower=bool(episode.truth[i,0]),f_safe_upper=bool(episode.truth[i,1]),
                                    is_intermediate=bool(i in episode.mid),
                                    reward=attained-previous,cumulative_gain=attained-start,
                                    headroom_lost=gap,headroom_remaining=remaining-attained))
    p=pd.DataFrame(reports)
    p.to_csv(output("shortlist_bellman_acquisition_audit"),index=False)
    print(p.groupby(["budget","policy","step"])[["reward","headroom_lost","headroom_remaining"]]
          .mean().round(5).to_string(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--transfer",action="store_true")
    arguments=p.parse_args()
    if arguments.transfer:
        import buckling_spectral_transfer
    audit()
