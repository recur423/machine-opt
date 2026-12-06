"""Paired group estimates, matched replay and action-branch validation."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("results")
CASE = ["family", "case", "material"]
KEYS = [*CASE, "warm"]
TARGET = "pairwise-multistep"


def load():
    replay = pd.read_csv(ROOT / "credit_control_replay.csv")
    fresh = pd.read_csv(ROOT / "credit_control_fresh.csv")
    pcg = pd.read_csv(ROOT / "credit_control_pcg.csv")
    historical = pd.read_csv(ROOT / "relative_rl.csv").query("budget == 6")
    expected = {"one-step-regression": "one-step", TARGET: "relative-mc",
                "finite-variation": "finite-variation"}
    for new, old in expected.items():
        joined = replay[replay["mode"].eq(new)].merge(
            historical[historical["mode"].eq(old)], on=KEYS, suffixes=("_new", "_old"),
            validate="one_to_one",
        )
        assert len(joined) == 48
        np.testing.assert_allclose(joined.initial, joined.c0, rtol=1.e-10)
        np.testing.assert_allclose(joined.final_new, joined.final_old, rtol=1.e-9)
    for data in (replay, fresh, pcg):
        assert data.used.le(data.budget).all() and data.gain.ge(-1.e-10).all()
        np.testing.assert_allclose(data.gain, 1-data.final/data.initial, atol=1.e-10)
        assert data.groupby(KEYS).initial.agg(lambda v:v.max()/v.min()-1).abs().max() < 1.e-10
    matches = pcg[pcg.iterations.eq(1)].merge(fresh[fresh["mode"].eq("finite-variation")],
                                             on=KEYS, validate="one_to_one",suffixes=("_pcg","_reference"))
    np.testing.assert_allclose(matches.initial_pcg, matches.initial_reference, rtol=1.e-10)
    pcg_one_matches = int(np.isclose(matches.final_pcg, matches.final_reference, rtol=1.e-9).sum())
    assert len(matches) == 48
    print("historical replay verified, one-iteration PCG final exact matches",
          pcg_one_matches, "/", len(matches))
    return replay, pd.concat((fresh,pcg.assign(mode="pcg-"+pcg.iterations.astype(str))),ignore_index=True)


def contrasts(data,label):
    p = data.pivot(index=KEYS,columns="mode",values="gain").reset_index()
    names = [v for v in p.columns if v not in KEYS and v != TARGET]
    rng = np.random.default_rng(849)
    output = []
    for base in names:
        v = p.assign(delta=100*(p[TARGET]-p[base]))
        clusters = v.groupby(CASE).delta.agg(["sum","count"]).to_numpy()
        selections = rng.integers(0,len(clusters),(10000,len(clusters)))
        totals = clusters[selections].sum(axis=1)
        lo,hi = np.quantile(totals[:,0]/totals[:,1],[.025,.975])
        wins, losses = (v.delta>1.e-7).sum(), (v.delta<-1.e-7).sum()
        output.append(dict(cohort=label,baseline=base,starts=len(v),groups=len(clusters),
                           mean_delta_pp=v.delta.mean(),lo_pp=lo,hi_pp=hi,
                           wins=wins,losses=losses,ties=len(v)-wins-losses))
    return output


def opportunities():
    events = pd.read_csv(ROOT / "credit_control_counterfactual.csv")
    out = []
    for key, group in events.groupby(KEYS):
        greedy, = group.loc[group.best_immediate.eq(1)].to_dict("records")
        lookahead, = group.loc[group.best_three_step.eq(1)].to_dict("records")
        early = 100*(greedy["empirical_gain_1"]-lookahead["empirical_gain_1"])
        later = 100*(lookahead["empirical_best_gain_3"]-greedy["empirical_best_gain_3"])
        assert early >= -1.e-10 and later >= -1.e-10
        out.append(dict(zip(KEYS,key)) | dict(
            candidate_count=len(group), immediate_price_pp=early, future_gain_pp=later,
            diagnostic_solves=int(group.diagnostic_solves.iloc[0]),
            distinct=greedy["action_index"] != lookahead["action_index"],
            strict_delay=early>.01 and later>.01))
    frame = pd.DataFrame(out)
    frame.to_csv(ROOT/"credit_control_opportunities.csv",index=False)
    print("counterfactual starts",len(frame),"strict delay",sum(frame.strict_delay),
          "mean gain pp",frame.future_gain_pp.mean(),
          "evaluation-only solves",frame.diagnostic_solves.sum())


def main():
    replay,fresh = load()
    report = []
    figures = []
    for label, data in (("replay",replay),("fresh",fresh),
                        ("fresh-Shore70",fresh[fresh.material.str.endswith("Shore70")])):
        report.extend(contrasts(data,label))
        mode = data.assign(gain_percent=100*data.gain)
        figures.append(mode.groupby("mode").agg(starts=("gain","size"),gain_percent=("gain_percent","mean"),
                       median_percent=("gain_percent","median"),median_seconds=("seconds","median"))
                       .reset_index().assign(cohort=label))
    stats = pd.DataFrame(report)
    stats.to_csv(ROOT/"credit_control_statistics.csv",index=False)
    pd.concat(figures,ignore_index=True).to_csv(ROOT/"credit_control_means.csv",index=False)
    print(stats.round(5).to_string(index=False))
    opportunities()


if __name__ == "__main__":
    main()

