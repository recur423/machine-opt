"""Paired analyses of site-diverse and elastic-descriptor policy variants."""
from pathlib import Path

import numpy as np
import pandas as pd

from report_credit_control import CASE, KEYS


ROOT=Path("results")


def compare(reference, variant, a, b, test):
    left=variant[variant["mode"].eq(a)][[*KEYS,"initial","gain","mode"]]
    right=reference[reference["mode"].eq(b)][[*KEYS,"initial","gain","mode"]]
    match=left.merge(right,on=KEYS,suffixes=("_a","_b"),validate="one_to_one")
    np.testing.assert_allclose(match.initial_a,match.initial_b,rtol=1.e-10)
    assert len(match)==48
    difference=100*(match.gain_a-match.gain_b)
    g=match.assign(difference=difference).groupby(CASE).difference.agg(["sum","count"]).to_numpy()
    boot=g[np.random.default_rng(849).integers(0,len(g),(10000,len(g)))].sum(axis=1)
    lo,hi=np.quantile(boot[:,0]/boot[:,1],[.025,.975])
    wins,losses=(difference>1.e-7).sum(),(difference<-1.e-7).sum()
    return dict(experiment=test,variant=a,reference=b,starts=len(match),mean_pp=difference.mean(),
                lower_pp=lo,upper_pp=hi,wins=wins,losses=losses,ties=len(match)-wins-losses,
                gain_variant=100*match.gain_a.mean(),gain_reference=100*match.gain_b.mean())


def main():
    reference=pd.read_csv(ROOT/"credit_control_fresh.csv")
    pcg=pd.read_csv(ROOT/"credit_control_pcg.csv").query("iterations==8").assign(mode="pcg-8")
    outputs=[]
    for label,fil in (("expanded-candidates","credit_control_diverse"),("elastic-feature","credit_control_elastic")):
        evaluated=pd.read_csv(ROOT/f"{fil}.csv")
        steps=pd.read_csv(ROOT/f"{fil}_steps.csv")
        assert len(evaluated)==144 and evaluated.used.le(evaluated.budget).all()
        np.testing.assert_allclose(evaluated.gain,1-evaluated.final/evaluated.initial,atol=1.e-10)
        if label=="expanded-candidates":
            assert steps.groupby([*KEYS,"mode"]).hard_count.nunique().eq(1).all()
            print("expanded step counts",evaluated.groupby("mode").expanded_steps.agg(["sum","mean"]).to_string())
            for mode in evaluated["mode"].unique():
                outputs.append(compare(reference,evaluated,mode,mode,label))
            outputs.append(compare(evaluated,evaluated,"pairwise-multistep","pairwise-one-step",
                                   "expanded-horizon"))
            outputs.append(compare(pcg,evaluated,"pairwise-multistep","pcg-8","expanded-vs-pcg"))
        else:
            assert steps.groupby([*KEYS,"mode"])["count"].nunique().eq(1).all()
            assert steps.gain_pcg4_upper.ge(steps.gain_actual-3.e-8).all()
            with np.load(ROOT/"credit_control_elastic_training.npz") as a, np.load(
                ROOT/"credit_control_training.npz"
            ) as b:
                np.testing.assert_allclose(a["features"][:,:20],b["features"],rtol=1.e-10,atol=1.e-10)
                np.testing.assert_allclose(a["returns"],b["returns"],rtol=1.e-10,atol=1.e-10)
                np.testing.assert_array_equal(a["groups"],b["groups"])
            for a,b in (("physics-regression","one-step-regression"),
                        ("physics-pairwise-one-step","pairwise-one-step"),
                        ("physics-pairwise-multistep","pairwise-multistep")):
                outputs.append(compare(reference,evaluated,a,b,label))
            outputs.append(compare(evaluated,evaluated,"physics-pairwise-multistep",
                                   "physics-pairwise-one-step","elastic-horizon"))
            outputs.append(compare(pcg,evaluated,"physics-pairwise-multistep","pcg-8","elastic-vs-pcg"))
    table=pd.DataFrame(outputs)
    table.to_csv(ROOT/"credit_control_variants_statistics.csv",index=False)
    print(table.round(4).to_string(index=False))


if __name__=="__main__":
    main()

