"""Reduced mechanical summaries for verified single and joint phase exchanges."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("results")


def statistics(frame, kind, key, models):
    measured = frame["interaction"].to_numpy()
    strong = np.abs(measured) > 1.e-3
    rows=[]
    for model in models:
        prediction = np.zeros_like(measured) if model=="additive" else frame[model].to_numpy()
        agreement = np.sign(prediction[strong])==np.sign(measured[strong])
        rows.append(dict(source=kind,group=key,predictor=model,pairs=len(frame),strong=sum(strong),
                         mean_abs_pp=100*np.mean(abs(measured)),
                         mae_pp=100*np.mean(abs(prediction-measured)),
                         median_abs_error_pp=100*np.median(abs(prediction-measured)),
                         normalized_mae=np.sum(abs(prediction-measured))/np.sum(abs(measured)),
                         sign_accuracy=agreement.mean() if agreement.size else np.nan,
                         spearman=frame["interaction"].corr(frame[model],method="spearman")
                         if model!="additive" else np.nan))
    return rows


def main():
    result=[]
    models=("additive","linear_cross","pcg4_interaction","pcg8_interaction")
    for suffix in ("","_expanded"):
        kind="exchange_interaction"+suffix
        r=pd.read_csv(ROOT/f"{kind}.csv")
        c=pd.read_csv(ROOT/f"{kind}_coverage.csv")
        print(kind,len(r),"covered starts",sum(c.pairs>0),"of",len(c),
              "absolute interaction above 1 pp",sum(r.interaction.abs()>.01),
              "both singly nonpositive and jointly positive",
              sum((r.first_gain<=0)&(r.second_gain<=0)&(r.combined_gain>0)))
        if "extra_action" in r:
            print("exchanges from expanded alternatives",sum(r.extra_action))
        result.extend(statistics(r,kind,"all",models))
        for tag,data in r.groupby("material"):
            result.extend(statistics(data,kind,tag,models))
        for tag,data in r.groupby("distance_band"):
            result.extend(statistics(data,kind,tag,models))
    sweep=pd.read_csv(ROOT/"exchange_contrast_sweep.csv")
    stable=["family","case","distance_band","i","j","initial_hard"]
    assert sweep.groupby(stable).contrast.nunique().eq(sweep.contrast.nunique()).all()
    assert sweep.poisson_ratio.nunique()==1
    for ratio,frame in sweep.groupby("contrast"):
        result.extend(statistics(frame,"contrast_sweep",str(ratio),
                                 ("additive","reference_linear_cross","pcg8_correction")))
    summary=pd.DataFrame(result)
    summary.to_csv(ROOT/"exchange_mechanics_statistics.csv",index=False)
    show=(summary.group.eq("all")|summary.source.eq("contrast_sweep"))
    print(summary[show].round(4).to_string(index=False))


if __name__=="__main__":
    main()

