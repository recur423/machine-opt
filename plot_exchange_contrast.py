"""Plot the fixed-layout Young's-modulus contrast sweep."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

root=Path("results")
stats=pd.read_csv(root/"exchange_mechanics_statistics.csv").query("source=='contrast_sweep'")
fig,(a,b)=plt.subplots(1,2,figsize=(9.4,3.6),layout="constrained")
fixed=stats[stats.predictor.eq("additive")].sort_values("group",key=lambda x:x.astype(float))
ratio=fixed.group.astype(float)
a.loglog(ratio,fixed.mean_abs_pp,"o-",color="#245a71",markersize=4)
a.set_xlabel("Stiff-to-soft Young's modulus ratio")
a.set_ylabel("Mean absolute interaction [percentage points]")
a.set_title("a   Interaction in the exact FEM solutions",loc="left",fontsize=11)
for model,label,style,color in (
    ("reference_linear_cross","Reference-tangent cross term","o-","#a5522e"),
    ("pcg8_correction","Eight PCG steps","s-","#245a71"),
):
    x=stats[stats.predictor.eq(model)].sort_values("group",key=lambda s:s.astype(float))
    b.loglog(x.group.astype(float),x.normalized_mae,style,label=label,color=color,markersize=4)
b.axhline(1.,ls=":",color="#4d5b63",linewidth=1,label="Zero interaction")
b.set_xlabel("Stiff-to-soft Young's modulus ratio")
b.set_ylabel("Absolute error / exact interaction magnitude")
b.set_title("b   Error in interaction estimates",loc="left",fontsize=11)
b.legend(frameon=False,fontsize=8)
for ax in (a,b):
    ax.grid(which="major",alpha=.18)
fig.savefig(root/"exchange_contrast_sweep.png",dpi=190)

