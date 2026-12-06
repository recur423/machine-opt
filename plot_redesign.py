"""Render an illustrative material reallocation after a change in service load."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd

from rl_redesign import BASE_LOAD, TEST

out=Path("results")
family,case,material,stage="mbb",0,"VeroWhite–Shore95",50
criterion=lambda p: p.family.eq(family)&p.case.eq(case)&p.material.eq(material)&p.initial.eq(stage)
layouts=pd.read_csv(out/"redesign_layouts.csv",dtype={"initial_bits":str,"final_bits":str})
layout=layouts[criterion(layouts)&layouts["mode"].eq("fitted-mc-shortlist")].iloc[0]
series=pd.read_csv(out/"redesign_steps.csv")
series=series[criterion(series)]
x=np.fromstring(layout.x,sep=" ",dtype=int)
y=np.fromstring(layout.y,sep=" ",dtype=int)
before=np.array(list(layout.initial_bits))=="1"
after=np.array(list(layout.final_bits))=="1"
assert before.sum()==after.sum()
fig,ax=plt.subplots(2,2,figsize=(9.0,6.0),layout="constrained")
for a,data,label,colors,limit in (
    (ax[0,0],before,"a  Design under the original load",("#e7ecef","#29586f"),(0,1)),
    (ax[0,1],after,"b  Redesign by the reinforcement-learning policy",("#e7ecef","#29586f"),(0,1)),
    (ax[1,0],after.astype(int)-before.astype(int),"c  Volume-preserving reallocation",
        ("#e08748","#e5e9eb","#29586f"),(-1,1))
):
    chart=np.full((layout.ny,layout.nx),np.nan)
    chart[y,x]=data
    a.imshow(chart,origin="lower",interpolation="nearest",cmap=ListedColormap(colors),
            vmin=limit[0],vmax=limit[1])
    a.set_title(label,loc="left",fontsize=11)
    a.set_xticks([]); a.set_yticks([])
    for side in a.spines.values():
        side.set_visible(False)
def load(a,p):
    center=p[0]*layout.nx-.5
    a.set_ylim(-.5,layout.ny+1.1)
    a.annotate("",xy=(center,layout.ny-.5),xytext=(center-1.1*p[1],layout.ny+.9),
               arrowprops={"arrowstyle":"-|>","color":"#a74824","lw":1.8})
load(ax[0,0],BASE_LOAD[family])
load(ax[0,1],TEST[family][case])
p=ax[1,1]
for rule,label,color,style in (
    ("one-step","One-step regression","#866044","s--"),
    ("fitted-mc","Monte Carlo action-value","#637277","^:"),
    ("fitted-mc-shortlist","Guarded multi-step policy","#29586f","o-")
):
    group=series[series["mode"].eq(rule)].sort_values("step")
    values=np.r_[group.c_old.iloc[0],group.c_new]
    p.plot(np.arange(len(values)),100*np.minimum.accumulate(values)/values[0],
            style,lw=1.65,ms=4,color=color,label=label)
p.set_xlabel("Additional fine analyses")
p.set_ylabel("Best verified compliance [% of initial]")
p.set_title("d  Stiffness recovery under the new load",loc="left",fontsize=11)
p.legend(frameon=False,fontsize=8)
fig.suptitle("Half MBB beam | VeroWhite–Shore95 | held-out load shift",fontsize=14)
for ext in ("png","svg"):
    fig.savefig(out/f"rl_redesign_mechanics.{ext}",dpi=210)

