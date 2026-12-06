"""Factorial fixed-volume exchange contrasts for two-arm buckling layouts."""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product

import numpy as np
import pandas as pd

from buckling_single_rail import decode, encode
from buckling_spectral_shortlist_data import MASKS, REF, TEST as FG, TRAIN, calc, first_table, graph, path
from buckling_spectral_transfer import CASES as GH
from buckling_spectral_depth import CAP


def corners(first, terminal):
    common, leaf=decode(first),decode(terminal)
    assert all(a==0 or a==b for a,b in zip(common,leaf))
    edits=[i for i,(a,b) in enumerate(zip(common,leaf)) if a!=b]
    if len(edits)!=2:
        raise ValueError("The terminal must contain two new exchanges")
    a,b=edits
    mid_a=encode(common[:a]+(leaf[a],)+common[a+1:])
    mid_b=encode(common[:b]+(leaf[b],)+common[b+1:])
    return mid_a,mid_b,(a//3!=b//3)


def record(name,hypothesis,first,leaf,spectrum,static):
    a,b,cross=corners(first,leaf)
    order=[first,a,b,leaf]
    f,va,vb,ab=np.log(spectrum.loc[order,"exact"].to_numpy()/spectrum.loc[REF,"exact"])
    alpha,beta,hinge=va-f,vb-f,ab-va-vb+f
    cs=static.loc[order,"compliance"].to_numpy()/static.loc[REF,"compliance"]
    modal=spectrum.loc[order,"mode_upper"].to_numpy()
    return dict(case=name,h=hypothesis,first=first,mid_a=a,mid_b=b,terminal=leaf,cross_arm=cross,
                gain_a=alpha,gain_b=beta,net_gain=ab-f,interaction=hinge,
                added_after_a=ab-va,added_after_b=ab-vb,
                first_upper=modal[0],a_upper=modal[1],b_upper=modal[2],terminal_upper=modal[3],
                first_c=cs[0],a_c=cs[1],b_c=cs[2],leaf_c=cs[3],
                feasible_corner_path=min(cs[1],cs[2])<=CAP and max(cs[0],cs[3])<=CAP,
                all_corners_feasible=bool(np.max(cs)<=CAP))


def audit():
    rows=[]
    for group,names in (("training",TRAIN),("FG",FG),("GH",GH)):
        for n,h in product(names,MASKS):
            first=first_table().loc[n,"first"]
            archive=pd.read_csv(path(f"{n}_{h}_2x_full")).set_index("state")
            stat=pd.read_csv(path(f"{n}_{h}_joint_static_4x")).set_index("state")
            size=sum(bool(x) for x in decode(first))+2
            for s in graph(first):
                if sum(bool(x) for x in decode(s))==size:
                    rows.append(dict(cohort=group,**record(n,h,first,s,archive,stat)))
    out=pd.DataFrame(rows)
    out.to_csv(path("arm_factorial_2x"),index=False)
    f=out[out.all_corners_feasible].copy()
    f["positive_interaction_5pct"]=f.interaction>=np.log(1.05)
    f["negative_interaction_5pct"]=f.interaction<=-np.log(1.05)
    print(f.groupby(["cohort","cross_arm"]).agg(n=("case","size"),net_median=("net_gain","median"),
           interaction_median=("interaction","median"),positive=("positive_interaction_5pct","mean"),
           negative=("negative_interaction_5pct","mean")).round(5).to_string(),flush=True)


def witnesses():
    cases={"GH06":("s120020","s122000"),"GH12":("s002110","s000112")}
    kind="arm_factorial"
    jobs=[]
    for n,h in product(cases,MASKS):
        f=first_table().loc[n,"first"]
        states={REF,f}
        for leaf in cases[n]:
            states.update([leaf,*corners(f,leaf)[:2]])
        jobs.append((n,h,4,sorted(states),kind))
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(calc,jobs))
    rows=[]
    for n,h in product(cases,MASKS):
        archive=pd.read_csv(path(f"{n}_{h}_4x_{kind}")).set_index("state")
        f=first_table().loc[n,"first"]
        rows.extend(record(n,h,f,s,archive,archive) for s in cases[n])
    out=pd.DataFrame(rows)
    out.to_csv(path("arm_factorial_witness_4x"),index=False)
    print(out[["case","h","mid_a","mid_b","terminal","cross_arm","gain_a","gain_b","net_gain",
               "interaction","all_corners_feasible"]].round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    audit()
    witnesses()
