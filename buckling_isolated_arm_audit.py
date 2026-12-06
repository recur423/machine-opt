"""Check whether independently loaded arm modes predict a connected fork's limit."""
from pathlib import Path

import numpy as np
import pandas as pd

from buckling_q4 import Buckling
from buckling_redistribution import ARM, NX, connected_at_root, root_layout, swaps
from credit_control import MATERIALS_FRESH


def isolate(phase, division, trials):
    beam = Buckling(NX,ARM,division,phase)
    force = beam.force()
    table = {}
    for name,z in trials.items():
        values=[]
        for region in (z[:ARM],z[-ARM:]):
            design = region.ravel()
            key = np.packbits(design).tobytes()
            if key not in table:
                modes,c,*_ = beam.solve(design,force,modes=2)
                table[key] = (modes[0],c)
            values.append(table[key])
        yield name, *values


def group_best(d, max_c):
    ok = d[d.approx_ratio_c<=max_c+1e-8]
    return ok.sort_values(["approx_ratio_lam","approx_ratio_c","trial"],
                          ascending=[False,True,True]).iloc[0]


def main():
    p=Path("results")
    all_rows = []
    for stock in ("outer","middle"):
        z,_ = root_layout(connected_at_root,stock=="middle")
        archive = "buckling_free_tip_arms" + ("_middle_stock" if stock=="middle" else "")
        d = pd.read_csv(p/f"{archive}.csv")
        trials = swaps(z,stock=="middle")
        for (material,division),g in d[d.division.isin((2,4))].groupby(["material","division"]):
            local = pd.DataFrame([(n,*a,*b) for n,a,b in isolate(MATERIALS_FRESH[material],division,trials)],
                                 columns=["trial","lower","lower_c","upper","upper_c"])
            y=g.merge(local,on="trial",validate="many_to_one")
            lower=y.lower/(.5-y.offset)
            upper=y.upper/(.5+y.offset)
            y["isolated_mode1"] = np.minimum(lower,upper)
            y["isolated_mode2"] = np.maximum(lower,upper)
            y["isolated_c"] = y.lower_c * (.5-y.offset)**2 + y.upper_c * (.5+y.offset)**2
            y["isolated_upper"] = upper<lower
            y["error1"] = y.isolated_mode1/y.mode1-1.
            y["loaded_stock"] = stock
            all_rows.append(y)
    f=pd.concat(all_rows,ignore_index=True)
    key=["material","loaded_stock","division","offset"]
    f.to_csv(p/"buckling_isolated_arm_audit.csv",index=False)
    print(f.groupby(["loaded_stock","division"]).error1.agg(["size","median","max","min"]).to_string())
    for (stock,division),g in f.groupby(["loaded_stock","division"]):
        distinct=g[(g.offset!=0)&((g.mode2_over_1-1)>.01)]
        agree=np.sum(distinct.isolated_upper.eq(distinct.mode1_upper_share>.5))
        print(stock,division,"distinct leading arm accuracy",agree,len(distinct))
    records=[]
    for k,group in f.groupby(key):
        initial=group[group.trial.eq("initial")].iloc[0]
        g=group.assign(approx_ratio_lam=group.isolated_mode1/initial.isolated_mode1,
                       approx_ratio_c=group.isolated_c/initial.isolated_c,
                       actual_ratio_lam=group.mode1/initial.mode1,
                       actual_ratio_c=group.compliance/initial.compliance)
        for cap in (1.,1.02,1.05):
            best=group_best(g,cap)
            feasible=g[g.actual_ratio_c<=cap+1e-8]
            oracle=feasible.loc[feasible.actual_ratio_lam.idxmax()]
            records.append(dict(zip(key,k),cap=cap,trial=best.trial,actual_lam=best.actual_ratio_lam,
                                actual_c=best.actual_ratio_c,oracle_trial=oracle.trial,
                                oracle_lam=oracle.actual_ratio_lam,oracle_c=oracle.actual_ratio_c))
    results=pd.DataFrame(records)
    results.to_csv(p/"buckling_isolated_arm_policies.csv",index=False)
    for stock in ("outer","middle"):
        print(stock,results.query("loaded_stock == @stock and division == 4 and cap == 1.02")[
            ["material","offset","trial","actual_lam","actual_c","oracle_trial","oracle_lam"]
        ].round(6).to_string(index=False))


if __name__=="__main__":
    main()

