"""Out-of-stream topology comparisons and mesh convergence of rank reversals."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from batch import LocalBounds, designs, select
from pilot import Mesh


CASES = {"cantilever": ((.32,.1),(.57,-.13),(.78,.16)),
         "mbb": ((.12,.08),(.21,-.16),(.32,.13)),
         "bracket": ((.65,.11),(.76,-.17),(.86,.12))}
STARTS = ((1.30,.12,None),(1.60,.11,107),(1.80,.12,101),
          (2.15,.13,103),(2.45,.14,105))
MODES = (("all",0.),("coarse",0.),("global",0.),("primal",0.),("patch",0.),
         ("lazy-global",0.),("lazy-primal",0.),
         ("lazy-primal",.001),("lazy-primal",.005),("lazy-primal",.01))


def experiment(output, factor, expanded):
    rows = []
    examples = []
    for family, locations in CASES.items():
        for case, load in enumerate(locations if expanded else locations[1:2],start=0 if expanded else 1):
            nx,ny = (26,14) if family!="bracket" else (22,18)
            coarse,fine = Mesh(nx,ny,family,load),Mesh(nx,ny,family,load,factor)
            bounds = LocalBounds(fine)
            for con in (10,100,1000) if expanded else (10,1000):
                coarse_time = perf_counter()
                trajectories = [designs(coarse,factor,fine,con,"binary",60,12,radius,move,seed)
                                for radius,move,seed in STARTS]
                candidates = [dict(trajectories[2][0],i=0)]
                for stage in range(1,6):
                    for t,traj in enumerate(trajectories):
                        candidates.append(dict(traj[stage],i=(stage-1)*5+t+1))
                coarse_time = perf_counter()-coarse_time
                truth = [fine.solve(c["e"])[0] for c in candidates]
                all_c = np.array([c["c"] for c in candidates])
                for i in range(1,len(candidates),5):
                    group=range(i,i+5)
                    ci = min(group,key=lambda n:all_c[n])
                    fi = min(group,key=lambda n:truth[n])
                    if ci != fi and all_c[fi] > all_c[ci]*(1+1e-6) and truth[ci] > truth[fi]*(1+1e-6):
                        examples.append(dict(factor=factor,family=family,case=case,contrast=con,
                                             coarse_winner=ci,fine_winner=fi,
                                             coarse_gap=all_c[fi]/all_c[ci]-1,
                                             fine_gap=truth[ci]/truth[fi]-1))
                configuration = dict(factor=factor,family=family,case=case,contrast=con,
                                     coarse_s=coarse_time)
                for mode,tolerance in MODES:
                    result = select(candidates,fine,bounds,mode,5,tolerance)
                    regret = result["final"]/min(truth)-1
                    if mode!="coarse":
                        assert regret <= tolerance+1e-8,(configuration,result,regret)
                    rows.append(dict(**configuration,**result,tolerance=tolerance,regret=regret))
                print(f"{factor} {family} {case} {con} coarse regret={rows[-9]['regret']:.5f}",
                      [r["fine_calls"] for r in rows[-len(MODES):]],flush=True)
    output.mkdir(exist_ok=True,parents=True)
    for prefix,data in (("multistart",rows),("reversals",examples)):
        if data:
            with (output/f"{prefix}_{factor}.csv").open("w",newline="") as f:
                writer = csv.DictWriter(f,fieldnames=data[0])
                writer.writeheader()
                writer.writerows(data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path("results"))
    p.add_argument("--factor",type=int,choices=(2,4),default=2)
    p.add_argument("--expanded",action="store_true")
    arg=p.parse_args()
    experiment(arg.output,arg.factor,arg.expanded)

