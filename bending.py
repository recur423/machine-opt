"""Independent three-point bending cases with binary layout deduplication."""
import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from material import MATERIALS, TensorMesh, phase_matrices, generate
from reanalysis import Evaluate


STARTS = ((1.35,.11,207),(1.55,.14,211),(1.85,.12,None),
          (2.05,.10,223),(2.55,.13,227))
LOADS = ((.45,0.),(.50,0.),(.55,0.))
METHODS=(("exhaustive",0,0.),("coarse-choice",0,0.),("coarse-bound",0,0.),
         ("reference",0,0.),("warm-convergence",6,0.),
         ("pair-certificate",1,0.),("pair-certificate",3,0.),
         ("pair-certificate",6,0.),("pair-certificate",3,.005))


def best_of_groups(engine, groups, mode, cap, tol):
    incumbent=engine.exact(groups[0][0])
    for group in groups[1:]:
        choices=sorted(group,key=lambda x:x["c"])
        if mode=="coarse-choice":
            choices=choices[:1]
        for b in choices:
            threshold=incumbent["cf"]*(1+5e-7)/(1+tol)
            if mode not in ("exhaustive","coarse-choice"):
                if b["c"] > threshold:
                    engine.pruned+=1
                    continue
            if mode in ("reference","pair-certificate","warm-convergence"):
                feasible=2*incumbent["cf"]-engine.local_energy(b["e"],incumbent["g"])
                if feasible > threshold:
                    engine.pruned+=1
                    continue
            system=None
            if mode in ("warm-convergence","pair-certificate"):
                system=engine.assemble(b["e"])
                if engine.early(b,incumbent,system,mode,cap,threshold):
                    engine.pruned+=1
                    continue
            state=engine.exact(b,system)
            if state["cf"] < incumbent["cf"]:
                incumbent=state
    return incumbent


def groups_for_load(coarse,fine,grid):
    generated=[generate(coarse,fine,grid,*p) for p in STARTS]
    initial=dict(generated[2][0],i=0)
    groups=[[initial]]
    seen={np.packbits(initial["phase"]).tobytes()}
    for block in range(1,6):
        accepted=[]
        for j,trajectory in enumerate(generated):
            b=dict(trajectory[block],i=(block-1)*5+j+1)
            unique=np.packbits(b["phase"]).tobytes()
            if unique not in seen:
                accepted.append(b)
                seen.add(unique)
        groups.append(accepted)
    return groups


def main():
    rows=[]
    stages=[]
    for name,pair in MATERIALS.items():
        law=phase_matrices(pair)
        for i,load in enumerate(LOADS):
            nx,ny=28,12
            coarse=TensorMesh(nx,ny,"threepoint",load,1,law)
            fine=TensorMesh(nx,ny,"threepoint",load,4,law)
            start=perf_counter()
            groups=groups_for_load(coarse,fine,4)
            generation_s=perf_counter()-start
            candidates=[b for group in groups for b in group]
            truth={b["i"]:fine.solve(b["e"])[0] for b in candidates}
            for j,g in enumerate(groups[1:],1):
                if not g:
                    continue
                a=min(g,key=lambda b:b["c"])
                b=min(g,key=lambda b:truth[b["i"]])
                stages.append(dict(material=name,location=load[0],block=j,n=len(g),
                                   coarse_winner=a["i"],fine_winner=b["i"],
                                   regret=truth[a["i"]]/truth[b["i"]]-1.))
            times={}; stats={}
            # Rotate the execution order across repetitions to limit warm-up effects.
            for rep in range(3):
                offset=(rep*3+i)%len(METHODS)
                for params in METHODS[offset:]+METHODS[:offset]:
                    mode,cap,tol=params
                    e=Evaluate(fine)
                    start=perf_counter()
                    got=best_of_groups(e,groups,mode,cap,tol)
                    times.setdefault(params,[]).append(perf_counter()-start)
                    regret=got["cf"]/min(truth.values())-1
                    if mode!="coarse-choice":
                        assert abs(regret) <= tol+1e-8, (name,load,params,regret)
                    signed=(e.factors,e.assembled,e.cg_steps,e.pruned,got["i"],regret)
                    if params in stats:
                        assert stats[params]==signed
                    stats[params]=signed
            for params,(factor,assembled,steps,pruned,rank,regret) in stats.items():
                mode,cap,tol=params
                rows.append(dict(material=name,location=load[0],n=len(candidates),mode=mode,cap=cap,
                                 tolerance=tol,coarse_s=generation_s,eval_s=np.median(times[params]),
                                 min_eval_s=min(times[params]),max_eval_s=max(times[params]),
                                 factorizations=factor,assemblies=assembled,steps=steps,
                                 pruned=pruned,best=rank,regret=regret))
            print(name,load[0],len(candidates),"candidates:",
                  [(p[0],stats[p][0]) for p in METHODS],flush=True)
    output=Path("results")
    for name,data in (("bending_4",rows),("bending_stages",stages)):
        with (output/f"{name}.csv").open("w",encoding="utf-8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=data[0])
            writer.writeheader()
            writer.writerows(data)


if __name__=="__main__":
    main()

