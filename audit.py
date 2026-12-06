"""Audit coarse-to-fine rank reversals for distinct binary material layouts."""
import csv
from itertools import combinations
from pathlib import Path

import numpy as np

from material import MATERIALS, TensorMesh, phase_matrices
from pilot import nested
from reanalysis import GEOMETRIES, build


def ratio(a,b):
    return (a-b)/min(a,b)


def main():
    output=Path("results")
    pairs=[]; groups=[]
    for material,law in MATERIALS.items():
        for family,load in GEOMETRIES:
            nx,ny=(26,14) if family!="bracket" else (22,18)
            coarse,_,proposals=build(nx,ny,family,load,2,law)
            unique={}
            for state in proposals:
                key=np.packbits(state["phase"]).tobytes()
                unique.setdefault(key,state)
            states=list(unique.values())
            compliance={1:np.array([x["c"] for x in states])}
            for factor in (2,4,8):
                fine=TensorMesh(nx,ny,family,load,factor,phase_matrices(law))
                parents,_=nested(coarse,fine,factor)
                compliance[factor]=np.array([fine.solve(x["phase"][parents])[0] for x in states])
                assert np.min(compliance[factor]/compliance[factor//2])>1-1e-8
            group=[]
            for i,j in combinations(range(len(states)),2):
                ds={f:ratio(c[i],c[j]) for f,c in compliance.items()}
                group.append(dict(material=material,family=family,a=states[i]["i"],b=states[j]["i"],
                                  **{f"delta{f}":v for f,v in ds.items()}))
            pairs.extend(group)
            for tol in (1e-5,1e-4,1e-3,5e-3):
                def reversed(item,f):
                    a,b=item["delta1"],item[f"delta{f}"]
                    return min(abs(a),abs(b))>tol and a*b<0
                ids=[f for f in (2,4,8)]
                coarse, best=[int(np.argmin(compliance[f])) for f in (1,8)]
                groups.append(dict(material=material,family=family,tol=tol,designs=len(states),
                    pairs=len(group),**{f"reverse{f}":sum(reversed(item,f) for item in group) for f in ids},
                    persistent=sum(all(reversed(item,f) for f in ids) for item in group),
                    max_fine8_rank_reversal=max((abs(item["delta8"]) for item in group if reversed(item,8)),default=0.),
                    coarse_pick_regret8=compliance[8][coarse]/compliance[8][best]-1))
            print(material,family,len(states),"distinct designs",
                  [groups[-4][f"reverse{f}"] for f in (2,4,8)],flush=True)
    for name,items in (("ranking_audit",groups),("distinct_pairs",pairs)):
        with (output/f"{name}.csv").open("w",encoding="utf-8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=items[0])
            writer.writeheader()
            writer.writerows(items)


if __name__=="__main__":
    main()

