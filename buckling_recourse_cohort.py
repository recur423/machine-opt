"""Frozen case split for direct two-load asymmetric twin-arm verification."""
import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd

from buckling_single_rail import Case, case_rows, decode, states
from credit_control import save_rows


def record(name, phase, length, link, width, bias0, bias1, reserve, x0, x1, material):
    return Case(name,phase,length,link,width,bias0,material,reserve,x0,x1),bias1


# Each test length is absent from training. Each case has independently solved loads.
GROUPS = {case.name:(case,bias) for case,bias in (
    record("D01","train",27,.31,2,.063,-.027,.27,.55,.11,"Shore95"),
    record("D02","train",27,.62,4,.034,-.083,.68,.18,.66,"Shore70"),
    record("D03","train",27,.44,1,.079,-.049,.39,.79,.29,"Shore95"),
    record("D04","train",33,.26,3,.056,-.074,.64,.13,.52,"Shore95"),
    record("D05","train",33,.48,5,.092,-.051,.47,.54,.36,"Shore70"),
    record("D06","train",33,.67,2,.022,-.067,.32,.72,.17,"Shore70"),
    record("D07","train",39,.34,3,.085,-.038,.60,.38,.74,"Shore70"),
    record("D08","train",39,.53,4,.073,-.020,.73,.47,.22,"Shore95"),
    record("D09","train",39,.71,0,.041,-.088,.35,.26,.57,"Shore70"),
    record("D10","train",45,.30,2,.064,-.086,.57,.76,.43,"Shore95"),
    record("D11","train",45,.57,5,.029,-.062,.44,.34,.12,"Shore70"),
    record("D12","train",45,.69,3,.099,-.046,.62,.22,.78,"Shore95"),
    record("V01","external",24,.47,2,.038,-.071,.67,.15,.65,"Shore95"),
    record("V02","external",30,.36,4,.084,-.041,.31,.61,.22,"Shore70"),
    record("V03","external",30,.73,3,.055,-.057,.56,.41,.81,"Shore95"),
    record("V04","external",36,.58,5,.078,-.035,.43,.78,.24,"Shore70"),
    record("V05","external",36,.29,1,.042,-.077,.63,.18,.57,"Shore95"),
    record("V06","external",42,.41,2,.094,-.059,.36,.63,.37,"Shore70"),
    record("V07","external",42,.61,3,.031,-.086,.70,.33,.72,"Shore95"),
    record("V08","external",48,.49,0,.064,-.043,.46,.53,.19,"Shore70"),
)}


def file(root, name, division, scenario, tag=""):
    return root/f"buckling_recourse_cohort_{division}x_{name}_load{scenario}{tag}.csv"


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--division",type=int,choices=(1,2,4,8),required=True)
    p.add_argument("--cases",required=True)
    p.add_argument("--selection",type=Path)
    args=p.parse_args()
    root=Path("results")
    dataframe=pd.read_csv(args.selection) if args.selection else None
    names=[name for name,(case,_) in GROUPS.items() if case.split==args.cases] or args.cases.split(",")
    for name in names:
        case,bias=GROUPS[name]
        for j,c in enumerate((case,replace(case,bias=bias))):
            chosen=list(states()) if dataframe is None else [
                decode(s) for s in dataframe[(dataframe.case==name)&(dataframe.scenario==j)].state
            ]
            assert chosen, (name,j)
            path=file(root,name,args.division,j,"_frozen" if dataframe is not None else "")
            records=[dict(x,scenario=j) for x in case_rows(c,args.division,chosen)]
            save_rows(path,records)
            print(name,j,args.division,len(records),flush=True)


if __name__ == "__main__":
    main()

