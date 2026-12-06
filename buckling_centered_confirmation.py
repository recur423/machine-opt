"""Pre-set independent confirmation cases for centered action values."""
import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd

from buckling_recourse_cohort import file, record
from buckling_single_rail import case_rows, decode, states
from credit_control import save_rows


def varied(spec,lower,upper):
    c,b=record(*spec)
    return replace(c,lower_height=lower,upper_height=upper),b


TEST={c.name:(c,b) for c,b in (
    record("H01","external",21,.42,2,.062,-.031,.32,.15,.63,"Shore70"),
    record("H02","external",24,.63,3,.051,-.079,.68,.33,.73,"Shore95"),
    record("H03","external",30,.28,1,.092,-.040,.43,.67,.29,"Shore95"),
    record("H04","external",36,.55,4,.057,-.066,.74,.24,.45,"Shore70"),
    record("H05","external",42,.68,2,.088,-.026,.36,.55,.16,"Shore95"),
    record("H06","external",48,.30,0,.046,-.072,.59,.36,.61,"Shore70"),
    record("H07","external",51,.57,5,.031,-.093,.28,.22,.72,"Shore70"),
    record("H08","external",54,.41,3,.073,-.049,.66,.76,.33,"Shore95"),
    varied(("J01","external",21,.40,2,.071,-.037,.42,.46,.20,"Shore95"),7,6),
    varied(("J02","external",24,.65,3,.036,-.080,.63,.69,.34,"Shore70"),6,8),
    varied(("J03","external",30,.36,4,.058,-.045,.71,.31,.65,"Shore95"),8,6),
    varied(("J04","external",36,.57,2,.083,-.039,.37,.24,.54,"Shore70"),6,7),
    varied(("J05","external",42,.71,1,.042,-.074,.55,.32,.71,"Shore70"),7,6),
    varied(("J06","external",48,.35,3,.085,-.043,.30,.47,.24,"Shore95"),8,6),
    varied(("J07","external",51,.60,4,.027,-.092,.58,.76,.41,"Shore95"),6,7),
    varied(("J08","external",54,.43,0,.070,-.045,.69,.18,.64,"Shore70"),6,8),
)}


def stratum(name):
    return "equal" if name.startswith("H") else "unequal"


def main(*, cases=TEST, grouping=stratum):
    cli=argparse.ArgumentParser()
    cli.add_argument("--cases",required=True)
    cli.add_argument("--division",type=int,choices=(1,2,4,8),required=True)
    cli.add_argument("--selection",type=Path)
    cli.add_argument("--tag", default="centered_test", choices=("centered_test", "centered_witness", "bellman_test", "bellman_cross", "bellman_witness", "branch_test", "branch_extra", "branch_confirmation", "material_reveal"))
    args=cli.parse_args()
    p=Path("results")
    selection=pd.read_csv(args.selection) if args.selection else None
    for name in args.cases.split(","):
        case,bias=cases[name]
        for j,c in enumerate((case,replace(case,bias=bias))):
            chosen=list(states()) if selection is None else [
                decode(x) for x in selection[(selection.case==name)&(selection.scenario==j)].state
            ]
            assert chosen
            rows=[dict(r,scenario=j,stratum=grouping(name)) for r in case_rows(c,args.division,chosen)]
            tag=f"_{args.tag}" if selection is not None else ""
            save_rows(file(p,name,args.division,j,tag),rows)
            print(name,j,args.division,len(rows),flush=True)


if __name__=="__main__":
    main()

