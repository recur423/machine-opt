"""Freeze a new geometry cohort for the budgeted two-move layout policies."""
import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd

from buckling_recourse_cohort import file, record
from buckling_single_rail import case_rows, decode, states
from credit_control import save_rows


TEST = {c.name:(c,b) for c,b in (
    record("Q01","external",21,.61,3,.038,-.084,.54,.66,.14,"Shore95"),
    record("Q02","external",24,.32,2,.064,-.038,.34,.63,.25,"Shore70"),
    record("Q03","external",30,.50,4,.082,-.028,.62,.26,.51,"Shore95"),
    record("Q04","external",36,.71,2,.025,-.077,.71,.40,.76,"Shore70"),
    record("Q05","external",42,.33,4,.066,-.042,.31,.72,.44,"Shore95"),
    record("Q06","external",48,.56,3,.089,-.056,.38,.47,.18,"Shore70"),
    record("Q07","external",51,.38,1,.058,-.073,.59,.19,.66,"Shore95"),
    record("Q08","external",54,.68,4,.043,-.034,.67,.33,.78,"Shore70"),
)}


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--cases",required=True)
    cli.add_argument("--division",type=int,choices=(1,2,4,8),required=True)
    cli.add_argument("--selection",type=Path)
    cli.add_argument("--tag",choices=("budget","centered"),default="budget")
    args=cli.parse_args()
    base=Path("results")
    table=pd.read_csv(args.selection) if args.selection else None
    for name in args.cases.split(","):
        c,b=TEST[name]
        for j,variant in enumerate((c,replace(c,bias=b))):
            selected=[decode(s) for s in table[(table.case==name)&(table.scenario==j)].state] if table is not None else list(states())
            if not selected and args.tag=="centered":
                continue
            assert selected,(name,j)
            rows=[dict(r,scenario=j) for r in case_rows(variant,args.division,selected)]
            save_rows(file(base,name,args.division,j,f"_{args.tag}" if table is not None else ""),rows)
            print(name,j,args.division,len(rows),flush=True)


if __name__=="__main__":
    main()



