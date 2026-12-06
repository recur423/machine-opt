"""Direct two-load finite-element pilot with asymmetric initial hard reinforcement."""
import argparse
from dataclasses import replace
import pandas as pd
from pathlib import Path

from buckling_single_rail import Case, CAP, case_rows, decode, states
from credit_control import save_rows


TRIALS = {
    "A01": (Case("A01","pilot",33,.46,3,.070,"Shore95",.70,.14,.60),-.045),
    "A02": (Case("A02","pilot",39,.56,2,.045,"Shore70",.28,.52,.15),-.060),
    "A03": (Case("A03","pilot",36,.33,4,.080,"Shore95",.42,.45,.75),-.010),
    "A04": (Case("A04","pilot",42,.68,2,.075,"Shore70",.60,.35,.60),-.055),
}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--cases",required=True)
    p.add_argument("--division",type=int,choices=(1,2,4),required=True)
    p.add_argument("--selection",type=Path)
    args=p.parse_args()
    selected=pd.read_csv(args.selection) if args.selection else None
    base=Path("results")
    every=list(states())
    for name in args.cases.split(","):
        c,negative=TRIALS[name]
        for scenario,variant in enumerate((c,replace(c,bias=negative))):
            chosen=every if selected is None else [
                decode(v) for v in selected[(selected.case==name)&(selected.scenario==scenario)].state
            ]
            assert chosen
            rows=[dict(r,scenario=scenario) for r in case_rows(variant,args.division,chosen)]
            tag="_selected" if selected is not None else ""
            save_rows(base/f"buckling_asymmetric_rail_{args.division}x_{name}_load{scenario}{tag}.csv",rows)
            print(name,"scenario",scenario,"rows",len(rows),"best",round(max(
                r["critical_ratio"] for r in rows if r["compliance_ratio"]<=CAP
            ),6),flush=True)


if __name__=="__main__":
    main()


