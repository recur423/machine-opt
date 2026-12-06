"""Factorial modulus and Poisson-ratio sweep on the K06 material reversal."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from buckling_bellman_cohort import TEST
from buckling_single_rail import case_rows, decode


ROOT = Path("results")
LAYOUTS = ("s000000", "s000222", "s020022")
MODULI = (5.02, 7., 10., 14., 20., 28., 38., 46.)
POISSON = (.440, .480)
SCENARIOS = (0, 1)
KEY = ["scenario", "soft_poisson", "soft_modulus"]
CAP = 1.05


def path(tag):
    return ROOT / f"buckling_phase_factorial_K06_{tag}.csv"


def pair(data):
    saved = []
    for key, block in data.groupby(KEY):
        list_of_rows = block.set_index("state")
        a,b = (list_of_rows.loc[z] for z in LAYOUTS[1:])
        saved.append(dict(zip(KEY,key), delta_pp=100*(b.critical_ratio-a.critical_ratio),
                          ratio_reference=a.critical_ratio, ratio_alternative=b.critical_ratio,
                          compliance_reference=a.compliance_ratio, compliance_alternative=b.compliance_ratio,
                          feasible=max(a.compliance_ratio,b.compliance_ratio)<=CAP,
                          mode_gap_reference=a.mode2/a.mode1-1., mode_gap_alternative=b.mode2/b.mode1-1.,
                          mode1_upper_share_reference=a.mode1_upper_share,
                          mode1_upper_share_alternative=b.mode1_upper_share))
    return pd.DataFrame(saved)


def solve(scale, scenario, nu):
    prototype, alternate = TEST["K06a"]
    case = prototype if scenario==0 else replace(prototype, bias=alternate)
    if scale == 2:
        values = MODULI
    else:
        pool = pd.read_csv(path("8x_selection"))
        values = pool[pool.scenario.eq(scenario) & pool.soft_poisson.eq(nu)].soft_modulus
    states = tuple(map(decode,LAYOUTS))
    result = []
    for modulus in values:
        materials = ((2085., .340), (float(modulus), nu))
        result.extend(dict(r, scenario=scenario, soft_modulus=modulus, soft_poisson=nu)
                      for r in case_rows(case,scale,states,phase=materials))
        print(scale, scenario, nu, modulus, flush=True)
    pd.DataFrame(result).to_csv(path(f"{scale}x_load{scenario}_{nu:.3f}"),index=False)


def combined(scale):
    raw = pd.concat([pd.read_csv(path(f"{scale}x_load{j}_{nu:.3f}"))
                     for j in SCENARIOS for nu in POISSON],ignore_index=True)
    assert raw.groupby(KEY).size().eq(3).all()
    assert raw.hard_cells.nunique()==1
    assert raw.force_residual.lt(1e-7).all() and raw.eigen_residual.lt(1e-6).all()
    raw.to_csv(path(f"{scale}x_raw"),index=False)
    p = pair(raw)
    p.to_csv(path(f"{scale}x_pairs"),index=False)
    return p


def selection():
    medium=combined(2)
    assert len(medium)==32
    chosen=[]
    for key,t in medium.groupby(KEY[:-1]):
        values=t.sort_values("soft_modulus")
        e=values.soft_modulus.to_numpy()
        diff=values.delta_pp.to_numpy()
        required={e[0],e[-1]}
        for i in range(len(e)-1):
            if diff[i]*diff[i+1] <= 0:
                required.update([e[i],e[i+1]])
        chosen.extend(dict(zip(KEY,(*key,modulus))) for modulus in sorted(required))
    table = pd.DataFrame(chosen)
    table.to_csv(path("8x_selection"),index=False)
    print("fine layout solves",len(table)*3)
    print(medium.round(5).to_string(index=False))


def summarize():
    fine = combined(8)
    observed = fine[KEY].merge(pd.read_csv(path("8x_selection")),on=KEY,validate="one_to_one")
    assert len(fine)==len(observed)
    endpoints=fine[fine.soft_modulus.isin([MODULI[0],MODULI[-1]])].pivot(
        index=KEY[:-1],columns="soft_modulus",values="delta_pp")
    print(fine.round(5).to_string(index=False))
    print("fixed Poisson endpoint contrasts")
    print(endpoints.round(5).to_string())
    print("material design feasibility at the fine grid",int(fine.feasible.sum()),len(fine))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices=("solve","selection","summarize"))
    cli.add_argument("--division",type=int,choices=(2,8))
    cli.add_argument("--scenario",type=int,choices=SCENARIOS)
    cli.add_argument("--poisson",type=float,choices=POISSON)
    args=cli.parse_args()
    if args.stage=="solve":
        solve(args.division,args.scenario,args.poisson)
    else:
        {"selection":selection,"summarize":summarize}[args.stage]()

