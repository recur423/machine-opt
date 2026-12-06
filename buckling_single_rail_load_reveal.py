"""Exact decision-timing bounds for two mirrored compressive loading scenarios."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from buckling_single_rail import CASES, ZERO, case_rows, children, encode
from buckling_single_rail_policy import Bank, CAPS, backup, utility


def reflect(s):
    return s[3:]+s[:3]


def report(bank):
    y=bank.truth
    scenario=(y,{s:y[reflect(s)] for s in y})
    direct=list(case_rows(replace(bank.case,bias=-bank.case.bias),2,
                          (ZERO,(0,0,0,2,2,2),(2,0,0,0,0,1))))
    for r in direct:
        mirrored=scenario[1][tuple(map(int,r["state"][1:]))]
        np.testing.assert_allclose((r["critical_ratio"],r["compliance_ratio"]),
                                   (mirrored.critical_ratio,mirrored.compliance_ratio),
                                   rtol=5e-7,atol=5e-8)
    for cap in CAPS:
        rewards=[{s:utility(rows[s],cap) for s in rows} for rows in scenario]
        horizon=[backup(rows,cap) for rows in scenario]
        a,b=rewards
        p,q=horizon
        def agree(s):
            return (a[s]+b[s])/2
        def after1(s):
            return (p[s]+q[s])/2
        def after2(s,t):
            return (max(a[s],p[t])+max(b[s],q[t]))/2
        def after3(s,t,u):
            return (max(a[s],a[t],a[u])+max(b[s],b[t],b[u]))/2
        pairs=[(s,t) for s in children(ZERO) for t in children(s)]
        triples=[(s,t,u) for s,t in pairs for u in children(t)]
        static=max(y,key=agree)
        wait1=max(children(ZERO),key=after1)
        wait2=max(pairs,key=lambda v:after2(*v))
        wait3=max(triples,key=lambda v:after3(*v))
        v1,v2,v3=after1(wait1),after2(*wait2),after3(*wait3)
        v0=(p[ZERO]+q[ZERO])/2
        assert v0>=v1-1e-12>=v2-2e-12>=v3-3e-12>=agree(static)-4e-12
        yield dict(case=bank.case.name,bias=bank.case.bias,cap=cap,fixed_state=encode(static),
                   fixed_gain=agree(static),reveal_at_start_gain=v0,
                   reveal_first_gain=v1,reveal_first_common=encode(wait1),
                   reveal_second_gain=v2,reveal_second_common=" ".join(map(encode,wait2)),
                   reveal_after_gain=v3,reveal_after_common=" ".join(map(encode,wait3)))


def main():
    path=Path("results")
    values=pd.DataFrame([r for c in CASES.values() if c.split=="external" and c.bias!=0.
                           for r in report(Bank(c,path))])
    values.to_csv(path/"buckling_single_rail_load_reveal.csv",index=False)
    cols=["fixed_gain","reveal_after_gain","reveal_second_gain","reveal_first_gain","reveal_at_start_gain"]
    print(values.groupby("cap")[cols].mean().round(6).to_string())


if __name__=="__main__":
    main()

