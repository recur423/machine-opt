"""Evaluate frozen two-step X endpoints under a second soft-phase tangent scale."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from buckling_consistent_service import ResponseTape, TEST
from buckling_interface_policy import ALLOWANCE, CAP
from buckling_joint_estimator_policy import ROOT
from buckling_joint_prospective import path
from credit_control import MATERIALS_FRESH


ALPHA=(.5,1./20,11./1050,19./7000,519./673750)
LOCK=3.8079
MU=1.30639
C10,C01,C20,C11,C02=-133.408,147.161,145.6603,-466.481,432.4102
E_ORIG={tag:MATERIALS_FRESH[f"VeroWhite–{tag}"][1][0] for tag in ("Shore95","Shore70")}
E_TANGENT={"Shore95":6.*(C10+C01),"Shore70":3.*MU}
METHODS=("bond_two","learn_full","immediate_first_learn_last")


def chain_derivative(i1):
    return sum(i*a*LOCK**(2-2*i)*i1**(i-1) for i,a in enumerate(ALPHA,1))


def coupon():
    rows=[]
    for stretch in (.95,.99,.999999,1.,1.000001,1.01,1.05):
        i1=stretch**2+2./stretch-3.
        i2=2.*stretch+stretch**-2-3.
        t70=MU*(stretch-stretch**-2)*chain_derivative(i1+3.)/chain_derivative(3.)
        t95=2.*((stretch-stretch**-2)*(C10+C11*i2+2.*C20*i1)
                 +(1.-stretch**-3)*(C01+C11*i1+2.*C02*i2))
        for tag,t in (("Shore95",t95),("Shore70",t70)):
            e=stretch-1.
            rows.append(dict(phase=tag,engineering_strain=e,engineering_stress_mpa=t,
                             secant_mpa=t/e if e else E_TANGENT[tag],
                             original_young_mpa=E_ORIG[tag],
                             derivative_from_fit_mpa=E_TANGENT[tag],
                             slope_ratio=E_TANGENT[tag]/E_ORIG[tag]))
    y=pd.DataFrame(rows)
    check=y[np.isclose(abs(y.engineering_strain),1.e-6)]
    for tag,g in check.groupby("phase"):
        ordered=g.sort_values("engineering_strain")
        central=np.diff(ordered.engineering_stress_mpa)[0]/np.diff(ordered.engineering_strain)[0]
        np.testing.assert_allclose(central,E_TANGENT[tag],rtol=1.e-8)
    y.to_csv(path("material_tangent_coupons"),index=False)


def evaluate(pair):
    n,group=pair
    case=TEST[n]
    factor=E_TANGENT[case.tag]/E_ORIG[case.tag]
    tape=ResponseTape(case,2,soft_factor=factor)
    states=sorted(set(group.state)|{ROOT},key=lambda s:(s!=ROOT,s))
    for s in states:
        tape.observe(s)
    raw=pd.DataFrame(tape.observed.values()).assign(soft_factor=factor)
    raw.to_csv(path(f"{n}_alternative_tangent_2x"),index=False)
    return raw


def main():
    coupon()
    p=pd.read_csv(path("X_corrected_selected_2x"))
    p=p[p.allowance.eq(1.25)&p.policy.isin(METHODS)]
    pairs=list(p.groupby("case"))
    with ProcessPoolExecutor(max_workers=3) as pool:
        raw=pd.concat(pool.map(evaluate,pairs),ignore_index=True)
    raw.to_csv(path("X_alternative_tangent_observed_2x"),index=False)
    rows=[]
    col=f"capacity_1_{ALLOWANCE.index(1.25)}"
    for n,g in p.groupby("case"):
        w=raw[raw.case.eq(n)].set_index("state")
        root=w.loc[ROOT]
        for z in g.itertuples(index=False):
            x=w.loc[z.state]
            c=x.initial_c/root.initial_c
            vals=[x[col+s]/root[col+s] for s in ("","_face")]
            gain=max(0.,min(vals)-1.) if c<=CAP*(1.+1.e-9) else 0.
            rows.append(dict(case=n,geometry=z.geometry,phase=z.phase,policy=z.policy,state=z.state,
                             original_gain=z.gain,tangent_gain=gain,compliance_ratio=c,
                             eligible=c<=CAP*(1.+1.e-9),governing=x.governing,
                             soft_factor=x.soft_factor))
    out=pd.DataFrame(rows)
    out.to_csv(path("X_alternative_tangent_frozen_2x"),index=False)
    print("alternative tangent layouts",len(raw),"policies",len(out),flush=True)
    print(out.groupby(["phase","policy"])[["original_gain","tangent_gain"]].mean().mul(100.),
          flush=True)


if __name__=="__main__":
    main()