"""Correct the archived X policy fits while keeping every old result intact."""
from itertools import product

import joblib
import numpy as np
import pandas as pd

from buckling_consistent_service import TEST, ResponseTape, path as archive
from buckling_interface_policy import ALLOWANCE, FIRST, GEOMETRY
from buckling_joint_estimator_policy import ROOT, normalized_bank, raw_data
from buckling_joint_prospective import CAPS, CONTROLS, first_choices, path
from buckling_single_rail import decode, encode, level


def raw(n,d):
    return raw_data(n,d,extra=("_joint_abl","_corrected"))


def frozen():
    joint,end,legacy,old_end=joblib.load(path("weights").with_suffix(".joblib"))
    rows=[]
    for n,eta in product(TEST,CAPS):
        k=ALLOWANCE.index(eta)
        b=normalized_bank(n,1,k,raw(n,1))
        choices=first_choices(b,joint,legacy)
        for p,i,last,old in CONTROLS:
            a=FIRST[choices[i]]
            terminal=(old_end if old else end) if last else None
            s=b.successor(a,model=terminal)
            rows.extend(dict(case=n,geometry=n[:-1],phase=b.phase,allowance=eta,policy=p,
                             step=j,state=encode(q)) for j,q in enumerate((decode(ROOT),a,s)))
    results=pd.DataFrame(rows)
    results.to_csv(path("X_corrected_paths"),index=False)
    return results


def evaluate(plans,d):
    out=[]
    added=[]
    for n,entries in plans.groupby("case"):
        records=raw(n,d)
        missing=sorted(set(entries.state)-set(records.state))
        if missing:
            tape=ResponseTape(TEST[n],d)
            tape.observe(ROOT)
            for s in missing:
                tape.observe(s)
            pd.DataFrame(tape.observed.values()).to_csv(archive(f"{n}_{d}x_corrected"),index=False)
            records=raw(n,d)
        added.extend(dict(case=n,state=s,division=d) for s in missing)
        lookup=records.set_index("state")
        for key,g in entries.groupby(GEOMETRY):
            k=ALLOWANCE.index(key[3])
            b=normalized_bank(n,d,k,records)
            s=max(map(decode,g.state),key=lambda q:(b.truth(q),-level(q)))
            result=dict(zip(GEOMETRY,key),state=encode(s),gain=b.truth(s))
            if d==4:
                column=f"capacity_1_{k}_linear_edge"
                alt=lookup.loc[encode(s),column]/lookup.loc[ROOT,column]
                result["gain3"]=max(0.,min(result["gain"],alt-1.))
            out.append(result)
    result=pd.DataFrame(out)
    result.to_csv(path(f"X_corrected_selected_{d}x"),index=False)
    pd.DataFrame(added,columns=["case","state","division"]).to_csv(
        path(f"X_corrected_new_{d}x"),index=False)
    print("X",d,"new layouts",len(added),flush=True)
    return result


if __name__=="__main__":
    d=evaluate(evaluate(frozen(),2),4)
    oracles=pd.read_csv(archive("joint_final_4x")).set_index(GEOMETRY)
    historic=d[d.policy.eq("legacy_full")].assign(policy="learn_full").set_index(GEOMETRY)
    np.testing.assert_allclose(historic.gain,oracles.loc[historic.index,"gain"],rtol=1.e-10)
    np.testing.assert_allclose(historic.gain3,oracles.loc[historic.index,"gain_3"],rtol=1.e-10)
    tab=[]
    rng=np.random.default_rng(419)
    for eta,g in d.groupby("allowance"):
        for score in ("gain","gain3"):
            w=g.pivot_table(index="geometry",columns="policy",values=score)
            for challenger,baseline in (("learn_full","bond_two"),
                                         ("learn_full","legacy_full"),
                                         ("learn_full","immediate_first_learn_last"),
                                         ("legacy_full","bond_two")):
                t=100.*(w[challenger]-w[baseline]).to_numpy()
                lo,hi=np.quantile(rng.choice(t,(20000,len(t))).mean(axis=1),[.025,.975])
                tab.append(dict(allowance=eta,score=score,policy=challenger,baseline=baseline,
                                mean_pp=t.mean(),low=lo,high=hi,wins=sum(t>1.e-7),
                                losses=sum(t<-1.e-7)))
    result=pd.DataFrame(tab)
    result.to_csv(path("X_corrected_paired_4x"),index=False)
    print(result.round(5).to_string(index=False),flush=True)