"""Score frozen policies with the complete-interface equilibrium reconstruction."""
import numpy as np
import pandas as pd

from buckling_interface_service import TEST, ROOT, path


def score():
    old=pd.read_csv(path("audit_4x"))
    raw=pd.concat([pd.read_csv(path(f"{n}_4x_projected_final")) for n in TEST],ignore_index=True)
    requested=pd.read_csv(path("joint_final_selection"))
    available=raw[["case","state"]]
    assert len(raw)==len(requested)==66 and not available.duplicated().any()
    assert set(map(tuple,requested.to_numpy()))==set(map(tuple,available.to_numpy()))
    assert raw[["capacity","capacity125","bulk","limit"]].gt(0.).all().all()
    check=available.merge(old[["case","state"]].drop_duplicates(),on=["case","state"])
    assert len(check)==len(old[["case","state"]].drop_duplicates())
    roots=raw[raw.state.eq(ROOT)].set_index("case")
    rows=[]
    for r in old.itertuples(index=False):
        name=r.case
        row=raw[(raw.case.eq(name))&(raw.state.eq(r.state))].iloc[0]
        column="capacity" if r.allowance==1. else "capacity125"
        ratio=float(row[column]/roots.loc[name,column])
        rows.append(dict(case=name,phase=r.phase,geometry=r.geometry,policy=r.policy,
                         allowance=r.allowance,state=r.state,edge_gain=r.gain,
                         equilibrium_ratio=ratio,gain=max(0.,ratio-1.) if r.eligible else 0.,
                         edge_consistency=row.max_equilibrium_residual))
    d=pd.DataFrame(rows)
    d.to_csv(path("audit_projected_4x"),index=False)
    print(d.groupby(["allowance","policy"])[["edge_gain","gain"]].mean().mul(100.).round(5).to_string())
    out=[]
    rng=np.random.default_rng(419)
    for allowance,q in d.groupby("allowance"):
        for phase in ("both","Shore95","Shore70"):
            z=q if phase=="both" else q[q.phase.eq(phase)]
            w=z.pivot_table(index="geometry",columns="policy",values="gain")
            for policy in ("learn_return","guarded_return","learn_full"):
                for baseline in ("bond_two","bulk_only","learn_immediate"):
                    diff=(w[policy]-w[baseline]).to_numpy()*100.
                    a,b=np.quantile(rng.choice(diff,(20000,len(diff))).mean(axis=1),[.025,.975])
                    out.append(dict(allowance=allowance,phase=phase,policy=policy,baseline=baseline,
                                    mean_pp=diff.mean(),low=a,high=b,wins=sum(diff>1.e-7),
                                    losses=sum(diff<-1.e-7)))
    e=pd.DataFrame(out)
    e.to_csv(path("paired_projected_4x"),index=False)
    print(e[(e.phase.eq("both"))&e.policy.eq("learn_return")].round(5).to_string(index=False))
    print("equilibrium reconstruction max relative residual",raw.max_equilibrium_residual.max())


def witnesses():
    witness=pd.read_csv(path("witness"))
    out=[]
    for n,y in witness.groupby("case"):
        for d in (2,4):
            regular=pd.read_csv(path(f"{n}_{d}x"))
            points=pd.read_csv(path(f"{n}_{d}x_nodal"))
            projected=pd.read_csv(path(f"{n}_{d}x"+("_projected" if d==2 else "_projected_final")))
            for mode,raw,column,b in (("bulk",regular,"service_load","service_load"),
                                      ("faces",regular,"capacity_1_1","service_load"),
                                      ("interior_nodes",points,"capacity","bulk"),
                                      ("projected_faces",projected,"capacity","bulk")):
                z=raw.set_index("state")
                for s in y.state:
                    out.append(dict(case=n,division=d,state=s,estimator=mode,
                                    load=z.loc[s,column],gain_pp=100*(z.loc[s,column]/z.loc[ROOT,column]-1.),
                                    original=z.loc[s,b]))
    rows=pd.DataFrame(out)
    rows.to_csv(path("witness_estimators"),index=False)
    print(rows[rows.state.ne(ROOT)].pivot_table(index=["case","division","state"],columns="estimator",
                                              values="gain_pp").round(5).to_string())


if __name__=="__main__":
    score()
    witnesses()
