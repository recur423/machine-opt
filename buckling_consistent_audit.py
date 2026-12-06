"""Verify the common-tape holdout and summarize endpoint and mode sensitivity."""
import numpy as np
import pandas as pd

from buckling_consistent_service import CASES, TEST, TRAIN, path
from buckling_consistent_policy import ESTIMATORS, KEY, PROTOCOL, bank
from buckling_single_rail import ZERO, encode, decode, level
from buckling_interface_service import path as previous_path


def verify_bank():
    reports=[]
    caches={}
    for d,cases,selection in ((1,CASES,None),(2,TEST,"fine_selection"),(4,TEST,"final_selection")):
        requested=None if selection is None else pd.read_csv(path(selection))
        raw=pd.concat([pd.read_csv(path(f"{n}_{d}x")) for n in cases],ignore_index=True)
        assert not raw[["case","state"]].duplicated().any()
        assert raw.max_residual.lt(5.e-8).all() and raw.min_det.gt(0.).all()
        assert raw.groupby("case").hard_cells.nunique().eq(1).all()
        assert set(raw.case)==set(cases)
        if requested is None:
            assert raw.groupby("case").size().eq(73).all()
        else:
            assert set(map(tuple,raw[["case","state"]].to_numpy()))==set(map(tuple,requested.to_numpy()))
        required=["service_load","capacity_1_1","capacity_1_2","capacity_1_1_face","capacity_1_2_face"]
        assert raw[required].gt(0).all().all()
        for column in required[1:]:
            assert (raw[column]<=raw.service_load+1e-12).all()
        caches[d]=raw
        reports.append(dict(division=d,layouts=len(raw),cases=raw.case.nunique(),
                            residual_max=raw.max_residual.max(),
                            min_determinant=raw.min_det.min(),
                            projection_median=raw.max_equilibrium_residual.median(),
                            projection_95=raw.max_equilibrium_residual.quantile(.95),
                            projection_max=raw.max_equilibrium_residual.max(),
                            max_numerical_fence=raw.governing.eq("max_green_strain").sum(),
                            negative_rejections=raw.rejected_unstable.sum()))
    # Check the new joint evaluator against the historical face-only solver.
    for n in TRAIN:
        a=caches[1][caches[1].case.eq(n)].set_index("state").sort_index()
        b=pd.read_csv(previous_path(f"{n}_1x")).set_index("state").sort_index()
        for key in ("service_load","initial_c","capacity_1_0","capacity_1_1","capacity_1_2"):
            paired=key+"_face" if key.startswith("capacity") else key
            np.testing.assert_allclose(a[paired],b[key],rtol=1e-10,atol=1e-13)
    report=pd.DataFrame(reports)
    report.to_csv(path("verified_bank"),index=False)
    print(report.round(8).to_string(index=False))
    return caches


def mode_disagreements(bank1):
    rows=[]
    for n in TEST:
        a=bank1[bank1.case.eq(n)].set_index("state")
        root=a.loc[encode(ZERO)]
        a=a[a.initial_c<=1.05*root.initial_c]
        for j in (1,2):
            p=a[f"capacity_1_{j}"]
            f=a[f"capacity_1_{j}_face"]
            high=a.service_load
            sharp=p<high*(1.-1.e-9)
            other=f<high*(1.-1.e-9)
            u=p.idxmax()
            v=f.idxmax()
            bulk=high.idxmax()
            rows.append(dict(case=n,geometry=n[:-1],phase=root.phase,allowance=PROTOCOL[j-1],
                             eligible=len(a),face_and_proj=(sharp&other).sum(),
                             proj_only=(sharp&~other).sum(),face_only=(other&~sharp).sum(),
                             neither=(~sharp&~other).sum(),proj_best=u,face_best=v,bulk_best=bulk,
                             dropped_projected_pp=100.*(p.loc[u]-p.loc[v])/root[f"capacity_1_{j}"],
                             dropped_bulkchoice_pp=100.*(p.loc[u]-p.loc[bulk])/root[f"capacity_1_{j}"]))
    d=pd.DataFrame(rows)
    d.to_csv(path("mode_disagreements"),index=False)
    print(d.groupby("allowance")[["eligible","face_and_proj","proj_only","face_only","neither"]].sum().to_string())
    print(d.nlargest(5,"dropped_projected_pp").round(5).to_string(index=False))


def verify_policy():
    raw=pd.read_csv(path("paths"))
    for _,p in raw.groupby(KEY):
        s=[decode(k) for k in p.sort_values("step").state]
        assert len(s)==3 and s[0]==ZERO and level(s[1])==1 and level(s[2])==2
        assert all(a==0 or b==a for a,b in zip(s[1],s[2]))
    out=pd.read_csv(path("audit_4x"))
    assert len(out)==len(raw)//3*len(ESTIMATORS)
    choices=pd.read_csv(path("selected_2x"))
    selected=out[KEY+["state"]].drop_duplicates().sort_values(KEY).reset_index(drop=True)
    chosen=choices[KEY+["state"]].sort_values(KEY).reset_index(drop=True)
    pd.testing.assert_frame_equal(selected,chosen)
    assert np.isfinite(out.gain).all()
    ceilings=pd.read_csv(path("ceilings"))
    ceilings["headroom_pp"]=(ceilings.oracle_route-ceilings.physics_two_actual)*100
    print(ceilings.groupby(["training_measure","allowance"]).headroom_pp.agg(["mean","max"]).round(5))
    r=out[(out.training_measure.eq("projected"))&(out.evaluation_measure.eq("projected"))&
          (out.allowance.eq(1.25))]
    summary=r.pivot_table(index="geometry",columns="policy",values="gain")
    main=100*(summary.learn_return-summary.bond_two)
    per=r.pivot_table(index=["geometry","case","phase"],columns="policy",values="gain")
    per["difference_pp"]=100*(per.learn_return-per.bond_two)
    per.to_csv(path("primary_case_differences"))
    print("primary leave-one-out means:",
          [round(main.drop(g).mean(),5) for g in main.index])
    print(per[["learn_return","bond_two","difference_pp"]].round(5).to_string())
    print("final admissible",int(out.eligible.sum()),len(out))


def edge_sensitivity():
    frozen=pd.read_csv(path("selected_2x"))
    rows=[]
    for n,group in frozen.groupby("case"):
        observed=pd.read_csv(path(f"{n}_4x")).set_index("state")
        for t in group.itertuples(index=False):
            a=observed.loc[t.state]
            origin=observed.loc[encode(ZERO)]
            col="capacity_1_2_linear_edge" if t.allowance==1.25 else "capacity_1_1_linear_edge"
            ratio=float(a[col]/origin[col])
            eligible=a.initial_c<=1.05*origin.initial_c
            rows.append(dict(training_measure=t.training_measure,case=n,geometry=t.geometry,phase=t.phase,
                             allowance=t.allowance,policy=t.policy,state=t.state,raw_ratio=ratio,
                             gain=max(0.,ratio-1.) if eligible else 0.,eligible=eligible,
                             governing="bond" if a[col]<a.service_load-1.e-12 else a.governing))
    out=pd.DataFrame(rows)
    out.to_csv(path("audit_linear_edge_4x"),index=False)
    records=[]
    rng=np.random.default_rng(419)
    for (m,a),g in out.groupby(["training_measure","allowance"]):
        p=g.pivot_table(index="geometry",columns="policy",values="gain")
        for policy in ("learn_return","consensus_return"):
            if policy not in p:
                continue
            for base in ("bond_two","learn_immediate","bulk_only"):
                delta=(p[policy]-p[base]).to_numpy()*100.
                low,high=np.quantile(rng.choice(delta,(20000,len(delta))).mean(axis=1),[.025,.975])
                records.append(dict(training_measure=m,allowance=a,policy=policy,baseline=base,
                                    mean_pp=delta.mean(),low=low,high=high,
                                    wins=int(sum(delta>1.e-7)),losses=int(sum(delta<-1.e-7))))
    q=pd.DataFrame(records)
    q.to_csv(path("paired_linear_edge_4x"),index=False)
    print("Linear-edge check")
    print(q[q.baseline.eq("bond_two")].round(5).to_string(index=False))



if __name__=="__main__":
    data=verify_bank()
    mode_disagreements(data[1])
    verify_policy()
    edge_sensitivity()
