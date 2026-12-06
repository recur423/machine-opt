"""Test whether physical cross-section features explain coarse-to-fine safety residuals."""
from concurrent.futures import ProcessPoolExecutor,as_completed

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score

from buckling_binary_rl_features import Model
from buckling_binary_rl_paired_material import set_solver
from buckling_binary_rl_policy import REF
from buckling_binary_rl_relabel import STEM,path,save
from buckling_service_policy import model_fit


BASE=("length","span_link","connect_width","load_bias","e_ratio","axial_1x","lateral_1x","buckling_1x")
PHYS=("axial_bar","bending_beam","lower_ei_min","upper_ei_min","lower_ei_q10","upper_ei_q10",
      "lower_ei_worst_third","upper_ei_worst_third")
KEY=("axial","lateral","buckling")


def stiffness(e,weak,rho,width,heights,bias):
    modulus=np.where(rho[e.parent],e.phase[0][0],e.phase[1][0]*weak)
    mat=np.zeros((e.mesh.ny,e.mesh.nx))
    mat[e.mesh.y,e.mesh.x]=modulus
    curves=[]
    for j,a in enumerate((mat[:heights[0]],mat[-heights[1]:])):
        yy=np.arange(len(a),dtype=float)[:,None]+.5
        EA=a.sum(axis=0)
        center=(a*yy).sum(axis=0)/EA
        EI=(a*((yy-center)**2+1./12.)).sum(axis=0)
        assert (EA>0).all() and (EI>0).all()
        curves.append((EA,EI))
    length=width-np.arange(width)-.5
    A=sum((.5+bias*(2*i-1))**2*np.sum(1./ea) for i,(ea,_) in enumerate(curves))
    C=sum(.25*np.sum(length**2/ei) for _,ei in curves)
    return A,C,curves[0][1],curves[1][1]


def dataset(group):
    set_solver()
    n,t,data=group
    m=Model(n,REF,t)
    c=m.models[0][0]
    case=m.length
    config=m.geometry
    heights=int(config[7]),int(config[8])
    eccentricity=float(config[3])
    root=m.layout((0,0))
    baseline=[stiffness(e,w,root,m.length,heights,eccentricity) for e,f,w,q,r in m.models]
    obs=[]
    for row in data.itertuples(index=False):
        k=int(row.removed),int(row.added)
        p=m.measure(k,full=True)
        z=m.layout(k)
        values=[]
        for (e,f,w,q,r),(ax,bend,lo,hi) in zip(m.models,baseline):
            A,B,L,H=stiffness(e,w,z,m.length,heights,eccentricity)
            rel_l,rel_h=L/lo,H/hi
            values.append((A/ax,B/bend,rel_l.min(),rel_h.min(),np.quantile(rel_l,.1),np.quantile(rel_h,.1),
                           min(np.mean(a) for a in np.array_split(rel_l,3)),
                           min(np.mean(a) for a in np.array_split(rel_h,3))))
        worst=np.asarray(values)
        physical=np.r_[worst[:,:2].max(axis=0),worst[:,2:].min(axis=0)]
        coarse=np.array([p[k] for k in KEY])
        truth=np.array([getattr(row,k) for k in KEY])
        assert np.isfinite(physical).all() and np.isfinite(coarse).all() and np.isfinite(truth).all()
        obs.append(dict(case=n,target=t,step=int(row.step),removed=k[0],added=k[1],sampling=row.sampling,
                        **dict(zip(BASE,[case,config[1],config[2],eccentricity,c.phase[0][0]/c.phase[1][0],*coarse])),
                        **dict(zip(PHYS,physical)),**dict(zip([k+"_4x" for k in KEY],truth))))
    return pd.DataFrame(obs)


def score(results):
    metrics=[]
    for model,g in results.groupby("method"):
        error=np.abs(g[["out_axial","out_lateral","out_buckling"]].to_numpy()-
                     g[["axial_4x","lateral_4x","buckling_4x"]].to_numpy())
        r_bad=~g.passed_4x
        p_bad=~g.estimated_pass
        metrics.append(dict(method=model,n=len(g),actual_bad=int(r_bad.sum()),bad_marked=int((r_bad&p_bad).sum()),
                            false_reject=int((~r_bad&p_bad).sum()),false_safe=int((r_bad&~p_bad).sum()),
                            auc=roc_auc_score(r_bad,g.risk),ap=average_precision_score(r_bad,g.risk),
                            axial_MAE=error[:,0].mean(),lateral_MAE=error[:,1].mean(),
                            buckling_MAE=error[:,2].mean()))
    return pd.DataFrame(metrics)


def run():
    p=pd.read_csv(path(STEM+"mesh4"))
    jobs=[(n,g.target.unique().item(),g) for n,g in p.groupby("case")]
    with ProcessPoolExecutor(max_workers=4) as pool:
        frames=[f.result() for f in as_completed(pool.submit(dataset,x) for x in jobs)]
    cohort=pd.concat(frames,ignore_index=True).sort_values(["case","step","removed","added"]).reset_index(drop=True)
    ordered=sorted(cohort.case.unique())
    fold=cohort.case.map({c:i%4 for i,c in enumerate(ordered)}).to_numpy()
    coarse=cohort[["axial_1x","lateral_1x","buckling_1x"]].to_numpy()
    refined=cohort[["axial_4x","lateral_4x","buckling_4x"]].to_numpy()
    target=refined-coarse
    def limit(values):
        return np.max(np.column_stack(((values[:,:2]-1.05)/.02,(.95-values[:,2])/.05)),axis=1)
    truth=limit(refined)<=0.
    estimates=[]
    for label,inputs in (("coarse",None),("residual",BASE),("section_residual",(*BASE,*PHYS))):
        fitted=coarse.copy()
        if inputs is not None:
            data=cohort.loc[:,list(inputs)].to_numpy()
            for f in range(4):
                hold=fold==f
                for j in range(3):
                    model=model_fit(data[~hold],target[~hold,j])
                    fitted[hold,j]+=model.predict(data[hold])
        risks=limit(fitted)
        estimates.append(cohort.assign(method=label,fold=fold,out_axial=fitted[:,0],out_lateral=fitted[:,1],
                                       out_buckling=fitted[:,2],risk=risks,estimated_pass=risks<=0.,passed_4x=truth))
    detail=pd.concat(estimates,ignore_index=True)
    stats=score(detail)
    save(cohort,"repair_section_features")
    save(detail,"repair_section_crossvalidation")
    save(stats,"repair_section_crossvalidation_summary")
    print(stats.round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
