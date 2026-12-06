"""Compare displacement shapes and force sharing in the V04 layout crossover."""
import numpy as np
import pandas as pd

from buckling_robust_service_bank import ALL, build, path
from buckling_service_cohort import Service
from buckling_service_stability import guarded_curve
from buckling_single_rail import Layout, decode


def arm_profile(runner, displacement, heights, root=3):
    eng=runner.engine
    w=displacement[1::2].reshape(eng.mesh.ny+1,eng.mesh.nx+1)
    d=eng.division
    slices=(slice(0,heights[0]*d+1),slice(eng.mesh.ny-heights[1]*d,None))
    profile=np.array([np.trapezoid(w[s],axis=0)/(d*h) for s,h in zip(slices,heights)])
    return profile[:,root*d:]


def force_share(runner,displacement,heights,length,fraction):
    eng=runner.engine
    d=eng.division
    x,y=eng.mesh.x,eng.mesh.y
    section=x==int(fraction*length*d)
    grad=runner.gradient(displacement)
    strain=(grad+grad.swapaxes(-1,-2)+grad.swapaxes(-1,-2)@grad)/2.
    v=np.stack((strain[...,0,0],strain[...,1,1],2.*strain[...,0,1]),axis=-1)
    s=np.einsum("eij,eqj->eqi",runner.model.phase,v,optimize=True)
    pxx=(1.+grad[...,0,0])*s[...,0]+grad[...,0,1]*s[...,2]
    axial=-np.sum(pxx*runner.model.weights,axis=1)*d
    lower,upper=heights
    force=np.array([axial[cm&section].sum() for cm in (y<lower*d,y>=eng.mesh.ny-upper*d)])
    assert min(force)>0.
    return force,force/force.sum()


def run():
    case=ALL["V04a"]
    layout=Layout(case)
    stored=[]
    for upper_sign in (1.,-1.):
        e,xy,f,measure,height=build(case,2,1.2,upper_sign)
        for state in ("s000000","s022000","s202000"):
            service=Service(e,layout.design(decode(state)).ravel(),xy,f,measure,height)
            forecast,c=service.forecast()
            points=[(0.,np.zeros(e.mesh.n))]
            save=lambda row,u:points.append((row["load"],u.copy()))
            result,_=guarded_curve(service,forecast,c,.0875,accept=save)
            stored.append((state,upper_sign,service,result,points))
            print(state,upper_sign,result["service_load"],flush=True)
    common=.8*min(r["service_load"] for _,_,_,r,_ in stored)
    summary,profiles=[],[]
    for state,sign,service,result,points in stored:
        load=np.asarray([p[0] for p in points])
        for point,variable in (("common",common),("threshold",result["service_load"])):
            j=int(np.flatnonzero(load>=variable)[0])
            frac=(variable-load[j-1])/(load[j]-load[j-1])
            u=points[j-1][1]+frac*(points[j][1]-points[j-1][1])
            p=arm_profile(service,u,case.heights)
            loc=np.argmax(abs(p),axis=1)
            peak=p[np.arange(2),loc]
            fore,prior=force_share(service,u,case.heights,case.length,.30)
            f,share=force_share(service,u,case.heights,case.length,.80)
            fd=abs(sum(f)/variable-1.)
            summary.append(dict(case=case.name,state=state,upper_sign=sign,point=point,
                                load=variable,terminal_load=result["service_load"],
                                lower_peak=peak[0],upper_peak=peak[1],lower_peak_position=3.+loc[0]/2.,
                                upper_peak_position=3.+loc[1]/2.,lower_force_fraction_before_tie=prior[0],lower_force_fraction_after_tie=share[0],
                                internal_cut_before_relative_error=abs(sum(fore)/variable-1.),
                                internal_cut_relative_error=fd,governing=result["governing"]))
            profiles.extend(dict(state=state,upper_sign=sign,point=point,x=3.+i/2.,
                                 lower_transverse=p[0,i],upper_transverse=p[1,i])
                            for i in range(p.shape[1]))
    a=pd.DataFrame(summary)
    a.to_csv(path("V04a_mechanical_fields"),index=False)
    pd.DataFrame(profiles).to_csv(path("V04a_mechanical_profiles"),index=False)
    print(a.round(6).to_string(index=False))


if __name__=="__main__":
    run()
