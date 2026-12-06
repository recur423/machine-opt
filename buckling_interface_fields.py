"""Compare fixed interface load states for the frozen reversal witnesses."""
import numpy as np
import pandas as pd

from buckling_interface_service import ALL, Bond, ROOT, build, forecast, path
from buckling_service_cohort import Service
from buckling_service_stability import guarded_curve
from buckling_single_rail import HEIGHT,Layout,decode


def sampling_locations(bond,reference):
    coef=(1.+np.array([-1.,1.])/np.sqrt(3.))/2.
    xyz=[]
    for dof,grad,tensor,a,b,delta,tangent,normal in bond.edges:
        p=reference[dof[:,0,a*2]//2,:]
        xyz.append((p[:,None,:]+coef[None,:,None]*delta[:,None,:]).reshape(-1,2))
    return np.concatenate(xyz)


def measure():
    source=pd.read_csv(path("witness"))
    results=[]
    for name, group in source.groupby("case"):
        c=ALL[name]
        d=pd.read_csv(path(f"{name}_2x")).set_index("state").loc[group.state]
        target=.8*d.capacity_1_1.min()
        eng,xy,f,measure,h=build(c,2,1.,1.)
        layout=Layout(c)
        for state in sorted(group.state,key=lambda s:(s!=ROOT,s)):
            z=layout.design(decode(state)).ravel()
            service=Service(eng,z,xy,f,measure,h)
            bond=Bond(service.model,z)
            if state==ROOT:
                tail=.10*bond.total
            p0,c0,_=forecast(service,bond,tail)
            points=[(0.,np.zeros(eng.mesh.n))]
            def accept(row,u):
                points.append((row["load"],u.copy()))
            result,_=guarded_curve(service,p0,c0,.0875,accept=accept)
            assert result["service_load"]>=target
            j=next(k for k,point in enumerate(points) if point[0]>=target)
            u0,u1=points[j-1][1],points[j][1]
            a,b=points[j-1][0],points[j][0]
            u=u0+(target-a)/(b-a)*(u1-u0)
            peel,shear,jump=bond.fields(u)
            value=np.hypot(peel,shear/2.)
            i=np.argsort(-value,kind="stable")
            area=bond.weights[i]
            w=np.clip(tail-(np.cumsum(area)-area),0.,area)
            xyq=sampling_locations(bond,xy)
            total_mix=w@(value[i]**2)
            center=w@xyq[i]/tail
            results.append(dict(case=name,state=state,load=target,mixed=w@value[i]/tail,
                                peel=w@peel[i]/tail,shear=w@shear[i]/tail,
                                peel_power_fraction=(w@(peel[i]**2))/total_mix,
                                x_centroid=center[0],y_centroid=center[1],
                                upper_fraction=w@(xyq[i,1]>HEIGHT/2)/tail,
                                tail_jump=w@jump[i]/tail,load_bracket=b-a))
    a=pd.DataFrame(results)
    a.to_csv(path("witness_common_load"),index=False)
    print(a.round(7).to_string(index=False))


if __name__=="__main__":
    measure()
