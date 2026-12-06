"""A two-location measurement at the untouched reference as an information control."""
import numpy as np
import pandas as pd
from scipy.sparse.linalg import splu

from buckling_latent_sensing import CASES, FIRST, REF, model, patches, path, probe_load
from buckling_latent_sensing_policy import Mechanics, PRIMARY, SIZE, mutual_information, probability
from buckling_single_rail import ZERO, Layout


def signal(name,d):
    c=CASES[name]
    e=model(c,d)
    q=probe_load(e,c)
    z=Layout(c).design(ZERO).ravel()[e.parent]
    full=np.zeros(e.mesh.n)
    weights=q.reshape(-1,2)
    rows=np.arange(e.mesh.n//2)//(e.mesh.nx+1)
    lower=rows<c.lower_height*d+1
    upper=rows>=e.mesh.ny-c.upper_height*d
    assert np.isclose(weights[lower,1].sum(),.5) and np.isclose(weights[upper,1].sum(),.5)
    entry=pd.read_csv(path("cohorts")).set_index("name").loc[name]
    values=[]
    for group,m in zip(("lower","upper"),patches(c,e)):
        a=np.where(m,entry[f"scale_{group}"],1.)
        stiffness=e.matrix(np.where(z[:,None,None],e.k1,e.k0*a[:,None,None]))
        full[e.free]=splu(stiffness).solve(q[e.free])
        v=full[1::2]
        u_lo=v[lower]@weights[lower,1]
        u_hi=v[upper]@weights[upper,1]
        assert min(u_lo,u_hi)>0
        values.append((np.log(u_hi/u_lo),u_lo+u_hi))
    return np.asarray(values)


def main():
    rows=[]
    for n in CASES:
        if CASES[n].split!="test":
            continue
        c=Mechanics(n,1)
        f=Mechanics(n,2)
        a,b=signal(n,1),signal(n,2)
        np.testing.assert_allclose(a[:,1],c.lateral[c.initial],rtol=1.e-11)
        np.testing.assert_allclose(b[:,1],f.lateral[f.initial],rtol=1.e-11)
        options=sorted({int(v) for key in FIRST if c.ok[c.index[key]].all() for v in c.options[key]
                        if c.ok[v].all()})
        edges=np.r_[-np.inf,np.linspace(a[:,0].min()-5*PRIMARY,a[:,0].max()+5*PRIMARY,SIZE-1),np.inf]
        q=probability(a[:,0],edges,PRIMARY)
        truth=probability(b[:,0],edges,PRIMARY)
        one=np.asarray(options)[np.argmax(c.reward[options]@q,axis=0)]
        mapped=[f.index[x] for x in c.axis[one]]
        reward,fail=f.adjudicate(mapped,truth)
        rows.append(dict(case=n,root_signal_gap_1x=np.diff(a[:,0]).item(),
                         root_signal_gap_2x=np.diff(b[:,0]).item(),information=mutual_information(truth),
                         gain=reward,failure=fail,unique_endpoints=len(set(mapped))))
    data=pd.DataFrame(rows)
    data.to_csv(path("root_two_location_control_2x"),index=False)
    print(data.round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    main()