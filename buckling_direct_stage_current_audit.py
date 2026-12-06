"""Audit current-field compliance screening and the two-mode buckling approximation."""

from itertools import product

import numpy as np
import pandas as pd
from scipy.linalg import eigh

from buckling_latent_sensing import REF
from buckling_single_rail import decode
from buckling_direct_stage_data import HOLDOUT, MASKS, VERSION, build, path
from buckling_direct_stage_policy import ROOT, CHILDREN, CODES, CAPS, Tape


def audit():
    rows=[]
    for n in HOLDOUT:
        t=Tape(n)
        fields=[pd.read_csv(path(f"{n}_{h}_direct_local_fields")).set_index(["current","candidate"]) for h in MASKS]
        for current in np.flatnonzero(t.safe):
            sons=CHILDREN[current]
            if not sons:
                continue
            keys=[(CODES[current],CODES[j]) for j in sons]
            raw=np.stack([f.loc[keys,["axial_lb","lateral_lb","first_proxy"]].to_numpy() for f in fields],axis=1)
            scale=t.reference[:,:3]
            pred=raw/scale
            reject=(pred[:,:,:2]>CAPS*(1.+1.e-10)).any(axis=(1,2))
            admissible=t.safe[list(sons)]
            assert not (reject&admissible).any()
            for k,j in enumerate(sons):
                val=t.merit[j] if admissible[k] else np.nan
                low1=float(t.cheap[j,:,2].min()-1.)
                local=float(pred[k,:,2].min()-1.)
                rows.append(dict(case=n,from_state=CODES[current],to_state=CODES[j],
                                 safe=admissible[k],certified_impossible=reject[k],fine=val,
                                 single_mesh=low1,current_field=local))
    out=pd.DataFrame(rows)
    out.to_csv(path("direct_stage_current_preview_audit"),index=False)
    all_bad=int((~out.safe).sum())
    blocked=int(out.certified_impossible.sum())
    print("all edges / unsafe / excluded",len(out),all_bad,blocked,flush=True)
    inversions=[]
    for (n,s),record in out[out.safe].groupby(["case","from_state"]):
        a=record.fine.to_numpy()
        i,j=np.triu_indices(len(a),1)
        active=abs(np.log((1.+a[i])/(1.+a[j])))>np.log(1.01)
        for method in ("single_mesh","current_field"):
            b=record[method].to_numpy()
            flipped=((a[i]-a[j])*(b[i]-b[j])<0.)&active
            inversions.append(dict(case=n,parent=s,method=method,pairs=active.sum(),inversions=flipped.sum()))
    comparison=pd.DataFrame(inversions)
    comparison.to_csv(path("direct_stage_current_preview_inversions"),index=False)
    text=comparison.groupby("method")[["pairs","inversions"]].sum()
    text["fraction"]=text.inversions/text.pairs
    print(text.round(5).to_string(),flush=True)


def prestress():
    rows=[]
    for n,h in product(("KD02","KD07"),MASKS):
        _,e,l,f,w=build(n,h,2)
        root=l.design(decode(REF)).ravel()
        K,G,F,u,_,_=e.assemble(root,f,soft_scale=w)
        loads,_,basis=e.spectrum(K,G,F,2)
        frozen=basis.T@(G@basis)
        for j in CHILDREN[ROOT]:
            s=CODES[j]
            design=l.design(decode(s)).ravel()
            K,G,F,u,_,_=e.assemble(design,f,soft_scale=w)
            actual=e.spectrum(K,G,F,2)[0][0]
            stiff=basis.T@(K@basis)
            true_stress=basis.T@(G@basis)
            loose=eigh((frozen+frozen.T)/2.,stiff,eigvals_only=True)[-1]
            exact_stress=eigh((true_stress+true_stress.T)/2.,stiff,eigvals_only=True)[-1]
            assert loose>0.
            true_ratio=1./(actual*exact_stress) if exact_stress>0 else np.inf
            assert true_ratio>=1.-1.e-8
            rows.append(dict(case=n,softened=h,state=s,frozen_ratio=1./(actual*loose),prestress_ratio=true_ratio))
    p=pd.DataFrame(rows)
    p.to_csv(path("direct_stage_current_prestress_split"),index=False)
    print("relative error percent",100*(p[["frozen_ratio","prestress_ratio"]]-1.).abs().quantile([.5,.95]),flush=True)


if __name__=="__main__":
    audit()
    prestress()
