"""Screen a material-budget-neutral paired exchange for stage-wise path barriers."""
import numpy as np
import pandas as pd

from buckling_direct_sparse_data import VALIDATION
from buckling_direct_stage_data import FIT, HOLDOUT
from buckling_direct_stage_policy import CHILDREN, CODES, ROOT, Tape, CAPS, path


def reachable(safe,paired):
    seen={ROOT:()}
    for i,nexts in enumerate(CHILDREN):
        if i not in seen:
            continue
        best=seen[i]
        for j in nexts:
            if safe[j]:
                seen.setdefault(j,(*best,(i,j,1)))
            if paired:
                for k in CHILDREN[j]:
                    if safe[k]:
                        seen.setdefault(k,(*best,(i,k,2)))
    return seen


def route_str(seq):
    return "|".join(f"{CODES[i]}>{CODES[j]}" for i,j,_ in seq)


def main():
    records=[]
    for group,names in (("fit",FIT),("KD",HOLDOUT),("LM",VALIDATION)):
        for n in names:
            t=Tape(n)
            for limit in (1.,1.025,CAPS[0]):
                safe=(t.real[:,:,:2]<=limit*(1.+1.e-10)).all(axis=(1,2))
                assert not (safe&~t.safe).any()
                v=reachable(safe,False)
                q=reachable(safe,True)
                for kind in ("robust","average"):
                    gain=t.merit if kind=="robust" else t.real[:,:,2].mean(axis=1)-1.
                    j=max(v,key=gain.__getitem__)
                    k=max(q,key=gain.__getitem__)
                    assert gain[k]>=gain[j]-1.e-9
                    records.append(dict(case=n,group=group,cap=limit,target=kind,
                                        safe=int(sum(safe)),single_count=len(v),paired_count=len(q),
                                        single_gain=gain[j],paired_gain=gain[k],extra=gain[k]-gain[j],
                                        first_mono=CODES[j],paired_final=CODES[k],single_path=route_str(v[j]),
                                        paired_path=route_str(q[k])))
    df=pd.DataFrame(records)
    df.to_csv(path("paired_exchange_screen"),index=False)
    print(df[df.target.eq("robust")].groupby(["group","cap"]).extra.agg(["mean","max"]).round(5))
    print(df.loc[(df.extra>.01)&df.target.eq("robust"),["case","cap","single_gain","paired_gain","extra","paired_path"]]
          .round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    main()
