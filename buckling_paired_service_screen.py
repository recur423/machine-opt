"""Validate a pre-decision coarse-grid screen for when paired exchanges matter."""
from itertools import product

import numpy as np
import pandas as pd

from buckling_direct_stage_data import HOLDOUT
from buckling_direct_sparse_data import VALIDATION
from buckling_direct_stage_policy import FIT, ROOT, Tape, CODES, path
from buckling_paired_service_data import CASES
from buckling_paired_exchange_screen import reachable


def gain_for(values,mask):
    single=reachable(mask,False)
    pair=reachable(mask,True)
    a=max(single,key=values.__getitem__)
    b=max(pair,key=values.__getitem__)
    return values[b]-values[a],CODES[a],CODES[b]


def main():
    rows=[]
    for section,cohort in (("DS_EF",FIT),("KD",HOLDOUT),("LM",VALIDATION),("NS",CASES)):
        for name,cap in product(cohort,(1.025,1.05)):
            t=Tape(name)
            rough=(t.cheap[:,:,:2]<=cap*(1.+1.e-10)).all(axis=(1,2))
            fine=(t.real[:,:,:2]<=cap*(1.+1.e-10)).all(axis=(1,2))
            assert rough[ROOT] and fine[ROOT]
            g1,a1,b1=gain_for(t.cheap[:,:,2].min(axis=1)-1.,rough)
            g2,a2,b2=gain_for(t.merit,fine)
            rows.append(dict(case=name,group=section,cap=cap,coarse_gate=g1>.02,double_gate=g2>.02,
                             gain_1x=g1,gain_2x=g2,single_1x=a1,paired_1x=b1,single_2x=a2,paired_2x=b2))
    record=pd.DataFrame(rows)
    record.to_csv(path("paired_service_coarse_screen"),index=False)
    summary=[]
    for (name,cap),g in record.groupby(["group","cap"]):
        selected=g[g.coarse_gate]
        summary.append(dict(group=name,cap=cap,n=len(g),coarse_positive=int(g.coarse_gate.sum()),
                            double_positive=int(g.double_gate.sum()),positive_both=int((g.double_gate&g.coarse_gate).sum()),
                            median_coarse_positive_gain_2x=selected.gain_2x.median(),
                            max_double_gain=g.gain_2x.max()))
    df=pd.DataFrame(summary)
    df.to_csv(path("paired_service_coarse_screen_summary"),index=False)
    print(df.round(5).to_string(index=False))
    print(record[record.group.eq("NS")&((record.gain_1x>.005)|(record.gain_2x>.005))]
          .round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    main()
