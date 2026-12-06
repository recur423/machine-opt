"""Check the two largest strategy-specific differences on an eightfold analysis mesh."""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from buckling_latent_sensing_policy import probability
from buckling_spectral_depth import CAP
from buckling_spectral_shortlist_data import MASKS, REF, calc, path


def calculate(job):
    if job[0].startswith("GH"):
        import buckling_spectral_transfer
    return calc(job)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--transfer",action="store_true")
    args=parser.parse_args()
    if args.transfer:
        import buckling_spectral_transfer
        suffix="_transfer_global24"
        modes=("path_expected","fitted_q","fitted_immediate")
        pairs={n:modes for n in ("GH06","GH12")}
    else:
        suffix=""
        pairs={"FG07":("path_expected","learn_return"),"FG08":("path_expected","learn_immediate")}
    kind="shortlist_witness"+suffix
    p=pd.read_csv(path("shortlist_frozen_paths"+suffix))
    jobs=[]
    for n,m in pairs.items():
        q=p[p.case.eq(n)&p.policy.isin(m)&p.budget.eq(4)]
        codes=sorted({REF}|set(q["first"])|set(q.mid)|set(q.terminal))
        jobs.extend((n,h,8,codes,kind) for h in MASKS)
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(calculate,jobs))
    rows=[]
    for n,m in pairs.items():
        q=p[p.case.eq(n)&p.policy.isin(m)&p.budget.eq(4)]
        raw=[pd.read_csv(path(f"{n}_{h}_8x_{kind}")).set_index("state") for h in MASKS]
        for method,g in q.groupby("policy"):
            g=g.sort_values("bin")
            f=g["first"].iloc[0]
            v=np.array([np.log(r.loc[f,"lateral_c"]/r.loc[REF,"lateral_c"]) for r in raw])
            law=.5*probability(v,np.r_[g.lo,g.hi.iloc[-1]],.012)
            yes=[]
            v=[]
            for r in raw:
                c=np.maximum(r.loc[g.mid,"compliance"].to_numpy(),r.loc[g.terminal,"compliance"].to_numpy())
                yes.append(np.maximum(c,r.loc[f,"compliance"])<=CAP*r.loc[REF,"compliance"])
                v.append(r.loc[g.terminal,"exact"].to_numpy()/r.loc[REF,"exact"]-1.)
            okay=np.array(yes)
            rows.append(dict(case=n,policy=method,gain=(np.where(okay,v,0.)*law).sum(),
                             risk=((~okay)*law).sum()))
    frames=pd.DataFrame(rows)
    frames.to_csv(path("shortlist_witness_8x"+suffix),index=False)
    print(frames.round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    main()