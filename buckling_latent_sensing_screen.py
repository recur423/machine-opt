"""Independent, prospectively screened assessment of action-dependent material sensing."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

from buckling_latent_sensing import CASES, FIRST, PREVIEWS, REF, bank_entry, calibrate, path
from buckling_latent_sensing_policy import Mechanics, PRIMARY, TRAIN
from buckling_latent_sensing_risk import ALPHA, Branch
from buckling_service_policy import model_fit
from buckling_single_rail import Case


FAMILIES=(
    (21,.47,2,.048,.40,.61,.32,7,8,"Shore95"),
    (24,.38,2,-.036,.49,.31,.59,8,7,"Shore95"),
    (24,.65,3,.060,.61,.24,.68,7,6,"Shore70"),
    (27,.53,2,.084,.43,.30,.70,8,6,"Shore95"),
    (27,.34,3,-.054,.63,.69,.27,6,8,"Shore70"),
    (30,.59,2,.039,.54,.33,.64,8,6,"Shore95"),
    (30,.49,4,-.069,.46,.68,.28,7,8,"Shore95"),
    (30,.33,3,.095,.66,.29,.76,6,8,"Shore70"),
    (33,.55,1,.049,.40,.25,.70,7,6,"Shore95"),
    (33,.39,2,-.086,.52,.72,.24,8,7,"Shore70"),
    (36,.42,3,.072,.44,.42,.65,8,8,"Shore95"),
    (36,.64,2,-.045,.60,.60,.32,7,6,"Shore70"),
    (39,.48,4,.032,.37,.23,.63,8,7,"Shore95"),
    (39,.35,3,-.065,.63,.73,.25,6,8,"Shore95"),
    (42,.56,2,.076,.48,.36,.67,8,6,"Shore70"),
    (45,.43,3,-.047,.56,.62,.31,7,8,"Shore95"),
)
EXTRA={}
for i,(length,pos,width,bias,r,x0,x1,l,u,mat) in enumerate(FAMILIES,1):
    key=f"DW{i:02d}"
    EXTRA[key]=Case(key,"screen",length,pos,width,bias,mat,r,x0,x1,l,u)
assert set(EXTRA).isdisjoint(CASES)
CASES.update(EXTRA)


def pool_run(jobs,workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(bank_entry,jobs))


def freeze(workers):
    fixed=pd.DataFrame(calibrate(c) for c in EXTRA.values())
    file=path("screen_cohorts")
    if file.is_file():
        pd.testing.assert_frame_equal(fixed,pd.read_csv(file),check_dtype=False)
    else:
        fixed.to_csv(file,index=False)
    pool_run([(n,1,h,PREVIEWS) for n,h in product(EXTRA,("lower","upper"))],workers)


def screen():
    rows=[]
    for n in EXTRA:
        a=Branch(n,1,ALPHA,evaluate_truth=False)
        b=Branch(n,1,0.,evaluate_truth=False)
        v=a.coarse[a.valid].max()
        w=b.coarse[b.valid].max()
        i=a.first()
        rows.append(dict(case=n,coarse_chance=v,coarse_both=w,decision_margin=v-w,
                         reading_bits=a.t.info[FIRST.index(i)],proposed_first=i))
    x=pd.DataFrame(rows).sort_values(["decision_margin","reading_bits","case"],
                                     ascending=[False,False,True],kind="stable")
    x["cohort"]="comparison"
    x.loc[x.index[:8],"cohort"]="enriched"
    p=path("screen_scores")
    if p.exists():
        pd.testing.assert_frame_equal(x.reset_index(drop=True),pd.read_csv(p),check_dtype=False)
    else:
        x.to_csv(p,index=False)
    print(x.round(6).to_string(index=False),flush=True)
    return x


def choose(workers):
    s=pd.read_csv(path("screen_scores"))
    # Use bottom four as a separate low-score comparison under the same protocol.
    sites=pd.concat([s.head(8),s.tail(4)]).copy()
    sites.to_csv(path("screen_selection"),index=False)
    pool_run([(n,2,h,PREVIEWS) for n,h in product(sites.case,("lower","upper"))],workers)

    training=[Branch(n,2,ALPHA) for n in TRAIN]
    learner=model_fit(np.concatenate([b.x[b.valid] for b in training]),
                      np.concatenate([(b.real-b.coarse)[b.valid] for b in training]))
    out,tasks=[],[]
    for z in sites.itertuples(index=False):
        n=z.case
        b=Branch(n,2,ALPHA)
        strict=Branch(n,2,0.)
        a=b.first(learner)
        records=((a,b.codes[a],"learned_chance"),
                 (a,b.blind[a],"matched_blind"),
                 (b.first(),b.codes[b.first()],"mechanical_chance"),
                 (strict.first(),strict.codes[strict.first()],"mechanical_both"))
        state_set={REF}
        for first,terminal,m in records:
            for j,end in enumerate(terminal):
                out.append(dict(case=n,cohort=z.cohort,method=m,first=first,terminal=end,
                                left=b.t.edges[first][j],right=b.t.edges[first][j+1],bin=j))
                state_set.update((first,end))
        tasks.extend((n,4,h,sorted(state_set)) for h in ("lower","upper"))
    plan=pd.DataFrame(out)
    plan.to_csv(path("independent_frozen_bins"),index=False)
    summarize(plan,2)
    pool_run(tasks,workers)
    summarize(plan,4)


def summarize(plan,division):
    a=[]
    for key,g in plan.groupby(["case","cohort","method"]):
        n,cohort,method=key
        b=Mechanics(n,division)
        g=g.sort_values("bin")
        first=g["first"].iloc[0]
        edges=np.r_[g.left.to_numpy(),g.right.iloc[-1]]
        law=b.law(first,edges,PRIMARY)
        gains,failure=b.adjudicate([b.index[t] for t in g.terminal],law)
        a.append(dict(case=n,cohort=cohort,method=method,first=first,
                      expected_gain=gains,failure=failure,distinct=g.terminal.nunique()))
    s=pd.DataFrame(a)
    s.to_csv(path(f"independent_outcomes_{division}x"),index=False)
    stats=[]
    rng=np.random.default_rng(589)
    for key,grp in s.groupby("cohort"):
        w=grp.pivot(index="case",columns="method",values="expected_gain")
        for a,b in (("learned_chance","mechanical_chance"),("learned_chance","matched_blind"),
                    ("mechanical_chance","mechanical_both")):
            d=100.*(w[a]-w[b]).to_numpy()
            low,hi=np.quantile(rng.choice(d,(20000,len(d))).mean(axis=1),[.025,.975])
            stats.append(dict(cohort=key,method=a,baseline=b,delta_pp=d.mean(),low=low,high=hi,
                              wins=int(sum(d>1.e-6)),losses=int(sum(d<-1.e-6))))
    summary=pd.DataFrame(stats)
    summary.to_csv(path(f"independent_paired_{division}x"),index=False)
    print(division,s.groupby(["cohort","method"])[["expected_gain","failure","distinct"]].mean().round(6),flush=True)
    print(summary.round(6).to_string(index=False),flush=True)
    return summary


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("freeze","screen","choose"))
    p.add_argument("--workers",type=int,default=6)
    a=p.parse_args()
    if a.stage=="freeze":
        freeze(a.workers)
    elif a.stage=="screen":
        screen()
    else:
        choose(a.workers)