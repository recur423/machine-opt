"""Direct material actions with a bounded number of coarse candidate analyses."""
import argparse
from functools import lru_cache
from itertools import product

import joblib
import numpy as np
import pandas as pd
from scipy.special import ndtr

from buckling_direct_sparse_data import VALIDATION
from buckling_direct_stage_current import CurrentTape
from buckling_direct_stage_fields import descendants
from buckling_direct_stage_policy import CAPS, CHILDREN, CODES, FIT, INDEX, LAYOUTS, MASKS, ROOT, VERSION, State, Tape, path, pick, verify
from buckling_service_policy import model_fit


WIDTHS=(2,4)
ATTEMPTS=3
TEMPLATES=tuple(INDEX[s] for s in ("s111000","s222000","s000111","s000222"))
METHODS=("sparse_physics","sparse_immediate","sparse_rollout","guided_rollout","full_physics")


class SparseTape(CurrentTape):
    def __init__(self,n):
        super().__init__(n)
        matrices=[pd.read_csv(path(f"{n}_{h}_1x_{VERSION}")).set_index("state").loc[list(CODES),
                  ["compliance","lateral_c","exact","second"]].to_numpy() for h in MASKS]
        self.coarse_archive=np.stack(matrices,axis=1)
        self.coarse_cache={}

    def coarse(self,i):
        if i not in self.coarse_cache:
            self.coarse_cache[i]=self.coarse_archive[i]
        return self.coarse_cache[i]

    @lru_cache
    def patched(self,state,left,revealed):
        now=state.current
        if not CHILDREN[now]:
            return ()
        local,_,_,_,gap,lb,blocked=super().context(now)
        forecast=local.copy()
        margin=lb.copy()
        gap=gap.copy()
        excluded=blocked.copy()
        cheap_reference=self.coarse(ROOT)
        cheap_current=self.coarse(now)
        available=set(descendants(now))&revealed
        for j in available:
            low=self.coarse(j)
            ratio=low/cheap_current
            forecast[j]=ratio*self.real[now]
            gap[j]=np.log(low[:,3]/low[:,2])
            margin[j]=np.maximum(margin[j],low[:,:2]/self.reference[:,:2])
            carry=low[:,2]/cheap_reference[:,2]
            assert np.isfinite(carry).all()
        excluded|=(margin>CAPS*(1.+1.e-10)).any(axis=(1,2))
        p=ndtr((CAPS-forecast[:,:,:2])/.016).prod(axis=(1,2))
        p[excluded]=0.
        gain=forecast[:,:,2].min(axis=1)-1.-self.merit[now]

        @lru_cache
        def route(candidate,left):
            options=CHILDREN[candidate]
            v=max(0.,gain[candidate])
            if left>1:
                v=max(v,max((route(k,left-1) for k in options if not excluded[k]),default=0.))
            return p[candidate]*v

        options=[]
        for a in CHILDREN[now]:
            if excluded[a] or a in state.rejected:
                continue
            step=p[a]*max(0.,gain[a])
            future=route(a,left)
            hit=sum(j in revealed for j in descendants(a))
            feats=np.r_[self.geo,LAYOUTS[now],LAYOUTS[a],self.real[now].ravel(),
                        local[a].ravel(),forecast[a].ravel(),gap[a],(CAPS-margin[a]).ravel(),
                        self.merit[now],p[a],step,future,gain[a],left,len(state.rejected),
                        a in revealed,hit]
            assert np.isfinite(feats).all()
            options.append((a,step,future,feats))
        return tuple(options)

    @lru_cache
    def select_preview(self,state,left,revealed,width,guide):
        initial=self.patched(state,left,revealed)
        missing=[a for a in initial if a[0] not in revealed]
        priority=sorted(missing,key=lambda v:(-v[2],-v[1],v[0]))
        if guide and priority:
            base=self.actions(state,left)
            val=guide[left].predict([v[-1] for v in base])
            by_q=sorted(zip(base,val),key=lambda z:(-z[1],z[0][0]))
            learn={z[0][0]:k for k,z in enumerate(by_q)}
            combined=sorted(enumerate(priority),key=lambda z:(z[0]+learn[z[1][0]],z[0]))
            priority=[v for _,v in combined]
        extra=tuple(a[0] for a in priority[:width])
        for j in extra:
            self.coarse(j)
        history=revealed|set(extra)
        candidates=tuple(v for v in self.patched(state,left,history) if v[0] in history)
        return candidates,frozenset(history),extra


class Guide:
    """Identity-hash wrapper for caching calls with a fixed trained proposal policy."""
    def __init__(self,models):
        self.models=models

    def __getitem__(self,left):
        return self.models[left]


def select(options,policy,models,left,width):
    if not options:
        return None
    if policy=="sparse_physics":
        value=np.array([v[2] for v in options])
    else:
        key="immediate" if policy=="sparse_immediate" else "return"
        value=models[key][left].predict([np.r_[v[-1],width] for v in options])
    i=max(range(len(options)),key=lambda j:(value[j],options[j][2],options[j][1],-j))
    return options[i][0] if value[i]>1.e-8 else None


def fit(guide,*,tape_type=SparseTape,tag=""):
    rng=np.random.default_rng(71914)
    samples={i:[] for i in range(1,ATTEMPTS+1)}
    initial_memory=frozenset((ROOT,*TEMPLATES))
    for n in FIT:
        t=tape_type(n)
        @lru_cache
        def tail(s,left,revealed,width):
            if left==0:
                return t.merit[s.current]
            options,history,_=t.select_preview(s,left,revealed,width,None)
            selected=select(options,"sparse_physics",None,left,width)
            if selected is None:
                return t.merit[s.current]
            state,_=t.advance(s,selected)
            return tail(state,left-1,history,width)
        processed=set()
        for width,run in product(WIDTHS,range(12)):
            s=State()
            history=initial_memory
            proposal=guide if run%2 else None
            for left in range(ATTEMPTS,0,-1):
                options,extended,_=t.select_preview(s,left,history,width,proposal)
                if not options:
                    break
                event=(s,left,extended,width)
                if event not in processed:
                    processed.add(event)
                    for candidate,_,_,features in options:
                        s2,reward=t.advance(s,candidate)
                        horizon_value=tail(s2,left-1,extended,width)-t.merit[s.current]
                        samples[left].append((n,np.r_[features,width],reward,horizon_value))
                if run<=1:
                    action=select(options,"sparse_physics",None,left,width)
                else:
                    action=options[int(rng.integers(len(options)))][0]
                if action is None:
                    break
                s,_=t.advance(s,action)
                history=extended
        # The caches are per training geometry. They are never reused across cases.
        t.patched.cache_clear()
        t.select_preview.cache_clear()
    learned={"immediate":{},"return":{}}
    summary=[]
    for left,points in samples.items():
        names,x,r,total=zip(*points)
        learned["immediate"][left]=model_fit(x,r)
        learned["return"][left]=model_fit(x,total)
        summary.append(dict(remaining=left,transitions=len(x),geometries=len(set(names)),
                            immediate=np.mean(r),act_then_roll_out=np.mean(total)))
    pd.DataFrame(summary).to_csv(path("direct_sparse_training"+tag),index=False)
    print(pd.DataFrame(summary).round(5).to_string(index=False),flush=True)
    return learned


def run(t,mode,width,learned,guide):
    s=State()
    history=frozenset((ROOT,*TEMPLATES)) if mode!="full_physics" else frozenset(range(len(CODES)))
    previewed=[]
    steps=[]
    for left in range(ATTEMPTS,0,-1):
        if mode=="full_physics":
            options=t.actions(s,left)
            j=pick(options,"coarse_path",left,None)
            action=options[j][0] if j is not None else None
        else:
            options,history,new=t.select_preview(s,left,history,width,guide if mode=="guided_rollout" else None)
            previewed.extend(dict(left=left,current=CODES[s.current],candidate=CODES[j]) for j in new)
            action=select(options,mode,learned,left,width)
        if action is None:
            break
        ne,r=t.advance(s,action)
        steps.append(dict(attempt=ATTEMPTS-left+1,source=CODES[s.current],candidate=CODES[action],
                          committed=ne.current==action,next=CODES[ne.current],reward=r,
                          max_axial=t.real[action,:,0].max(),max_lateral=t.real[action,:,1].max()))
        s=ne
    stats=dict(final=CODES[s.current],gain_2x=t.merit[s.current],attempts=len(steps),
               committed=sum(x["committed"] for x in steps),coarse_candidates=len(history)-1)
    if mode!="full_physics":
        assert stats["coarse_candidates"]<=len(TEMPLATES)+ATTEMPTS*width
    return stats,steps,previewed


def report(width,learned,guide,*,tape_type=SparseTape,tag="",cases=VALIDATION):
    summary,ledger,coarse=[],[],[]
    for name in cases:
        lite=tape_type(name)
        physical=Tape(name)
        upper=lite.ceilings()
        for mode in METHODS:
            t=physical if mode=="full_physics" else lite
            st,attempted,revealed=run(t,mode,width,learned,guide)
            identifiers=dict(case=name,budget=ATTEMPTS,preview_width=width,policy=mode)
            summary.append(dict(**identifiers,**st,terminal_ceiling=upper[0],route_ceiling=upper[1],reachable=upper[2]))
            ledger.extend(dict(**identifiers,**x) for x in attempted)
            coarse.extend(dict(**identifiers,left=ATTEMPTS+1,current=CODES[ROOT],candidate=CODES[j])
                          for j in TEMPLATES if mode!="full_physics")
            coarse.extend(dict(**identifiers,**x) for x in revealed)
    outcome=pd.DataFrame(summary)
    paths=pd.DataFrame(ledger)
    suffix=f"_sparse{width}"+tag
    outcome.to_csv(path("direct_stage_2x"+suffix),index=False)
    paths.to_csv(path("direct_stage_paths"+suffix),index=False)
    pd.DataFrame(coarse).to_csv(path(f"direct_sparse_coarse_log_{width}"+tag),index=False)
    print(outcome.groupby("policy")[["coarse_candidates","attempts","gain_2x"]].mean().round(5),flush=True)
    paired=tuple(product(("sparse_rollout","guided_rollout"),("sparse_physics","sparse_immediate","full_physics")))
    verify(paths,outcome,suffix=suffix,cases=cases,comparisons=paired)


def models():
    guide=Guide(joblib.load(path("direct_stage_weights_current").with_suffix(".joblib"))["fitted_q"])
    file=path("direct_sparse_weights").with_suffix(".joblib")
    if file.exists():
        return joblib.load(file),guide
    learned=fit(guide)
    joblib.dump(learned,file)
    return learned,guide


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("train","evaluate"))
    parser.add_argument("--width",type=int,choices=WIDTHS)
    args=parser.parse_args()
    result,guide=models()
    if args.stage=="evaluate":
        for width in ((args.width,) if args.width else WIDTHS):
            report(width,result,guide)
