"""Direct RL phase exchanges for binary two-material topology optimization."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from material import MATERIALS, ROOT, TensorMesh, phase_matrices
from pilot import density_filter, nested, update
from rl_priority import regressor


BUDGETS=(2,4,6)
METHODS=("coarse-sensitivity","fine-sensitivity","one-step","fitted-q","fitted-q-without-mesh-error",
         "random","fine-simp")
TRAIN={
    "cantilever": ((.23,0.),(.40,-.2),(.62,.15),(.78,-.15)),
    "mbb": ((.12,0.),(.16,.15),(.22,-.15),(.30,.13)),
    "bracket": ((.62,0.),(.70,.14),(.79,-.15),(.87,.17)),
}
TEST={
    "cantilever": ((.36,.1),(.68,-.1)),
    "mbb": ((.14,-.1),(.26,.10)),
    "bracket": ((.67,-.14),(.84,.10)),
    "threepoint": ((.44,0.),(.50,0.),(.56,0.)),
}
FEATURES=np.arange(20)
WITHOUT=np.delete(FEATURES,[2,8,9,16])


class Problem:
    def __init__(self, family, boundary, phases, factor, *, shape=None):
        nx,ny=(18,10) if family not in ("bracket","threepoint") else (
                (18,14) if family=="bracket" else (20,10))
        if shape is not None:
            nx,ny=shape
        law=phase_matrices(phases)
        self.coarse=TensorMesh(nx,ny,family,boundary,1,law)
        self.fine=TensorMesh(nx,ny,family,boundary,factor,law)
        self.parent,self.prolong=nested(self.coarse,self.fine,factor)
        self.h0,self.h1=law[2:]
        self.hdiff=self.h1-self.h0
        self.u_increase=self.h0 @ np.linalg.solve(self.h1,self.h0)-self.h0
        self.u_decrease=self.h1 @ np.linalg.solve(self.h0,self.h1)-self.h1
        self.n=len(self.coarse.x)
        self.n1=round(.42*self.n)
        self.family=family
        self.contrast=np.log10(phases[0][0]/phases[1][0])
        self.filter=density_filter(self.coarse,1.65)
        self.volume=np.asarray(self.filter.mean(axis=0)).ravel()
        self.rng_color=np.indices(self.coarse.cell_map.shape)
        self.neighbors=np.full((self.n,4),self.n)
        x,y=self.coarse.x,self.coarse.y
        pairs=[]
        for k,(dx,dy) in enumerate(((1,0),(0,1),(-1,0),(0,-1))):
            xx,yy=x+dx,y+dy
            rows=np.flatnonzero((xx>=0)&(xx<nx)&(yy>=0)&(yy<ny))
            ids=self.coarse.cell_map[yy[rows],xx[rows]]
            active=ids>=0
            self.neighbors[rows[active],k]=ids[active]
            if k<2:
                pairs.extend(zip(rows[active],ids[active]))
        self.blocks=(np.arange(self.n)[:,None],np.array(pairs))
        self.xy=np.column_stack((x/nx,y/ny))
        self.f_calls=0

    @staticmethod
    def quadratic(g,h):
        return np.einsum("bi,ij,bj->b",g,h,g,optimize=True)

    def binarize(self, rho):
        y=np.zeros(self.n,dtype=bool)
        y[np.argsort(rho,kind="stable")[-self.n1:]]=True
        return y

    def initial(self, steps, seed):
        raw=np.full(self.n,.42)
        if seed is not None:
            raw+=np.random.default_rng(seed).normal(0,.06,self.n)
            raw+=.42-(self.volume@raw)
        for _ in range(steps):
            p=self.filter @ raw
            _,_,g=self.coarse.solve(p**3)
            grad=-3*p**2*self.quadratic(g,self.hdiff)
            raw=update(raw,p,self.filter.T@grad,self.volume,.42,move=.12)
        return self.binarize(self.filter@raw),raw

    def combine(self,elems):
        return np.bincount(self.parent,weights=elems,minlength=self.n)

    def state(self, layout):
        assert int(layout.sum())==self.n1
        cc,uc,gc=self.coarse.solve(layout)
        cf,_,gf=self.fine.solve(layout[self.parent])
        self.f_calls+=1
        pc=(self.prolong@uc)[self.fine.dof]@ROOT
        gap=gf-pc
        low=self.quadratic(gap,self.h0)
        high=self.quadratic(gap,self.h1)
        mesh_energy=self.combine(np.where(layout[self.parent],high,low))
        assert abs(mesh_energy.sum()-(cf-cc))<3e-7*cf
        return dict(layout=layout,cc=cc,cf=cf,gf=gf,
                    sf=self.combine(self.quadratic(gf,self.hdiff)),sc=self.quadratic(gc,self.hdiff),
                    mesh_energy=mesh_energy,upper_add=self.combine(self.quadratic(gf,self.u_increase)),
                    upper_remove=self.combine(self.quadratic(gf,self.u_decrease)))

    def actions(self,s,step,*,excluded=None):
        z=s["layout"]
        blocked=np.zeros(self.n,dtype=bool)
        if excluded is not None:
            blocked[excluded]=True
        neighbors=self.neighbors
        n_h=np.r_[z,False][neighbors].sum(axis=1)
        n_s=np.r_[~z,False][neighbors].sum(axis=1)
        cf,cc=s["cf"],s["cc"]
        sc,sf,err=s["sc"]/cc,s["sf"]/cf,s["mesh_energy"]/cf
        seen=set()
        chosen=[]
        for cells in self.blocks:
            hard=z[cells]
            allowed=(~blocked[cells]).all(axis=1)
            adds=cells[allowed&(~hard).all(axis=1)&(n_h[cells].sum(axis=1)>0)]
            removes=cells[allowed&hard.all(axis=1)&(n_s[cells].sum(axis=1)>0)]
            if not len(adds) or not len(removes):
                continue
            a_f=sf[adds].sum(axis=1); r_f=sf[removes].sum(axis=1)
            a_c=sc[adds].sum(axis=1); r_c=sc[removes].sum(axis=1)
            a_er=err[adds].sum(axis=1); r_er=err[removes].sum(axis=1)
            a_up=s["upper_add"][adds].sum(axis=1)/cf
            r_up=s["upper_remove"][removes].sum(axis=1)/cf
            candidates=set()
            for a_score,r_score in ((a_f,r_f),(a_c,r_c),(a_f-a_c,r_f-r_c),
                                    (a_er,r_er),(-a_up,r_up)):
                ai=np.argsort(-a_score,kind="stable")[:6]
                ri=np.argsort(r_score,kind="stable")[:6]
                candidates.update((i,j) for i in ai for j in ri)
            ordered=np.asarray(sorted(candidates))
            ia,ir=ordered.T
            fs=a_f[ia]-r_f[ir]
            cs=a_c[ia]-r_c[ir]
            us=a_up[ia]+r_up[ir]
            # The primal lower bound for the new stiffness is C_f times
            # (1-fs). The action generator allows intermediate setbacks.
            valid=(fs>=-.10)
            # Retain candidates by several phase-reallocation signals.
            criteria=(fs,cs,fs-cs,-np.arcsinh(us),a_er[ia]-r_er[ir])
            indices=[]
            for score in criteria:
                ix=np.argsort(-np.where(valid,score,-np.inf),kind="stable")[:5]
                indices.extend(k for k in ix if valid[k])
            for k in dict.fromkeys(indices):
                i,j=ordered[k]
                a,r=adds[i],removes[j]
                key=(tuple(a),tuple(r))
                if key in seen:
                    continue
                seen.add(key)
                d=np.linalg.norm(self.xy[a].mean(axis=0)-self.xy[r].mean(axis=0))
                x=np.array([cs[k],fs[k],fs[k]-cs[k],np.arcsinh(us[k]),a_f[i],r_f[j],
                            a_c[i],r_c[j],a_er[i],r_er[j],len(a)/2,n_h[a].mean()/4,n_s[r].mean()/4,
                            d,self.xy[a,0].mean(),self.xy[r,0].mean(),err.sum(),
                            self.contrast,step/6,cf/cc-1])
                chosen.append((a,r,x))
        return chosen

    def apply(self,s,proposal):
        a,r,_=proposal
        z=s["layout"].copy()
        assert not z[a].any() and z[r].all() and len(a)==len(r)
        z[a]=True
        z[r]=False
        return self.state(z)

    def fine_simp(self, raw, initial, budget):
        best=initial
        trial=raw.copy()
        for _ in range(budget//2):
            rho=self.filter @ trial
            _,_,g=self.fine.solve((rho**3)[self.parent])
            self.f_calls+=1
            grad=-3*rho**2*self.combine(self.quadratic(g,self.hdiff))
            trial=update(trial,rho,self.filter.T@grad,self.volume,.42,move=.12)
            binary=self.state(self.binarize(self.filter@trial))
            if binary["cf"]<best["cf"]:
                best=binary
        return best


def get_training(quick):
    examples=[]; targets=[]; next_states=[]
    rng=np.random.default_rng(361)
    calls=0
    for family,locations in TRAIN.items():
        if quick:
            locations=locations[:2]
        for load in locations:
            for name,phases in MATERIALS.items():
                env=Problem(family,load,phases,2)
                bases=[env.initial(s,107 if s==24 else None)[0] for s in (10,24,45)]
                caches={}
                def cached(z):
                    key=np.packbits(z).tobytes()
                    if key not in caches:
                        caches[key]=env.state(z)
                    return caches[key]
                for rep in range(20 if not quick else 10):
                    s=cached(bases[rep%3])
                    for k in range(6):
                        actions=env.actions(s,k)
                        if not actions:
                            break
                        measures=np.stack([p[2] for p in actions])
                        if rep%5==0:
                            j=np.argmax(measures[:,0])
                        elif rep%5==1:
                            j=np.argmax(measures[:,1])
                        elif rep%5==2:
                            j=np.argmin(measures[:,3])
                        elif rep%5==3:
                            j=rng.choice(np.argsort(-measures[:,1])[:8])
                        else:
                            j=rng.integers(len(actions))
                        a,r,_=actions[j]
                        z=s["layout"].copy()
                        z[a]=True; z[r]=False
                        b=cached(z)
                        new=env.actions(b,k+1)
                        examples.append(measures[j])
                        gain=100*np.log(s["cf"]/b["cf"])
                        targets.append(float(np.clip(gain,-12.,12.)))
                        next_states.append(np.stack([p[2] for p in new]) if new else np.empty((0,len(FEATURES))))
                        s=b
                calls+=env.f_calls
                print("train",family,load,name,"transitions",len(examples),"fine calls",calls,flush=True)
    return np.stack(examples),np.array(targets),next_states,calls


def fit(examples,rewards,successors,features):
    xx=examples[:,features]
    sizes=np.array([len(x) for x in successors])
    idx=np.repeat(np.arange(len(sizes)),sizes)
    expanded=np.concatenate([x[:,features] for x in successors],axis=0)
    models=[]
    target=rewards
    for _ in range(max(BUDGETS)):
        model=regressor().fit(xx,target)
        models.append(model)
        best=np.full(len(sizes),-np.inf)
        best[sizes==0]=0
        np.maximum.at(best,idx,model.predict(expanded))
        # A stop action with zero further return is always available.
        target=rewards+np.maximum(best,0.)
    return models


def rollout(env,raw,start,method,budget,models,noerr,seed):
    n0=env.f_calls
    begin=perf_counter()
    best=start
    if method=="fine-simp":
        best=env.fine_simp(raw,start,budget)
        trace=[]
    else:
        rng=np.random.default_rng(seed)
        initial=start
        s=initial
        trace=[]
        for t in range(budget):
            actions=env.actions(s,t)
            if not actions:
                break
            x=np.stack([a[2] for a in actions])
            if method=="random":
                score=rng.random(len(actions))
            elif method=="coarse-sensitivity":
                score=x[:,0]
            elif method=="fine-sensitivity":
                score=x[:,1]
            elif method=="one-step":
                score=models[0].predict(x)
            elif method=="fitted-q":
                score=models[budget-t-1].predict(x)
            else:
                score=noerr[budget-t-1].predict(x[:,WITHOUT])
            k=int(np.argmax(score))
            a,r,f=actions[k]
            new=env.apply(s,actions[k])
            trace.append(dict(t=t,remove=" ".join(map(str,r)),add=" ".join(map(str,a)),
                              c_old=s["cf"],c_new=new["cf"],cc_old=s["cc"],cc_new=new["cc"],
                              local_gap_add=f[8],local_gap_remove=f[9],material_count=int(new["layout"].sum())))
            if new["cf"] < best["cf"]:
                best=new
            s=new
    return best,trace,env.f_calls-n0,perf_counter()-begin


def main(quick):
    start=perf_counter()
    data,reward,future,training_calls=get_training(quick)
    generation=perf_counter()-start
    start=perf_counter()
    model=fit(data,reward,future,FEATURES)
    ablated=fit(data,reward,future,WITHOUT)
    fitting=perf_counter()-start
    rows=[]; events=[]; maps=[]
    for case_id,(family,loads) in enumerate(TEST.items()):
        for j,load in enumerate(loads if not quick else loads[:1]):
            for material,phases in MATERIALS.items():
                env=Problem(family,load,phases,4 if not quick else 2)
                for initial_steps,seed in ((15,None),(38,117)):
                    initial,raw=env.initial(initial_steps,seed)
                    reference=env.state(initial)
                    case=dict(family=family,case=j,material=material,initial_steps=initial_steps)
                    for budget in BUDGETS:
                        for mode in METHODS:
                            got,trace,used,elapsed=rollout(env,raw,reference,mode,budget,model,ablated,31)
                            assert used<=budget and got["layout"].sum()==reference["layout"].sum()
                            gain=1-got["cf"]/reference["cf"]
                            row=dict(**case,mode=mode,budget=budget,used=used,time_s=elapsed,initial=reference["cf"],
                                     final=got["cf"],gain=gain,edit=int(np.sum(got["layout"]!=reference["layout"])))
                            rows.append(row)
                            if budget==6:
                                events.extend(dict(**case,mode=mode,**t) for t in trace)
                                maps.append(dict(**case,mode=mode,nx=env.coarse.nx,ny=env.coarse.ny,
                                    x=" ".join(map(str,env.coarse.x)), y=" ".join(map(str,env.coarse.y)),
                                    initial_bits="".join("1" if v else "0" for v in initial),
                                    final_bits="".join("1" if v else "0" for v in got["layout"])))
                    print("holdout",family,j,material,initial_steps,
                          {r["mode"]:round(100*r["gain"],3) for r in rows[-len(METHODS):]},flush=True)
    root=Path("results")
    for name,data in (("direct_rl",rows),("direct_rl_steps",events),("direct_rl_layouts",maps)):
        with (root/f'{name}{ "_quick" if quick else ""}.csv').open("w",encoding="utf-8",newline="") as f:
            wr=csv.DictWriter(f,fieldnames=data[0])
            wr.writeheader(); wr.writerows(data)
    with (root/f'direct_training{ "_quick" if quick else ""}.csv').open("w",encoding="utf-8",newline="") as f:
        wr=csv.writer(f)
        wr.writerow(("transitions","fine_calls","generation_s","fit_s","quick"))
        wr.writerow((len(reward),training_calls,generation,fitting,quick))
    print("generation",generation,"fitting",fitting,"training calls",training_calls,flush=True)


if __name__=="__main__":
    argument=argparse.ArgumentParser(description=__doc__)
    argument.add_argument("--quick",action="store_true")
    main(argument.parse_args().quick)


