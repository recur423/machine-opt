"""Measure action features and collect finite-element transitions on training geometries."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import blake2s
from time import perf_counter

import numpy as np
import pandas as pd

from buckling_binary_rl_data import CONFIG, REF, path
from buckling_paired_exchange_cross_column import Mixed, CAP, BUCKLING_FLOOR


TRAIN_WIDTH=6


class Model(Mixed):
    def __init__(self,n,s,t,division=1,*,cap=CAP,floor=BUCKLING_FLOOR):
        super().__init__(n,s,t,division,maximum=3)
        self.cap=cap
        self.floor=floor
        self.length=CONFIG[n].length
        c=CONFIG[n]
        self.geometry=np.array([c.length,c.link_position,c.link_width,c.bias,c.reserve_lower,c.reserve_x_lower,
                                c.reserve_x_upper,c.lower_height,c.upper_height,c.tag=="Shore95"])
        self.tags=np.asarray(self.operations,dtype=int)
        self.width=len(self.operations)
        self.projection_checks=0
        self.projection_seconds=0.

    def measure(self,mask,full=False,*,spectrum_solver=None):
        record=super().measure(mask,full=full,spectrum_solver=spectrum_solver)
        record["passed"]=bool(max(record["axial"],record["lateral"])<=self.cap*(1.+1.e-10)
                              and record["buckling"]>=self.floor)
        return record

    def edges(self,mask,*,include_all=False):
        start=perf_counter()
        taken,filled=mask
        dr=np.array([bool(taken&(1<<i)) for i in range(self.width)])
        ar=np.array([bool(filled&(1<<i)) for i in range(self.width)])
        pending=np.flatnonzero(~dr)
        destination=np.flatnonzero(~ar)
        if not len(pending):
            return [],0
        assert self.visited[mask]["passed"]
        rho=self.layout(mask)
        estimated=[]
        energies=[]
        for engine,f,weak,q,root in self.models:
            _,_,factor,u,*_=engine.assemble(rho,f,soft_scale=weak)
            v=np.zeros_like(u)
            v[engine.free]=factor.solve(q)
            fields=np.column_stack((u,v))[engine.mesh.dof]
            actual=np.array([f@u,q@v[engine.free]])
            delta=engine.k1-engine.k0*weak[:,None,None]
            strain=np.einsum("eia,eij,eja->ea",fields,delta,fields,optimize=True)
            by_cell=np.column_stack([np.bincount(engine.parent,weights=strain[:,j],minlength=len(rho))
                                     for j in range(2)])
            lost=by_cell[self.tags[pending,2]]
            gained=by_cell[self.tags[destination,3]]
            total=actual[None,None,:]+gained[None,:,:]-lost[:,None,:]
            assert (total>0.).all()
            estimated.append(actual**2/total/root[:2])
            energies.append((lost/actual,gained/actual))
        self.projection_checks+=2
        joint=np.stack(estimated,axis=2)
        major=joint.max(axis=(2,3))
        admissible = np.ones(major.shape, dtype=bool) if include_all else major<=self.cap*(1.+1.e-10)
        indices = np.argwhere(admissible)
        dr_rate=np.array([dr[self.tags[:,0]==i].mean() if (self.tags[:,0]==i).any() else 0. for i in range(3)])
        ar_rate=np.array([ar[self.tags[:,0]==i].mean() if (self.tags[:,0]==i).any() else 0. for i in range(3)])
        drop=self.tags[pending]
        add=self.tags[destination]
        oldcols=drop[:,1]/self.length
        newcols=add[:,1]/self.length
        present=self.visited[mask]
        common=np.r_[self.geometry,dr.mean(),self.width,present["axial"],present["lateral"],
                     present["buckling"],self.cap,self.floor,dr_rate,ar_rate]
        def neighbors(position):
            row,column=divmod(int(position),self.length)
            row_layout=rho[row*self.length:(row+1)*self.length]
            return [float(row_layout[column+t]) if 0<=column+t<self.length else 0. for t in (-2,-1,1,2)]
        near_drop=np.array([neighbors(x) for x in drop[:,2]])
        near_add=np.array([neighbors(x) for x in add[:,3]])
        if not len(indices):
            self.projection_seconds+=perf_counter()-start
            return [],major.size
        i,j=indices.T
        k,m=pending[i],destination[j]
        rm,av=drop[i],add[j]
        score=major[i,j]
        preserve=score+.007*(near_drop[i,1:3].sum(axis=1)-near_add[j,1:3].sum(axis=1))
        loc=np.column_stack((rm[:,0],av[:,0],rm[:,2]//self.length,av[:,3]//self.length,
                             oldcols[i],newcols[j],abs(oldcols[i]-newcols[j]),rm[:,0]==av[:,0],k==m))
        estimates=[joint[i,j].reshape(len(i),4),*[M for b,g in energies for M in (b[i],g[j])]]
        features=np.column_stack((np.broadcast_to(common,(len(i),len(common))),loc,near_drop[i],
                                  near_add[j],*estimates)).astype(np.float32)
        assert np.isfinite(features).all()
        options=[((taken|(1<<int(a)),filled|(1<<int(b))),float(l),float(p),x)
                 for a,b,l,p,x in zip(k,m,score,preserve,features)]
        self.projection_seconds+=perf_counter()-start
        return options,major.size-len(options)


def quality(env,k):
    a=env.visited[k]
    return max(a["axial"],a["lateral"]),-a["buckling"],k


def gather(job):
    n,t=job
    dest=path(f"{n}_binary_rl_transitions").with_suffix(".npz")
    if dest.exists():
        saved=np.load(dest)
        return dict(case=n,target=t,transitions=len(saved["y"]),measured=int(saved["measured"]),
                    steps=int(saved["achieved"]),required=int(saved["required"]))
    env=Model(n,REF,t)
    start=(0,0)
    env.measure(start)
    frontier=[start]
    x=[]
    y=[]
    parents=[]
    kids=[]
    seed=int.from_bytes(blake2s(n.encode(),digest_size=4).digest(),"big")
    rng=np.random.default_rng(seed)
    deepest=0
    for stage in range(env.width):
        detected={}
        for s in frontier:
            proposals,_=env.edges(s)
            energy=sorted(range(len(proposals)),key=lambda j:(proposals[j][1],proposals[j][0]))
            continuity=sorted(range(len(proposals)),key=lambda j:(proposals[j][2],proposals[j][0]))
            sampled=rng.choice(len(proposals),min(3,len(proposals)),replace=False)
            action=list(dict.fromkeys(energy[:8]+continuity[:6]+sampled.tolist()))
            for j in action:
                nxt,lb,_,feature=proposals[j]
                r=env.measure(nxt)
                assert max(r["axial"],r["lateral"])>=lb-5.e-8
                x.append(feature)
                y.append(bool(r["passed"]))
                parents.append(s)
                kids.append(nxt)
                if r["passed"]:
                    detected[nxt]=True
        if not detected:
            break
        order=sorted(detected,key=lambda k:quality(env,k))
        frontier=order[:TRAIN_WIDTH-1]
        if len(order)>=TRAIN_WIDTH:
            frontier.append(order[int(rng.integers(TRAIN_WIDTH-1,len(order)))])
        deepest+=1
    np.savez_compressed(dest,x=np.asarray(x,dtype=np.float32),y=np.asarray(y,dtype=bool),
                        parent=np.asarray(parents,dtype=np.int64),child=np.asarray(kids,dtype=np.int64),
                        achieved=deepest,required=env.width,measured=len(env.visited)-1)
    out=dict(case=n,target=t,transitions=len(x),measured=len(env.visited)-1,steps=deepest,required=env.width)
    print("training binary transitions",out,flush=True)
    return out


if __name__=="__main__":
    targets=pd.read_csv(path("binary_search_rl_fit_targets"))
    chosen=[(x.case,x.target) for x in targets.itertuples() if x.regions]
    with ProcessPoolExecutor(max_workers=5) as pool:
        rows=pd.DataFrame(pool.map(gather,chosen))
    rows.to_csv(path("binary_search_rl_training_summary"),index=False)
    print(rows.to_string(index=False),flush=True)
