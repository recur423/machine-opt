"""Fixed-size, dual-load material exchanges with a soft-phase strain constraint."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

import patch_adjoint
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from credit_control import FRESH, FRESH_SHAPES, MATERIALS_FRESH, STARTS, save_rows
from exchange_interaction_expanded import modified
from multiload_coarse_policy import TEST_LOAD, TEST_SHAPE, TEST_STARTS
from multiload_planning import action_fields, layout_key
from pilot import ROOT, update
from rl_redesign import BASE_LOAD
from rl_topology import Problem


CAP = 1.
TAIL_FRACTION = .05
FEASIBILITY_TOL = 1e-8
ID = ["family","material","warm"]
EXTERNAL_LOAD = {
    "cantilever": ((.267, -.260), (.748, .257)),
    "mbb": ((.178, .154), (.326, -.170)),
    "bracket": ((.651, -.218), (.847, .242)),
    "threepoint": ((.404, 0.), (.647, 0.)),
}
EXTERNAL_SHAPE = {
    "cantilever": (30, 18), "mbb": (30, 16),
    "bracket": (26, 22), "threepoint": (32, 14),
}
EXTERNAL_STARTS = ((35, 470), (61, 723))
PATCH_CENTER = {
    "cantilever": (.58,.51), "mbb": (.49,.61),
    "bracket": (.37,.64), "threepoint": (.51,.47),
}

FEATURES = [
    "coarse_g_a", "coarse_g_b", "coarse_s_a", "coarse_s_b", "coarse_g", "coarse_s",
    "additive_cost", "additive_s", "compatible_fraction", "attenuation_a", "attenuation_b",
    "hard_x", "hard_y", "soft_x", "soft_y", "exchange_distance", "log_contrast", "soft_nu",
    "log_c_b_over_a", "log_s_b_over_a", "nx_over_ny", "load_a_x", "load_a_horizontal",
    "load_b_x", "load_b_horizontal",
]


def gauss_gradients(division):
    signs = np.array([[-1,-1],[1,-1],[1,1],[-1,1]])
    points = (-1/np.sqrt(3), 1/np.sqrt(3))
    matrices=[]
    for a,b in product(points,repeat=2):
        x = signs[:,0]*(1+signs[:,1]*b)/2
        y = signs[:,1]*(1+signs[:,0]*a)/2
        bmat = np.zeros((3,8))
        bmat[0,::2], bmat[1,1::2] = x,y
        bmat[2,::2], bmat[2,1::2] = y,x
        matrices.append(bmat*division)
    return np.stack(matrices)


def distortional_squared(strain, nu):
    xx,yy,xy = np.moveaxis(strain,2,0)
    zz = -nu[:,None,None]/(1-nu[:,None,None])*(xx+yy)
    mean = (xx+yy+zz)/3
    return (2/3)*((xx-mean)**2+(yy-mean)**2+(zz-mean)**2+.5*xy**2)


def check_strain_operator():
    expected=np.array([.2,-.1,.15])
    for division in (1,2,4,8):
        x,y=np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]]).T/division
        u=np.c_[.2*x+.075*y,-.1*y+.075*x].ravel()
        calculated=gauss_gradients(division)@u
        np.testing.assert_allclose(calculated,np.tile(expected,(4,1)),rtol=1e-14,atol=1e-15)
        rigid=np.c_[-y,x].ravel()
        np.testing.assert_allclose(gauss_gradients(division)@rigid,0,rtol=0,atol=1e-15)


class ElasticStrain:
    def __init__(self, envs, division, phases, eligible, *, protected=None, adjoint=False, random_sites=False, patch_scale=1., soft_field=None, boundary_operator=None):
        self.envs=envs
        self.env=envs[0]
        self.mesh=self.env.fine
        self.division=division
        self.laws=phases
        assert all(np.array_equal(self.mesh.free, env.fine.free) for env in envs)
        self.f=np.column_stack([env.fine.f for env in envs])
        self.gradients=gauss_gradients(division)
        self.eligible=eligible
        self.patch_counts=np.bincount(self.env.parent,minlength=self.env.n)
        assert (self.patch_counts==division**2).all()
        self.protected=protected
        self.boundary_operator=boundary_operator
        self.soft_field=None if soft_field is None else np.broadcast_to(soft_field,(self.env.n,))
        assert self.soft_field is None or (self.soft_field>0).all()
        zone_scale=np.asarray(patch_scale, dtype=float)
        self.patch_stiffness=None
        if (zone_scale!=1).any():
            assert protected is not None and np.all(zone_scale>0)
            design_scale=np.ones(self.env.n)
            design_scale[protected]=zone_scale
            self.patch_stiffness=design_scale[self.env.parent,None,None]
        self.adjoint=adjoint
        self.random_sites=random_sites
        assert not adjoint or protected is not None
        self.top=(int(np.ceil(TAIL_FRACTION*(self.env.n-self.env.n1))) if protected is None
                  else int(protected.sum()))
        self.calls=0

    def strain_statistic(self, patch, layout):
        selected=patch[(~layout)&self.eligible]
        assert len(selected)>=self.top
        return np.partition(selected,-self.top,axis=0)[-self.top:].mean(axis=0)

    def strain_gradient(self, factor, patch, strain, displacement):
        return patch_adjoint.zone_gradient(self.mesh,factor,self.gradients,self.protected,patch,
                                           strain,displacement,self.laws[1][1],self.soft_field)

    def solve(self, layout, *, states=False, verify=False, displacements=False):
        mesh,env=self.mesh,self.env
        assert int(layout.sum())==env.n1
        if self.protected is not None:
            assert not layout[self.protected].any()
        hard=layout[env.parent]
        soft_k=mesh.k0 if self.soft_field is None else self.soft_field[env.parent,None,None]*mesh.k0
        stiffness=np.where(hard[:,None,None],mesh.k1,soft_k)
        if self.patch_stiffness is not None:
            stiffness*=self.patch_stiffness
        k=coo_matrix((stiffness.ravel(),(mesh.rows,mesh.cols)),shape=(mesh.n,mesh.n)).tocsc()
        if self.boundary_operator is not None:
            k=k+self.boundary_operator
        free=mesh.free
        active=k[free,:][:,free]
        u=np.zeros_like(self.f)
        factor=splu(active)
        u[free]=factor.solve(self.f[free])
        self.calls+=1
        assert np.linalg.norm(active@u[free]-self.f[free])<1e-7
        c=np.sum(u*self.f,axis=0)
        element_u=u[mesh.dof]
        strain=np.einsum("gkd,edl->egkl",self.gradients,element_u,optimize=True)
        nu=np.where(hard,self.laws[0][1],self.laws[1][1])
        squared=distortional_squared(strain,nu).mean(axis=1)
        patch=np.sqrt(np.stack([
            np.bincount(env.parent,weights=squared[:,i],minlength=env.n)/self.patch_counts
            for i in range(self.f.shape[1])
        ],axis=1))
        tail=self.strain_statistic(patch,layout)
        if verify:
            if self.patch_stiffness is None and self.soft_field is None and self.boundary_operator is None:
                direct=np.array([problem.fine.solve(hard)[0] for problem in self.envs])
            else:
                from scipy.sparse.linalg import spsolve
                direct=np.array([load@spsolve(active,load) for load in self.f[free].T])
            np.testing.assert_allclose(c,direct,rtol=1e-8,atol=0)
            xx,yy,xy=np.moveaxis(strain,2,0)
            pr=nu[:,None,None]
            modulus=np.where(hard,1.,self.laws[1][0]/self.laws[0][0])[:,None,None]
            if self.soft_field is not None:
                modulus*=np.where(hard,1.,self.soft_field[env.parent])[:,None,None]
            if self.patch_stiffness is not None:
                modulus*=self.patch_stiffness
            energy=modulus*(xx*xx+yy*yy+2*pr*xx*yy+(1-pr)*xy*xy/2)/(1-pr*pr)
            structural=energy.mean(axis=1).sum(axis=0)/self.division**2
            if self.boundary_operator is not None:
                structural+=np.sum(u*(self.boundary_operator@u),axis=0)
            np.testing.assert_allclose(structural,c,rtol=1e-8,atol=0)
        if states:
            assert self.division==1
            s=[]
            for i,problem in enumerate(self.envs):
                g=element_u[:,:,i]@ROOT
                slope=problem.quadratic(g,problem.hdiff)
                add=problem.quadratic(g,problem.u_increase)
                remove=problem.quadratic(g,problem.u_decrease)
                if self.soft_field is not None:
                    soft=self.soft_field
                    e0=problem.quadratic(g,problem.h0)
                    e1=problem.quadratic(g,problem.h1)
                    slope=e1-soft*e0
                    add=soft**2*(add+e0)-soft*e0
                    remove=(remove+e1)/soft-e1
                s.append(dict(layout=layout,cf=c[i],cc=c[i],sf=slope,sc=slope,mesh_energy=np.zeros(env.n),
                              upper_add=add,upper_remove=remove))
            if self.adjoint:
                derivative=self.strain_gradient(factor,patch,strain,u)
                for i,state in enumerate(s):
                    state["ds"]=derivative[:,i]
            return np.r_[c,tail],patch,s
        response=np.r_[c,tail]
        return (response,u) if displacements else response


def hotspot_moves(env, layout, per_cell, states, initial):
    pairs=env.blocks[1]
    hard=layout[pairs]
    n_h=np.r_[layout,False][env.neighbors].sum(axis=1)
    n_s=np.r_[~layout,False][env.neighbors].sum(axis=1)
    soft_blocks=pairs[(~hard).all(axis=1)&(n_h[pairs].sum(axis=1)>0)]
    hard_blocks=pairs[hard.all(axis=1)&(n_s[pairs].sum(axis=1)>0)]
    if not len(soft_blocks) or not len(hard_blocks):
        return []
    severity=per_cell/initial[2:]
    scores=severity[soft_blocks].sum(axis=1)
    keep=np.unique(np.argsort(-scores,axis=0,kind="stable")[:2])
    loss=np.stack([s["sf"]/s["cf"] for s in states]).mean(axis=0)
    drops=hard_blocks[np.argsort(loss[hard_blocks].sum(axis=1),kind="stable")[:3]]
    return [(a,r,None) for a,r in product(soft_blocks[keep],drops)]


def constraints(values, initial):
    relative=values/initial
    return relative[:,:2].max(axis=1),relative[:,2:].max(axis=1)


def feasible(cost, severity):
    return np.where(severity<=CAP+FEASIBILITY_TOL,cost,np.inf)


def step_choice(values, initial):
    g,s=constraints(values,initial)
    ok=s<=CAP+FEASIBILITY_TOL
    return int(np.lexsort((g,np.where(ok,g,s),~ok))[0])


def holder(one, two, initial):
    g1,s1=constraints(one,initial)
    g2,s2=constraints(two,initial)
    return np.minimum(1.,np.minimum(feasible(g1,s1),feasible(g2,s2)))


def expand(model, layout, step, initial, stop=None):
    c,patch,states=model.solve(layout,states=True)
    if initial is None:
        initial=c
    allowed={}
    for env,state in zip(model.envs,states):
        for a,r,_ in env.actions(state,step):
            if len(a)==2 and (model.protected is None or not model.protected[a].any()):
                allowed[(tuple(a),tuple(r))]=(a,r,None)
    conventional=set(allowed)
    if model.protected is None:
        graded=np.where(model.eligible[:,None],patch,0.)
        for a,r,_ in hotspot_moves(model.env,layout,graded,states,initial):
            allowed.setdefault((tuple(a),tuple(r)),(a,r,None))
    tangent=None
    if model.adjoint:
        tangent=np.column_stack([-state["sf"] for state in states]+[state["ds"] for state in states])
        proposed=patch_adjoint.moves(model.env,model.protected,layout,tangent,c,initial)
        if model.random_sites:
            new=[a for a in proposed if (tuple(a[0]),tuple(a[1])) not in conventional
                 and layout_key(modified(layout,a))!=stop]
            blocked=set(conventional)
            if stop is not None:
                previous=np.unpackbits(np.frombuffer(stop,dtype=np.uint8))[:layout.size].astype(bool)
                undo_a=tuple(np.flatnonzero(previous & ~layout))
                undo_r=tuple(np.flatnonzero(layout & ~previous))
                blocked.add((undo_a,undo_r))
                blocked.add((undo_a[::-1],undo_r))
                blocked.add((undo_a,undo_r[::-1]))
                blocked.add((undo_a[::-1],undo_r[::-1]))
            proposed=patch_adjoint.random_moves(model.env,model.protected,layout,blocked,len(new))
        for a,r,_ in proposed:
            allowed.setdefault((tuple(a),tuple(r)),(a,r,None))
    actions,layouts,feature_new=[],[],[]
    for identity,act in allowed.items():
        trial=modified(layout,act)
        if layout_key(trial)!=stop:
            if tangent is not None:
                a,r,_=act
                act=(a,r,c+tangent[a].sum(axis=0)-tangent[r].sum(axis=0))
            actions.append(act)
            layouts.append(trial)
            feature_new.append(identity not in conventional)
    raw=np.stack([model.solve(z) for z in layouts]) if layouts else np.empty((0,4))
    return c,patch,actions,layouts,raw,feature_new


def features(model, actions, values, initial, patch, loads, *, current=None):
    relative=values/initial
    g,s=constraints(values,initial)
    mask=[set(np.r_[a,r]) for a,r,_ in actions]
    disjoint=np.array([[a.isdisjoint(b) for b in mask] for a in mask])
    reference=1. if current is None else current/initial
    pair=relative[:,None,:]+relative[None,:,:]-reference
    pair_g=pair[:,:,:2].max(axis=2)
    pair_s=pair[:,:,2:].max(axis=2)
    pair_ok=np.where(disjoint,feasible(pair_g,pair_s),np.inf)
    best=np.maximum(0.,np.minimum(1.,np.minimum(feasible(g,s),pair_ok.min(axis=1))))
    pair_strain=np.minimum(s,np.where(disjoint,pair_s,np.inf).min(axis=1))
    a_coords=np.stack([model.env.xy[a].mean(axis=0) for a,_,_ in actions])
    r_coords=np.stack([model.env.xy[r].mean(axis=0) for _,r,_ in actions])
    attenuation=np.stack([(patch[a]/initial[2:]).mean(axis=0) for a,_,_ in actions])
    invariant=(model.env.contrast*np.log(10),model.laws[1][1],np.log(initial[1]/initial[0]),
               np.log(initial[3]/initial[2]),model.env.coarse.nx/model.env.coarse.ny,*loads[0],*loads[1])
    x=np.c_[relative,g,s,best,pair_strain,disjoint.mean(axis=1),attenuation,a_coords,r_coords,
            np.linalg.norm(a_coords-r_coords,axis=1),np.tile(invariant,(len(actions),1))]
    assert np.isfinite(x).all() and x.shape==(len(actions),len(FEATURES))
    return x


def dual_initial(envs, steps, seed):
    """Optimize a smooth dual-load objective before discretizing to the fixed volume."""
    env=envs[0]
    rng=np.random.default_rng(seed)
    raw=.42+rng.normal(0,.06,env.n)
    raw+=.42-env.volume@raw
    reference=np.array([load.coarse.solve(np.full(env.n,.42**3))[0] for load in envs])
    for _ in range(steps):
        projected=env.filter@raw
        response=[load.coarse.solve(projected**3) for load in envs]
        relative=np.array([item[0] for item in response])/reference
        weights=(relative/relative.max())**7
        weights/=weights.sum()
        stress=np.stack([load.quadratic(item[2],load.hdiff) for load,item in zip(envs,response)])
        gradient=-3*projected**2*((weights/reference)@stress)
        raw=update(raw,projected,env.filter.T@gradient,env.volume,.42,move=.12)
    return env.binarize(env.filter@raw)


def run_case(case):
    split,family,material,warm,seed,division,*options=case
    dual_start,fixed_patch,adjoint,random_sites=(options+[False]*4)[:4]
    phase=MATERIALS_FRESH[material]
    if split=="train":
        paired,shape=FRESH[family],FRESH_SHAPES[family]
    elif split=="external":
        paired,shape=EXTERNAL_LOAD[family],EXTERNAL_SHAPE[family]
    else:
        paired,shape=TEST_LOAD[family],TEST_SHAPE[family]
    first_envs=[Problem(family,load,phase,1,shape=shape) for load in paired]
    if dual_start:
        start=dual_initial(first_envs,warm,seed)
    else:
        reference=Problem(family,BASE_LOAD[family],phase,1,shape=shape)
        start,raw=reference.initial(warm,seed)
    fine_envs=[Problem(family,load,phase,division,shape=shape) for load in paired]
    ref=first_envs[0].fine
    protected=None
    if fixed_patch:
        center_x,center_y=np.floor(np.array(PATCH_CENTER[family])*shape).astype(int)
        protected=(abs(ref.x-center_x)<=1)&(abs(ref.y-center_y)<=1)
        assert protected.sum()==9
        start=reference.binarize(np.where(protected,-np.inf,reference.filter@raw))
    boundary=ref.fixed|np.logical_or.reduce([env.fine.f!=0 for env in first_envs])
    eligible=~boundary[ref.dof].any(axis=1)
    assert eligible.sum()>ref.dof.shape[0]*.5
    if protected is not None:
        assert not np.any(protected & ~eligible)
        eligible=protected
    coarse=ElasticStrain(first_envs,1,phase,eligible,protected=protected,adjoint=adjoint,random_sites=random_sites)
    fine=ElasticStrain(fine_envs,division,phase,eligible,protected=protected)
    begin=perf_counter()
    c0,patch,actions,layouts,c1,extra=expand(coarse,start,0,None)
    assert len(actions)>1 and np.isfinite(c0).all() and (c0>0).all()
    x=features(coarse,actions,c1,c0,patch,paired)
    derivative_error=max(patch_adjoint.validate_derivative(coarse,start,c0,actions[j],actions[j][-1])
                         for j in sorted({0,len(actions)//2,len(actions)-1})) if adjoint else 0.
    c2,ends,actions2,unconstrained,second_counts=[],[],[],[],[]
    for z in layouts:
        current,_,second,children,after,_=expand(coarse,z,1,c0,layout_key(start))
        if children:
            j=step_choice(after,c0)
            j_free=int(np.argmin(constraints(after,c0)[0]))
            ends.append(children[j])
            actions2.append(second[j])
            unconstrained.append(children[j_free])
            c2.append(after[j])
        else:
            ends.append(z)
            unconstrained.append(z)
            actions2.append(([],[],None))
            c2.append(current)
        second_counts.append(len(children))
    c2=np.stack(c2)
    coarse_seconds=perf_counter()-begin
    cache={layout_key(start):fine.solve(start,verify=True)}

    def observe(items):
        r=[]
        for z in items:
            key=layout_key(z)
            if key not in cache:
                cache[key]=fine.solve(z)
            r.append(cache[key])
        return np.stack(r)

    f0=cache[layout_key(start)]
    f1,f2,f2_free=(observe(seq) for seq in (layouts,ends,unconstrained))
    fine_end=holder(f1,f2,f0)
    near_true=int(np.argmin(fine_end))
    np.testing.assert_allclose(fine.solve(ends[near_true],verify=True),f2[near_true],rtol=1e-8)
    f1_g,f1_s=constraints(f1,f0)
    f2_g,f2_s=constraints(f2,f0)
    free_g,free_s=constraints(f2_free,f0)
    coarse_end=holder(c1,c2,c0)
    meta=dict(split=split,family=family,material=material,warm=warm,seed=seed,division=division,
              hard_count=int(start.sum()),eligible_count=int(eligible.sum()),tail_count=fine.top,
              c0_a=f0[0],c0_b=f0[1],s0_a=f0[2],s0_b=f0[3],
              coarse_factorizations=coarse.calls,fine_factorizations=fine.calls,
              coarse_seconds=coarse_seconds,derivative_error=derivative_error,
              protected_cells="" if protected is None else " ".join(map(str,np.flatnonzero(protected))))
    linear_names=("linear_c_a","linear_c_b","linear_s_a","linear_s_b")
    return [dict(**meta,index=j,**action_fields(a,"step1"),**action_fields(b,"step2"),
                 **(dict(zip(linear_names,a[-1]/c0)) if adjoint else {}),
                 hotspot_extra=new,**dict(zip(FEATURES,v)),fine_g1=f1_g[j],fine_s1=f1_s[j],
                 fine_g2=f2_g[j],fine_s2=f2_s[j],fine_free_g2=free_g[j],fine_free_s2=free_s[j],
                 fine_now=min(1.,feasible(f1_g[j],f1_s[j])),fine_end=fine_end[j],coarse_end=coarse_end[j],
                 fine_c1_a=f1[j,0],fine_c1_b=f1[j,1],fine_s1_a=f1[j,2],fine_s1_b=f1[j,3],
                 fine_c2_a=f2[j,0],fine_c2_b=f2[j,1],fine_s2_a=f2[j,2],fine_s2_b=f2[j,3],
                 second_candidates=second_counts[j])
            for j,(a,b,new,v) in enumerate(zip(actions,actions2,extra,x))]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("split",choices=("train","test","external"))
    parser.add_argument("--division",type=int,default=2)
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--pilot",action="store_true")
    parser.add_argument("--dual-start",action="store_true")
    parser.add_argument("--fixed-patch",action="store_true")
    parser.add_argument("--patch-adjoint",action="store_true")
    parser.add_argument("--patch-random",action="store_true")
    args=parser.parse_args()
    if args.patch_random and not args.patch_adjoint:
        parser.error("--patch-random uses the same extra action count as --patch-adjoint")
    if args.patch_adjoint and not args.fixed_patch:
        parser.error("--patch-adjoint requires a fixed soft patch")
    if args.dual_start and args.fixed_patch:
        parser.error("use the dual-load start and fixed patch in separate trials")
    check_strain_operator()
    starts={"train":STARTS["fresh"],"test":TEST_STARTS,"external":EXTERNAL_STARTS}[args.split]
    jobs=[(args.split,f,m,w,s,args.division,args.dual_start,args.fixed_patch,args.patch_adjoint,args.patch_random)
          for f,m,(w,s) in product(FRESH,MATERIALS_FRESH,starts)]
    if args.pilot:
        jobs=[job for job in jobs if job[2]=="VeroWhite–Shore70" and job[3]==starts[0][0]]
    all_rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for job,rows in zip(jobs,pool.map(run_case,jobs)):
            all_rows.extend(rows)
            best=min(row["fine_end"] for row in rows)
            print(job[1:4],len(rows),sum(row["fine_s1"]>CAP+FEASIBILITY_TOL for row in rows),
                  "best feasible gain",round(100*(1-best),4),flush=True)
    tag=("_pilot" if args.pilot else "")+("_dualstart" if args.dual_start else "")+("_fixedpatch" if args.fixed_patch else "")
    tag+= "_adjoint" if args.patch_adjoint else ""
    tag+= "_random" if args.patch_random else ""
    save_rows(Path("results")/f"strain_exchange_{args.split}_{args.division}x{tag}.csv",all_rows)


if __name__=="__main__":
    main()



