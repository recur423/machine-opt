"""Material exchanges before and after observation of the fixed patch modulus."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix

import patch_adjoint

from credit_control import FRESH,MATERIALS_FRESH,STARTS,save_rows
from exchange_interaction_expanded import modified
from fixed_patch_rollout import ready
from multiload_planning import action_fields,layout_key
from rl_redesign import BASE_LOAD
from rl_topology import Problem
from strain_exchange import CAP,EXTERNAL_STARTS,FEASIBILITY_TOL,ElasticStrain,expand


SCALES=(.5,1.,2.)
NOMINAL=1
NO_MOVE=([],[],None)
ZONE_CENTERS={
    "cantilever":((.35,.50),(.70,.50)), "mbb":((.30,.60),(.70,.60)),
    "bracket":((.25,.65),(.66,.65)), "threepoint":((.36,.47),(.66,.47)),
}


class Scenario(ElasticStrain):
    def __init__(self,envs,division,phase,patch,scale,zones=None,design_defect=False,pad_pair=None):
        patch_scale,soft_field=(1.,scale) if design_defect else (scale,None)
        support=pad_operator(envs[0].fine,division,pad_pair) if pad_pair is not None else None
        super().__init__(envs,division,phase,patch,protected=patch,adjoint=division==1,
                         patch_scale=patch_scale,soft_field=soft_field,boundary_operator=support)
        self.responses={}
        self.zones=zones
        self.limits=None
        self.zone_measures=None

    def strain_statistic(self, patch, layout):
        if self.zones is None:
            return super().strain_statistic(patch,layout)
        self.zone_measures=np.stack([patch[zone].mean(axis=0) for zone in self.zones])
        return (self.zone_measures/self.limits).max(axis=0) if self.limits is not None else self.zone_measures.max(axis=0)

    def strain_gradient(self,factor,patch,strain,displacement):
        if self.zones is None:
            return super().strain_gradient(factor,patch,strain,displacement)
        active=np.argmax(self.zone_measures/self.limits,axis=0)
        derivative=np.stack([patch_adjoint.zone_gradient(self.mesh,factor,self.gradients,zone,patch,
                                                         strain,displacement,self.laws[1][1])
                             for zone in self.zones])
        cells=np.arange(self.env.n)[:,None]
        columns=np.arange(2)[None,:]
        return derivative[active[None,:],cells,columns]/self.limits[active,columns[0]]

    def solve(self, layout, *, states=False, verify=False):
        key=layout_key(layout)
        if states:
            response=super().solve(layout,states=True)
            self.responses[key]=response[0]
            return response
        if key not in self.responses or verify:
            self.responses[key]=super().solve(layout,verify=verify)
        return self.responses[key]


def risk_and_cost(response,reference):
    relative=response/reference
    return relative[...,:2].max(axis=-1),relative[...,2:].max(axis=-1)


def key_order(g,r):
    failed=r>CAP+FEASIBILITY_TOL
    return (failed,np.maximum(0.,r-CAP)*failed,g)


def strict_order(g,r):
    """Aggregate feasibility, positive constraint violation, then normalized compliance."""
    components=key_order(g,r)
    return tuple(np.asarray(t).mean(axis=-1) for t in components)


def choose_single(g,r):
    invalid,excess,cost=key_order(g,r)
    return int(np.lexsort((cost,excess,invalid))[0])


def choose_multi(g,r):
    viol,excess,cost=strict_order(g,r)
    return int(np.lexsort((cost,excess,viol))[0])


def pool(models,z,step,coarse0):
    catalogue={}
    for model in models:
        _,_,acts,layouts,_,_=expand(model,z,step,coarse0)
        catalogue.update({layout_key(layout):(act,layout) for act,layout in zip(acts,layouts)})
    return list(catalogue.values())


def measure(models, options):
    return np.array([[m.solve(layout) for m in models] for _,layout in options])


def shortlist(metrics, reference, width=2):
    g,r=risk_and_cost(metrics,reference)
    buckets=[]
    for k in range(g.shape[1]):
        invalid,excess,cost=key_order(g[:,k],r[:,k])
        buckets.extend(np.lexsort((cost,excess,invalid))[:width])
    viol,excess,cost=strict_order(g,r)
    buckets.extend(np.lexsort((cost,excess,viol))[:width])
    return list(dict.fromkeys(int(x) for x in buckets))


def undo(arc):
    return (arc[1],arc[0],None)


def establish_zones(z,envs,nominal):
    envs[nominal].solve(z)
    bounds=envs[nominal].zone_measures.copy()
    assert np.all(bounds>0)
    for env in envs:
        env.limits=bounds
        env.responses.clear()
    return bounds


def zone_setup(family,loads,phase,coarse_envs,warm,seed):
    grid=coarse_envs[0].coarse
    zone=[]
    for x,y in ZONE_CENTERS[family]:
        ix,iy=np.floor(np.array([x,y])*[grid.nx,grid.ny]).astype(int)
        part=(abs(grid.x-ix)<=1)&(abs(grid.y-iy)<=1)
        assert part.sum()==9
        zone.append(part)
    combined=zone[0]|zone[1]
    assert combined.sum()==18
    fixed=grid.fixed|np.logical_or.reduce([env.coarse.f!=0 for env in coarse_envs])
    assert not fixed[grid.dof[combined]].any()
    origin=Problem(family,BASE_LOAD[family],phase,1,shape=(grid.nx,grid.ny))
    _,raw=origin.initial(warm,seed)
    return origin.binarize(np.where(combined,-np.inf,origin.filter@raw)),combined,zone


def scenarios(env,mask,spatial,zones=None):
    if zones is not None:
        return [("nominal",1.),("soft_zone1",np.where(zones[0][mask],.5,1.)),
                ("soft_zone2",np.where(zones[1][mask],.5,1.))],0
    if not spatial:
        return [(str(s),s) for s in SCALES],NOMINAL
    x,y=env.coarse.x[mask],env.coarse.y[mask]
    x_scale=.65*(x-np.median(x))
    y_scale=.65*(y-np.median(y))
    fields=[("nominal",1.),("soft_left",1+x_scale),("soft_right",1-x_scale),
            ("soft_lower",1+y_scale),("soft_upper",1-y_scale)]
    assert all(np.isclose(np.mean(value),1) for _,value in fields)
    return fields,0


def endpoint_candidates(models, first_action, layout, initial, coarse_ref, wide=False):
    children=pool(models,layout,1,coarse_ref)
    keep=shortlist(measure(models,children),coarse_ref,width=4 if wide else 2) if children else []
    endpoints=[(NO_MOVE,layout)]+[children[k] for k in keep]
    if len(first_action[0]) and layout_key(initial) not in {layout_key(y) for _,y in endpoints}:
        reset=undo(first_action)
        assert np.array_equal(modified(layout,reset),initial)
        endpoints.append((reset,initial))
    return endpoints,len(children)


DEFECT_CENTERS={
    "cantilever":((.55,.28),(.55,.74)), "mbb":((.28,.72),(.60,.72)),
    "bracket":((.70,.73),(.52,.78)), "threepoint":((.37,.73),(.66,.73)),
}


def defect_fields(env,mask,family):
    grid=env.coarse
    x,y=grid.x/grid.nx,grid.y/grid.ny
    footprints=[]
    for cx,cy in DEFECT_CENTERS[family]:
        region=(abs(x-cx)<.11)&(abs(y-cy)<.12)&(~mask)
        assert region.sum()>3
        footprints.append(region)
    fields=[("nominal",1.),("defect_region1",np.where(footprints[0],.1,1.)),
            ("defect_region2",np.where(footprints[1],.1,1.))]
    return fields,footprints


def pad_operator(mesh,division,values):
    """Integrate two bottom-edge normal elastic supports with known total stiffness."""
    length=mesh.nx/division
    nodes=np.arange(mesh.nx+1)/division
    rows,cols,terms=[],[],[]
    gauss=np.array([-1/np.sqrt(3),1/np.sqrt(3)])
    for position,stiffness in zip((.29,.68),values):
        a,b=(position-.04)*length,(position+.04)*length
        for i,(x,y) in enumerate(zip(nodes[:-1],nodes[1:])):
            lo,hi=max(x,a),min(y,b)
            if hi<=lo:
                continue
            points=(hi+lo)/2+(hi-lo)/2*gauss
            fraction=(points-x)/(y-x)
            N=np.c_[1-fraction,fraction]
            contribution=(N.T@N)*(hi-lo)/2*stiffness/(b-a)
            dofs=2*np.array([i,i+1])+1
            assert not mesh.fixed[dofs].any()
            rows.extend(np.repeat(dofs,2))
            cols.extend(np.tile(dofs,2))
            terms.extend(contribution.ravel())
    matrix=coo_matrix((terms,(rows,cols)),shape=(mesh.n,mesh.n)).tocsc()
    np.testing.assert_allclose(matrix.sum(),sum(values),rtol=1e-13)
    return matrix


PADS=((1.01,1.01),(2.,.02),(.02,2.))


def run(job, *, specification=None, support_pairs=None):
    split,family,material,warm,seed,division,*options=job
    spatial,twopatch,design_defect,wide,elastic_pads=(options+[False]*5)[:5]
    z,loads,phase,mask,coarse_envs,fine_envs=ready(family,material,warm,seed,division,
                                                 initial_training=split=="train", specification=specification)
    zones=None
    if twopatch:
        z,mask,zones=zone_setup(family,loads,phase,coarse_envs,warm,seed)
    fields,nominal=scenarios(coarse_envs[0],mask,spatial,zones)
    if design_defect:
        fields,footprints=defect_fields(coarse_envs[0],mask,family)
        nominal=0
    if elastic_pads:
        fields=[("balanced",1.),("left_stiff",1.),("right_stiff",1.)]
        nominal=0
    pads=(PADS if support_pairs is None else support_pairs) if elastic_pads else [None]*len(fields)
    c=[Scenario(coarse_envs,1,phase,mask,t,zones=zones,design_defect=design_defect,pad_pair=pair)
       for (_,t),pair in zip(fields,pads)]
    f=[Scenario(fine_envs,division,phase,mask,t,zones=zones,design_defect=design_defect,pad_pair=pair)
       for (_,t),pair in zip(fields,pads)]
    fine_limits=None
    if zones is not None:
        establish_zones(z,c,nominal)
        fine_limits=establish_zones(z,f,nominal)
    coarse_ref=c[nominal].solve(z,verify=True)
    fine_ref=f[nominal].solve(z,verify=True)
    start_metrics=measure(c,[(NO_MOVE,z)])[0]
    fine_at_start=np.stack([m.solve(z,verify=True) for m in f])
    first_options=pool(c,z,0,coarse_ref)
    first_metrics=measure(c,first_options)
    first_idx=list(range(len(first_options))) if wide else shortlist(first_metrics,coarse_ref)
    first=[(NO_MOVE,z)]+[first_options[i] for i in first_idx]
    records=[]
    for i,(a,x) in enumerate(first):
        second,child_count=endpoint_candidates(c,a,x,z,coarse_ref,wide)
        c_metrics,f_metrics=measure(c,second),measure(f,second)
        c_g,c_r=risk_and_cost(c_metrics,coarse_ref)
        f_g,f_r=risk_and_cost(f_metrics,fine_ref)
        for j,(b,y) in enumerate(second):
            assert y.sum()==z.sum() and not y[mask].any()
            assert len(b[0])==len(b[1])
            for k,(scenario,scale) in enumerate(fields):
                tag=dict(family=family,material=material,warm=warm,split=split,seed=seed,
                         division=division,scenario=k,scenario_name=scenario,patch_scale=np.mean(scale),
                         patch_min=np.min(scale),patch_max=np.max(scale),first=i,second=j,
                         first_pool=len(first_options),second_pool=child_count,
                         **action_fields(a,"stage1"),**action_fields(b,"stage2"))
                start=fine_at_start[k]/fine_ref
                cstart=start_metrics[k]/coarse_ref
                records.append(dict(**tag,coarse_g=c_g[j,k],coarse_r=c_r[j,k],fine_g=f_g[j,k],fine_r=f_r[j,k],
                                    coarse_ga=c_metrics[j,k,0]/coarse_ref[0],coarse_gb=c_metrics[j,k,1]/coarse_ref[1],
                                    coarse_ra=c_metrics[j,k,2]/coarse_ref[2],coarse_rb=c_metrics[j,k,3]/coarse_ref[3],
                                    fine_ga=f_metrics[j,k,0]/fine_ref[0],fine_gb=f_metrics[j,k,1]/fine_ref[1],
                                    fine_ra=f_metrics[j,k,2]/fine_ref[2],fine_rb=f_metrics[j,k,3]/fine_ref[3],
                                    start_coarse_g=max(cstart[:2]),start_coarse_r=max(cstart[2:]),
                                    start_fine_g=max(start[:2]),start_fine_r=max(start[2:]),
                                    nominal_c_a=fine_ref[0],nominal_c_b=fine_ref[1],
                                    nominal_s_a=fine_ref[2],nominal_s_b=fine_ref[3],
                                    hard_count=int(z.sum()),protected=" ".join(map(str,np.flatnonzero(mask)))))
    for row in records:
        if elastic_pads:
            row["pad_left"],row["pad_right"]=pads[row["scenario"]]
        if design_defect:
            for k,part in enumerate(footprints):
                row[f"defect_{k}_cells"]=" ".join(map(str,np.flatnonzero(part)))
        if zones is not None:
            for k,zone in enumerate(zones):
                row[f"zone_{k}_cells"]=" ".join(map(str,np.flatnonzero(zone)))
                row[f"zone_{k}_limit_a"],row[f"zone_{k}_limit_b"]=fine_limits[k]
        row.update(coarse_factorizations=sum(m.calls for m in c),fine_factorizations=sum(m.calls for m in f))
    return records


def main():
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=("train","external"))
    p.add_argument("--division",type=int,default=2)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--spatial",action="store_true")
    p.add_argument("--two-patches",action="store_true")
    p.add_argument("--design-defect",action="store_true")
    p.add_argument("--wide",action="store_true")
    p.add_argument("--elastic-pads",action="store_true")
    args=p.parse_args()
    if sum((args.spatial,args.two_patches,args.design_defect,args.elastic_pads))>1:
        p.error("select one type of material uncertainty per experiment")
    starts=STARTS["fresh"] if args.split=="train" else EXTERNAL_STARTS
    jobs=[(args.split,f,m,w,s,args.division,args.spatial,args.two_patches,args.design_defect,args.wide,args.elastic_pads) for f,m,(w,s) in product(FRESH,MATERIALS_FRESH,starts)]
    if args.elastic_pads:
        jobs=[j for j in jobs if j[1] in ("cantilever","mbb","threepoint")]
    if args.pilot:
        materials=("VeroWhite–Shore70","VeroWhite–TangoPlus") if args.elastic_pads else ("VeroWhite–Shore70",)
        jobs=[j for j in jobs if j[2] in materials and j[3]==starts[0][0]]
    records=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for job,table in zip(jobs,pool.map(run,jobs)):
            records.extend(table)
            print(job[1:4],len(table),"scenario results, coarse/fine",
                  table[0]["coarse_factorizations"],table[0]["fine_factorizations"],flush=True)
    tag=("_pilot" if args.pilot else "")+("_spatial" if args.spatial else "")
    tag+= "_twopatch" if args.two_patches else ""
    tag+= "_defect" if args.design_defect else ""
    tag+= "_wide" if args.wide else ""
    tag+= "_pads" if args.elastic_pads else ""
    save_rows(Path("results")/f"patch_uncertainty_{args.split}_{args.division}x{tag}.csv",records)


if __name__=="__main__":
    main()

