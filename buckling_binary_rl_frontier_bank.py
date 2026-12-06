"""Complete mechanically verified forward and reverse layers for direction scheduling."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from itertools import product
import json
from time import perf_counter

import pandas as pd

from buckling_binary_rl_data import CONFIG,MASKS,REF,lock
from buckling_binary_rl_paired_material import set_solver
from buckling_binary_rl_radius_bidirectional import neighbors
from buckling_binary_rl_radius_exact8 import Checker
from buckling_binary_rl_radius_live_scheduler import CASES as BZ
from buckling_binary_rl_radius_pair import CASES as BY,bank,choose
from buckling_binary_rl_relabel import STEM,path,save
from buckling_latent_sensing import calibrate
from buckling_single_rail import Case


SHAPES=(
    (15,.38,1,.065,.57,.27,.66,8,7),
    (18,.61,2,-.083,.43,.67,.31,7,8),
    (15,.59,1,-.076,.47,.69,.25,8,7),
    (18,.41,2,.091,.59,.29,.73,7,8),
)
NEW={}
TAG="frontier_"
for i,args in enumerate(SHAPES,1):
    g=f"CA{i:02d}"
    pool=[]
    for tag in ("Shore70","Shore95"):
        name=g+"_"+tag
        assert name not in CONFIG
        span,tie,width,bias,reserve,xl,xu,hl,hu=args
        CONFIG[name]=Case(name,"binary_frontier",span,tie,width,bias,tag,reserve,xl,xu,hl,hu)
        pool.append(name)
    NEW[g]=tuple(pool)


def destination(key):
    return path(STEM+TAG+key).with_suffix(".json")


def store(meta,tag):
    f=destination(tag)
    tmp=f.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta,allow_nan=False),encoding="utf-8")
    tmp.replace(f)


def freeze(workers):
    names=[n for pair in NEW.values() for n in pair]
    lock(pd.DataFrame(calibrate(CONFIG[n],validation_rtol=1.e-9) for n in names),path(STEM+TAG+"cohorts"))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(bank,product(names,MASKS)))
    data=pd.DataFrame(choose(group,pair) for group,pair in NEW.items())
    lock(data,path(STEM+TAG+"targets"))
    print(data.round(6).to_string(index=False),flush=True)


def gather(cache,case,target,d):
    if cache.raw:
        return
    name=f"radius{d}_{case}_{target}"
    sources=[path(STEM+name+"_layouts"),path(STEM+f"radius_bidir{d}_{case}_{target}_layouts")]
    for raw in sources:
        if raw.exists():
            frame=pd.read_csv(raw)
            for row in frame.to_dict("records"):
                s=(int(row["removed"]),int(row["added"]))
                if s in cache.raw:
                    assert bool(cache.raw[s]["passed"])==bool(row["passed"])
                else:
                    cache.raw[s]=row
    if cache.raw:
        cache.flush()


worker_cache = None


def initialize_measurements(case, target, division):
    global worker_cache
    set_solver()
    worker_cache = Checker(case, target, "unused_worker_checkpoint", division, projected=True)
    worker_cache.saved = float("inf")


def measure_candidate(node):
    return node, worker_cache.measure(node)


def measurements(cache, choices, pool):
    if pool is None:
        for node in choices:
            cache.measure(node)
    else:
        pending = sorted(choices.keys() - cache.raw.keys())
        for node, result in pool.map(measure_candidate, pending, chunksize=2):
            cache.raw[node] = result
            if len(cache.raw) - cache.saved >= 16:
                cache.flush()


def direction(env, cache, radius, forward, root, pool):
    accepted = {root}
    accepted_layers = [[root]]
    queried_layers = []
    for _ in range(env.width):
        choices = neighbors(env, accepted, radius, forward)
        measurements(cache, choices, pool)
        accepted = {node for node in choices if cache.raw[node]["passed"]}
        queried_layers.append(sorted(choices))
        accepted_layers.append(sorted(accepted))
        if not accepted:
            for _ in range(len(queried_layers), env.width):
                queried_layers.append([])
                accepted_layers.append([])
            break
    return dict(active=accepted_layers, queries=queried_layers)


def survey(job, pool=None):
    case,geometry,target,d,radii,independent=job
    set_solver()
    slug=TAG+f"{d}_{case}_{target}"
    cache=Checker(case,target,slug+"_shared",d,projected=True)
    e=cache.exact
    gather(cache,case,target,d)
    root=(0,0)
    final=(e.required,e.required)
    a,b=cache.measure(root),cache.measure(final)
    assert a["passed"]
    stats=[]
    for r in radii:
        ident=f"{d}_{case}_{target}_r{r}"
        if destination(ident).exists():
            entry=json.loads(destination(ident).read_text(encoding="utf-8"))
            stats.append(entry["meta"])
            continue
        count=len(cache.raw)
        begin=perf_counter()
        forward=direction(e,cache,r,True,root,pool) if b["passed"] else None
        backward=direction(e,cache,r,False,final,pool) if b["passed"] else None
        physical=b["passed"] and final in {tuple(x) for x in forward["active"][-1]}
        meta=dict(case=case,geometry=geometry,target=target,division=d,radius=r,steps=e.width,
                  material=CONFIG[case].tag,span=CONFIG[case].length,bias=CONFIG[case].bias,
                  anchor_qualified=bool(b["passed"]),route_exists=bool(physical),independent=independent,
                  old_measurements=count,total_measurements=len(cache.raw),seconds=perf_counter()-begin)
        if b["passed"]:
            assert physical==(root in {tuple(x) for x in backward["active"][-1]})
        cache.flush()
        store(dict(meta=meta,header=slug+"_shared",forward=forward,backward=backward),ident)
        stats.append(meta)
        print(ident,meta["route_exists"],"new layouts",len(cache.raw)-count,flush=True)
    return stats


def jobs(group):
    manifest=pd.read_csv(path(STEM+TAG+"targets")).set_index("geometry")
    for g in (("CA01","CA02") if group=="training" else ("CA03","CA04")):
        t=manifest.loc[g,"target"]
        if t!=REF:
            for n in NEW[g]:
                yield n,g,t,4 if group=="training" else 8,(0,1),group=="independent"
    if group=="training":
        for g,roster,label,rr in (("BY01",BY,"radius_pair_targets",(0,1)),
                                    ("BY02",BY,"radius_pair_targets",(0,)),
                                    ("BY03",BY,"radius_pair_targets",(0,)),
                                    ("BZ01",BZ,"radius_live_targets",(0,))):
            old=pd.read_csv(path(STEM+label)).set_index("geometry")
            t=old.loc[g,"target"]
            if t!=REF:
                for n in roster[g]:
                    yield n,g,t,4,rr,False
        yield "LM01","LM01","s020000",4,(0,1,2),False


def run(group, workers, within_case):
    entries = []
    if within_case:
        for job in jobs(group):
            case, _, target, division, radii, _ = job
            if all(destination(f"{division}_{case}_{target}_r{r}").exists() for r in radii):
                for r in radii:
                    saved = destination(f"{division}_{case}_{target}_r{r}").read_text(encoding="utf-8")
                    entries.append(json.loads(saved)["meta"])
                continue
            with ProcessPoolExecutor(max_workers=workers, initializer=initialize_measurements,
                                     initargs=(case, target, division)) as pool:
                entries.extend(survey(job, pool))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(survey, job) for job in jobs(group)]
            entries = [entry for future in as_completed(futures) for entry in future.result()]
    report=pd.DataFrame(entries).sort_values(["geometry","case","radius"])
    save(report,TAG+"bank_"+group)
    print(report[["case","division","radius","route_exists","anchor_qualified","total_measurements"]]
          .to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("freeze","training","independent"))
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--within-case", action="store_true")
    a=p.parse_args()
    if a.stage=="freeze":
        freeze(a.workers)
    else:
        run(a.stage,a.workers,a.within_case)
