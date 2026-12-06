"""Frozen paired-material validation of the low-budget binary layout policies."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from hashlib import sha256
from itertools import product
from os import environ

import joblib
import numpy as np
import pandas as pd
from scipy.sparse.linalg import splu

import buckling_q4
from buckling_binary_rl_data import COLS, CONFIG, MASKS, REF, CODES, VERSION, bank, lock, path
from buckling_binary_rl_features import Model, quality
from buckling_binary_rl_multifidelity_witness import safety_margin
from buckling_binary_rl_policy import SAME_BEAM, search
from buckling_latent_sensing import calibrate
from buckling_single_rail import Case, level, decode
from credit_control import MATERIALS_FRESH


CROSS_ARM = environ.get("TOPOLOGY_PAIRED_TARGET") == "cross_arm"
STEM = "paired_binary_rl_cross_arm_" if CROSS_ARM else "paired_binary_rl_"
SHAPES = (
    (42,.60,3,.088,.60,.33,.69,7,8),
    (48,.59,3,.078,.62,.30,.73,8,7),
    (51,.64,2,-.086,.44,.70,.28,7,8),
    (45,.39,4,-.073,.50,.64,.34,8,7),
)
MATERIALS = ("Shore70","Shore95")
DESIGNS = {}
for i, (length,tie,width,bias,reserve,xl,xu,hl,hu) in enumerate(SHAPES,1):
    geometry = f"BV{i:02d}"
    DESIGNS[geometry] = []
    for material in MATERIALS:
        name = f"{geometry}_{material}"
        assert name not in CONFIG
        CONFIG[name] = Case(name, "paired_binary_rl", length,tie,width,bias,material,reserve,xl,xu,hl,hu)
        DESIGNS[geometry].append(name)

WEIGHTS = path("binary_search_rl_weights").with_suffix(".joblib")
POLICIES = ("energy","energy_margin","immediate","fitted_q")
LIMIT = 12
MODELS = None


def save(frame, name):
    dest = path(STEM + name)
    draft = dest.with_suffix(".tmp")
    frame.to_csv(draft,index=False)
    draft.replace(dest)


def set_solver():
    buckling_q4.splu = partial(splu,permc_spec="MMD_AT_PLUS_A")


def init_search():
    global MODELS
    MODELS = joblib.load(WEIGHTS)


def bank_job(job):
    set_solver()
    return bank(job)


def choose(geometry, names):
    response = []
    for n,h in product(names,MASKS):
        q = pd.read_csv(path(f"{n}_{h}_1x_{VERSION}")).set_index("state").loc[list(CODES),COLS]
        response.append((q/q.loc[REF]).to_numpy())
    values = np.stack(response,axis=1)
    feasible = (values[:,:,:2] <= 1.05*(1.+1.e-10)).all(axis=(1,2))
    feasible &= (values[:,:,2] >= .95).all(axis=1)
    robust = values[:,:,2].min(axis=1) - 1.
    regions = np.array([level(decode(c)) for c in CODES])
    candidates = feasible & (regions >= 2) & (robust > 0)
    if CROSS_ARM:
        both = [any(decode(c)[:3]) and any(decode(c)[3:]) for c in CODES]
        candidates &= both
    if not candidates.any():
        return dict(geometry=geometry,target=REF,qualifying=0,changed_regions=0,score=0.)
    best = int(np.argmax(np.where(candidates,robust,-np.inf)))
    return dict(geometry=geometry,target=CODES[best],qualifying=int(candidates.sum()),
                changed_regions=int(regions[best]),score=float(robust[best]))


def endpoint(job):
    geometry,name,target = job
    set_solver()
    if target == REF:
        return dict(geometry=geometry,case=name,target=target,axial_4x=1.,lateral_4x=1.,
                    buckling_4x=1.,passed_4x=True)
    model = Model(name,REF,target,4)
    x = model.measure((model.required,model.required),full=True)
    return dict(geometry=geometry,case=name,target=target,axial_4x=x["axial"],lateral_4x=x["lateral"],
                buckling_4x=x["buckling"],passed_4x=x["passed"])


def freeze(workers):
    rows = []
    mapping = {}
    for geometry,names in DESIGNS.items():
        for n in names:
            case = CONFIG[n]
            rows.append(calibrate(case,validation_rtol=1.e-9))
            hard,soft = MATERIALS_FRESH[f"VeroWhite–{case.tag}"]
            mapping[n] = dict(geometry=geometry,material=case.tag,hard_modulus=hard[0],soft_modulus=soft[0])
    lock(pd.DataFrame(rows),path(STEM+"cohorts"))
    lock(pd.DataFrame([dict(case=n,**r) for n,r in mapping.items()]),path(STEM+"material_map"))
    digest = sha256(WEIGHTS.read_bytes()).hexdigest()
    protocol = dict(weights_sha256=digest,coarse_quota=LIMIT,beam=SAME_BEAM,
                    paired_groups=len(DESIGNS),validation_mesh=4)
    if CROSS_ARM:
        protocol["cross_arm"] = True
    lock(pd.DataFrame([protocol]),path(STEM+"protocol"))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(bank_job,product(mapping,MASKS,(1,))))
    frozen = pd.DataFrame(choose(k,v) for k,v in DESIGNS.items())
    lock(frozen,path(STEM+"targets"))
    jobs = [(p.geometry,n,p.target) for p in frozen.itertuples() for n in DESIGNS[p.geometry]]
    with ProcessPoolExecutor(max_workers=min(workers,3)) as pool:
        measured = list(pool.map(endpoint,jobs))
    endpoints = pd.DataFrame(measured)
    save(endpoints,"endpoints_4x")
    print(frozen.round(6).to_string(index=False),flush=True)
    print(endpoints.round(6).to_string(index=False),flush=True)


def rank_margin(env,key):
    return -safety_margin(env.visited[key]),quality(env,key)


def solve(job):
    geometry,name,target,method = job
    key = name+"_"+method
    checkpoint = path(STEM+"coarse_"+key)
    route_file = path(STEM+"route_"+key)
    if checkpoint.exists() and route_file.exists():
        return pd.read_csv(checkpoint).iloc[0].to_dict(),pd.read_csv(route_file)
    reference = "energy" if method == "energy_margin" else method
    chooser = rank_margin if method == "energy_margin" else quality
    details,states = search(name,target,reference,LIMIT,SAME_BEAM,MODELS,beam_key=chooser)
    details.update(method=method,geometry=geometry,material=CONFIG[name].tag)
    trajectory = pd.DataFrame(dict(case=name,target=target,method=method,step=i,removed=s[0],added=s[1])
                              for i,s in enumerate(states))
    save(trajectory,"route_"+key)
    save(pd.DataFrame([details]),"coarse_"+key)
    print(name,method,details["coarse_prefix"],"/",details["steps"],details["trial_layouts"],flush=True)
    return details,trajectory


def check_case(job):
    set_solver()
    name,target,rows,paths = job
    model = Model(name,REF,target,4)
    mem_file = path(STEM+"memo_4x_"+name)
    fields = ["axial","lateral","buckling","force","eigen","passed"]
    if mem_file.exists():
        for x in pd.read_csv(mem_file).to_dict("records"):
            model.visited[(int(x["removed"]),int(x["added"]))] = {k:x[k] for k in fields}

    def checkpoint():
        save(pd.DataFrame(dict(removed=a,added=b,**r) for (a,b),r in model.visited.items()),"memo_4x_"+name)

    verified = []
    checked = []
    for row in rows.to_dict("records"):
        owner = row["method"]
        trajectory = paths[paths.method.eq(owner)].sort_values("step")
        prefix = 0
        failed = False
        last = None
        for i,r,a in trajectory[["step","removed","added"]].itertuples(index=False,name=None):
            mask = int(r),int(a)
            val = model.visited.get(mask)
            if val is None:
                val = model.measure(mask,full=True)
                assert val["force"] < 1e-7 and val["eigen"] < 1e-6
                if len(model.visited) % 16 == 0:
                    checkpoint()
            if not failed and val["passed"]:
                prefix = int(i)
                last = val
            else:
                failed = True
            checked.append(dict(case=name,target=target,method=owner,step=i,removed=mask[0],added=mask[1],**val))
        assert last is not None
        verified.append(dict(**row,verified_prefix=prefix,progress_4x=prefix/row["steps"],
                             complete_4x=prefix==row["steps"],gain_4x=last["buckling"]-1.))
    checkpoint()
    frame = pd.DataFrame(verified)
    save(frame,"verified_"+name)
    print(name,"fourfold layouts",len(model.visited),frame[["method","verified_prefix"]].values.tolist(),flush=True)
    return frame,pd.DataFrame(checked)


def evaluate(workers):
    protocol = pd.read_csv(path(STEM+"protocol")).iloc[0]
    assert protocol.weights_sha256 == sha256(WEIGHTS.read_bytes()).hexdigest()
    frozen = pd.read_csv(path(STEM+"targets"))
    runs = [(t.geometry,n,t.target,m) for t in frozen.itertuples() if t.target != REF
            for n in DESIGNS[t.geometry] for m in POLICIES]
    with ProcessPoolExecutor(max_workers=workers,initializer=init_search) as pool:
        outputs = list(pool.map(solve,runs))
    stats = pd.DataFrame([r for r,_ in outputs])
    series = pd.concat([g for _,g in outputs],ignore_index=True)
    save(stats,"coarse")
    save(series,"paths_1x")
    jobs = [(n,g.target.unique().item(),g,series[series.case.eq(n)]) for n,g in stats.groupby("case")]
    checked = []
    with ProcessPoolExecutor(max_workers=min(workers,3)) as pool:
        for future in as_completed(pool.submit(check_case,item) for item in jobs):
            checked.append(future.result())
    tab = pd.concat([a for a,_ in checked],ignore_index=True).sort_values(["case","method"])
    raw = pd.concat([b for _,b in checked],ignore_index=True).sort_values(["case","method","step"])
    save(tab,"verified")
    save(raw,"paths_4x")
    print(tab.groupby(["material","method"])[["complete_4x","progress_4x","trial_layouts","gain_4x"]]
          .mean().round(6).to_string(),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase",choices=("freeze","evaluate"))
    parser.add_argument("--workers",type=int,default=4)
    args = parser.parse_args()
    (freeze if args.phase=="freeze" else evaluate)(args.workers)
