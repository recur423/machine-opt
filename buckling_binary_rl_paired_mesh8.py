"""Eightfold replay of endpoint-complete paths that distinguish low-budget policies."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed

import pandas as pd

from buckling_binary_rl_features import Model
from buckling_binary_rl_paired_material import STEM, save, set_solver
from buckling_binary_rl_policy import REF, path


def init(case,target):
    global ENGINE
    set_solver()
    ENGINE=Model(case,REF,target,8)


def solve(state):
    val=ENGINE.measure(state,full=True)
    assert val["force"]<1.e-7 and val["eigen"]<1.e-6
    return val


def run(sieve):
    branch = STEM+"sieve_" if sieve else STEM
    scores = pd.read_csv(path(branch+"verified"))
    logs = pd.read_csv(path(branch+"paths_4x"))
    frozen = []
    for name,g in scores.groupby("case"):
        stats = g.set_index("method")
        q = stats.loc["fitted_q"]
        controls = stats.loc[stats.index.intersection(["energy","energy_margin","immediate"])]
        if sieve and q.complete_4x:
            chosen = ("sieve_rescue","fitted_q")
        elif sieve:
            continue
        elif q.complete_4x and not controls.complete_4x.any():
            chosen = ("q_only","fitted_q")
        elif not q.complete_4x and controls.complete_4x.any():
            chosen = ("control_only",next(k for k in ("immediate","energy_margin","energy")
                                         if stats.loc[k,"complete_4x"]))
        else:
            continue
        category,method = chosen
        frozen.append(dict(case=name,target=q.target,selected=method,category=category,steps=int(q.steps)))
    planned = pd.DataFrame(frozen,columns=["case","target","selected","category","steps"])
    variant = "sieve_" if sieve else ""
    save(planned,variant+"mesh8_selection")
    print(planned.to_string(index=False),flush=True)
    results = []
    records = []
    for n in planned.itertuples(index=False):
        data = logs[logs.case.eq(n.case)&logs.method.eq(n.selected)].sort_values("step")
        assert len(data) == n.steps+1 and data.passed.all()
        checkpoint = path(branch+"mesh8_layouts_"+n.case)
        history = pd.read_csv(checkpoint).to_dict("records") if checkpoint.exists() else []
        done = {int(x["step"]) for x in history}
        with ProcessPoolExecutor(max_workers=2,initializer=init,initargs=(n.case,n.target)) as pool:
            tasks = {pool.submit(solve,(int(a.removed),int(a.added))):a
                     for a in data.itertuples(index=False) if int(a.step) not in done}
            for future in as_completed(tasks):
                a=tasks[future]
                val=future.result()
                history.append(dict(case=n.case,target=n.target,method=n.selected,category=n.category,
                                    step=int(a.step),removed=int(a.removed),added=int(a.added),ratio_4x=a.buckling,**val))
                save(pd.DataFrame(history),variant+"mesh8_layouts_"+n.case)
                if len(history)%12==0:
                    print(n.case,n.selected,len(history),"/",len(data),flush=True)
        trace = pd.DataFrame(history).sort_values("step")
        assert len(trace)==len(data)
        broken = trace.loc[~trace.passed,"step"]
        n_pass = int(broken.iloc[0])-1 if len(broken) else n.steps
        results.append(dict(case=n.case,target=n.target,method=n.selected,category=n.category,steps=n.steps,
                            verified_steps_8x=n_pass,complete_8x=n_pass==n.steps,
                            min_buckling_8x=trace.buckling.min(),max_axial_8x=trace.axial.max(),
                            max_lateral_8x=trace.lateral.max(),target_gain_8x=trace.iloc[-1].buckling-1.))
        records.append(trace)
    save(pd.DataFrame(results,columns=["case","target","method","category","steps","verified_steps_8x","complete_8x",
                                      "min_buckling_8x","max_axial_8x","max_lateral_8x","target_gain_8x"]),variant+"mesh8")
    if records:
        save(pd.concat(records,ignore_index=True),variant+"mesh8_layouts")
        print(pd.DataFrame(results).round(6).to_string(index=False),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sieve",action="store_true")
    run(parser.parse_args().sieve)
