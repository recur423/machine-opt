"""Equal-continuation counterfactual after learned and greedy first material exchanges."""
import csv
from pathlib import Path

import numpy as np

from finite_variation import scores
from rl_redesign import TEST, start_case
from rl_topology import Problem, MATERIALS


def continuation(env, start, first):
    a=np.fromstring(first["add"],sep=" ",dtype=int)
    r=np.fromstring(first["remove"],sep=" ",dtype=int)
    step=env.apply(start,(a,r,None))
    assert abs(step["cf"]/float(first["c_new"])-1)<1e-8
    values=[step["cf"]]
    for i in (1,2):
        options=env.actions(step,i)
        if options:
            step=env.apply(step,options[int(np.argmax(scores(env,step,options)))])
        values.append(step["cf"])
    return values


def main():
    output=Path("results")
    with (output/"redesign_steps.csv").open(encoding="utf-8") as f:
        first=[r for r in csv.DictReader(f) if r["step"]=="0"]
    groups={}
    for row in first:
        label=tuple(row[v] for v in ("family","case","material","initial"))
        groups.setdefault(label,{})[row["mode"]]=row
    report=[]
    for tag,run in groups.items():
        name,case,material,initial=tag
        a=run.get("fitted-mc")
        b=run.get("one-step")
        if not a or not b:
            continue
        if (a["add"],a["remove"])==(b["add"],b["remove"]):
            report.append([*tag,False,0.,0.,0.,False])
            continue
        e=Problem(name,TEST[name][int(case)],MATERIALS[material],4)
        stage=int(initial)
        z,_=start_case(name,material,4,stage,None if stage==24 else 119)
        start=e.state(z)
        q=continuation(e,start,a)
        g=continuation(e,start,b)
        c=start["cf"]
        first_difference=(g[0]-q[0])/c
        final_difference=(min(c,*g)-min(c,*q))/c
        terminal_difference=(g[-1]-q[-1])/c
        report.append([*tag,True,first_difference,final_difference,terminal_difference,
                       bool(first_difference<-1e-6 and final_difference>1e-6)])
    with (output/"redesign_counterfactual.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f)
        w.writerow(("family","case","material","initial","different_moves","first_gain_advantage",
                    "three_step_incumbent_advantage","third_step_advantage","delayed_gain"))
        w.writerows(report)
    print("groups",len(report),"different first moves",sum(row[4] for row in report),
          "delayed gains",sum(row[-1] for row in report))


if __name__=="__main__":
    main()

