"""Correct service-load labels by following locally stable equilibria."""
import argparse
from pathlib import Path
from time import process_time

import numpy as np
import pandas as pd
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigsh, splu

from buckling_nonlinear import imperfect, section_sensor
from buckling_q4 import Buckling
from buckling_service_cohort import ALL, FORECASTS, LIMITS, Service, path
from buckling_single_rail import HEIGHT, ROOT, ZERO, Layout, decode, encode, force, level, states
from credit_control import MATERIALS_FRESH


MIN_INCREMENT = .0005
MAX_SENSOR_ERROR = .003
THRESHOLD_RESOLUTION = .00625


class TangentCheck:
    """Detect negative curvature by symmetric elimination, with an eigenvalue fallback."""

    def __init__(self, initial):
        self.initial = initial
        self.factor = splu(initial)
        self.inverse = LinearOperator(initial.shape, matvec=self.factor.solve, dtype=float)
        self.scale = float(np.max(np.abs(initial.diagonal())))
        self.start = np.random.default_rng(991).standard_normal(initial.shape[0])
        self.calls = 0
        self.fallbacks = 0

    def eigen_sign(self, tangent):
        try:
            eigenvalue = eigsh(tangent, k=1, M=self.initial, Minv=self.inverse,
                              which="SA", v0=self.start, tol=2e-6,
                              maxiter=650, return_eigenvectors=False)[0]
        except ArpackNoConvergence:
            return 0
        return int(np.sign(eigenvalue)) if abs(eigenvalue) > 1e-9 else 0

    def sign(self, tangent):
        self.calls += 1
        try:
            factor = splu(tangent, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.,
                          options={"SymmetricMode": True, "Equil": False})
            pivots = factor.U.diagonal()
            # With matching permutations and no row pivot the diagonal signs give the inertia.
            if np.array_equal(factor.perm_r, factor.perm_c) and np.min(np.abs(pivots)) > self.scale*1.e-11:
                return 1 if np.all(pivots > 0.) else -1
        except RuntimeError:
            pass
        self.fallbacks += 1
        return self.eigen_sign(tangent)


def reading(service, u, e, load):
    value = dict(load=load, lateral_over_height=service.shape(u)/service.height,
                 max_green_strain=e.max_strain, min_det=e.min_det)
    value.update(service.extra(u))
    return value


def guarded_curve(service, forecast, compliance, max_step, *, eigen_audit=False, require_tangent=True,
                  sensor_tolerance=MAX_SENSOR_ERROR, accept=None):
    model = service.model
    force = service.force
    f = force[model.free]
    u = np.zeros(model.m.n)
    e = model.compute(u)
    reference = np.min(forecast)*compliance
    check = TangentCheck(e.tangent)
    slope = np.zeros_like(u)
    slope[model.free] = check.factor.solve(f)/compliance
    load_slope = 1./compliance
    load = 0.
    displacement = 0.
    trace = [dict(reading(service,u,e,load), residual=0., shortening=0., increment=0.,
                  newton_iterations=0, tangent_sign=1)]
    rejected = dict(solver=0, unstable=0, unresolved=0, prediction=0, threshold=0)
    checked_eigen = 0
    last_rejected_load = np.nan
    step = max_step
    status = "step_limit"
    while displacement < 7. and len(trace) < 500:
        predicted = u+slope*(step*reference)
        trial = model.solve((displacement+step)*reference, force, predicted,
                            load+load_slope*step*reference)
        reason = None
        if trial is None or trial[1] <= 0.:
            reason = "solver"
        else:
            after,new_load,e,n,residual = trial
            local = check.sign(e.tangent) if require_tangent or eigen_audit else 1
            if eigen_audit:
                expected = check.eigen_sign(e.tangent)
                checked_eigen += 1
                assert expected == local, (expected,local,new_load)
            if local <= 0:
                reason = "unstable" if local < 0 else "unresolved"
                last_rejected_load = new_load
            else:
                row = reading(service,after,e,new_load)
                event = any(row[k] >= limit for k,limit in LIMITS.items())
                defect = service.shape(after-predicted)/service.height
                if defect > sensor_tolerance and step > THRESHOLD_RESOLUTION:
                    reason = "prediction"
                elif event and step > THRESHOLD_RESOLUTION:
                    reason = "threshold"
        if reason is not None:
            rejected[reason] += 1
            step /= 2.
            if step < MIN_INCREMENT:
                status = "stability_limit" if reason == "unstable" else "unresolved_" + reason
                break
            continue
        displacement += step
        trace.append(dict(row,residual=residual,shortening=displacement,increment=step,
                          newton_iterations=n,tangent_sign=1))
        if accept is not None:
            accept(trace[-1],after)
        if event:
            status = "service_event"
            break
        slope = (after-u)/(step*reference)
        load_slope = (new_load-load)/(step*reference)
        u,load = after,new_load
        if n <= 5:
            step = min(max_step,1.30*step)
    else:
        if displacement >= 7.:
            status = "shortening_limit"
    result = service.crossing(trace,status)
    if status == "stability_limit":
        # Use the last established stable equilibrium as a conservative lower value.
        result.update(service_load=trace[-1]["load"],governing="stability_limit",
                      load_lower=trace[-1]["load"])
    result.update(**{f"rejected_{k}":v for k,v in rejected.items()}, tangent_calls=check.calls,
                  eigen_fallbacks=check.fallbacks, eigen_audit_checks=checked_eigen,
                  last_unstable_load=last_rejected_load, final_increment=trace[-1]["increment"])
    return result,trace


def guarded_bank(name, division, selection, step, suffix, eigen_audit, extend=False):
    case,_ = ALL[name]
    phase = MATERIALS_FRESH[f"VeroWhite–{case.tag}"]
    engine = Buckling(case.length,HEIGHT,division,phase,domain=case.region)
    layout = Layout(case)
    height = min(case.heights)
    ref = imperfect(engine,.002,ROOT,height)
    measure = section_sensor(engine,ROOT,case.heights)
    f = force(engine,case.bias,case.heights)
    chosen = ([z for z in states() if level(z) <= 2] if selection is None else
              [decode(code) for code in selection.loc[selection.case.eq(name),"state"]])
    assert len(chosen) == len(set(chosen)) and ZERO in chosen
    target = path(f"{name}_{division}x_bank{suffix}")
    data = []
    if extend and target.exists():
        previous = pd.read_csv(target)
        if not previous.step_scale.eq(step).all():
            raise ValueError(f"Incompatible step size for {target}")
        data = previous.to_dict("records")
    covered = {row["state"] for row in data}
    for state in (state for state in chosen if encode(state) not in covered):
        cpu = process_time()
        geometry = layout.design(state).ravel()
        service = Service(engine,geometry,ref,f,measure,height)
        forecast,c = service.forecast()
        result,_ = guarded_curve(service,forecast,c,step,eigen_audit=eigen_audit)
        data.append(dict(case=name,geometry=name[:-1],phase=case.tag,length=case.length,
                         ties=case.link_width,tie_position=case.tie_start/case.length,
                         upper_height=case.upper_height,lower_height=case.lower_height,bias=case.bias,
                         reserve_lower=case.reserve_lower,reserve_x_lower=case.reserve_x_lower,
                         reserve_x_upper=case.reserve_x_upper,state=encode(state),depth=level(state),
                         division=division,step_scale=step,hard_cells=int(geometry.sum()),initial_c=c,
                         elapsed_cpu=process_time()-cpu,**dict(zip(FORECASTS,forecast)),**result))
    df = pd.DataFrame(data)
    df.to_csv(target,index=False)
    print(name,division,len(df),df.status.value_counts().to_dict(),
          "unstable trials",int(df.rejected_unstable.sum()),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--cases",required=True)
    cli.add_argument("--division",type=int,choices=(1,2,4),required=True)
    cli.add_argument("--step",type=float,default=.0875)
    cli.add_argument("--selection",type=Path)
    cli.add_argument("--pilot",action="store_true")
    cli.add_argument("--eigen-audit",action="store_true")
    cli.add_argument("--extend",action="store_true")
    args = cli.parse_args()
    selected = pd.read_csv(args.selection) if args.selection else None
    for key in args.cases.split(","):
        guarded_bank(key,args.division,selected,args.step,
                     "_stable_pilot" if args.pilot else "_stable",args.eigen_audit,args.extend)
