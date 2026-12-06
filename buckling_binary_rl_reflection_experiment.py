"""Check reflected physics and compare matched fitted-Q training sets on held-out geometries."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import joblib
import numpy as np
import pandas as pd

from buckling_binary_rl_data import CONFIG
from buckling_binary_rl_exchange_order_audit import is_step
from buckling_binary_rl_features import Model, quality
from buckling_binary_rl_paired_material import rank_margin, set_solver
from buckling_binary_rl_policy import SAME_BEAM, search
from buckling_binary_rl_reflection import AveragedPredictor, ReflectedModel, Reflection, score_orientations
from buckling_binary_rl_relabel import REF, STEM, path, save, training
from buckling_binary_rl_relabel_replay import CASES as REPAIRED_CASES, archive
from buckling_binary_rl_relabel_replay_eval import CASES as BX, QUOTA
from buckling_binary_rl_relabel_replay_fit import values


TAG = "reflection_"
WEIGHTS = path(STEM + TAG + "training").with_suffix(".joblib")
VARIANTS = ("original", "duplicate", "reflection")
METHODS = ("energy", "energy_margin", *(f"{variant}_{model}" for variant, model
                                      in product(VARIANTS, ("immediate", "q"))))
AVERAGES = ("original_q_average", "reflection_q_average")
FIELDS = ("axial", "lateral", "buckling", "force", "eigen", "passed")


def targets():
    return pd.read_csv(path("binary_search_rl_fit_targets")).set_index("case").target


def training_data():
    """Read the existing archived data with the same row and label rules as the baseline."""
    verified = pd.read_csv(path(STEM + "matched_edges"))
    override = {case: archive(case) for case in REPAIRED_CASES}
    X, mirrored, edges, reflections, ids = [], [], [], [], {}
    for case, target in targets().items():
        before, after, _, features, _, retained, *_ = training(case)
        data = verified[verified.case.eq(case)]
        idx, = np.nonzero(retained)
        retained_features = features[idx]
        assert len(idx) == len(data)
        mirror = Reflection(CONFIG[case], REF, target)
        X.append(retained_features)
        mirrored.append(mirror.features(retained_features))
        for j, row in zip(idx, data.itertuples(index=False), strict=True):
            start, finish = before[j], after[j]
            assert str(start) == row.parent and str(finish) == row.child
            fine = override.get(case, {})
            legal = bool(row.safe_1x and fine.get(start, {"passed": row.parent_2x})["passed"]
                         and fine.get(finish, {"passed": row.child_2x})["passed"])
            src, dst = (case, *start), (case, *finish)
            ids.setdefault(src, len(ids))
            ids.setdefault(dst, len(ids))
            edges.append((case, src, dst, legal, bool(row.ends), True))
            reflected_name = mirror.case.name
            reflections.append((reflected_name, (reflected_name, *mirror.masks(*start)),
                                (reflected_name, *mirror.masks(*finish)), legal, bool(row.ends), True))
    assert len(edges) == 8478
    return np.concatenate(X), np.concatenate(mirrored), edges, reflections, ids


def audit():
    set_solver()
    rng = np.random.default_rng(31771)
    proof = []
    for case, target in targets().items():
        transform = Reflection(CONFIG[case], REF, target)
        parents, children, flags, _, _, _, _, _ = training(case)
        selected = rng.choice(np.flatnonzero(flags), size=2, replace=False)
        for division in (1, 2):
            source = Model(case, REF, target, division)
            reflected = ReflectedModel(source, transform)
            expected = np.stack([entry[-1] for entry in source.models])
            actual = np.stack([entry[-1] for entry in reversed(reflected.models)])
            np.testing.assert_allclose(actual, expected, rtol=5e-8)
            for index in selected:
                left = parents[index]
                right = transform.masks(*left)
                np.testing.assert_array_equal(transform.flip_layout(source.layout(left)),
                                              reflected.layout(right))
                old, new = source.measure(left, full=True), reflected.measure(right, full=True)
                assert old["passed"] == new["passed"]
                if not old["passed"]:
                    continue
                options = {node: (lower, continuity, x) for node, lower, continuity, x
                           in source.edges(left, include_all=True)[0]}
                reflected_options = {node: (lower, continuity, x) for node, lower, continuity, x
                                     in reflected.edges(right, include_all=True)[0]}
                assert {transform.masks(*node) for node in options} == set(reflected_options)
                predicted = transform.features(np.stack([r[2] for r in options.values()]))
                matched = [reflected_options[transform.masks(*node)] for node in options]
                observed = np.stack([r[2] for r in matched])
                np.testing.assert_allclose(predicted, observed, rtol=1.e-6, atol=1.e-7)
                np.testing.assert_allclose([r[:2] for r in options.values()], [r[:2] for r in matched],
                                           rtol=2.e-8)
                moved = children[index]
                out, mirror_out = source.measure(moved, full=True), reflected.measure(
                    transform.masks(*moved), full=True)
                assert out["passed"] == mirror_out["passed"]
                response_errors = [abs(a[key] / b[key] - 1.) for a, b in ((old, new), (out, mirror_out))
                                   for key in FIELDS[:3]]
                assert max(response_errors) < 5.e-8
                proof.append(dict(case=case, target=target, division=division,
                                  parent_removed=left[0], parent_added=left[1], options=len(options),
                                  max_feature_error=np.max(np.abs(predicted - observed)),
                                  max_relative_response_error=max(response_errors)))
    report = pd.DataFrame(proof)
    save(report, TAG + "audit")
    print(len(report), "parent comparisons,", report.options.sum(), "matching actions;",
          "max relative response error", report.max_relative_response_error.max(), flush=True)


def fit():
    X, X_mirror, edges, mirrored, ids = training_data()
    output, reports = {}, []
    duplicate = [("duplicate_" + case, ("duplicate_" + src[0], *src[1:]),
                  ("duplicate_" + dst[0], *dst[1:]), *rest)
                 for case, src, dst, *rest in edges]
    datasets = ((X, []), (np.concatenate([X, X]), duplicate),
                (np.concatenate([X, X_mirror]), mirrored))
    for variant, (data, extra) in zip(VARIANTS, datasets, strict=True):
        vertices = ids.copy()
        for _, src, dst, *_ in extra:
            vertices.setdefault(src, len(vertices))
            vertices.setdefault(dst, len(vertices))
        weights, report = values(data, edges + extra, vertices, variant)
        reports.append(dict(report, original_layout_solves="shared archived measurements",
                            extra_layout_solves=0))
        output.update({key: weights[key] for key in (f"{variant}_immediate", f"{variant}_q")})
    joblib.dump(output, WEIGHTS, compress=3)
    save(pd.DataFrame(reports), TAG + "fit_summary")


def score_holdout():
    """On frozen fine-grid labels, compare local ranking and reflection consistency."""
    set_solver()
    weights = joblib.load(WEIGHTS)
    history = pd.read_csv(path(STEM + "ritz_window_8x_candidates"))
    endpoints = pd.read_csv(path(STEM + "ritz_window_8x_endpoints")).query("role == 'entry'").set_index("window")
    predictions = []
    for window, frame in history.groupby("window"):
        entry = endpoints.loc[window]
        case, target = entry.case, entry.target
        env = Model(case, REF, target)
        transform = Reflection(CONFIG[case], REF, target)
        parent = int(entry.removed), int(entry.added)
        known = {(int(row.removed), int(row.added)): bool(row.passed)
                 for row in frame.itertuples(index=False)}
        assert all(is_step(parent, child) for child in known)
        assert env.measure(parent)["passed"]
        available = [row for row in env.edges(parent, include_all=True)[0] if row[0] in known]
        assert len(available) == len(known) == 4
        data = np.stack([row[3] for row in available])
        scores = score_orientations(weights, data, transform)
        for i, (child, elastic, *_) in enumerate(available):
            base = dict(case=case, target=target, window=window,
                        parent_removed=parent[0], parent_added=parent[1],
                        removed=child[0], added=child[1], passed=known[child])
            predictions.append(dict(**base, method="energy", score=-elastic, mirrored_score=-elastic))
            predictions.extend(dict(**base, method=key, score=pred[0][i], mirrored_score=pred[1][i])
                               for key, pred in scores.items())
    report = pd.DataFrame(predictions)
    save(report, TAG + "holdout_scores")
    selected = []
    keys = ["case", "window", "method"]
    for identity, child in report.groupby(keys):
        y = child.passed.to_numpy(bool)
        score = child.score.to_numpy()
        difference = score[y, None] - score[None, ~y]
        mirrored = child.mirrored_score.to_numpy()
        mirrored_difference = mirrored[y, None] - mirrored[None, ~y]
        selected.append(dict(zip(keys, identity),
                             candidates=len(child), pairs=difference.size,
                             correctly_ordered=np.sum(difference > 0.) + .5 * np.sum(difference == 0.),
                             mirrored_correctly_ordered=np.sum(mirrored_difference > 0.)
                             + .5 * np.sum(mirrored_difference == 0.),
                             first_same=bool(np.argmax(score) == np.argmax(mirrored)),
                             max_gap=(child.score - child.mirrored_score).abs().max(),
                             mean_gap=(child.score - child.mirrored_score).abs().mean()))
    stats = pd.DataFrame(selected)
    save(stats, TAG + "holdout_ranking")
    tab = stats.groupby("method").agg(cases=("case", "nunique"), parents=("case", "count"),
                                    pairs=("pairs", "sum"), ordered=("correctly_ordered", "sum"),
                                    mirror_ordered=("mirrored_correctly_ordered", "sum"),
                                    first_same=("first_same", "sum"),
                                    mean_gap=("mean_gap", "mean"))
    tab["pair_accuracy"] = tab.ordered / tab.pairs
    tab["mirrored_accuracy"] = tab.mirror_ordered / tab.pairs
    print(tab.to_string(), flush=True)


def case_search(job):
    case, target, method = job
    policy = "energy" if method == "energy_margin" else method
    set_solver()
    models = joblib.load(WEIGHTS) if policy != "energy" else {}
    if method in AVERAGES:
        transform = Reflection(CONFIG[case], REF, target)
        models[method] = AveragedPredictor(models[method.removesuffix("_average")], transform)
    result, route = search(case, target, policy, QUOTA, SAME_BEAM, models,
                           beam_key=rank_margin if method == "energy_margin" else quality)
    result["method"] = method
    print(case, method, result["coarse_prefix"], "/", result["steps"],
          result["trial_layouts"], flush=True)
    return result, route


def verify_case(item):
    case, target, routes, division, average = item
    set_solver()
    verifier = Model(case, REF, target, division)
    if division == 4:
        historical = path(STEM + "repair_holdout_memo_4x_" + case)
        if historical.exists():
            pilots = pd.read_csv(historical)
            verifier.visited.update({(int(row.removed), int(row.added)): {k: getattr(row, k) for k in FIELDS}
                                     for row in pilots.itertuples(index=False)})
    if average and path(STEM + TAG + f"paths_{division}x").is_file():
        cached_routes = pd.read_csv(path(STEM + TAG + f"paths_{division}x"))
        for row in cached_routes[cached_routes.case.eq(case)].itertuples(index=False):
            verifier.visited.setdefault((int(row.removed), int(row.added)),
                                        {k: getattr(row, k) for k in FIELDS})
    shared = len(verifier.visited)
    checked, scores = [], []
    for result, route in routes:
        prefix = 0
        reached = verifier.measure((0, 0), full=(0, 0) not in verifier.visited)
        assert reached["passed"]
        for step, node in enumerate(route):
            if node not in verifier.visited:
                verifier.measure(node, full=True)
            verdict = verifier.visited[node]
            assert verdict["force"] < 1.e-7 and verdict["eigen"] < 1.e-6
            checked.append(dict(case=case, target=target, method=result["method"], step=step,
                                removed=node[0], added=node[1], **verdict))
            if not verdict["passed"]:
                break
            prefix, reached = step, verdict
        scores.append(dict(result, division=division, verified_prefix=prefix,
                           progress=prefix / result["steps"], complete=prefix == result["steps"],
                           gain=reached["buckling"] - 1.))
    print(case, division, "new fine-grid checks", len(verifier.visited) - shared,
          [(r["method"], r["verified_prefix"]) for r in scores], flush=True)
    return scores, checked, dict(case=case, division=division, cached_layouts=shared,
                                 new_layouts=len(verifier.visited) - shared)


def evaluate(workers, division, average=False):
    manifest = pd.read_csv(path(STEM + "repair_holdout_endpoints_4x"))
    active = manifest[manifest.passed_4x]
    assert set(active.case) <= set(BX)
    policies = AVERAGES if average else METHODS
    prefix = TAG + ("average_" if average else "")
    tasks = [(row.case, row.target, method) for row in active.itertuples(index=False)
             for method in policies]
    summary = prefix + "coarse"
    archive_tag = prefix + "paths_1x"
    if path(STEM + summary).exists() and path(STEM + archive_tag).exists():
        main = pd.read_csv(path(STEM + summary))
        paths = pd.read_csv(path(STEM + archive_tag))
        assert set(map(tuple, main[["case", "target", "method"]].to_numpy())) == set(tasks)
        coarse = [(r, list(zip(route.removed, route.added)))
                  for r in main.to_dict("records")
                  for route in [paths[paths.case.eq(r["case"]) & paths.method.eq(r["method"])]]]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            coarse = list(pool.map(case_search, tasks))
        save(pd.DataFrame(row for row, _ in coarse), summary)
        save(pd.DataFrame(dict(case=row["case"], target=row["target"], method=row["method"],
                               step=i, removed=node[0], added=node[1])
                          for row, route in coarse for i, node in enumerate(route)), archive_tag)
    work = [(case, target, [pair for pair in coarse if pair[0]["case"] == case], division, average)
            for case, target in active[["case", "target"]].itertuples(index=False, name=None)]
    results = list(map(verify_case, work))
    save(pd.DataFrame(row for _, records, _ in results for row in records), prefix + f"paths_{division}x")
    report = pd.DataFrame(row for stats, _, _ in results for row in stats)
    save(report, prefix + f"verified_{division}x")
    save(pd.DataFrame(log for _, _, log in results), prefix + f"check_counts_{division}x")
    print(report.groupby("method")[["complete", "progress", "trial_layouts"]].mean().to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit", "fit", "score_holdout", "evaluate", "evaluate_average"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--division", type=int, choices=(2, 4, 8), default=4)
    args = parser.parse_args()
    if args.stage in ("evaluate", "evaluate_average"):
        evaluate(args.workers, args.division, average=args.stage == "evaluate_average")
    elif args.stage == "fit":
        fit()
    elif args.stage == "score_holdout":
        score_holdout()
    else:
        audit()


if __name__ == "__main__":
    main()
