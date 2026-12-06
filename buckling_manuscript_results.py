"""Generate the manuscript's quantitative text and tables from measured CSVs."""
from pathlib import Path

import pandas as pd

from buckling_binary_rl_relabel import STEM, path


OUT = Path("output/pdf")
LAYOUT = "ritz_rejection_8x_basis2"


def results(tag):
    return pd.read_csv(path(STEM + tag))


def include(name, paragraphs):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"buckling_{name}.tex").write_text("\n\n".join(paragraphs) + "\n", encoding="utf-8")


def layout_results():
    q = results(LAYOUT + "_queries")
    setup = results(LAYOUT + "_setup").reference_seconds.sum()
    assert len(q) == len(q.drop_duplicates(["case", "target", "removed", "added"]))
    modal = int(q.rejection.eq("modal").sum())
    passed = int(q.passed.sum())
    static = int(q.rejection.eq("static").sum())
    calls = int(q.direct_eigen_calls.sum())
    spectra = q.direct_eigen_seconds.sum()
    assembly = q.steady_seconds.sum()
    options = []
    for depth in range(3):
        rejected = q[f"ritz_reject_{depth}"].eq(True)
        assert not (rejected & q.passed).any()
        count = int(q[f"cascade_eigen_calls_{depth}"].sum())
        elapsed = (setup + assembly + q[f"ritz_seconds_{depth}"].sum()
                   + q[f"cascade_eigen_seconds_{depth}"].sum())
        options.append((int(rejected.sum()), count, elapsed))
    saved, remaining, elapsed = options[-1]
    direct = spectra + assembly
    abstract = (f"Across {len(q)} held-out layouts enriched for failures, the procedure "
                f"proved {saved} of {modal} buckling-only violations and reduced "
                f"the number of candidate eigenproblems from {calls} to {remaining}, "
                f"with identical acceptance decisions.")
    panel = (f"The {len(q)} layouts span {q.case.nunique()} geometries. "
             f"On the finer grid, {passed} passed, {modal} failed only buckling, and "
             f"{static} failed compliance. Table~\\ref{{tab:spectrum}} compares direct "
             f"verification with the nested projection levels. "
             f"The full candidate counts include the two softening scenarios separately.")
    table = [
        r"\begin{table}[tb]\centering",
        r"\caption{Matched layout verification on the \(8\times\) mesh. Time is reconstructed from paired measurements of assembly, reference-basis setup, projection, and the exact solves still required.}",
        r"\label{tab:spectrum}",
        r"\begin{tabular}{lrrr}\toprule",
        r"Verification & Ritz rejections & Exact candidate solves & Time (s)\\ \midrule",
        f"Direct & 0 & {calls} & {direct:.1f} " + r"\\",
    ]
    labels = ("Reference modes", "One enrichment", "Two enrichments")
    for label, (rejected, count, duration) in zip(labels, options, strict=True):
        table.append(f"{label} & {rejected} & {count} & {duration:.1f} " + r"\\")
    table += [r"\bottomrule\end{tabular}", r"\end{table}"]
    direction = "lower" if elapsed < direct else "higher"
    timing = (f"With two enrichments the eigenproblem count fell by "
              f"{100 * (1 - remaining / calls):.1f}\\%. The reconstructed cost was "
              f"{elapsed:.1f} s, {100 * abs(elapsed / direct - 1):.1f}\\% {direction} than "
              f"direct verification on this panel. The comparison includes the {setup:.2f} s "
              "reference-basis preparation and uses the same assembled candidate matrices "
              "and the same early-exit rule for the direct fallback. It measures a specific "
              "candidate mixture using recorded operation times.")
    return abstract, [panel, "\n".join(table), timing]


def window_results():
    ends = results("ritz_window_8x_endpoints")
    windows = results("ritz_window_8x_policies")
    candidates = results("ritz_window_8x_candidates")
    eligible = windows.window.nunique()
    total = ends.window.nunique()
    num_feasible = int(windows.groupby("window").complete.first().sum())
    counts = windows.groupby("policy")[["queries", "passed_first", "direct_eigen", "ritz_eigen"]].sum()
    assert (windows.groupby("window").complete.nunique() == 1).all()
    order_pairs = []
    for number, group in candidates.groupby("window"):
        endpoints = ends[ends.window.eq(number)].set_index("role")
        parent, goal = (tuple(map(int, endpoints.loc[role, ["removed", "added"]]))
                        for role in ("entry", "exit"))
        nodes = {(int(row.removed), int(row.added)): row for row in group.itertuples()}
        for node, row in nodes.items():
            reverse = tuple(a ^ b ^ c for a, b, c in zip(parent, goal, node))
            if row.rejection == "modal" and nodes[reverse].passed:
                order_pairs.append((number, row.case))
    witnesses = len({number for number, _ in order_pairs})
    geometries = len({name for _, name in order_pairs})
    text = (f"From {total} archived two-edit windows, {eligible} met the entry requirements "
            f"and had a fully tested four-layout intermediate set. In {num_feasible} windows "
            f"at least one intermediate passed. Across {witnesses} windows in {geometries} "
            f"held-out geometries, {len(order_pairs)} matched edit pairs had a passing "
            "order and a reversed order that failed buckling alone. We identify reversed "
            "orders by the complementary removal and addition bits within each window. "
            "Table~\\ref{tab:learn} reports "
            "first-choice outcomes and the total candidate and eigenproblem counts until "
            "a route is found or the four intermediates are exhausted.")
    table = [r"\begin{table}[tb]\centering",
             r"\caption{Frozen action rankings over qualifying two-exchange windows. Endpoint checks are common to each policy. The exact and screened columns count eigenproblems under the same ordering.}",
             r"\label{tab:learn}",
             r"\begin{tabular}{lrrrr}\toprule",
             r"Ranking & First pass & Candidates & Exact & Screened\\ \midrule"]
    order = (("energy", "Elastic trial bound"), ("archive_immediate", "Immediate learning"),
             ("archive_q", "Fitted Q"))
    for key, label in order:
        c = counts.loc[key]
        table.append(f"{label} & {int(c.passed_first)} & {int(c.queries)} & "
                     f"{int(c.direct_eigen)} & {int(c.ritz_eigen)} " + r"\\")
    table.extend([r"\bottomrule\end{tabular}", r"\end{table}"])
    return [text, "\n".join(table)]


def live_results():
    live = results("ritz_live_8x_summary")
    pairs = live.pivot(index=["case", "entry_removed", "entry_added", "exit_removed", "exit_added"],
                       columns="method", values=["fine_candidates", "reaches_window_end",
                                                 "full_candidate_eigen_calls", "elapsed_including_basis"])
    assert pairs[("fine_candidates", "direct")].equals(pairs[("fine_candidates", "ritz")])
    assert pairs[("reaches_window_end", "direct")].equals(pairs[("reaches_window_end", "ritz")])
    wins = int(pairs[("reaches_window_end", "direct")].sum())
    direct, ritz = (int(pairs[("full_candidate_eigen_calls", key)].sum()) for key in ("direct", "ritz"))
    times = [float(pairs[("elapsed_including_basis", key)].sum()) for key in ("direct", "ritz")]
    return (f"We also called the verification gate inside the existing fitted-Q beam search "
            f"on {len(pairs)} windows, including DS03. Both variants tested the same layouts "
            f"in the same order and reached {wins} local endpoints. Candidate eigenproblem "
            f"counts were {direct} with direct verification and {ritz} with the gate. The "
            f"recorded wall times over these one-pass runs were {times[0]:.1f} and "
            f"{times[1]:.1f} s, including basis preparation in the second run.")


def main():
    abstract, paragraphs = layout_results()
    if path(STEM + "ritz_window_8x_policies").exists():
        abstract += " Matched windows on held-out geometries reproduce the exchange-order effect."
        paragraphs.extend(window_results())
    if path(STEM + "ritz_live_8x_summary").exists():
        paragraphs.append(live_results())
    include("abstract_results", [abstract])
    include("main_results", paragraphs)


if __name__ == "__main__":
    main()
