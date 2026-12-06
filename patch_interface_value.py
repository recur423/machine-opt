"""Matched offline immediate- and two-step action values for interface-constrained exchanges."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from credit_control import save_rows
from multiload_value import fit
from patch_recourse_policy import costs, first_features, parse_cells
from patch_verification import edits
from report_patch_interface import KEY, TOL


PHYSICS = ["g_a", "g_b", "r_a", "r_b"]
COARSE_TRACTION = ["tension_ratio_a", "tension_ratio_b"]
NODAL_TRACTION = ["nodal_tension_ratio_a", "nodal_tension_ratio_b"]
MECHANICAL_FEATURES = ["tension_a", "tension_b", "shear_a", "shear_b",
                       "tension_ratio_a", "tension_ratio_b", "shear_ratio_a", "shear_ratio_b",
                       "jump_n_a", "jump_n_b", "jump_t_a", "jump_t_b",
                       "interface_faces", "tail_faces"]


def loss(values):
    return costs(values[:, :2].max(axis=1), values[:, 2:].max(axis=1))


def endpoint_indices(values, blocks):
    score = loss(values)
    return np.asarray([idx[score[idx].argmin()] for idx in blocks])


def additive_choice(first_values, raw_first):
    sites = [set(parse_cells(a) + parse_cells(b)) for a,b in
             zip(raw_first.stage1_hard, raw_first.stage1_soft)]
    allow = np.array([[a.isdisjoint(b) for b in sites] for a in sites])
    additive = np.maximum(first_values[:,None] + first_values[None,:] - first_values[0], 0.)
    score = loss(additive.reshape(-1, first_values.shape[-1])).reshape(allow.shape)
    return int(np.where(allow, score, np.inf).min(axis=1).argmin())


class Context:
    def __init__(self, raw, coarse, fine, alternate=None, continuation_grid=1):
        self.key = tuple(raw[k].iloc[0] for k in KEY)
        index = ["first", "second"]
        raw = raw.sort_values(index).reset_index(drop=True)
        coarse = coarse.sort_values(index).reset_index(drop=True)
        fine = fine.sort_values(index).reset_index(drop=True)
        assert not raw.duplicated(index).any()
        cols = [*KEY, *index]
        np.testing.assert_array_equal(raw[cols].to_numpy(), coarse[cols].to_numpy())
        np.testing.assert_array_equal(raw[cols].to_numpy(), fine[cols].to_numpy())
        self.first_indices = np.flatnonzero(raw.second.eq(0))
        self.actions = raw.loc[self.first_indices, "first"].to_numpy()
        self.first_raw = raw.iloc[self.first_indices]
        self.blocks = [np.flatnonzero(raw["first"].eq(i)) for i in self.actions]
        self.raw = raw
        self.net = [edits(row) for _,row in raw.iterrows()]
        coarse_first = coarse.iloc[self.first_indices]
        self.features = np.c_[first_features(self.first_raw, 1),
                              coarse_first[MECHANICAL_FEATURES].to_numpy()]
        self.coarse = coarse[[*PHYSICS, *COARSE_TRACTION]].to_numpy()
        self.fine = fine[[*PHYSICS, *NODAL_TRACTION]].to_numpy()
        self.fine_direct = fine[[*PHYSICS, *COARSE_TRACTION]].to_numpy()
        self.next_by_coarse = endpoint_indices(self.coarse, self.blocks)
        self.next_by_fine = endpoint_indices(self.fine, self.blocks)
        self.alt = None
        if alternate is not None:
            alternate = alternate.sort_values(index).reset_index(drop=True)
            np.testing.assert_array_equal(raw[cols].to_numpy(), alternate[cols].to_numpy())
            self.alt = alternate[[*PHYSICS, *NODAL_TRACTION]].to_numpy()
        self.continuation_grid = continuation_grid
        continuation_values = self.coarse if continuation_grid == 1 else (
            self.fine if self.alt is None else self.alt
        )
        self.continuation = endpoint_indices(continuation_values, self.blocks)
        self.one = loss(self.fine[self.first_indices])
        self.multi = loss(self.fine[self.continuation])
        self.target_min = loss(self.fine[self.next_by_fine])

    def calls(self, rows):
        return len({self.net[i] for i in rows})


def contexts(path, split, continuation_grid=1):
    scale = 2 if split == "train" else 4
    raw = pd.read_csv(path/f"patch_uncertainty_{split}_{scale}x_pads.csv").query("scenario == 0")
    suffix = "_train" if split == "train" else ""
    c = pd.read_csv(path/f"patch_interface_1x_all_balanced{suffix}.csv")
    f = pd.read_csv(path/f"patch_interface_{scale}x_all_balanced_equilibrated{suffix}.csv")
    alt = None if split == "train" else pd.read_csv(path/"patch_interface_2x_all_balanced_equilibrated.csv")
    c, f = c.groupby(KEY), f.groupby(KEY)
    alt = alt.groupby(KEY) if alt is not None else None
    return [Context(g,c.get_group(key),f.get_group(key),
                    alt.get_group(key) if alt is not None else None, continuation_grid)
            for key,g in raw.groupby(KEY,sort=False)]


def policies(c, models):
    # Each fixed-budget policy observes the same initial and first-move coarse
    # responses and evaluates only the selected continuation on the coarse mesh.
    one_source = loss(c.coarse[c.first_indices])
    greedy = int(one_source.argmin())
    additive = additive_choice(c.coarse[c.first_indices], c.first_raw)
    modeled = [int(m.predict(c.features).argmin()) for m in models]
    selections = [("coarse_one", greedy), ("coarse_additive", additive),
                  *zip(("fitted_one", "fitted_return", "fitted_optimal_backup"), modeled)]
    for name, action in selections:
        if c.continuation_grid == 1:
            yield name, c.continuation[action], c.calls(np.r_[c.first_indices, c.blocks[action]]), 0
        else:
            yield name, c.continuation[action], c.calls(c.first_indices), c.calls(c.blocks[action])
    for name, source in (("coarse_full_tree",c.coarse),
                                ("two_x_full_tree",c.alt),
                                ("four_x_full_tree",c.fine)):
        best = loss(source).argmin()
        yield name, best, c.calls(np.arange(len(source))) if name == "coarse_full_tree" else 0, (
            c.calls(np.arange(len(source))) if name != "coarse_full_tree" else 0
        )


def main():
    path = Path("results")
    parser = argparse.ArgumentParser()
    parser.add_argument("--continuation-grid", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    train = contexts(path, "train", args.continuation_grid)
    test = contexts(path, "external", args.continuation_grid)
    assert set(c.key for c in train).isdisjoint(c.key for c in test)
    data = np.vstack([c.features for c in train])
    assert np.isfinite(data).all()
    models = [fit(data, np.concatenate([getattr(c,k) for c in train]))
              for k in ("one", "multi", "target_min")]
    labels = []
    for c in train:
        for i, action in enumerate(c.actions):
            b, o = c.continuation[i], c.next_by_fine[i]
            labels.append(dict(zip(KEY,c.key), first=int(action),
                               continuation_second=int(c.raw.iloc[b].second),
                               best_known_second=int(c.raw.iloc[o].second),
                               immediate_cost=c.one[i], rollout_cost=c.multi[i],
                               bellman_backup_cost=c.target_min[i]))
    results = []
    for c in test:
        for name, idx, c_calls, fine_calls in policies(c,models):
            row = c.raw.iloc[idx]
            g = c.fine[idx,:2].max()
            sr = c.fine[idx,2:4].max()
            tr = c.fine[idx,4:].max()
            direct_tr = c.fine_direct[idx,4:].max()
            results.append(dict(zip(KEY,c.key), policy=name, first=int(row["first"]), second=int(row.second),
                                g=g, strain=sr, tension=tr, tension_direct=direct_tr,
                                valid=max(sr,tr)<=1+TOL, valid_direct=max(sr,direct_tr)<=1+TOL,
                                loss=loss(c.fine[idx:idx+1])[0], evaluated_coarse_layouts=c_calls,
                                tree_layouts_using_refined_mesh=fine_calls))
    suffix = "_continuation2x" if args.continuation_grid == 2 else ""
    save_rows(path/f"patch_interface_value_labels{suffix}.csv", labels)
    save_rows(path/f"patch_interface_value_external{suffix}.csv", results)
    frame = pd.DataFrame(results)
    print("train contexts and first-state labels:",len(train),len(labels))
    print("external contexts:",len(test))
    print(frame.groupby("policy")[["g","loss","valid","valid_direct","evaluated_coarse_layouts",
                                    "tree_layouts_using_refined_mesh"]].mean().round(6).to_string())


if __name__ == "__main__":
    main()


