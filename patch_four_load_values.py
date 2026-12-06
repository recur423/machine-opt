"""Compare two-step offline actions against matched mechanical policies as active loads grow."""
from pathlib import Path

import numpy as np
import pandas as pd

from credit_control import save_rows
from multiload_value import fit
from patch_four_loads import LOADS
from patch_recourse_policy import costs, first_features
from patch_verification import edits


COUNT = 6
TOL = 1e-8
KEY = ["family","material","warm","scenario"]
PAIRS = [*KEY, "first", "second"]
METHODS = ("mech_immediate", "mean_load", "one_load", "worst_load", "linear_pair",
           "fitted_immediate", "fitted_return")


def responses(d, active):
    return np.stack([d[[f"{var}_{load}" for load in active]].to_numpy() for var in ("g","r","t")],
                    axis=1)


def metrics(values):
    g = values[:,0,:].max(axis=1)
    risk = values[:,1:,:].max(axis=(1,2))
    risk = np.where(risk<=1+TOL, np.minimum(1.,risk), risk)
    return g, risk


def loss(values):
    return costs(*metrics(values))


class Context:
    def __init__(self, raw, source, continuation, truth, active):
        self.key = tuple(raw[k].iloc[0] for k in KEY)
        order = ["first","second"]
        raw, source, continuation, truth = [
            d.sort_values(order).reset_index(drop=True) for d in (raw, source, continuation, truth)
        ]
        assert len(raw) and tuple(raw.loc[0,order]) == (0,0)
        assert not raw.duplicated(PAIRS).any()
        for frame in (source,continuation,truth):
            np.testing.assert_array_equal(frame[PAIRS].to_numpy(),raw[PAIRS].to_numpy())
        self.rows = raw
        self.source = responses(source,active)
        self.continuation = responses(continuation,active)
        self.truth = responses(truth,active)
        self.start = np.flatnonzero(raw.second.eq(0))
        self.net = [edits(row) for _,row in raw.iterrows()]
        self.first = self.source[self.start]
        self.blocks = []
        for i in self.start:
            path = np.flatnonzero(raw["first"].eq(raw.at[i,"first"]))
            found = set()
            unique = [0]
            found.add(self.net[0])
            for j in path:
                if self.net[j] not in found and len(unique) <= COUNT:
                    unique.append(j)
                    found.add(self.net[j])
            self.blocks.append(np.asarray(unique, dtype=int))
        low_score = loss(self.continuation)
        high_score = loss(self.truth)
        self.endpoints = np.asarray([b[low_score[b].argmin()] for b in self.blocks])
        self.immediate = high_score[self.start]
        self.reward = high_score[self.endpoints]
        self.per_branch_upper = np.asarray([b[high_score[b].argmin()] for b in self.blocks])
        work = [f"work_cosine_{a}{b}" for i,a in enumerate(active) for b in active[i+1:]]
        site = first_features(raw.iloc[self.start],1)
        descriptors = source.iloc[self.start][
            [f"pos_{a}" for a in active]+[f"fx_{a}" for a in active]+work
        ].to_numpy()
        self.features = np.c_[site, descriptors, self.first.reshape(len(self.start),-1),
                              self.first.mean(axis=2), self.first.max(axis=2), self.first.min(axis=2)]
        self.source_traces = source.iloc[self.start]
        self.lower = low_score
        self.upper = high_score

    def first_rules(self):
        g = self.first[:,0,:]
        tangent = np.maximum(self.first[:,None] + self.first[None,:] - self.first[0], 0.)
        edits = [set(self.net[i][0])|set(self.net[i][1]) for i in self.start]
        allow = np.asarray([[a.isdisjoint(b) for b in edits] for a in edits])
        score = loss(tangent.reshape(-1,*self.first.shape[1:])).reshape(allow.shape)
        additive = np.where(allow,score,np.inf).min(axis=1)
        return (int(loss(self.first).argmin()),int(g.mean(axis=1).argmin()),int(g.min(axis=1).argmin()),
                int(g.max(axis=1).argmin()),int(additive.argmin()))


def inputs(path, split):
    archived_scale = 2 if split=="train" else 4
    archive = pd.read_csv(path/f"patch_uncertainty_{split}_{archived_scale}x_pads.csv").query("scenario == 0")
    analytic = pd.read_csv(path/f"patch_four_loads_{split}_1x_all.csv")
    continuation = pd.read_csv(path/f"patch_four_loads_{split}_2x_all.csv")
    if split=="external":
        files = [path/f"patch_four_loads_external_4x_{m}.csv" for m in ("Shore70","Shore95","TangoPlus")]
        true = pd.concat([pd.read_csv(file) for file in files], ignore_index=True)
    else:
        true = continuation
    return (archive.groupby(KEY,sort=False), analytic.groupby(KEY), continuation.groupby(KEY), true.groupby(KEY))


def contexts(data, active):
    raw, source, continuation, truth = data
    return [Context(g,source.get_group(key),continuation.get_group(key),truth.get_group(key),active)
            for key,g in raw]


def evaluate(context, models):
    c = context
    modeled = tuple(int(m.predict(c.features).argmin()) for m in models)
    for name, i in zip(METHODS, c.first_rules() + modeled):
        j = c.endpoints[i]
        yield name, i, j, len(c.blocks[i])-1
    for name, i in (("fine_first",int(c.immediate.argmin())),("value_oracle",int(c.reward.argmin()))):
        j = c.endpoints[i]
        yield name, i, j, len(c.blocks[i])-1
    by_fine = int(c.upper[c.per_branch_upper].argmin())
    yield "bounded_fine_tree", by_fine, c.per_branch_upper[by_fine], len(c.blocks[by_fine])-1
    yield "all_2x", None, int(c.lower.argmin()), len(set(c.net))-1
    yield "all_4x", None, int(c.upper.argmin()), len(set(c.net))-1


def main():
    root = Path("results")
    datasets = {split:inputs(root,split) for split in ("train","external")}
    predictions, labels = [], []
    for number in (2,3,4):
        train, external = (contexts(datasets[split], LOADS[:number]) for split in datasets)
        assert {c.key for c in train}.isdisjoint({c.key for c in external})
        x = np.vstack([c.features for c in train])
        immediate = np.concatenate([c.immediate for c in train])
        delayed = np.concatenate([c.reward for c in train])
        models = (fit(x, immediate),fit(x, delayed))
        for c in train:
            for i, j in enumerate(c.endpoints):
                labels.append(dict(zip(KEY,c.key),load_count=number,
                                   first=int(c.rows.iloc[c.start[i]]["first"]),
                                   chosen_second=int(c.rows.iloc[j].second),
                                   immediate_loss=c.immediate[i], continuation_loss=c.reward[i]))
        for c in external:
            for name, first, j, count in evaluate(c, models):
                observed = c.truth[j:j+1]
                g,r = (float(x[0]) for x in metrics(observed))
                row = c.rows.iloc[j]
                picked = int(c.rows.iloc[c.start[first]]["first"]) if first is not None else None
                predictions.append(dict(zip(KEY,c.key),load_count=number,policy=name,first=int(row["first"]),
                                        second=int(row.second),picked_first=picked,final_ratio=g,risk=r,
                                        valid=r<=1+TOL,ordinary_loss=float(loss(observed)[0]),
                                        checked_first_coarse=(len(c.start) if first is not None else 0),
                                        checked_continuations=count,
                                        **{f"g_{load}":value for load,value in zip(LOADS[:number],observed[0,0,:])},
                                        **{f"r_{load}":value for load,value in zip(LOADS[:number],observed[0,1,:])},
                                        **{f"t_{load}":value for load,value in zip(LOADS[:number],observed[0,2,:])}))
    pd.DataFrame(predictions).to_csv(root/"patch_four_loads_policies.csv",index=False)
    save_rows(root/"patch_four_loads_labels.csv",labels)
    d = pd.DataFrame(predictions)
    print(d.groupby(["load_count","policy"]).agg(valid=("valid","sum"),g=("final_ratio","mean"),
          second_checks=("checked_continuations","mean")).round(5).to_string())


if __name__ == "__main__":
    main()

