"""Replay the same material exchanges under up to four simultaneous design load cases."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from credit_control import FRESH_SHAPES, save_rows
from exchange_interaction_expanded import modified
from fixed_patch_rollout import ready
from patch_interface_pilot import Interface, affine_check
from patch_uncertainty import PADS, pad_operator
from patch_verification import COARSE, FINE, edits
from rl_topology import Problem
from strain_exchange import EXTERNAL_SHAPE, ElasticStrain, ID


# Position fraction on the loaded boundary and horizontal resultant with vertical resultant -1.
EXTRA = {
    "train": {
        "cantilever": ((.50, .30), (.88, -.29)),
        "mbb": ((.47, -.24), (.69, .27)),
        "threepoint": ((.55, .28), (.85, -.23)),
    },
    "external": {
        "cantilever": ((.52, -.32), (.90, .33)),
        "mbb": ((.48, .29), (.70, -.28)),
        "threepoint": ((.54, -.30), (.84, .25)),
    },
}
LOADS = ("a", "b", "c", "d")


def measures(model, interface, layout):
    response, u = model.solve(layout, displacements=True)
    if interface.division == 1:
        traction, jump, count = interface.measures(layout, u)
    else:
        traction, jump = interface.equilibrated(layout, u)
        count = sum(np.count_nonzero(layout[a] != layout[b]) for a,b,*_ in interface.faces)
    m = u.shape[1]
    values = np.stack((response[:m], response[m:], *traction))
    return values, float(np.max(jump)), count, u


def replay(key, rows, division):
    family, material, warm, scenario = key
    first = rows.iloc[0]
    split = first.split
    z, known, phases, patch, coarse, fine = ready(family, material, int(warm), int(first.seed),
                                                  division, initial_training=split == "train")
    shape = (FRESH_SHAPES if split == "train" else EXTERNAL_SHAPE)[family]
    extra = EXTRA[split][family]
    fine += [Problem(family, load, phases, division, shape=shape) for load in extra]
    fine_mesh = fine[0].fine
    support = pad_operator(fine_mesh, division, PADS[scenario])
    model = ElasticStrain(fine, division, phases, patch, protected=patch, boundary_operator=support)
    interface = Interface(coarse[0].coarse, fine_mesh, division, phases, z, fine[0].parent)
    initial, defect, count, u = measures(model, interface, z)
    gram = model.f.T @ u
    np.testing.assert_allclose(gram, gram.T, rtol=1e-9, atol=1e-9)
    correlation = gram / np.sqrt(gram.diagonal()[:, None] * gram.diagonal()[None, :])
    assert np.linalg.eigvalsh(correlation).min() > 0
    assert (initial > 0).all()
    response_metadata = dict(zip(ID + ["scenario"], key), split=split, division=division)
    for index, load in enumerate(LOADS):
        position, horizontal = (*known, *extra)[index]
        response_metadata.update({f"pos_{load}":position, f"fx_{load}":horizontal})
        for j, other in enumerate(LOADS[index+1:], start=index+1):
            response_metadata[f"work_cosine_{load}{other}"] = correlation[index,j]
    cache = {((), ()):(initial, defect, count)}
    records = []
    for _, row in rows.iterrows():
        net = edits(row)
        if net not in cache:
            layout = modified(z, (list(net[0]), list(net[1]), None))
            response, local_defect, n_faces, _ = measures(model, interface, layout)
            cache[net] = response, local_defect, n_faces
        response, local_defect, n_faces = cache[net]
        ratio = response / initial
        if "coarse_ga" in row and (division == 1 or division == first.division):
            old_columns = COARSE if division == 1 else FINE
            np.testing.assert_allclose(ratio[:2,:2].ravel(), row[list(old_columns)].to_numpy(dtype=float),
                                       rtol=1e-8, atol=1e-9)
        records.append(dict(response_metadata, first=int(row["first"]), second=int(row.second),
                            interface_faces=n_faces, tail_faces=interface.tail,
                            interface_defect=local_defect,
                            **{f"{name}_{load}":ratio[i,j] for i,name in enumerate(("g","r","t","s"))
                               for j,load in enumerate(LOADS)}))
    return records, model.calls


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("train","external"), required=True)
    parser.add_argument("--division", type=int, choices=(1,2,4,8), required=True)
    parser.add_argument("--material", default="all")
    parser.add_argument("--native-choice", action="store_true")
    args = parser.parse_args()
    if args.native_choice and args.split != "external":
        parser.error("The four-load pilot currently has external choices only")
    affine_check()
    path = Path("results")
    reference = 2 if args.split == "train" else 4
    if args.native_choice:
        data = pd.read_csv(path/"patch_native_four_external_2x_all_one.csv")
        data["g"] = data[[f"fine_g_{a}" for a in LOADS]].max(axis=1)
        data["risk"] = data[[f"fine_{v}_{a}" for v in ("r","t") for a in LOADS]].max(axis=1)
        groups = [*ID,"scenario"]
        selected = [data[(data["first"]==0)&(data.second==0)]]
        for cap in (1.,1.02,1.05):
            eligible = data[data.risk<=cap+1e-8].sort_values(["g","first","second"])
            selected.append(eligible.groupby(groups,sort=False).head(1))
        first_steps = pd.concat(selected).assign(second=0)[groups+["first","second"]].drop_duplicates()
        selected.append(data.merge(first_steps,on=groups+["first","second"],validate="one_to_one"))
        data = pd.concat(selected).drop_duplicates(groups+["first","second"])
    else:
        data = pd.read_csv(path/f"patch_uncertainty_{args.split}_{reference}x_pads.csv")
    data = data[data.scenario.eq(0)]
    if args.material != "all":
        data = data[data.material.eq(args.material)]
    if data.empty:
        parser.error("No archived material exchange paths match these inputs")
    output = []
    for key, rows in data.groupby([*ID,"scenario"],sort=False):
        result, calls = replay(key, rows, args.division)
        print(key, "paths", len(result), "factorizations", calls, flush=True)
        output.extend(result)
    tag = args.material.rsplit("–",1)[-1]
    if args.native_choice:
        tag += "_native_choice"
    save_rows(path/f"patch_four_loads_{args.split}_{args.division}x_{tag}.csv",output)


if __name__ == "__main__":
    main()



