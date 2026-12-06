"""Reflect material-exchange replay data without changing the fitted-Q update."""

from dataclasses import replace

import numpy as np

from buckling_binary_rl_features import Model
from buckling_latent_sensing import model, probe_load
from buckling_paired_exchange_transitions import decomposition
from buckling_single_rail import HEIGHT, Layout, decode, encode, force


def reflect_coordinates(case, target):
    reflected = replace(
        case, name=case.name + "_reflection", bias=-case.bias,
        reserve_lower=1. - case.reserve_lower,
        reserve_x_lower=case.reserve_x_upper, reserve_x_upper=case.reserve_x_lower,
        lower_height=case.upper_height, upper_height=case.lower_height,
    )
    digits = decode(target)
    return reflected, encode(digits[3:] + digits[:3])


def operations(case, source, target):
    base, goal, sections, _ = decomposition(Layout(case), source, target, maximum=3)
    moves = [(region, int(col), remove, add) for region, cells in enumerate(sections)
             for col, (remove, add) in sorted(cells.items())]
    return base, goal, moves


class Reflection:
    """Represent the vertical reflection of one geometry, target and action graph."""

    def __init__(self, case, source, target):
        self.original = case
        self.case, self.target = reflect_coordinates(case, target)
        base, _, moves = operations(case, source, target)
        self.base = self.flip_layout(base)
        # Reflect the occupied cells directly. Rebuilding them by rounding the
        # nominal reflected reserve fraction can change the layout at a half-cell.
        active = np.flatnonzero(np.array(decode(source)) != np.array(decode(target)))
        order = np.argsort((active + 3) % 6)
        self.regions = np.empty(len(active), dtype=int)
        self.regions[order] = np.arange(len(active))
        reflected = [(self.regions[region], col, self.flip_cell(a), self.flip_cell(b), i)
                     for i, (region, col, a, b) in enumerate(moves)]
        reflected.sort()
        self.operations = [row[:4] for row in reflected]
        self.bits = np.empty(len(moves), dtype=int)
        self.bits[[row[4] for row in reflected]] = np.arange(len(moves))

    def flip_cell(self, cell):
        row, column = divmod(cell, self.original.length)
        return (HEIGHT - 1 - row) * self.original.length + column

    def flip_layout(self, layout):
        return layout.reshape(HEIGHT, self.original.length)[::-1].ravel()

    def masks(self, removed, added):
        def translate(bits):
            result = 0
            while bits:
                selected = bits & -bits
                result |= 1 << int(self.bits[selected.bit_length() - 1])
                bits -= selected
            return result

        return translate(removed), translate(added)

    def features(self, features):
        """Reflect the existing 52-column action representation."""
        if features.ndim != 2 or features.shape[1] != 52:
            raise ValueError("The reflection requires the binary exchange action representation.")
        output = features.copy()
        # Geometry: reverse eccentricity, the reserve split, and the two arm descriptors.
        output[:, 3] = -features[:, 3]
        output[:, 4] = 1. - features[:, 4]
        output[:, 5:9] = features[:, [6, 5, 8, 7]]

        # Per-region progress and the removed/added cell coordinates.
        for offset in (17, 20):
            output[:, offset + self.regions] = features[:, offset:offset + len(self.regions)]
        output[:, 23:25] = self.regions[features[:, 23:25].astype(int)]
        output[:, 25:27] = HEIGHT - 1 - features[:, 25:27]

        # Local neighborhoods stay ordered along the columns. The two softening cases swap.
        output[:, 40:44] = features[:, [42, 43, 40, 41]]
        output[:, 44:52] = features[:, [48, 49, 50, 51, 44, 45, 46, 47]]
        return output


class ReflectedModel(Model):
    """Use reflected prestress, loads and softening for an independent mechanics check."""

    def __init__(self, original, transform):
        self.cap = original.cap
        self.floor = original.floor
        self.length = original.length
        self.base = transform.base
        self.operations = transform.operations
        self.tags = np.asarray(self.operations, dtype=int)
        self.width = len(self.operations)
        self.required = (1 << self.width) - 1
        c = transform.case
        self.geometry = np.array([c.length, c.link_position, c.link_width, c.bias,
                                  c.reserve_lower, c.reserve_x_lower, c.reserve_x_upper,
                                  c.lower_height, c.upper_height, c.tag == "Shore95"])
        self.visited = {}
        self.static_solves = self.spectrum_solves = self.projection_checks = 0
        self.projection_seconds = 0.
        self.models = []
        for engine, _, weak, _, _ in reversed(original.models):
            reflected = model(c, engine.division)
            x, y = engine.mesh.x, engine.mesh.y
            field = np.full((engine.mesh.ny, engine.mesh.nx), np.nan)
            field[engine.mesh.ny - 1 - y, x] = weak
            weak_mirror = field[reflected.mesh.y, reflected.mesh.x]
            assert np.isfinite(weak_mirror).all() and len(weak) == len(weak_mirror)
            axial = force(reflected, c.bias, c.heights)
            lateral = probe_load(reflected, c)[reflected.free]
            k, g, factor, u, *_ = reflected.assemble(self.base, axial, soft_scale=weak_mirror)
            first = reflected.spectrum(k, g, factor, 1)[0].item()
            reference = np.array([axial @ u, lateral @ factor.solve(lateral), first])
            self.models.append((reflected, axial, weak_mirror, lateral, reference))


def score_orientations(weights, features, transform):
    """Return canonical and mirrored predictions, plus averaging without retraining."""
    reflected = transform.features(features)
    scores = {key: (model.predict(features), model.predict(reflected))
              for key, model in weights.items()}
    for key in ("original_q", "reflection_q"):
        if key in scores:
            left, right = scores[key]
            average = (left + right) * .5
            scores[key + "_average"] = average, average
    return scores


class AveragedPredictor:
    """Combine the two coordinate views using the same fitted value model."""

    def __init__(self, predictor, transform):
        self.predictor = predictor
        self.transform = transform

    def predict(self, features):
        inputs = np.asarray(features)
        return (self.predictor.predict(inputs)
                + self.predictor.predict(self.transform.features(inputs))) * .5
