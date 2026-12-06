"""Reject an exchange using a Rayleigh–Ritz upper bound on its fine-grid buckling load."""
from time import perf_counter

import numpy as np
from scipy.linalg import eigh

from buckling_binary_rl_compliance_bound import prolongation
from buckling_paired_exchange_transitions import BUCKLING_FLOOR


SAFETY_MARGIN = 2.e-8


def reference_modes(model, coarse=None):
    """Generate four modes per load case on the reference material layout."""
    source = model if coarse is None else coarse
    vectors = []
    for (engine, axial, scales, _, ref), (fine, *_) in zip(source.models, model.models, strict=True):
        k, g, factor, *_ = engine.assemble(source.base, axial, soft_scale=scales)
        values, _, modes = engine.spectrum(k, g, factor, 4)
        np.testing.assert_allclose(values[0], ref[2], rtol=2.e-8)
        vectors.append(modes if coarse is None else prolongation(engine, fine) @ modes)
    return vectors


def projected_upper_bound(stiffness, compression, subspace):
    """Form small projected matrices using one sparse multiplication per block."""
    elastic = stiffness @ subspace
    gram = subspace.T @ elastic
    norms = np.sqrt(np.maximum(0., gram.diagonal()))
    positive = norms > 0.
    if not positive.any():
        return np.inf
    scale = norms[positive]
    normalized = subspace[:, positive] / scale
    gram = gram[np.ix_(positive, positive)] / scale[:, None] / scale
    values, vectors = eigh((gram + gram.T) * .5)
    active = values > 1.e-12 * values[-1]
    transform = vectors[:, active] / np.sqrt(values[active])
    geometric = normalized.T @ (compression @ normalized)
    quotient = transform.T @ geometric @ transform
    last = len(quotient) - 1
    _, directions = eigh((quotient + quotient.T) * .5, subset_by_index=(last, last))
    trial = normalized @ (transform @ directions[:, 0])
    denominator = trial @ (compression @ trial)
    return float(trial @ (stiffness @ trial) / denominator) if denominator > 0. else np.inf


def trial_upper_bounds(stiffness, compression, factor, modes, reference, depth):
    """Yield each nested-space bound with its incremental computation time."""
    vectors = [modes]
    block = modes
    for step in range(depth + 1):
        start = perf_counter()
        if step:
            block = factor.solve(compression @ block)
            vectors.append(block)
        upper = projected_upper_bound(stiffness, compression, np.column_stack(vectors)) / reference
        yield upper, perf_counter() - start


def screening_decision(systems, bases, *, depth=2, floor=BUCKLING_FLOOR):
    """Apply the cheapest projection to both cases before expanding either basis."""
    streams = [trial_upper_bounds(k, g, factor, modes, reference, depth)
               for (k, g, factor, reference), modes in zip(systems, bases, strict=True)]
    for _ in range(depth + 1):
        for stream in streams:
            upper, _ = next(stream)
            if upper < floor - SAFETY_MARGIN:
                return upper
    return None


def assemble_candidate(model, node):
    layout = model.layout(node)
    systems, axial_results, lateral_results = [], [], []
    for engine, axial, scales, lateral, ref in model.models:
        k, g, factor, u, force, _ = engine.assemble(layout, axial, soft_scale=scales)
        if force >= 1.e-7:
            raise ArithmeticError("The candidate prestress equilibrium did not converge.")
        axial_results.append(axial @ u / ref[0])
        lateral_results.append(lateral @ factor.solve(lateral) / ref[1])
        systems.append((k, g, factor, ref[2]))
    return systems, max(axial_results), max(lateral_results)


class BucklingGate:
    """Fine-grid acceptance callback for the existing material-exchange search."""

    def __init__(self, model, coarse=None, screening_limit=None):
        self.model = model
        self.lazy_coarse = coarse if callable(coarse) else None
        self.bases = None if coarse is None or self.lazy_coarse else reference_modes(model, coarse)
        self.screening_limit = screening_limit
        self.results = {}

    def __call__(self, _kernel, node, response):
        if node not in self.results:
            coarse_buckling = response["buckling"]
            use_ritz = self.screening_limit is None or coarse_buckling <= self.screening_limit
            self.results[node] = dict(self.measure(node, use_ritz=use_ritz),
                                      coarse_buckling=coarse_buckling)
        return self.results[node]["passed"]

    def measure(self, node, *, use_ritz=True):
        systems, axial, lateral = assemble_candidate(self.model, node)
        row = dict(axial=axial, lateral=lateral, passed=False, verdict_source="compliance",
                   full_eigen_calls=0, ritz_upper=np.nan, exact_buckling=np.nan)
        if max(axial, lateral) > self.model.cap * (1. + 1.e-10):
            return row
        if use_ritz and self.lazy_coarse is not None:
            self.bases = reference_modes(self.model, self.lazy_coarse())
            self.lazy_coarse = None
        if use_ritz and self.bases is not None:
            upper = screening_decision(systems, self.bases, floor=self.model.floor)
            if upper is not None:
                return dict(row, verdict_source="ritz", ritz_upper=upper)
        minimum = np.inf
        for calls, ((k, g, factor, ref), (engine, *_)) in enumerate(
                zip(systems, self.model.models, strict=True), start=1):
            values, residual, _ = engine.spectrum(k, g, factor, 1)
            if residual.item() >= 1.e-6:
                raise ArithmeticError("The exact buckling eigenpair did not converge.")
            minimum = min(minimum, values.item() / ref)
            if minimum < self.model.floor:
                return dict(row, verdict_source="eigenvalue", full_eigen_calls=calls)
        return dict(row, passed=True, verdict_source="accepted", full_eigen_calls=len(systems),
                    exact_buckling=minimum)
