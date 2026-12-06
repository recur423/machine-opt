"""Matched second-phase materials for the candidate reranking experiment."""
from dataclasses import replace

from buckling_recourse_cohort import record
from buckling_centered_confirmation import main


BASE = (
    ("K01", "external", 21, .34, 3, .048, -.075, .64, .26, .47),
    ("K02", "external", 24, .58, 4, .083, -.033, .38, .61, .22),
    ("K03", "external", 30, .66, 2, .046, -.089, .53, .22, .75),
    ("K04", "external", 36, .42, 5, .069, -.045, .67, .76, .31),
    ("K05", "external", 42, .53, 3, .038, -.076, .35, .29, .63),
    ("K06", "external", 48, .61, 2, .065, -.041, .49, .59, .32),
    ("K07", "external", 51, .33, 4, .082, -.054, .69, .16, .51),
    ("K08", "external", 54, .51, 1, .030, -.082, .51, .72, .21),
)
HEIGHTS = ((7, 6), (6, 7), (6, 8), (8, 6), (7, 6), (6, 7), (6, 8), (8, 6))
TEST = {}
for spec, (lower, upper) in zip(BASE, HEIGHTS):
    for suffix, material in (("a", "Shore95"), ("b", "Shore70")):
        original, *settings = spec
        case, other = record(original + suffix, *settings, material)
        TEST[case.name] = replace(case, lower_height=lower, upper_height=upper), other


if __name__ == "__main__":
    main(cases=TEST, grouping=lambda name: name[:-1])

