"""Held-out paired geometries for budgeted branch exploration."""
from dataclasses import replace

from buckling_centered_confirmation import main
from buckling_recourse_cohort import record


BASE = (
    ("L01", 18, .41, 3, .035, -.082, .56, .45, .18, 6, 7),
    ("L02", 24, .37, 4, .078, -.049, .61, .72, .53, 8, 6),
    ("L03", 30, .55, 2, .064, -.032, .43, .19, .36, 6, 8),
    ("L04", 36, .68, 3, .046, -.075, .36, .57, .24, 7, 6),
    ("L05", 42, .38, 1, .083, -.056, .69, .41, .78, 6, 7),
    ("L06", 48, .56, 4, .073, -.038, .46, .26, .69, 6, 8),
    ("L07", 54, .32, 2, .039, -.088, .54, .74, .28, 7, 6),
    ("L08", 57, .64, 3, .059, -.066, .67, .33, .71, 8, 6),
)
TEST = {}
for name, *values, lower, upper in BASE:
    for suffix, material in (("a", "Shore95"), ("b", "Shore70")):
        case, other = record(name + suffix, "external", *values, material)
        TEST[case.name] = replace(case, lower_height=lower, upper_height=upper), other


if __name__ == "__main__":
    main(cases=TEST, grouping=lambda name: name[:-1])

