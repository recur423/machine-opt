"""Frozen matched geometries for independent physical-menu policy confirmation."""
from dataclasses import replace

from buckling_centered_confirmation import main
from buckling_recourse_cohort import record


BASE = (
    ("M01",18,.48,2,.071,-.032,.37,.22,.67,7,6),
    ("M02",21,.59,3,.051,-.083,.57,.34,.19,6,8),
    ("M03",24,.44,2,.091,-.053,.65,.47,.72,7,7),
    ("M04",30,.31,4,.030,-.076,.45,.63,.29,8,6),
    ("M05",36,.55,3,.063,-.041,.69,.38,.61,6,7),
    ("M06",42,.64,2,.040,-.088,.32,.26,.75,7,8),
    ("M07",48,.34,5,.082,-.060,.58,.71,.27,7,6),
    ("M08",51,.46,1,.053,-.036,.39,.57,.13,6,8),
    ("M09",54,.62,3,.038,-.071,.64,.28,.74,8,6),
    ("M10",57,.40,4,.073,-.049,.50,.69,.36,6,7),
    ("M11",60,.52,2,.083,-.033,.43,.17,.51,8,7),
    ("M12",63,.65,1,.056,-.094,.68,.33,.75,7,6),
)
TEST = {}
for name, *values, lower, upper in BASE:
    for suffix, material in (("a", "Shore95"), ("b", "Shore70")):
        case, other = record(name + suffix, "external", *values, material)
        TEST[case.name] = replace(case, lower_height=lower, upper_height=upper), other


if __name__ == "__main__":
    main(cases=TEST, grouping=lambda name: name[:-1])

