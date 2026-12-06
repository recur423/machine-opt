"""Independent paired structures for late material characterization."""
from dataclasses import replace

from buckling_centered_confirmation import main
from buckling_recourse_cohort import record


BASE = (
    ("N01",18,.35,2,.052,-.087,.61,.31,.57,6,8),
    ("N02",21,.47,3,.035,-.057,.37,.75,.21,7,6),
    ("N03",24,.64,2,.084,-.043,.54,.18,.72,7,7),
    ("N04",30,.48,5,.073,-.055,.68,.37,.19,6,7),
    ("N05",36,.31,3,.046,-.091,.45,.61,.24,8,6),
    ("N06",42,.57,4,.085,-.065,.32,.25,.62,7,8),
    ("N07",48,.63,2,.042,-.033,.58,.71,.36,6,8),
    ("N08",51,.34,3,.061,-.080,.40,.47,.68,7,6),
    ("N09",54,.54,2,.037,-.073,.53,.22,.54,8,7),
    ("N10",57,.48,1,.070,-.046,.65,.62,.25,6,7),
    ("N11",60,.38,4,.079,-.053,.48,.33,.71,7,6),
    ("N12",63,.56,2,.050,-.084,.67,.51,.30,6,8),
)
TEST = {}
for name, *values, lower, upper in BASE:
    for suffix, material in (("a", "Shore95"), ("b", "Shore70")):
        case, other = record(name + suffix, "external", *values, material)
        TEST[case.name] = replace(case, lower_height=lower, upper_height=upper), other


if __name__ == "__main__":
    main(cases=TEST, grouping=lambda name: name[:-1])

