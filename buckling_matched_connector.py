"""Compare a soft midspan connector at identical hard-material count and placements."""
from pathlib import Path

import numpy as np

from buckling_q4 import Buckling
from buckling_strip_path import NX, NY, design, geometry, load
from credit_control import MATERIALS_FRESH, save_rows


rows=[]
for material in ("VeroWhite–Shore95","VeroWhite–Shore70"):
    engines={linked:Buckling(NX,NY,4,MATERIALS_FRESH[material],domain=geometry(linked))
             for linked in (False,True)}
    for state in ((0,0),(7,0),(0,7),(7,7)):
        base=design(geometry(False),state)
        n=int(base.sum())
        extra=design(geometry(True),state,hard_count=n)
        np.testing.assert_array_equal(extra,base)
        for linked,engine in engines.items():
            for offset in (-.04,0.,.04):
                lam,c,*_=engine.solve(base.ravel(),load(engine,offset))
                rows.append(dict(material=material,mid_link=linked,offset=offset,
                                 moved_lower=state[0],moved_upper=state[1],hard_cells=n,
                                 mode1=lam[0],mode2=lam[1],compliance=c))
save_rows(Path("results")/"buckling_reinforcement_matched_hard.csv",rows)

