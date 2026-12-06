"""Use controlled soft-phase elastic parameters with the existing topology solver."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from buckling_consistent_service import ResponseTape, TRAIN
from buckling_interface_service import ROOT
from buckling_joint_prospective import PREVIEWS
from credit_control import MATERIALS_FRESH


MID_E=15.2
MID_NU=.46
MID={k[:-1]+"m":replace(c,name=k[:-1]+"m") for k,c in TRAIN.items() if k.endswith("a")}


def path(label):
    return Path("results")/f"buckling_material_branch_{label}.csv"


def tape(c,division,young,nu,**kw):
    base=MATERIALS_FRESH[f"VeroWhite–{c.tag}"][1][0]
    model=ResponseTape(c,division,soft_factor=young/base,soft_poisson=nu,**kw)
    np.testing.assert_allclose([model.soft_e,model.soft_nu],[young,nu],rtol=1.e-13)
    return model


def midpoint(name):
    b=tape(MID[name],1,MID_E,MID_NU)
    if path(name+"_1x").is_file():
        return
    b.observe(ROOT)
    for s in PREVIEWS:
        b.observe(s)
    raw=pd.DataFrame(b.observed.values())
    assert len(raw)==73
    raw.to_csv(path(name+"_1x"),index=False)
    print(name,len(raw),raw.process_seconds.sum(),flush=True)