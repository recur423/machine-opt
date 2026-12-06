"""Verify the fixed-layout interaction sweep on a finer analysis grid."""
from pathlib import Path

import numpy as np
import pandas as pd

from credit_control import FRESH,save_rows
from exchange_contrast_sweep import fixed_case


def main():
    root=Path("results")
    earlier=pd.read_csv(root/"exchange_contrast_sweep.csv")
    refined=[]
    for family,loads in FRESH.items():
        for case,load in enumerate(loads):
            rows=fixed_case(family,case,load,contrasts=(45.,3300.),factor=8,one_pair=True)
            for row in rows:
                include=earlier
                for key in ("family","case","contrast","distance_band","i","j"):
                    include=include[include[key].eq(row[key])]
                assert len(include)==1
                row["interaction_4"]=float(include.interaction.iloc[0])
                row["refinement_difference"]=row["interaction"]-row["interaction_4"]
                row["same_sign"]=bool(np.sign(row["interaction"])==np.sign(row["interaction_4"]))
                refined.append(row)
            print(family,case,"verified",len(refined),flush=True)
    save_rows(root/"exchange_contrast_refinement.csv",refined)


if __name__=="__main__":
    main()

