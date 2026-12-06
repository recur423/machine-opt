"""Fine material scan when the coarser mesh misses a known Y08 crossing."""
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from buckling_material_branch import path
from buckling_material_crossing import frozen, run_one


def main():
    routes=frozen()
    tasks=[("Y08",4,e,.46,routes["Y08"]) for e in (5.02,7.,10.,14.,20.,46.)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        raw=pd.concat(pool.map(run_one,tasks),ignore_index=True)
    raw.to_csv(path("Y08_fixed_nu_observed_4x"),index=False)
    print("fine fixed-nu Y08",len(tasks),"conditions",flush=True)


if __name__=="__main__":
    main()