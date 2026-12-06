"""Direct material actions from current-field projections instead of a candidate bank."""
import joblib
import numpy as np
import pandas as pd
from scipy.special import ndtr

from buckling_direct_stage_data import MASKS, CODES, REF, path
from buckling_direct_stage_policy import INDEX, Tape, CAPS, fit, freeze, verify


FIELDS=("axial_lb","lateral_lb","first_proxy","second_proxy")


class CurrentTape(Tape):
    def __init__(self,name):
        super().__init__(name,coarse_bank=False)
        self.previews=[pd.read_csv(path(f"{name}_{h}_direct_local_fields")).set_index("current") for h in MASKS]

    def load_preview(self,i):
        return [d.loc[CODES[i]].set_index("candidate") for d in self.previews]

    def context(self,current):
        if current not in self._context_cache:
            local=self.load_preview(current)
            same=local[0].index.to_list()
            indexes=np.asarray([INDEX[s] for s in same])
            raw=np.stack([x.loc[same,list(FIELDS)].to_numpy() for x in local],axis=1)
            normalized=raw/self.reference
            projection=np.zeros((len(CODES),2,4))
            projection[indexes]=normalized
            lower=projection[:,:,:2]
            gap=np.zeros((len(CODES),2))
            gap[indexes]=np.log(raw[:,:,3]/raw[:,:,2])
            confidence=np.zeros(len(CODES))
            exceed=np.ones(len(CODES),dtype=bool)
            exceed[indexes]=(lower[indexes]>CAPS*(1.+1.e-10)).any(axis=(1,2))
            confidence[indexes]=ndtr((CAPS-lower[indexes])/.016).prod(axis=(1,2))
            confidence[exceed]=0.
            gain=projection[:,:,2].min(axis=1)-1.-self.merit[current]
            self._context_cache[current]=projection,confidence,gain,projection,gap,lower,exceed
        return self._context_cache[current]


if __name__=="__main__":
    label="_current"
    cache=path("direct_stage_weights"+label).with_suffix(".joblib")
    if cache.exists():
        learned=joblib.load(cache)
    else:
        learned=fit(tape_type=CurrentTape,suffix=label)
        joblib.dump(learned,cache)
    tracks,report=freeze(learned,tape_type=CurrentTape,suffix=label)
    verify(tracks,report,suffix=label)
