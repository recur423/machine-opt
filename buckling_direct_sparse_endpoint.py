"""Allocate some of the same coarse budget to coupled endpoint layouts."""
from functools import lru_cache

import joblib
import numpy as np

from buckling_direct_sparse_policy import ATTEMPTS, CODES, LAYOUTS, ROOT, VALIDATION, SparseTape, descendants, fit, models, path, report


DEPTH=np.count_nonzero(LAYOUTS,axis=1)


class EndpointTape(SparseTape):
    @lru_cache
    def select_preview(self,state,left,revealed,width,guide):
        if left<2:
            return super().select_preview(state,left,revealed,width,guide)
        options=self.patched(state,left,revealed)
        if not options:
            return super().select_preview(state,left,revealed,width,guide)
        geometry,confidence,direct_gain,_,_,_,excluded=self.context(state.current)
        future={}
        initial=self.coarse(state.current)
        usable=sorted((set(descendants(state.current))&revealed)-{state.current})
        if usable:
            delta=np.stack([self.coarse(k)[:,2]/initial[:,2]*self.real[state.current,:,2]-
                            geometry[k,:,2] for k in usable])
        for a,instant,continuation,_ in options:
            terminal=[j for j in descendants(a) if DEPTH[state.current]+2<=DEPTH[j]<=DEPTH[state.current]+left
                      and not excluded[j] and j not in revealed]
            if not terminal:
                continue
            add=geometry[terminal,:,2].copy()
            if usable:
                distance=np.sum(LAYOUTS[terminal,None,:]!=LAYOUTS[usable][None,:,:],axis=2)
                affinity=np.exp(-distance)
                add+=(affinity@delta)/(1.+affinity.sum(axis=1,keepdims=True))
            objective=add.min(axis=1)-1.-self.merit[state.current]
            score=confidence[terminal]*confidence[a]*(np.maximum(0.,objective)+.05)+.1*continuation
            order=sorted(zip(terminal,score),key=lambda q:(-q[1],q[0]))
            future[a]=order
        planned=[]
        for _ in range(width//2):
            if not future:
                break
            order=[(term,k,merit) for k,queue in future.items() for term,merit in queue[:1]]
            chosen,leg,_=max(order,key=lambda items:(items[2],-items[0]))
            planned.append(chosen)
            self.coarse(chosen)
            future.pop(leg)
            for k in list(future):
                future[k]=[x for x in future[k] if x[0]!=chosen]
                if not future[k]:
                    future.pop(k)
        matched,seen,local=super().select_preview(state,left,revealed|set(planned),width-len(planned),guide)
        return matched,seen,(*planned,*local)


if __name__=="__main__":
    _,guide=models()
    cache=path("direct_sparse_weights_endpoint").with_suffix(".joblib")
    if cache.exists():
        learned=joblib.load(cache)
    else:
        learned=fit(guide,tape_type=EndpointTape,tag="_endpoint")
        joblib.dump(learned,cache)
    report(4,learned,guide,tape_type=EndpointTape,tag="_endpoint")
