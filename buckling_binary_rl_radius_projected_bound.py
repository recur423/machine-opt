"""Primal flexible-load bounds evaluated in the projected coarse space."""
from time import perf_counter

import numpy as np

import buckling_q4
from buckling_binary_rl_compliance_bound import static_matrix

class ProjectionCertificate:
    def __init__(self,checker):
        base=checker.exact.layout((0,0))
        cells={i for _,_,a,b in checker.exact.operations for i in (a,b)}
        self.base=base
        self.parts=[]
        self.max_galerkin_error=0.
        self.max_load_error=0.
        start=perf_counter()
        for low,high,P in checker.pairs:
            lo,source,w0,side0,ref0=low
            hi,load,w,side,ref=high
            high_stiffness=static_matrix(hi,base,w)
            origin=(P.T@high_stiffness@P).tocsc()
            lower_stiffness=static_matrix(lo,base,w0)
            delta=lower_stiffness-origin
            self.max_galerkin_error=max(self.max_galerkin_error,float(np.max(np.abs(delta.data),initial=0.)))
            matrices={}
            for cell in sorted(cells):
                varied=base.copy()
                varied[cell]=not varied[cell]
                change=(static_matrix(hi,varied,w)-high_stiffness).tocsc()
                matrices[cell]=(P.T@change@P).tocsc()
                diff=static_matrix(lo,varied,w0)-lower_stiffness-matrices[cell]
                self.max_galerkin_error=max(self.max_galerkin_error,float(np.max(np.abs(diff.data),initial=0.)))
            refined_load=P.T@np.column_stack((load[hi.free],side))
            trial_load=np.column_stack((source[lo.free],side0))
            self.max_load_error=max(self.max_load_error,float(np.max(np.abs(refined_load-trial_load))))
            self.parts.append((lo,w0,ref[:2],origin,matrices,refined_load))
        self.seconds=perf_counter()-start

    def preview(self,rho):
        changed=np.flatnonzero(rho!=self.base)
        projected=[]
        for lo,w0,ref,root,mats,load in self.parts:
            A=static_matrix(lo,rho,w0)
            u=buckling_q4.splu(A).solve(load)
            action=root@u
            for k in changed:
                action+=mats[k]@u
            bound=np.einsum("ij,ij->j",u,2.*load-action)/ref
            projected.append(bound)
        return np.max(projected,axis=0)


