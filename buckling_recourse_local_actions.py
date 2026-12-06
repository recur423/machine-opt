"""Action derivatives from the currently solved elastic state and two buckling modes."""
import argparse
from pathlib import Path

import numpy as np

from buckling_q4 import Buckling
from buckling_recourse_cohort import GROUPS
from buckling_single_rail import HEIGHT, ZERO, Layout, children, encode, force, level, states
from credit_control import MATERIALS_FRESH, save_rows


def derivatives(engine, u, modal):
    mesh=engine.mesh
    ue=u[mesh.dof]
    mode=np.zeros((mesh.n,modal.shape[1]))
    mode[engine.free]=modal
    ve=mode[mesh.dof]
    dk=engine.k1-engine.k0
    law=engine.material_law
    dlaw=law[1]-law[0]
    eps=np.einsum("qki,ei->eqk",engine.gradient,ue,optimize=True)
    variation=np.einsum("kl,eql->eqk",dlaw,eps,optimize=True)
    mode_shape=ve.reshape(len(mesh.dof),4,2,modal.shape[1]).transpose(0,2,1,3)
    gradient=np.einsum("qki,ecim->eqckm",engine.dn,mode_shape,optimize=True)
    gx=gradient[:,:,:,0,:]
    gy=gradient[:,:,:,1,:]
    quad=np.stack(((gx*gx).sum(axis=2),(gy*gy).sum(axis=2),2*(gx*gy).sum(axis=2)),axis=2)
    width=4.*engine.division**2
    partial_dg=np.einsum("eqk,eqkm->em",variation,quad,optimize=True)/width
    return quad,partial_dg,dk,ve,ue


def evaluate(engine,layout,load):
    critical,compliance,_,_,_,vectors,u,factor=engine.solve(
        layout,load,modes=2,return_displacement=True,return_factor=True
    )
    quad,partial_dg,dk,ve,ue=derivatives(engine,u,vectors)
    mesh=engine.mesh
    constitutive=engine.material_law[layout[engine.parent].astype(int)]
    dzload=np.einsum("qki,ekl,eqlm->eim",engine.gradient,constitutive,quad,
                     optimize=True)/(4.*engine.division**2)
    g=np.zeros((mesh.n,vectors.shape[1]))
    np.add.at(g,mesh.dof.ravel(),dzload.reshape(-1,vectors.shape[1]))
    adjoint=np.zeros_like(g)
    adjoint[engine.free]=factor.solve(g[engine.free])
    reweight=np.einsum("eim,ij,ej->em",adjoint[mesh.dof],dk,ue,optimize=True)
    d_elastic=np.einsum("eim,ij,ejm->em",ve,dk,ve,optimize=True)
    d_c=-np.einsum("ei,ij,ej->e",ue,dk,ue,optimize=True)
    d_p=critical[None,:]**2*(partial_dg-reweight)+critical[None,:]*d_elastic
    return np.r_[critical,compliance],np.c_[d_p,d_c]


def check(engine,z,load,base,gradient,delta):
    if (base[1]-base[0])/base[0]<1e-5:
        return None
    h=1e-5
    crit,comp,*_=engine.solve(z.astype(float)+h*delta,load,modes=2)
    predicted=delta[engine.parent]@gradient
    measured=(np.r_[crit,comp]-base)/h
    relative=np.max(abs(predicted-measured)/np.maximum(abs(predicted),1e-7))
    assert relative<.025,(relative,predicted,measured)
    return relative


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--cases",required=True)
    cli.add_argument("--pilot",action="store_true")
    a=cli.parse_args()
    p=Path("results")
    names=[n for n,(c,_) in GROUPS.items() if c.split==a.cases] or a.cases.split(",")
    for name in names:
        c,bias=GROUPS[name]
        layout=Layout(c)
        engine=Buckling(c.length,HEIGHT,1,MATERIALS_FRESH[f"VeroWhite–{c.tag}"],domain=c.region)
        rows,audit_rows=[],[]
        for j,q in enumerate((c.bias,bias)):
            load=force(engine,q)
            states_to_do=[ZERO,*list(children(ZERO))[:3]] if a.pilot else [s for s in states() if level(s)<3]
            audit=[]
            for s in states_to_do:
                z=layout.design(s).ravel()
                values,grad=evaluate(engine,z,load)
                if s==ZERO:
                    reference=values
                for i,next_state in enumerate(children(s)):
                    delta=layout.design(next_state).ravel().astype(float)-z
                    if a.pilot and i==0:
                        error=check(engine,z,load,values,grad,delta)
                        if error is not None:
                            audit.append(error)
                            audit_rows.append(dict(case=name,scenario=j,state=encode(s),
                                                   action=encode(next_state),relative_error=error))
                    direction=delta[engine.parent]@grad
                    direct=direction/reference
                    rows.append(dict(case=name,scenario=j,state=encode(s),action=encode(next_state),
                                     d_lambda1=direct[0],d_lambda2=direct[1],d_compliance=direct[2],
                                     linear_lambda1=(values[0]+direction[0])/reference[0],
                                     linear_lambda2=(values[1]+direction[1])/reference[0],
                                     linear_compliance=(values[2]+direction[2])/reference[2]))
            print(name,j,len(states_to_do),max(audit,default=0.),flush=True)
        tag="_pilot" if a.pilot else ""
        save_rows(p/f"buckling_recourse_local_actions_{name}{tag}.csv",rows)
        if audit_rows:
            save_rows(p/f"buckling_recourse_local_fd_{name}.csv",audit_rows)


if __name__=="__main__":
    main()


