"""Probe the first elastic buckling modes of two joined compression arms."""
import argparse
from pathlib import Path

import numpy as np

from buckling_q4 import Buckling
from credit_control import MATERIALS_FRESH, save_rows


NX = 36
NY = 12
ARM = 3
END = 3


def coupled_arms(x,y,nx,ny):
    ratio = nx//NX
    return (y<ARM*ratio) | (y>=ny-ARM*ratio) | (x>=nx-END*ratio)


def connected_at_root(x,y,nx,ny):
    ratio = nx//NX
    return (y<ARM*ratio) | (y>=ny-ARM*ratio) | (x<END*ratio)


def pad_force(engine, bias):
    mesh = engine.mesh
    dofs = np.zeros(mesh.n)
    height = ARM*engine.division
    quads = np.full(height+1,1./height)
    quads[[0,-1]] *= .5
    for start, weight in ((0,.5-bias),(mesh.ny-height,.5+bias)):
        y = np.arange(start,start+height+1)
        nodes = y*(mesh.nx+1)+mesh.nx
        dofs[2*nodes] = -weight*quads
    np.testing.assert_allclose(dofs.sum(),-1.,atol=1e-14)
    assert np.max(np.abs(dofs[~mesh.free])) < 1e-14
    return dofs


def root_layout(domain, middle_stock):
    y,x = np.indices((NY,NX))
    mask = domain(x,y,NX,NY)
    low = (y<NY//2)&mask
    i,j = np.where(low)
    # Adding the reflected cells gives exact top-bottom symmetry at a fixed material count.
    primary, secondary = (ARM//2,0) if middle_stock else (0,ARM-1)
    priority = 10.*(i==primary) + 3.*(i==secondary) - 0.002*j
    order = np.argsort(-priority,kind="stable")[:round(.42*mask.sum()/2)]
    z = np.zeros((NY,NX),dtype=bool)
    z[i[order],j[order]] = True
    z[NY-1-i[order],j[order]] = True
    return z, mask


def swaps(z, middle_stock):
    actions = {"initial":z}
    regions = (3,15,27)
    for site, x in enumerate(regions):
        lower = np.array([[(y,x),(y,x+1)] for y in range(ARM)])
        upper = lower.copy()
        upper[:,:,0] = NY-1-lower[:,:,0]
        for remove_from, pool_r, pool_a in (("bottom",lower,upper),("top",upper,lower)):
            if middle_stock:
                pool_a = pool_r
                remove = pool_r[ARM//2]
            else:
                remove = next(row for row in pool_r if z[tuple(row.T)].all())
            add = next(row for row in pool_a if not z[tuple(row.T)].any())
            new = z.copy()
            new[tuple(remove.T)] = False
            new[tuple(add.T)] = True
            actions[f"move_from_{remove_from}_{site}"] = new
    moves = list(actions.items())[1:]
    for i,(name,a) in enumerate(moves):
        for other,b in moves[i+1:]:
            h = (a!=z)
            k = (b!=z)
            if (h&k).any():
                continue
            combined = np.where(h,a,b)
            actions[f"{name}__{other}"] = combined
    assert all(f.sum()==z.sum() for f in actions.values())
    return actions


def vertical_shapes(engine, vectors):
    total = np.zeros((engine.mesh.n,vectors.shape[1]))
    total[engine.free] = vectors
    return total[engine.mesh.dof][:,1::2,:]


def participation(engine, vectors, free_tips):
    m=engine.mesh
    shapes = vertical_shapes(engine,vectors)
    in_arm = m.x >= END*engine.division if free_tips else m.x < m.nx-END*engine.division
    lower=(m.y<m.ny/2)&in_arm
    upper=(m.y>=m.ny/2)&in_arm
    eig = (shapes**2).sum(axis=1)
    share = eig[upper].sum(axis=0)/(eig[upper].sum(axis=0)+eig[lower].sum(axis=0))
    return share


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--free-tips", action="store_true")
    cli.add_argument("--middle-stock", action="store_true")
    args = cli.parse_args()
    if args.middle_stock and not args.free_tips:
        cli.error("The middle-stock comparison uses individually loaded free tips")
    domain = connected_at_root if args.free_tips else coupled_arms
    eccentricity = .04 if args.free_tips else .12
    z,mask = root_layout(domain,args.middle_stock)
    table=[]
    for material in ("VeroWhite–Shore95","VeroWhite–Shore70"):
        phase = MATERIALS_FRESH[material]
        for division in (1,2,4):
            engine = Buckling(NX,NY,division,phase,domain=domain)
            for bias in (-eccentricity,0.,eccentricity):
                for name,trial in swaps(z,args.middle_stock).items():
                    load = pad_force(engine,bias) if args.free_tips else engine.force(offset=bias)
                    lam,c,fr,er,_,vectors=engine.solve(trial.ravel(),load)
                    shape=participation(engine,vectors,args.free_tips)
                    table.append(dict(material=material,division=division,offset=bias,trial=name,
                                      hard_fraction=trial.sum()/mask.sum(),mode1=lam[0],mode2=lam[1],mode3=lam[2],
                                      mode2_over_1=lam[1]/lam[0],mode1_upper_share=shape[0],
                                      mode2_upper_share=shape[1],force_residual=fr,eigen_residual=er.max(),compliance=c))
            print(material,division,"rows",len(table),flush=True)
    name = "free_tip_arms" if args.free_tips else "joined_arms"
    if args.middle_stock:
        name += "_middle_stock"
    save_rows(Path("results")/f"buckling_{name}.csv",table)


if __name__ == "__main__":
    main()




