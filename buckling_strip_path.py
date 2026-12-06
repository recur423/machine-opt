"""Compare middle-to-skin reinforcement paths at fixed hard-material amount."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from buckling_q4 import Buckling
from credit_control import MATERIALS_FRESH, save_rows


NX, NY, ARM, ROOT = 36, 18, 6, 3


def geometry(link):
    def active(x,y,nx,ny):
        d = nx//NX
        return ((y<ARM*d)|(y>=ny-ARM*d)|(x<ROOT*d)|
                ((x>=17*d)&(x<19*d) if link else False))
    return active


def load(engine, bias):
    m=engine.mesh
    length=ARM*engine.division
    ys=(np.arange(length+1),np.arange(m.ny-length,m.ny+1))
    q=np.ones(length+1)/length
    q[[0,-1]] *= .5
    f=np.zeros(m.n)
    for y,share in zip(ys,(.5-bias,.5+bias)):
        f[2*(y*(m.nx+1)+m.nx)] = -q*share
    assert np.max(np.abs(f[~m.free])) < 1e-14 and np.isclose(f.sum(),-1.)
    return f


def design(active, state, *, hard_count=None):
    yy, xx = np.indices((NY,NX))
    material=np.zeros((NY,NX),dtype=bool)
    center=np.array([2,3])
    skin=np.array([0,ARM-1])
    choose=active(xx,yy,NX,NY)
    for j,mask in enumerate(state):
        for k in range(3):
            rows=skin if (mask>>k)&1 else center
            if j==1:
                rows=NY-1-rows
            material[rows,12*k:12*(k+1)]=True
    # Reinforce identical cells near the common base without changing either longitudinal path.
    both_reserved = np.r_[center,skin,NY-1-center,NY-1-skin]
    others=choose & ~np.isin(yy,both_reserved)
    a,b=np.where(others & (yy<NY/2))
    target = .42*choose.sum() if hard_count is None else hard_count
    selected=np.argsort(b,kind="stable")[:round((target-material.sum())/2)]
    material[a[selected],b[selected]]=True
    material[NY-1-a[selected],b[selected]]=True
    assert not (material&~choose).any()
    assert abs(material.sum()-target)<=1
    return material


def states():
    for a,b in product(range(8),repeat=2):
        yield a,b


def participation(engine,vector):
    m=engine.mesh
    out=np.zeros(m.n)
    out[engine.free]=vector
    y=out[m.dof[:,1::2]]
    v=(y*y).sum(axis=1)
    a=(m.y<ARM*engine.division)&(m.x>=ROOT*engine.division)
    b=(m.y>=m.ny-ARM*engine.division)&(m.x>=ROOT*engine.division)
    return v[b].sum()/(v[a].sum()+v[b].sum())


def run(path, d, tag, full):
    materials = (f"VeroWhite–{tag}",)
    records = []
    for material, link in product(materials,(False,True)):
        active=geometry(link)
        engine=Buckling(NX,NY,d,MATERIALS_FRESH[material],domain=active)
        mask=active(*np.meshgrid(np.arange(NX),np.arange(NY)),NX,NY)
        archived=list(states())
        if d==4 and not full:
            coarse = pd.read_csv(path/f"buckling_reinforcement_paths_2x_{tag}.csv")
            focus=coarse[(coarse.mid_link==link)&(coarse.offset==0)].copy()
            G=focus.compliance/focus[(focus.a==0)&(focus.b==0)].compliance.iloc[0]
            eligible=focus[G<=1.02].sort_values("mode1",ascending=False).head(6)
            primary={(a,b) for a,b in zip(eligible.a,eligible.b)}
            # Complete designs and several path intermediates are fixed check points.
            primary.update({(0,0),(7,0),(0,7),(7,7),(1,0),(1,1),(3,0),(3,3),(7,3)})
            archived=sorted(primary)
        for a,b in archived:
            z=design(active,(a,b))
            n=z.sum()
            for bias in (0.,.04,-.04) if d==4 and not full else (0.,):
                lam,c,fr,er,_,modes=engine.solve(z.ravel(),load(engine,bias))
                records.append(dict(material=material,division=d,mid_link=link,offset=bias,a=a,b=b,
                                    completed_segments=a.bit_count()+b.bit_count(),
                                    hard_fraction=n/mask.sum(),mode1=lam[0],mode2=lam[1],mode3=lam[2],
                                    mode1_upper_share=participation(engine,modes[:,0]),compliance=c,
                                    force_residual=fr,eigen_residual=er.max()))
        print(material,"mid-link",link,"layouts",len(archived),"total records",len(records),flush=True)
    return records


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--division",type=int,choices=(2,4),required=True)
    cli.add_argument("--material",choices=("Shore70","Shore95"),default="Shore95")
    cli.add_argument("--full",action="store_true")
    args=cli.parse_args()
    p=Path("results")
    rows=run(p,args.division,args.material,args.full)
    suffix="_full" if args.full else ""
    save_rows(p/f"buckling_reinforcement_paths_{args.division}x_{args.material}{suffix}.csv",rows)


if __name__=="__main__":
    main()



