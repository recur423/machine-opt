"""Finite-element states for independent single-rail moves under elastic buckling."""
import argparse
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import label

from buckling_q4 import Buckling
from credit_control import MATERIALS_FRESH, save_rows


ARM, HEIGHT, ROOT, BUDGET = 6, 18, 3, 3
ZERO = (0,)*6
CAP = 1.02


@dataclass(frozen=True)
class Case:
    name: str
    split: str
    length: int
    link_position: float
    link_width: int
    bias: float
    tag: str
    reserve_lower: float = .50
    reserve_x_lower: float = 0.
    reserve_x_upper: float = 0.
    lower_height: int = ARM
    upper_height: int = ARM

    @property
    def heights(self):
        return self.lower_height,self.upper_height

    @property
    def tie_start(self):
        return round(self.link_position*self.length)-self.link_width//2

    def region(self,x,y,nx,ny):
        d=nx//self.length
        tie=(x>=self.tie_start*d)&(x<(self.tie_start+self.link_width)*d)
        return (y<self.lower_height*d)|(y>=ny-self.upper_height*d)|(x<ROOT*d)|tie


CASES = {
    c.name:c for c in (
        Case("T01","train",27,.39,2,-.06,"Shore95"),
        Case("T02","train",27,.61,4,.04,"Shore70"),
        Case("T03","train",27,.54,0,.08,"Shore95"),
        Case("T04","train",33,.32,4,.06,"Shore95"),
        Case("T05","train",33,.64,3,-.04,"Shore70"),
        Case("T06","train",33,.51,2,0.,"Shore95"),
        Case("T07","train",39,.57,4,-.08,"Shore70"),
        Case("T08","train",39,.41,2,.02,"Shore95"),
        Case("T09","train",39,.52,0,-.06,"Shore70"),
        Case("T10","train",45,.62,2,-.02,"Shore95"),
        Case("T11","train",45,.32,3,.08,"Shore70"),
        Case("T12","train",45,.51,4,0.,"Shore70"),
        Case("E01","external",30,.50,3,.05,"Shore95"),
        Case("E02","external",30,.66,2,-.03,"Shore70"),
        Case("E03","external",36,.50,2,-.05,"Shore95"),
        Case("E04","external",36,.34,4,.03,"Shore70"),
        Case("E05","external",42,.59,3,0.,"Shore95"),
        Case("E06","external",42,.45,0,.07,"Shore70"),
    )
}


def encode(s):
    return "s"+"".join(map(str,s))


def decode(code):
    assert len(code)==7 and code[0]=="s"
    return tuple(int(x) for x in code[1:])


def level(s):
    return sum(x!=0 for x in s)


def states():
    for depth in range(BUDGET+1):
        for selected in combinations(range(6),depth):
            for directions in product((1,2),repeat=depth):
                s=[0]*6
                for i,k in zip(selected,directions):
                    s[i]=k
                yield tuple(s)


def children(s):
    if level(s)==BUDGET:
        return
    for i,c in enumerate(s):
        if c==0:
            for k in (1,2):
                yield s[:i]+(k,)+s[i+1:]


class Layout:
    def __init__(self, case):
        self.case=case
        xx,yy=np.meshgrid(np.arange(case.length),np.arange(HEIGHT))
        active=self.case.region(xx,yy,case.length,HEIGHT)
        reserved=np.array([0,2,3,5,HEIGHT-1,HEIGHT-3,HEIGHT-4,HEIGHT-6])
        eligible=(yy<HEIGHT/2) & ~np.isin(yy,reserved)
        total=2*round((.42*active.sum()-4*case.length)/2)
        lower_count=round(case.reserve_lower*total)
        counts=(lower_count,total-lower_count)
        xpos=(case.reserve_x_lower,case.reserve_x_upper)
        z=np.zeros(active.shape,dtype=bool)
        for arm,(count,x) in enumerate(zip(counts,xpos)):
            domain=active if arm==0 else active[::-1]
            ay,ax=np.where(domain & eligible)
            idx=np.argsort(abs(ax-x*case.length),kind="stable")[:count]
            row=ay[idx] if arm==0 else HEIGHT-1-ay[idx]
            z[row,ax[idx]]=True
        assert z.sum()==total
        self.base=z
        self.n=int(z.sum())+4*case.length
        self.active=active

    def design(self,s):
        local = ((2,3),(0,3),(2,5))
        z=self.base.copy()
        n=self.case.length//3
        for i,v in enumerate(s):
            arm,seg=divmod(i,3)
            where=np.array(local[v])
            if arm:
                where=HEIGHT-1-where
            z[where,n*seg:n*(seg+1)]=True
        assert z.sum()==self.n and not (z&~self.active).any()
        return z

    def components(self,z):
        spans=0
        volume=0
        for strip in (z[:self.case.lower_height],z[-self.case.upper_height:]):
            labels,_=label(strip)
            shared=(set(labels[:,0])&set(labels[:,-1]))-{0}
            spans+=bool(shared)
            volume+=np.isin(labels,sorted(shared)).sum()
        return spans,int(volume)


def force(engine,bias,heights=(ARM,ARM)):
    m=engine.mesh
    lower,upper=(engine.division*h for h in heights)
    f=np.zeros(m.n)
    for start,h,share in ((0,lower,.5-bias),(m.ny-upper,upper,.5+bias)):
        weights=np.full(h+1,1./h)
        weights[[0,-1]]*=.5
        edge=(np.arange(start,start+h+1)*(m.nx+1)+m.nx)*2
        f[edge]=-share*weights
    assert np.all(f[~engine.free]==0.) and abs(f.sum()+1.)<1e-12
    return f


def mode_share(engine,vectors,heights=(ARM,ARM)):
    m=engine.mesh
    u=np.zeros((m.n,vectors.shape[1]))
    u[engine.free]=vectors
    norms=(u[m.dof[:,1::2]]**2).sum(axis=1)
    lower=(m.y<heights[0]*engine.division)&(m.x>=ROOT*engine.division)
    upper=(m.y>=m.ny-heights[1]*engine.division)&(m.x>=ROOT*engine.division)
    return norms[upper].sum(axis=0)/(norms[upper].sum(axis=0)+norms[lower].sum(axis=0))


def case_rows(case, division, requested, *, phase=None):
    meta=Layout(case)
    tag=f"VeroWhite–{case.tag}"
    materials = MATERIALS_FRESH[tag] if phase is None else phase
    engine=Buckling(case.length,HEIGHT,division,materials,domain=case.region)
    load=force(engine,case.bias,case.heights)
    ref_lam=ref_c=None
    for s in sorted({ZERO,*requested},key=lambda s:(level(s),s)):
        z=meta.design(s)
        lam,c,r,e,_,v=engine.solve(z.ravel(),load,modes=2)
        share=mode_share(engine,v,case.heights)
        spans,count=meta.components(z)
        if s==ZERO:
            ref_lam,ref_c=lam[0],c
        yield dict(case=case.name,split=case.split,material=case.tag,division=division,
                   length=case.length,lower_height=case.lower_height,upper_height=case.upper_height,link_x=case.tie_start/case.length,link_width=case.link_width,
                   load_bias=case.bias,hard_cells=meta.n,state=encode(s),depth=level(s),
                   reserve_lower=case.reserve_lower,reserve_x_lower=case.reserve_x_lower,
                   reserve_x_upper=case.reserve_x_upper,
                   mode1=lam[0],mode2=lam[1],compliance=c,critical_ratio=lam[0]/ref_lam,
                   compliance_ratio=c/ref_c,spanning_arms=spans,spanning_cells=count,
                   mode1_upper_share=share[0],mode2_upper_share=share[1],
                   force_residual=r,eigen_residual=e.max())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--division",type=int,choices=(1,2,4,8),required=True)
    parser.add_argument("--cases",required=True)
    parser.add_argument("--selection",type=Path)
    parser.add_argument("--tag",choices=("selected","adaptive"),default="selected")
    args=parser.parse_args()
    tab=pd.read_csv(args.selection) if args.selection else None
    out=Path("results")
    group = [c.name for c in CASES.values() if c.split==args.cases]
    names=group if group else args.cases.split(",")
    for name in names:
        case=CASES[name]
        chosen=list(states()) if tab is None else [
            decode(i) for i in tab[tab.case.eq(name)].state.unique()
        ]
        assert chosen
        rows=list(case_rows(case,args.division,chosen))
        suffix=f"_{args.tag}" if tab is not None else ""
        save_rows(out/f"buckling_single_rail_{args.division}x_{name}{suffix}.csv",rows)
        print(name,args.division,len(rows),"validated",
              "best",round(max(x["critical_ratio"] for x in rows if x["compliance_ratio"]<=CAP),6),
              flush=True)


if __name__=="__main__":
    main()




