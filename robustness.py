"""Independent triangle discretization and local material-parameter sensitivity."""
import csv
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from material import MATERIALS, TensorMesh, phase_matrices
from pilot import nested
from reanalysis import GEOMETRIES, build


def triangle(vertices,nu):
    xy=np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])[vertices]
    polygon=np.column_stack((np.ones(3),xy))
    b,c=np.linalg.inv(polygon)[1:]
    strain=np.zeros((3,6))
    strain[0,::2],strain[1,1::2]=b,c
    strain[2,::2],strain[2,1::2]=c,b
    d=np.array([[1,nu,0],[nu,1,0],[0,0,(1-nu)/2]])/(1-nu*nu)
    return abs(np.linalg.det(polygon))/2*(strain.T@d@strain)


def independent_triangles(mesh,phase,law,*,soft_scale=None,loads=None):
    (hard,nu_h),(soft,nu_s)=law
    all_rows,all_cols,all_values=[],[],[]
    for side,pair in enumerate(((np.array([0,1,2]),np.array([0,2,3])),
                               (np.array([0,1,3]),np.array([1,2,3])))):
        cells=(((mesh.x+mesh.y)%2)==side)
        for nodes in pair:
            dof=(2*nodes[:,None]+[0,1]).ravel()
            index=mesh.dof[cells][:,dof]
            h=triangle(nodes,nu_h)
            s=(soft/hard)*triangle(nodes,nu_s)
            all_rows.append(np.repeat(index,6,axis=1).ravel())
            all_cols.append(np.tile(index,(1,6)).ravel())
            weak = s if soft_scale is None else s * soft_scale[cells,None,None]
            all_values.append(np.where(phase[cells,None,None],h,weak).ravel())
    kt=coo_matrix((np.concatenate(all_values),(np.concatenate(all_rows),
                 np.concatenate(all_cols))),shape=(mesh.n,mesh.n)).tocsc()
    free=mesh.free
    f=(mesh.f if loads is None else loads)[free]
    k=kt[free,:][:,free]
    u=spsolve(k,f)
    assert np.linalg.norm(k@u-f)<1e-7
    return np.sum(f*u,axis=0)


def main():
    output=Path("results")
    with (output/"material_refinement.csv").open(encoding="utf-8") as f:
        choices=list(csv.DictReader(f))
    rows=[]
    for name,law in MATERIALS.items():
        for family,load in GEOMETRIES:
            candidates=[r for r in choices if r["pair"]==name and r["family"]==family]
            picked=max(candidates,key=lambda x:abs(float(x["fine8_a"])/float(x["fine8_b"])-1))
            nx,ny=(26,14) if family!="bracket" else (22,18)
            coarse,_,states=build(nx,ny,family,load,2,law)
            material=[states[int(picked[i])]["phase"] for i in ("a","b")]
            for grid in (4,8):
                mesh=TensorMesh(nx,ny,family,load,grid,phase_matrices(law))
                parents,_=nested(coarse,mesh,grid)
                a,b=[independent_triangles(mesh,p[parents],law) for p in material]
                rows.append(dict(material=name,family=family,a=picked["a"],b=picked["b"],analysis="T3",
                                 grid=grid,soft_multiplier=1.,soft_nu=law[1][1],relative=a/b-1))
            for soft in (.90,1.,1.10):
                for nu in sorted({law[1][1]-.02,law[1][1],min(.499,law[1][1]+.02)}):
                    varied=(law[0],(law[1][0]*soft,nu))
                    mesh=TensorMesh(nx,ny,family,load,4,phase_matrices(varied))
                    parents,_=nested(coarse,mesh,4)
                    a,b=[mesh.solve(p[parents])[0] for p in material]
                    rows.append(dict(material=name,family=family,a=picked["a"],b=picked["b"],analysis="Q4",
                                     grid=4,soft_multiplier=soft,soft_nu=nu,relative=a/b-1))
            print(name,family,"done",flush=True)
    with (output/"robustness.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()

