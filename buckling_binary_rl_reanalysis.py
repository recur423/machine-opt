"""Exact one-grid static reanalysis and a projected two-cell buckling bound."""
import numpy as np
from scipy.linalg import eigvalsh, lu_factor, lu_solve
from scipy.sparse import coo_matrix


class Projection:
    def __init__(self, engine, force, transverse, weak, layout, edited_cells, count=4):
        if engine.division != 1 or not layout.dtype == np.bool_:
            raise ValueError("This formulation expects binary parent cells on the onefold grid.")
        k, g, factor, u, _, _ = engine.assemble(layout,force,soft_scale=weak)
        loads, _, vectors = engine.spectrum(k,g,factor,count)
        self.loads = loads
        self.engine = engine
        self.weak = weak
        self.k = k
        self.factor = factor
        self.basis = vectors
        mesh = engine.mesh
        self.mod = np.zeros((mesh.n,count))
        self.mod[engine.free] = vectors
        self.mode_values = self.mod[mesh.dof]
        self.k0 = vectors.T @ (k @ vectors)
        self.g0 = vectors.T @ (g @ vectors)
        self.cell_to_element = np.full(len(layout),-1,dtype=int)
        self.cell_to_element[engine.parent] = np.arange(len(engine.parent))
        edited = self.cell_to_element[np.asarray(edited_cells)]
        assert (edited>=0).all()
        free = np.full(mesh.n,-1,dtype=int)
        free[engine.free] = np.arange(k.shape[0])
        self.locations = free[mesh.dof]
        self.sensitive = np.unique(self.locations[edited])
        self.sensitive = self.sensitive[self.sensitive>=0]
        inverse_columns = np.zeros((k.shape[0],len(self.sensitive)))
        inverse_columns[self.sensitive,np.arange(len(self.sensitive))] = 1.
        influence = factor.solve(inverse_columns)
        self.influence = influence
        self.reduced_influence = influence[self.sensitive]
        self.map = np.full(k.shape[0],-1,dtype=int)
        self.map[self.sensitive] = np.arange(len(self.sensitive))
        self.layout = layout
        self.delta_k = engine.k1-weak[:,None,None]*engine.k0
        self.delta_d = engine.material_law[1]-weak[:,None,None]*engine.material_law[0]
        self.u = np.column_stack((u[engine.free],factor.solve(transverse)))
        self.flex0 = np.array([force[engine.free]@self.u[:,0],transverse@self.u[:,1]])

        fields = self.mode_values.reshape(len(mesh.dof),4,2,count)
        gradients = np.einsum("gdi,eicm->egdcm",engine.dn,fields,optimize=True)
        dx,dy = gradients[:,:,0],gradients[:,:,1]
        outer = lambda x,y:np.einsum("egci,egcj->egij",x,y,optimize=True)
        weights = -np.stack((outer(dx,dx),outer(dy,dy),outer(dx,dy)+outer(dy,dx)),axis=2)/4.
        phase = layout[engine.parent]
        laws = np.where(phase[:,None,None],engine.material_law[1],
                        weak[:,None,None]*engine.material_law[0])
        def tensor(law):
            return np.einsum("egkij,ekl,gld->edij",weights,law,engine.gradient,optimize=True)
        local_stress = tensor(laws)
        self.delta_stress = tensor(self.delta_d)
        global_stress = np.zeros((mesh.n,count,count))
        np.add.at(global_stress,mesh.dof,local_stress)
        xy = global_stress[engine.free].reshape(k.shape[0],count*count)
        self.stress_influence = (xy.T @ influence).T.reshape(len(self.sensitive),count,count)
        self.count = count

    def predict(self,left,right):
        assert self.layout[left] and not self.layout[right]
        a,b = self.cell_to_element[[left,right]]
        locations = self.locations[[a,b]]
        free = np.unique(locations)
        free = free[free>=0]
        rows = self.map[free]
        assert (rows>=0).all()
        local_map = [np.searchsorted(free,line[line>=0]) for line in locations]
        delta = np.zeros((len(free),len(free)))
        k_ritz = self.k0.copy()
        for e,j,sign in zip((a,b),range(2),(-1.,1.)):
            nonfixed = locations[j]>=0
            choice = local_map[j]
            patch = sign*self.delta_k[e]
            delta[np.ix_(choice,choice)] += patch[np.ix_(nonfixed,nonfixed)]
            modes = self.mode_values[e]
            k_ritz += modes.T @ patch @ modes
        interaction = self.reduced_influence[np.ix_(rows,rows)]
        local_current = self.u[free]
        change = np.linalg.solve(np.eye(len(free))+delta@interaction,delta@local_current)
        refreshed = local_current-interaction@change
        flex = self.flex0-np.einsum("ij,ij->j",local_current,change)
        g_ritz = self.g0-np.einsum("i,ijk->jk",change[:,0],self.stress_influence[rows],optimize=True)
        for e,j,sign in zip((a,b),range(2),(-1.,1.)):
            displacement = np.zeros(8)
            displacement[locations[j]>=0] = refreshed[local_map[j],0]
            g_ritz += sign*np.einsum("i,ijk->jk",displacement,self.delta_stress[e],optimize=True)
        results = []
        for n in (2,self.count):
            values = eigvalsh(g_ritz[:n,:n],k_ritz[:n,:n],check_finite=False)
            results.append(1./values[-1] if values[-1]>0. else np.inf)
        return flex,np.asarray(results)

    def enriched(self,left,right):
        """Apply candidate stiffness inverse and two geometric-stiffness updates."""
        assert self.layout[left] and not self.layout[right]
        a,b = self.cell_to_element[[left,right]]
        locations = self.locations[[a,b]]
        free = np.unique(locations)
        free = free[free>=0]
        rows = self.map[free]
        assert (rows>=0).all()
        delta = np.zeros((len(free),len(free)))
        for e,line,sign in zip((a,b),locations,(-1.,1.)):
            nonfixed = line>=0
            indices = np.searchsorted(free,line[nonfixed])
            delta[np.ix_(indices,indices)] += sign*self.delta_k[e][np.ix_(nonfixed,nonfixed)]
        interaction = self.reduced_influence[np.ix_(rows,rows)]
        update = lu_factor(np.eye(len(free))+delta@interaction,check_finite=False)
        inverse = self.influence[:,rows]
        def corrected(values):
            change = lu_solve(update,delta@values[free],check_finite=False)
            return values-inverse@change,change

        u,change = corrected(self.u)
        flex = self.flex0-np.einsum("ij,ij->j",self.u[free],change)
        e = self.engine
        updated = self.layout.copy()
        updated[left],updated[right] = False,True
        full_u = np.zeros(e.mesh.n)
        full_u[e.free] = u[:,0]
        strain = np.einsum("gki,ei->egk",e.gradient,full_u[e.mesh.dof],optimize=True)
        hard = updated[e.parent]
        law = np.where(hard[:,None,None],e.material_law[1],self.weak[:,None,None]*e.material_law[0])
        stress = np.einsum("ekl,egl->egk",law,strain,optimize=True)
        tensors = np.empty((*stress.shape[:2],2,2))
        tensors[:,:,0,0],tensors[:,:,1,1],tensors[:,:,0,1],tensors[:,:,1,0] = (
            stress[:,:,0],stress[:,:,1],stress[:,:,2],stress[:,:,2])
        gg = np.einsum("gki,egkl,glj->eij",e.dn,tensors,e.dn,optimize=True)/4.
        local = np.zeros((len(gg),8,8))
        local[:,0::2,0::2],local[:,1::2,1::2] = gg,gg
        g = -e.matrix(local)
        m = len(free)
        k = self.k+coo_matrix((delta.ravel(),(np.repeat(free,m),np.tile(free,m))),shape=self.k.shape).tocsc()
        next_basis,_ = corrected(self.factor.solve(g@self.basis))
        later_basis,_ = corrected(self.factor.solve(g@next_basis))
        subspace = np.column_stack((self.basis,next_basis,later_basis))
        stiffness = k@subspace
        norms = np.sqrt(np.einsum("ij,ij->j",subspace,stiffness))
        subspace = subspace/norms
        gram = subspace.T@(k@subspace)
        from scipy.linalg import eigh
        diagonal,rotation = eigh(gram)
        keep = diagonal>1.e-12*diagonal[-1]
        independent = (subspace@rotation[:,keep])/np.sqrt(diagonal[keep])
        vals = eigvalsh(independent.T@(g@independent),independent.T@(k@independent),check_finite=False)
        return flex,1./vals[-1] if vals[-1]>0. else np.inf