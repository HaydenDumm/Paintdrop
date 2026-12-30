"""Local, pose-aware skin refinement for inferred worker copies.

Probe Blender's two actual armature modes with small simultaneous weight
transfers, then project edge constraints in the existing support. Never invent
a joint, edit topology, or alter artist masks. Validate with real poses.
"""
import time
import bpy
import numpy as np
from . import bind20, clothing, forms, playback, rig20, rig_review


def _length(delta):
    return np.sqrt(np.einsum('...i,...i->...', delta, delta))


def _counts(x, edges, rest):
    a, b = edges.T
    r = _length(x[:,b]-x[:,a])/rest
    return np.sum((r<.5)|(r>2.),axis=1)


def _solve(x, jac, edges, tri, rest, initial, limit, deadline):
    """Jacobi projection onto the admissible strain interval in weight space."""
    d = np.zeros((len(initial), 3))
    a, b = edges.T
    basis = x[:,b] - x[:,a]
    y = basis
    best = d.copy()
    base = _counts(x, edges, rest)
    score = int(base.sum())
    A,B,C = tri.T
    def normals(v):
        return np.cross(v[:,B]-v[:,A],v[:,C]-v[:,A])
    base_n = normals(x)
    base_area = _length(base_n)
    target = np.sum((_length(basis)/rest - 1.)**2,axis=1)*.995
    v = x
    for step in range(80):
        if time.monotonic() > deadline:
            raise TimeoutError('solve budget')
        length = _length(y)
        ratios = length / rest
        pi, ei = np.nonzero((ratios < .53) | (ratios > 1.84))
        if not len(pi):
            return d
        i, j = a[ei], b[ei]
        k = pi, ei
        axis = y[k]/np.maximum(length[k][:,None], 1.e-10)
        gl = -np.einsum('ni,nij->nj', axis, jac[pi,i])
        gr = np.einsum('ni,nij->nj', axis, jac[pi,j])
        change = rest[ei] * (np.clip(ratios[k], .53, 1.84) - ratios[k])
        factor = change / (_length(gl)**2 + _length(gr)**2 + 5.e-5)
        correction = np.zeros_like(d)
        np.add.at(correction, i, gl*factor[:,None])
        np.add.at(correction, j, gr*factor[:,None])
        freq = np.bincount(np.r_[i,j], minlength=len(d))
        # Project the change in oriented face area as well. Length-only
        # solutions can flip a compressed triangle while restoring its edges.
        dn = normals(v)-base_n
        dist = _length(dn)
        pi,ti = np.nonzero(dist > .41*base_area)
        if len(pi):
            i,j,k = A[ti], B[ti], C[ti]
            n = dn[pi,ti] / np.maximum(1.e-12,dist[pi,ti,None])
            gj = np.cross(v[pi,k]-v[pi,i],n)
            gk = np.cross(n,v[pi,j]-v[pi,i])
            gi = -gj-gk
            ids = (i,j,k)
            gradients = [np.einsum('ni,nij->nj',g,jac[pi,idx]) for g,idx in zip((gi,gj,gk),ids)]
            factor = 2.*(.41*base_area[pi,ti]-dist[pi,ti]) / (sum(_length(g)**2 for g in gradients)+1.e-11)
            for idx,g in zip(ids,gradients):
                np.add.at(correction,idx,g*factor[:,None])
            freq += 2*np.bincount(np.r_[i,j,k],minlength=len(d))
        d += .92 * correction / np.maximum(freq[:,None],1)
        # Counteract drift in the poses that already bend well. This is
        # a gradient step on total squared relative edge strain in each pose.
        if step%4 == 2:
            rise = np.sum((ratios-1.)**2,axis=1) - target
            for t in np.flatnonzero(rise > .002):
                g = np.zeros_like(d)
                grad = ((ratios[t]-1.)/np.maximum(ratios[t]*rest**2,1.e-9))[:,None]*y[t]
                np.add.at(g,b,grad)
                np.add.at(g,a,-grad)
                h = np.einsum('vi,vij->vj',g,jac[t])
                d -= .6*rise[t]*h/(np.sum(h*h)+1.e-7)
        # Transfer at most 5 percentage points out of any joint. Slot zero
        # starts at >= .25, so the support remains a nonnegative simplex.
        np.clip(d, np.maximum(-initial[:,1:],-.04), .04, out=d)
        d *= np.minimum(1.,.05/np.maximum(np.abs(d).sum(axis=1),1e-8))[:,None]
        moved = np.einsum('pvij,vj->pvi',jac,d)
        scale = np.minimum(1.,limit / np.maximum(_length(moved).max(0),1.e-10))
        moved *= scale[None,:,None]
        d *= scale[:,None]
        v = x + moved
        y = basis + (moved[:,b]-moved[:,a])
        if step % 5 == 4 or step < 4:
            counts = _counts(x+moved, edges, rest)
            if counts.sum() < score:
                best, score = d.copy(), int(counts.sum())
    return best


def _poses(rig, spec):
    """Include the opposite attack and jump to guard both shoulders."""
    from mathutils import Matrix
    poses = [{b.name:q for b,q in commands}
             for _,commands,_ in rig_review.pose_set(rig, dict(spec,poses=rig20.POSES))]
    def frame(key):
        return rig.data.bones[key].matrix_local.to_3x3().normalized()
    flip = Matrix.Diagonal((-1.,1.,1.))
    for label in ('strike','jump'):
        mirrored = {}
        for name, q in poses[rig20.POSES.index(label)].items():
            dest = name[:-1]+('R' if name.endswith('L') else 'L') if name.endswith(('L','R')) else name
            if dest in rig.data.bones:
                m = frame(dest).transposed() @ flip @ frame(name)
                mirrored[dest] = (m @ q.to_3x3() @ m.transposed()).to_4x4()
        poses.append(mirrored)
    return poses


def _probe(obj, rig, mod, poses, deadline):
    frames = []
    for dq in (False, True):
        mod.use_deform_preserve_volume = dq
        with playback.preview(rig) as pose:
            for cmd in poses:
                if time.monotonic() > deadline:
                    raise TimeoutError('probe budget')
                pose(cmd)
                ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
                frames.append(forms.field(ev.data.vertices))
    x = np.stack(frames)
    if not np.isfinite(x).all():
        raise ValueError('Invalid skinned geometry')
    return x


def _support(obj, rig, labels, indices, affected):
    deform = {b.name for b in rig.data.bones if b.use_deform}
    groups = {g.index:g for g in obj.vertex_groups if g.name in deform}
    links = []
    weights = np.zeros((len(indices),4))
    for local, index in enumerate(indices):
        if not affected[index] or labels[index].startswith(('hand','finger','eye','mouth','nose','foot')):
            continue
        slots = [v for v in obj.data.vertices[int(index)].groups if v.group in groups]
        slots.sort(key=lambda v:-v.weight)
        if not 2 <= len(slots) <= 4 or abs(sum(v.weight for v in slots)-1.) > 1.e-5:
            continue
        if any(groups[v.group].lock_weight or groups[v.group].name.startswith(('hand','fL','fR')) for v in slots):
            continue
        weights[local,:len(slots)] = [v.weight for v in slots]
        links.append((local,slots))
    return weights, links


def _write(obj, links, weights):
    for i, slots in links:
        for j, slot in enumerate(slots):
            slot.weight = float(weights[i,j])
    obj.data.update()
    obj.update_tag()


def _measure(v, edges, tri, rest):
    i,j,k = tri.T
    a,b = edges.T
    normals = np.cross(v[:,j]-v[:,i],v[:,k]-v[:,i])
    return _length(v[:,b]-v[:,a])/rest, normals, _length(normals)


def _limit(delta, x, jac, edges, tri, rest, deadline):
    """Locally back off to protect neighbouring edges and preserve normals."""
    old,n0,l0 = _measure(x,edges,tri,rest)
    low = np.where(old<.5,old*.98,np.minimum(.513,old))
    high = np.where(old>2.,old*1.02,np.maximum(1.95,old))
    for step in range(20):
        if time.monotonic() > deadline:
            raise TimeoutError('validation budget')
        trial = x + np.einsum('pvij,vj->pvi',jac,delta)
        new,n,l = _measure(trial,edges,tri,rest)
        bad_edges = np.any((new<low-1.e-6)|(new>high+1.e-6),axis=0)
        bad_tri = np.any((l<.6*l0)|(l>1.50*l0)|(np.sum(n0*n,-1)<.8*l0*l),axis=0)
        ids = np.unique(np.r_[edges[bad_edges].ravel(),tri[bad_tri].ravel()])
        if not len(ids):
            break
        delta[ids] *= .6 if step<9 else 0
    return delta


def _accept(x, trial, edges, tri, rest, num):
    """Validate actual Blender output independently of the linearized solve."""
    old,n0,l0 = _measure(x,edges,tri,rest)
    new,n,l = _measure(trial,edges,tri,rest)
    was, now = (old<.5)|(old>2.), (new<.5)|(new>2.)
    # Include mirror poses in the guard, report only the standard stress suite.
    def counts(bad):
        return dict(linear=int(bad[:num].sum()),dq=int(bad[len(bad)//2:len(bad)//2+num].sum()))
    before, after = counts(was), counts(now)
    drift = np.sum((new-1.)**2-(old-1.)**2,axis=1)
    valid = (after['linear'] < before['linear'] and not np.any(now & ~was)
             and not np.any((l<.55*l0)|(l>1.6*l0)|(np.sum(n0*n,-1)<.75*l0*l))
             and drift[:num].sum()<=0 and drift[len(drift)//2:len(drift)//2+num].sum()<=0)
    return valid,before,after


def refine(obj, rig, spec):
    """Run after game_weights on a single disposable inferred mesh."""
    if not bpy.app.background:
        raise ValueError('Use an inferred worker copy')
    skeleton = spec.get('skeleton')
    if not isinstance(skeleton,dict) or not skeleton.get('inferred'):
        return dict(accepted=False,skipped='custom binding')
    mod = next((m for m in obj.modifiers if m.type=='ARMATURE' and m.object==rig), None)
    if (obj.mode!='OBJECT' or obj.library or obj.data.library or obj.data.users!=1
            or obj.data.shape_keys or len(obj.modifiers)!=1 or not mod or not mod.show_viewport
            or not mod.use_vertex_groups or mod.use_bone_envelopes or mod.vertex_group
            or len(obj.data.vertices)>140000 or len(obj.data.edges)>450000):
        return dict(accepted=False,skipped='unsupported stack')
    try:
        scale = clothing._scale(obj)
        labels = bind20._labels(obj)
    except ValueError as exc:
        return dict(accepted=False,skipped=str(exc))
    poses = _poses(rig,spec)
    deadline = time.monotonic() + 8.
    mode = mod.use_deform_preserve_volume
    links, keep = [], False
    try:
        xyz = forms.field(obj.data.vertices)
        edges = forms.field(obj.data.edges,'vertices',2,'i')
        rest = _length(xyz[edges[:,1]]-xyz[edges[:,0]])
        valid = rest>1.e-8
        edges, rest = edges[valid], rest[valid]
        frames = _probe(obj,rig,mod,poses,deadline)
        a,b = edges.T
        affected = np.zeros(len(xyz),bool)
        for frame in frames:
            ratio = _length(frame[b]-frame[a])/rest
            affected[edges[(ratio < .5) | (ratio > 2.)]] = True
        if not affected.any():
            return dict(accepted=False,skipped='no severe strain')
        # Vary one ring. Include every incident edge and loop triangle in
        # the solve, even those whose other vertices must stay fixed.
        affected[edges[affected[edges].any(1)]]=True
        local = affected[edges].any(1)
        if local.sum()>16000:
            return dict(accepted=False,skipped='too many active edges')
        tris = forms.faces(obj)
        tris = tris[affected[tris].any(1)]
        if len(tris)>16000:
            return dict(accepted=False,skipped='too many active triangles')
        indices = np.unique(np.r_[edges[local].ravel(),tris.ravel()])
        index = np.full(len(xyz),-1,np.int32)
        index[indices] = np.arange(len(indices))
        sub = index[edges[local]]
        tri = index[tris]
        weights, links = _support(obj,rig,labels,indices,affected)
        if not links:
            return dict(accepted=False,skipped='protected influences')
        x,rest = frames[:,indices],rest[local]
        del frames
        # Each armature vertex deforms independently. Three simultaneous
        # .5% transfers expose every local derivative for four influences.
        jac = np.zeros((*x.shape,3),np.float32)
        for j in range(1,4):
            mask = [i for i,slots in links if len(slots)>j]
            if not mask:
                continue
            trial = weights.copy()
            trial[mask,0] -= .005
            trial[mask,j] += .005
            _write(obj,links,trial)
            jac[...,j-1][:,mask] = (_probe(obj,rig,mod,poses,deadline)[:,indices[mask]]-x[:,mask])/.005
        delta = _solve(x*scale,jac*scale,sub,tri,rest*scale,weights,.003,deadline)
        delta = _limit(delta,x,jac,sub,tri,rest,deadline)
        if not np.isfinite(delta).all():
            return dict(accepted=False,skipped='unstable linearization')
        trial = weights.copy()
        trial[:,1:] += delta
        trial[:,0] -= delta.sum(1)
        _write(obj,links,trial)
        after_x = _probe(obj,rig,mod,poses,deadline)[:,indices]
        valid,before,after = _accept(x,after_x,sub,tri,rest,len(rig20.POSES))
        mm = _length(after_x-x).max()*scale*1000.
        if not valid or mm>3.3:
            return dict(accepted=False,skipped='validation guard',before=before,candidate=after)
        changed = int(np.count_nonzero(np.any(trial.astype('f') != weights,axis=1)))
        keep = True
        return dict(accepted=True,before=before,after=after,peak_mm=round(float(mm),3),changed=changed)
    except TimeoutError:
        return dict(accepted=False,skipped='time limit')
    finally:
        if links and not keep:
            _write(obj,links,weights)
        mod.use_deform_preserve_volume = mode
        bpy.context.view_layer.update()
