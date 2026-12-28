"""Stage 1: read the .glb straight into numpy (fast, any number of parts and materials), weld seams, keep a working copy.
Prints what the model is made of. Writes high.npz, materials.json and the textures into the work folder."""
import json, struct
from kit import *
c = settings(); os.makedirs(WORK, exist_ok=True); b = open(c.source, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; j = json.loads(b[20:20 + n]); bin_ = b[20 + n + 8:]
bad = [e for e in j.get('extensionsRequired', []) if 'draco' in e.lower() or 'meshopt' in e.lower()]
if bad: sys.exit(f'{bad} compression: open the file in Blender once and export it again without compression.')
TY = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}; CO = dict(SCALAR=1, VEC2=2, VEC3=3, VEC4=4)
def acc(i):
    a = j['accessors'][i]; v = j['bufferViews'][a['bufferView']]; t = TY[a['componentType']]; k = CO[a['type']]; s = v.get('byteOffset', 0) + a.get('byteOffset', 0); st = v.get('byteStride')
    if st and st != np.dtype(t).itemsize * k: r = np.frombuffer(bin_, np.uint8, (a['count'] - 1) * st + np.dtype(t).itemsize * k, s); r = np.lib.stride_tricks.as_strided(r, (a['count'], np.dtype(t).itemsize * k), (st, 1)).copy().view(t)
    else: r = np.frombuffer(bin_, t, a['count'] * k, s).reshape(-1, k)
    return r if k > 1 else r.ravel()
def matrix(nd):
    if 'matrix' in nd: return np.array(nd['matrix'], float).reshape(4, 4).T
    M = np.eye(4); x, y, z, q = nd.get('rotation', (0, 0, 0, 1)); R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * q), 2 * (x * z + y * q)], [2 * (x * y + z * q), 1 - 2 * (x * x + z * z), 2 * (y * z - x * q)], [2 * (x * z - y * q), 2 * (y * z + x * q), 1 - 2 * (x * x + y * y)]])
    M[:3, :3] = R * np.array(nd.get('scale', (1, 1, 1))); M[:3, 3] = nd.get('translation', (0, 0, 0)); return M
def walk(i, M):
    nd = j['nodes'][i]; M = M @ matrix(nd)
    if 'mesh' in nd: yield nd.get('name') or j['meshes'][nd['mesh']].get('name') or f'part {i}', nd['mesh'], M
    for k in nd.get('children', []): yield from walk(k, M)
roots = j['scenes'][j.get('scene', 0)]['nodes'] if 'scenes' in j else range(len(j['nodes'])); Vs, Us, Fs, Ms, Ps, names, o = [], [], [], [], [], [], 0
for r in roots:
    for name, m, M in walk(r, np.eye(4)):
        if any(d.lower() in name.lower() for d in c.DROP): print('left out:', name); continue
        pi = len(names); names.append(name); flip = np.linalg.det(M[:3, :3]) < 0
        for p in j['meshes'][m]['primitives']:
            at = p['attributes']; V = acc(at['POSITION']).astype(np.float64) @ M[:3, :3].T + M[:3, 3]; F = (acc(p['indices']) if 'indices' in p else np.arange(len(V))).reshape(-1, 3).astype(np.int64)
            Vs.append(V); Us.append(acc(at['TEXCOORD_0']).astype(np.float32) if 'TEXCOORD_0' in at else np.zeros((len(V), 2), np.float32)); Fs.append((F[:, ::-1] if flip else F) + o); Ms.append(np.full(len(F), p.get('material', 0))); Ps.append(np.full(len(F), pi)); o += len(V)
V, U, F, mat, part = np.concatenate(Vs), np.concatenate(Us), np.concatenate(Fs), np.concatenate(Ms), np.concatenate(Ps); V = np.c_[V[:, 0], -V[:, 2], V[:, 1]] # to z up, facing -y
files = {}
for i, im in enumerate(j.get('images', [])): v = j['bufferViews'][im['bufferView']]; files[i] = f'tex{i}.' + im['mimeType'].split('/')[1]; open(w(files[i]), 'wb').write(bin_[v.get('byteOffset', 0):v.get('byteOffset', 0) + v['byteLength']])
def pic(t): return files.get(j['textures'][t['index']].get('source')) if t else None
mats = [dict(name=m.get('name', f'material {i}'), color=pic(m.get('pbrMetallicRoughness', {}).get('baseColorTexture')), factor=m.get('pbrMetallicRoughness', {}).get('baseColorFactor', [1, 1, 1, 1])[:3], normal=pic(m.get('normalTexture')), rough=pic(m.get('pbrMetallicRoughness', {}).get('metallicRoughnessTexture')), metallic=m.get('pbrMetallicRoughness', {}).get('metallicFactor', 1.), roughness=m.get('pbrMetallicRoughness', {}).get('roughnessFactor', 1.)) for i, m in enumerate(j.get('materials', [{}]))]
json.dump(dict(materials=mats, parts=names), open(w('materials.json'), 'w'), indent=1)
# weld inside each part only: layers that touch must stay apart
q = np.round((V - V.min(0)) * 1e5).astype(np.int64); vp = np.zeros(len(V), np.int64); vp[F.ravel()] = np.repeat(part, 3); key = (q[:, 0] << 42) ^ (q[:, 1] << 21) ^ q[:, 2]; order = np.lexsort((key, vp)); new = np.ones(len(V), bool); new[1:] = (key[order][1:] != key[order][:-1]) | (vp[order][1:] != vp[order][:-1]); idx = np.cumsum(new) - 1; inv = np.empty(len(V), np.int64); inv[order] = idx; W = V[order[new]]; G = inv[F]
ok = (G[:, 0] != G[:, 1]) & (G[:, 1] != G[:, 2]) & (G[:, 0] != G[:, 2]); more = {}; lb = os.path.splitext(c.source)[0] + '.labels' # a base made from dots knows what every triangle is
if os.path.exists(lb + '.npz'):
    q_ = np.load(lb + '.npz')['label']; info = json.load(open(lb + '.json'))
    if len(q_) == len(F): more['label'] = q_[ok]; json.dump(dict(materials=mats, parts=names, labels=info), open(w('materials.json'), 'w'), indent=1); print(f'labels: {len(info["names"])} parts known by name')
    else: print('labels do not fit this file (parts left out?): ignored')
F, G, mat, part = F[ok], G[ok], mat[ok], part[ok]; np.savez(w('high.npz'), U=U, F=F, W=W, G=G, mat=mat, part=part, **more)
E = np.sort(np.concatenate([G[:, [0, 1]], G[:, [1, 2]], G[:, [2, 0]]]), 1); _, cnt = np.unique(E[:, 0] * len(W) + E[:, 1], return_counts=True); lab = pieces(G, len(W)); lf = lab[G[:, 0]]; box = np.ptp(W, axis=0)
print(f'triangles {len(G)}  vertices {len(W)}  parts {len(names)}  materials {len(mats)} ({sum(1 for m in mats if m["color"])} textured)  loose pieces {len(np.unique(lf))}')
print(f'size {box.round(3)}  edges: open {(cnt == 1).sum()}, shared by 3+ {(cnt > 2).sum()}')
if len(names) > 1:
    for i, nm in enumerate(names):
        k = part == i
        if k.any(): u = np.unique(G[k]); print(f'  part {i:2d} {k.sum():8d} tris  z {W[u, 2].min():.3f}..{W[u, 2].max():.3f}  {nm}   [{", ".join(sorted({mats[t]["name"] for t in np.unique(mat[k])}))[:90]}]')
log('loaded')
