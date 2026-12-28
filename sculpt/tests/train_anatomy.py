"""Fit the small, local part prior from a rigged Source 1 model, without textures.
Usage: python tests/train_anatomy.py character.mdl anatomy.json
The .vvd must be next to the .mdl. Unsupported layouts fail closed.
"""
import argparse
import json
from pathlib import Path
import struct
import numpy as np


def load(model):
    raw = model.read_bytes()
    magic, version, checksum = struct.unpack_from('<4sii', raw)
    if magic != b'IDST' or version != 49:
        raise ValueError('Expected Source 1 MDL version 49.')
    n, start = struct.unpack_from('<ii', raw, 156)
    if not 1 <= n <= 256 or start < 164 or start+216*n > len(raw):
        raise ValueError('Invalid bone table.')
    names = []
    for i in range(start, start+n*216, 216):
        j = i + struct.unpack_from('<i', raw, i)[0]
        if not 0 <= j < len(raw) or raw.find(b'\0', j, j+256) < 0:
            raise ValueError('Invalid bone name.')
        names.append(raw[j:raw.index(b'\0', j)].decode().lower())
    v = model.with_suffix('.vvd').read_bytes()
    h = struct.unpack_from('<4s15i', v)
    if h[:3] != (b'IDSV', 4, checksum) or not 1 <= h[3] <= 8 or h[12]:
        raise ValueError('Need a matching VVD v4 without LOD fixups.')
    if h[4] <= 0 or h[14] < 64 or h[14]+h[4]*48 > len(v):
        raise ValueError('Invalid VVD vertex count or offset.')
    dtype = [('weights','<3f'), ('ids','3B'), ('count','B'), ('P','<3f'),
             ('normal','<3f'), ('uv','<2f')]
    data = np.frombuffer(v, dtype=dtype, count=h[4], offset=h[14])
    if (not np.isfinite(data['P']).all() or not np.isfinite(data['weights']).all()
            or not np.isin(data['count'], [1, 2, 3]).all()):
        raise ValueError('Invalid vertex data.')
    w = np.where(np.arange(3) < data['count'][:, None], data['weights'], -1.)
    ids = data['ids'][np.arange(len(w)), w.argmax(1)]
    if ids.max() >= n:
        raise ValueError('Bone index outside table.')
    return data['P'].astype(float), np.asarray(names)[ids]


def fit(P, bone):
    x, d, z = P.T
    def pick(*prefixes):
        return np.array([s.startswith(prefixes) for s in bone])
    def line(groups):
        # Estimate P(class | local height) with a Gaussian kernel, balancing
        # classes so densely tessellated fingers do not take over the wrist.
        low, high = np.percentile(z[np.logical_or.reduce(list(groups.values()))], [.1, 99.9])
        samples = np.linspace(0., 1., 65)[:, None]
        kde = []
        for key, mask in groups.items():
            if mask.sum() < 20:
                raise ValueError('Insufficient source weights for ' + key)
            t = (high-z[mask])/(high-low)
            kde.append(np.exp(-.5*((samples-t)/.035)**2).mean(axis=1))
        return dict(labels=list(groups), table=(kde/np.sum(kde, axis=0)).T.round(5).tolist())

    arm = line(dict(shoulder=pick('bip_upperarm_hlp_01'),
                    upper_arm=pick('bip_upperarm_hlp_02', 'bip_upperarm_hlp_03'),
                    forearm=pick('bip_lowerarm'),
                    hand=pick('bip_hand', 'bip_pinky', 'bip_ring', 'bip_thumb', 'bip_middle', 'bip_index')))
    leg = line(dict(thigh=pick('bip_hip_hlp'), shin=pick('bip_knee'), foot=pick('bip_foot','toe_', 'bip_toe')))
    head = pick('bip_head')
    top, chin = z[head].max(), z[head].min()
    width = np.percentile(abs(x[head]), 98)
    landmarks = {}
    for name, mask in [('eye', pick('c_eyelid','c_eye_offset')),
                       ('nose', pick('c_nose')), ('mouth', pick('c_lips'))]:
        a, b = abs(x[mask])/width, (top-z[mask])/(top-chin)
        if len(a) < 20:
            raise ValueError('Insufficient facial landmarks.')
        landmarks[name] = np.round([np.median(a) if name == 'eye' else 0, np.median(b),
                                    np.std(a) if name == 'eye' else np.sqrt(np.mean(a*a)), np.std(b)], 5).tolist()
    rear = pick('bip_ass')
    hip = pick('bip_hips', 'bip_hip_hlp_00','bip_ass')
    # Relative to the leg fork, normalized by hip breadth and depth.
    span = np.percentile(abs(x[hip]), 99)
    z0 = np.percentile(z[pick('bip_hips')], 1)
    location = np.column_stack((abs(x)/span, (z0-z)/span, (d-d[hip].min())/np.ptp(d[hip])))
    return dict(version=1, source='Juno v4', arm=arm, leg=leg, landmarks=landmarks,
                rear=dict(center=np.median(location[rear], 0).round(5).tolist(),
                          sigma=location[rear].std(axis=0).round(5).tolist()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    points, bones = load(args.model)
    result = fit(points, bones)
    args.output.write_text(json.dumps(result, indent=1, allow_nan=False)+'\n', encoding='utf-8')
    print(len(points), 'samples', result['landmarks'], result['rear'])
    for zone in ['arm','leg']:
        print(zone, np.unique(np.argmax(result[zone]['table'], 1), return_counts=True))
