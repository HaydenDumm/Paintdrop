"""Too many layers in one material turn a model pink. Count them, and let single values share a layer."""
import bpy
import numpy as np

from . import core26

LIMIT = 14          # attributes, UV maps and tangents one EEVEE material can read. Measured in Blender 5.3 on 2026-12-31: 15 turn pink


def trees(m):
    """The node tree of a material and the groups inside it."""
    out, todo = [], [m.node_tree] if m and m.node_tree else []
    while todo:
        t = todo.pop()
        if t not in out:
            out.append(t)
            todo += [n.node_tree for n in t.nodes if n.type=='GROUP' and n.node_tree]
    return out


def used(m):
    """Names of the layers this material reads from the mesh."""
    names = set()
    for t in trees(m):
        for n in t.nodes:
            if not any(o.is_linked for o in n.outputs):
                continue
            if n.type=='ATTRIBUTE' and n.attribute_type=='GEOMETRY':
                names.add('attribute '+n.attribute_name)
            elif n.type=='VERTEX_COLOR':
                names.add('attribute '+n.layer_name)
            elif n.type=='UVMAP':
                names.add('uv '+n.uv_map)
            elif n.type=='TANGENT':
                names.add('tangent '+(n.uv_map if n.direction_type=='UV_MAP' else 'radial'))
                if n.direction_type=='UV_MAP':
                    names.add('uv '+n.uv_map)
            elif n.type=='NORMAL_MAP' and n.space=='TANGENT':
                names |= {'tangent '+n.uv_map, 'uv '+n.uv_map}
            elif n.type=='TEX_COORD':
                names |= {k for k, s in (('uv ', 'UV'), ('generated', 'Generated')) if n.outputs[s].is_linked}
            elif n.type=='TEX_IMAGE' and not n.inputs[0].is_linked:
                names.add('uv ')
    return names


def crowded(o):
    """Materials of this object with more layers than fit, as {name: count}."""
    out = {}
    for m in o.data.materials:
        n = len(used(m)) if m else 0
        if n>LIMIT:
            out[m.name] = n
    return out


def single(m, meshes):
    """Attribute nodes that read one number per vertex. Only those can share."""
    out = {}
    for t in trees(m):
        for n in t.nodes:
            if n.type=='ATTRIBUTE' and n.attribute_type=='GEOMETRY' and any(s.is_linked for s in n.outputs) and not n.outputs['Alpha'].is_linked:
                a = [me.attributes.get(n.attribute_name) for me in meshes]
                if any(a) and all(x is None or x.data_type=='FLOAT' and x.domain=='POINT' for x in a):
                    out.setdefault(n.attribute_name, []).append((t, n))
    return out


def layers_check(d, stage):
    o = core26.mesh(d.get('head') or d.get('object'), 'mesh')
    return dict(limit=LIMIT, layers={m.name: len(used(m)) for m in o.data.materials if m}, too_many=sorted(crowded(o)))


def layers_share(d, stage):
    """Three single values travel in one layer. The picture stays the same, the original layers stay on the mesh."""
    o = core26.mesh(d.get('head') or d.get('object'), 'mesh')
    names = [m.name for m in o.data.materials if m and (len(used(m))>LIMIT or d.get('all'))]
    if not names:
        return dict(changed=0, note='Every material fits')
    plan, before, after = [], {}, {}
    for name in names:
        m = bpy.data.materials[name]
        users = [x.data for x in bpy.data.objects if x.type=='MESH' and any(q==m for q in x.data.materials)]
        rows = sorted(single(m, users))
        need = len(used(m))-LIMIT+2             # two places free for the next change
        before[name] = len(used(m))
        groups = []
        while rows and (need>0 or d.get('all')):
            g, rows = rows[:3], rows[3:]
            if len(g)<2:
                break
            groups.append(g)
            need -= len(g)-1
        plan.append((name, groups))
        after[name] = before[name]-sum(len(g)-1 for g in groups)
    if max(after.values())>LIMIT:
        raise ValueError('Too few single values to share: %s. Remove unused layers from the material'%', '.join('%s %d'%x for x in after.items()))
    done = []

    def do():
        done.clear()
        for name, groups in plan:
            m = bpy.data.materials[name]
            meshes = {x.data for x in bpy.data.objects if x.type=='MESH' and any(q==m for q in x.data.materials)}
            nodes = single(m, meshes)
            for g in groups:
                label = 'Shared: '+', '.join(g)
                for me in meshes:
                    a = np.zeros((len(me.vertices), 3), np.float32)
                    for i, k in enumerate(g):
                        if k in me.attributes:
                            v = np.empty(len(a), np.float32)
                            me.attributes[k].data.foreach_get('value', v)
                            a[:, i] = v
                    if label not in me.attributes:
                        me.attributes.new(label, 'FLOAT_VECTOR', 'POINT')
                        done.append(('layer', me.name, label))
                    me.attributes[label].data.foreach_set('vector', a.ravel())
                for i, k in enumerate(g):
                    for t, n in nodes[k]:
                        split = t.nodes.new('ShaderNodeSeparateXYZ')
                        split.location, split.label = n.location, k
                        old = [(l.from_socket.identifier, l.to_socket) for s in n.outputs for l in s.links]
                        for _, to in old:
                            t.links.new(split.outputs[i], to)
                        n.attribute_name = label
                        t.links.new(n.outputs['Vector'], split.inputs[0])
                        done.append(('node', t, n, split, k, old))

    def undo():
        for row in reversed(done):
            if row[0]=='node':
                _, t, n, split, k, old = row
                t.nodes.remove(split)
                n.attribute_name = k
                for out, to in old:
                    t.links.new(next(s for s in n.outputs if s.identifier==out), to)
            else:
                me = bpy.data.meshes.get(row[1])
                if me and row[2] in me.attributes:
                    me.attributes.remove(me.attributes[row[2]])
        done.clear()
    stage.also(do, undo)
    return dict(changed=len(names), before=before, after=after, note='After a change to one of the shared layers run this step again')


class PAINTDROP_OT_layers_share(bpy.types.Operator):
    bl_idname = 'paintdrop.layers_share'
    bl_label = 'Share material layers'
    bl_description = 'This material reads more layers than Blender can draw, which turns the model pink. Single values move together, the look stays the same'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.mode=='OBJECT' and context.object and context.object.type=='MESH'

    def execute(self, context):
        stage = core26.Stage()
        try:
            out = layers_share(dict(object=context.object.name), stage)
        except ValueError as exc:
            self.report({'ERROR'}, str(exc)[:180])
            return {'CANCELLED'}
        for do, _ in stage.steps:
            do()
        self.report({'INFO'}, out.get('note') if not out['changed'] else ', '.join('%s: %d to %d layers'%(k, out['before'][k], out['after'][k]) for k in out['before']))
        return {'FINISHED'}


def draw(layout, o):
    if o and o.type=='MESH':
        for name, n in crowded(o).items():
            layout.label(text='%s reads %d layers, %d fit'%(name[:28], n, LIMIT), icon='ERROR')
            layout.operator('paintdrop.layers_share', text='Stop the pink: share layers')


OPS = dict(layers_check=layers_check, layers_share=layers_share)
READS = {'layers_check'}


def register():
    bpy.utils.register_class(PAINTDROP_OT_layers_share)


def unregister():
    bpy.utils.unregister_class(PAINTDROP_OT_layers_share)
