"""Guarded material swaps on Blender's main thread. Never edit source images."""
import bpy
import numpy as np


def shader(mat):
    if not mat or not mat.use_nodes:
        raise ValueError('Use a node material')
    return next((n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED' and n.outputs[0].is_linked),None)


def install(mat,job,images,pixels,digest):
    path = job['path']
    # Merge direct paint edits at full resolution. A change on any input map
    # protects that texel across the entire output set.
    keep = None
    sources = images(mat)
    for name,node in sources.items():
        source = node.image
        current = pixels(source)
        original = np.load(path/(name+'.npy'),mmap_mode='r')
        if current.shape!=original.shape or current.shape[:2]!=job['size']:
            raise ValueError('Texture dimensions changed. Start a new job.')
        if digest(current)!=job['maps'][name][1]:
            changed = np.any(current!=original,axis=2)
            keep = changed if keep is None else keep|changed
        del current,original
    if keep is not None:
        if keep.mean()>.2:
            raise ValueError('Major repaint detected. Review the material and start a fresh pass.')
        # Protect the immediate brush edge as well.
        core = keep.copy()
        keep[1:] |= core[:-1]
        keep[:-1] |= core[1:]
        keep[:,1:] |= core[:,:-1]
        keep[:,:-1] |= core[:,1:]

    copy = mat.copy()
    copy.name = mat.name.split(' | PD')[0][:54]+' | PD'
    nodes,links = copy.node_tree.nodes,copy.node_tree.links
    bs = shader(copy)
    def add(kind,x,y):
        node = nodes.new(kind)
        node.location = (bs.location.x+x,bs.location.y+y)
        return node

    h,w = job['size']
    created = []
    def write(node,file,label,blank=None):
        packed = (path/file).with_suffix('.png')
        if keep is None and packed.exists():
            img = bpy.data.images.load(str(packed),check_existing=False)
            created.append(img)
            img.colorspace_settings.name = 'sRGB' if label=='Color' else 'Non-Color'
            if tuple(img.size)!=(w,h):
                raise ValueError('Worker output dimensions changed')
            img.pack()
            if not img.packed_file:
                raise ValueError('Unable to pack image')
            img.name = mat.name.split(' | PD')[0][:39]+' | PD '+label
            img.filepath_raw = '//Paintdrop/'+bpy.path.clean_name(img.name)+'.png'
            node.image = img
            return
        arr = np.load(path/file,mmap_mode='r')
        if blank is None:
            img = node.image.copy()
            if keep is not None:
                arr = arr.copy()
                arr[keep] = pixels(node.image)[keep]
        else:
            img = bpy.data.images.new('PD '+label,w,h,alpha=False)
            img.colorspace_settings.name = 'Non-Color'
            if arr.ndim==2:
                rgba = np.ones((h,w,4),'f')
                rgba[:,:,:3] = arr[:,:,None]
                arr = rgba
            elif keep is not None:
                arr = arr.copy()
            if keep is not None:
                arr[keep,:3] = blank
        created.append(img)
        img.name = img.name.split(' | PD')[0][:52]+' | PD'
        if arr.shape!=(h,w,4) or not np.isfinite(arr).all():
            raise ValueError('Invalid texture result')
        img.pixels.foreach_set(arr.ravel())
        img.update()
        img.pack()
        node.image = img

    try:
        targets = images(copy)
        write(targets['color'],'paint.npy','Color')
        if (path/'relief.npy').exists():
            if 'normal' in targets:
                write(targets['normal'],'relief.npy','Normal')
            elif not bs.inputs['Normal'].is_linked:
                tex = add('ShaderNodeTexImage',-650,-580)
                normal = add('ShaderNodeNormalMap',-270,-580)
                write(tex,'relief.npy','Normal',(.5,.5,1))
                links.new(tex.outputs[0],normal.inputs['Color'])
                links.new(normal.outputs[0],bs.inputs['Normal'])
        for index,label in enumerate(('roughness','ao','wear','glow')):
            if not (path/(label+'.npy')).exists():
                continue
            name = 'Paintdrop '+label
            tex = next((n for n in nodes if n.type=='TEX_IMAGE' and n.get('pd_map')==label),None)
            if not tex:
                tex = add('ShaderNodeTexImage',-1060,-480-370*index)
            tex['pd_map'] = label
            tex.label = name
            default = job['options']['default_roughness'] if not index else float(label=='ao')
            write(tex,label+'.npy',label,default)
            if label=='glow':
                spec=job['options']['design']
                if bs.inputs['Emission Color'].is_linked:
                    raise ValueError('Keep existing emission network. Use a separate material for glow.')
                gain=float(spec.get('emission',2.))
                if not 0<=gain<=10:
                    raise ValueError('Emission must be in [0,10]')
                if bs.inputs['Emission Strength'].is_linked:
                    node=bs.inputs['Emission Strength'].links[0].from_node
                    if node.get('pd_map')!='gain':
                        raise ValueError('Emission strength already driven')
                else:
                    node=add('ShaderNodeMath',-480,-1290)
                    node.operation='MULTIPLY'
                    node['pd_map']='gain'
                    links.new(tex.outputs[0],node.inputs[0])
                    links.new(node.outputs[0],bs.inputs['Emission Strength'])
                node.inputs[1].default_value=gain
                key=np.array(spec['glow_rgb'])
                bs.inputs['Emission Color'].default_value=(*np.where(key<=.04045,key/12.92,((key+.055)/1.055)**2.4),1.)
            # Keep custom roughness networks and avoid baking AO twice.
            if label=='roughness' and not bs.inputs['Roughness'].is_linked:
                links.new(tex.outputs[0],bs.inputs['Roughness'])
        nodes.active = targets['color']
    except Exception:
        bpy.data.materials.remove(copy)
        for img in created:
            if not img.users:
                bpy.data.images.remove(img)
        raise
    return copy, int(keep.sum()) if keep is not None else 0
