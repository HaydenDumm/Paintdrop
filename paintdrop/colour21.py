"""Robust display-space midtones, normalized rectangles from top left."""
import bpy
import numpy as np
from . import swatches


def sample(pixels,rect):
    x,y,r,b=rect
    if not (0<=x<r<=1 and 0<=y<b<=1):
        raise ValueError('Use normalized left, top, right, bottom')
    h,w=pixels.shape[:2]
    block=pixels[int(y*h):round(b*h),int(x*w):round(r*w)]
    colours=block[block[...,3]>.5,:3]
    if not len(colours):
        raise ValueError('No opaque samples in region')
    luma=colours @ [.2126,.7152,.0722]
    lo,hi=np.quantile(luma,[.18,.82])
    keep=colours[(luma>=lo)&(luma<=hi)]
    return np.median(keep if len(keep) else colours,axis=0).clip(0,1)


def match(d,write):
    def pixels(name):
        obj=bpy.data.objects.get(name)
        if obj and obj.type=='EMPTY' and isinstance(obj.data,bpy.types.Image):
            image=obj.data
        else:
            image=bpy.data.images[name]
        data=swatches.pixels(image)
        if image.is_float:
            c=data[:,:,:3].clip(0,1)
            data[:,:,:3]=np.where(c<=.0031308,12.92*c,1.055*c**(1/2.4)-.055)
        return data
    ref=pixels(d['reference'])
    render=pixels(d['render'])
    results=[]
    rows=[]
    for area in d['regions']:
        a=sample(ref,area['reference'])
        b=sample(render,area.get('render',area['reference']))
        results.append(dict(name=area['name'],reference=swatches.to_hex(a),render=swatches.to_hex(b),
                            delta_rgb=np.rint(255*(a-b)).astype(int).tolist()))
        rows.append(dict(items=[area['name']],tones=[a*.72,a,a+.2*(1-a)]))
    if write:
        if not rows or len(rows)>32:
            raise ValueError('Choose 1 to 32 areas')
        board=swatches.PREFIX+d['reference']
        if board!=d.get('board') or len(board.encode())>63:
            raise ValueError('Explicitly name board '+board)
        old=bpy.data.objects.get(board)
        if old and old.get('paintdrop_reference')!=d['reference']:
            raise ValueError('Name already occupied')
        swatches.build(dict(reference=d['reference'],_matched_rows=rows))
    return dict(matches=results)
