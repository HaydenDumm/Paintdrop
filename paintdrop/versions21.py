"""Choose an archived comparison scene in a separate Blender instance."""
from pathlib import Path
import subprocess
import bpy

MODELS={'0.1.6':'rigged.blend','0.2.0':'StudioRig.blend','0.2.3':'LiveStudio.blend'}


def library_config():
    return Path(bpy.utils.user_resource('CONFIG',path='paintdrop',create=True))/'comparison-library.txt'


def _model(root, version, filename):
    """Support historical filenames and newer archives with a selected copy."""
    folder=root/version
    marker=folder/'comparison.txt'
    if marker.is_file() and marker.stat().st_size<=1024:
        try:
            saved=marker.read_text(encoding='utf-8-sig').strip()
            if (Path(saved).name==saved and Path(saved).suffix.lower()=='.blend'
                    and (folder/saved).is_file() and not (folder/saved).is_symlink()):
                return str(folder/saved)
        except (OSError, ValueError):
            pass
    path=folder/filename
    return str(path) if path.is_file() else None


def listing(library=None):
    folder=library or getattr(bpy.context.window_manager,'pd21_library','')
    if not folder:
        folder=bpy.context.scene.get('paintdrop_model_library','')
    if not folder:
        for parent in Path(bpy.data.filepath).parents:
            for root in (parent/'art'/'Paintdrop Versions',parent/'Paintdrop Versions',parent):
                if any(_model(root,v,file) for v,file in MODELS.items()):
                    folder=str(root)
                    break
            if folder:
                break
    if not folder and library_config().is_file():
        folder=library_config().read_text(encoding='utf-8-sig').strip()
    root=Path(bpy.path.abspath(str(folder))) if folder else None
    return dict(library=str(root or ''),models={v:_model(root,v,file) if root else None
                                             for v,file in MODELS.items()})


class PAINTDROP_OT_compare_model(bpy.types.Operator):
    bl_idname='paintdrop.compare_model'
    bl_label='Open model in separate Blender'
    def execute(self,context):
        wm=context.window_manager
        path=listing()['models'][wm.pd21_model]
        if not path:
            self.report({'ERROR'},'Choose a library containing the '+wm.pd21_model+' model')
            return {'CANCELLED'}
        library_config().write_text(str(Path(path).parent.parent),encoding='utf8')
        subprocess.Popen([bpy.app.binary_path,'--disable-autoexec',path])
        return {'FINISHED'}


def draw(layout,context):
    box=layout.box()
    box.label(text='Comparison models')
    box.prop(context.window_manager,'pd21_library',text='Library')
    box.prop(context.window_manager,'pd21_model',text='Model')
    box.operator('paintdrop.compare_model',text='Open in New Blender')


def register():
    bpy.utils.register_class(PAINTDROP_OT_compare_model)
    wm=bpy.types.WindowManager
    wm.pd21_library=bpy.props.StringProperty(subtype='DIR_PATH')
    wm.pd21_model=bpy.props.EnumProperty(items=[(v,v,name) for v,name in MODELS.items()],default='0.2.3')


def unregister():
    del bpy.types.WindowManager.pd21_model
    del bpy.types.WindowManager.pd21_library
    bpy.utils.unregister_class(PAINTDROP_OT_compare_model)
