"""DotSculpt in Blender: pictures, dots, the engine and its results in one sidebar tab. dotsculpt.py and engine/ are put beside this file by build_addon.py."""
from . import ui

def register(): ui.register()
def unregister(): ui.unregister()
