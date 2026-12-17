"""Parhelion for Blender (docs/PLAN.md 3.14, M6): a render engine that drives the Parhelion
renderer, a separate process (D21), with Cycles' own settings and panels (D23).

Modules: export.py and scene_export.py (the scene from an evaluated depsgraph), graphs.py
(shader node graphs), server.py (the render server's client), engine.py (the engine),
sky_bake.py (a headless helper). tools/blend_to_parhelion.py uses the exporter without
registering anything.
"""

try:
    import bpy
except ImportError:   # server.py is used outside Blender too (tools/server_test.py)
    bpy = None

_patched = []   # panel classes that had "PARHELION" added to COMPAT_ENGINES


if bpy is not None:
    class ParhelionPreferences(bpy.types.AddonPreferences):
        bl_idname = __package__

        binary_path: bpy.props.StringProperty(
            name="Renderer", subtype="FILE_PATH",
            description="The parhelion executable (else $PARHELION_BINARY, else the one install_addon.sh "
                        "found, else bin/parhelion in the add-on)")

        def draw(self, context):
            self.layout.prop(self, "binary_path")


    class ParhelionSceneSettings(bpy.types.PropertyGroup):
        device: bpy.props.EnumProperty(
            name="Device", default="METAL",
            items=(("METAL", "Metal", "Render on the GPU"), ("CPU", "CPU", "Render on the CPU (same kernels)")))


    class RENDER_PT_parhelion(bpy.types.Panel):
        bl_label = "Parhelion"
        bl_space_type = "PROPERTIES"
        bl_region_type = "WINDOW"
        bl_context = "render"
        COMPAT_ENGINES = {"PARHELION"}

        @classmethod
        def poll(cls, context):
            return context.engine in cls.COMPAT_ENGINES

        def draw(self, context):
            from . import engine
            layout = self.layout
            layout.use_property_split = True
            layout.prop(context.scene.parhelion, "device")
            try:
                layout.label(text=engine.binary_path(), icon="CHECKMARK")
            except RuntimeError as e:
                layout.label(text=str(e), icon="ERROR")
            layout.label(text="Other settings: Cycles' panels (PARHELION follows them, or warns)")


def _all_subclasses(cls):
    out, todo = set(), [cls]
    while todo:
        for sub in todo.pop().__subclasses__():
            if sub not in out:
                out.add(sub)
                todo.append(sub)
    return out


def _compat_classes():
    """Every panel class (and Cycles' panel mixins) shown for Cycles."""
    classes = _all_subclasses(bpy.types.Panel)
    try:
        import cycles.ui as cui
        classes |= {v for v in vars(cui).values() if isinstance(v, type)}
    except ImportError:
        pass
    return [c for c in classes if "CYCLES" in getattr(c, "COMPAT_ENGINES", ())
            and isinstance(c.COMPAT_ENGINES, set)]


def _register_panels():
    for c in _compat_classes():
        if "PARHELION" not in c.COMPAT_ENGINES:
            c.COMPAT_ENGINES.add("PARHELION")
            _patched.append(c)


def _unregister_panels():
    for c in _patched:
        c.COMPAT_ENGINES.discard("PARHELION")
    _patched.clear()


_classes = (ParhelionPreferences, ParhelionSceneSettings, RENDER_PT_parhelion) if bpy is not None else ()


def register():
    from . import engine
    for c in _classes:
        bpy.utils.register_class(c)
    bpy.types.Scene.parhelion = bpy.props.PointerProperty(type=ParhelionSceneSettings)
    bpy.utils.register_class(engine.ParhelionRenderEngine)
    _register_panels()


def unregister():
    from . import engine
    _unregister_panels()
    engine.shutdown()
    bpy.utils.unregister_class(engine.ParhelionRenderEngine)
    del bpy.types.Scene.parhelion
    for c in reversed(_classes):
        bpy.utils.unregister_class(c)
