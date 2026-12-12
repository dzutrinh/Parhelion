"""Front for blender/parhelion/graphs.py (the shader node graph exporter, which moved into the
add-on package in M6 step 3). As a module it is graphs itself; as a script it adds the graphs
of an opened .blend to a manifest (tests/scenes/*.json), under "graphs":

  Blender -b scene.blend --factory-startup --python tools/export_scene.py -- \\
      --manifest tests/scenes/scene.json
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "blender"))
from parhelion import graphs  # noqa: E402

if __name__ == "__main__":
    import bpy

    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if "--manifest" not in argv:
        raise SystemExit("usage: Blender -b file.blend --python tools/export_scene.py -- --manifest m.json")
    mpath = Path(argv[argv.index("--manifest") + 1]).resolve()
    data = json.loads(mpath.read_text()) if mpath.exists() else {}
    data["graphs"] = graphs.export_graphs(bpy.context.scene, mpath.parent)
    mpath.write_text(json.dumps(data, indent=2) + "\n")
    g = data["graphs"]
    print("@@GRAPHS", mpath.name, len(g["materials"]), "materials,",
          sum(len(m.get("graph", {}).get("nodes", [])) for m in g["materials"].values()), "nodes")
else:
    sys.modules[__name__] = graphs
