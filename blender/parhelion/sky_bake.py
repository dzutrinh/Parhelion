"""Bakes one Multiple Scattering sky for graphs.bake_sky(render_safe=True), which cannot render
inside a render callback. Run by headless Blender:

    Blender -b --factory-startup --python sky_bake.py -- --settings JSON --key KEY --out DIR

Writes DIR/sky/ms_KEY.exr and DIR/record.json (the "cycles_bake" record, file relative to DIR).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from parhelion import graphs  # noqa: E402


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    settings = json.loads(argv[argv.index("--settings") + 1])
    key = argv[argv.index("--key") + 1]
    out = Path(argv[argv.index("--out") + 1])
    out.mkdir(parents=True, exist_ok=True)
    graphs.bake_sky_settings(settings, key, out)


main()
