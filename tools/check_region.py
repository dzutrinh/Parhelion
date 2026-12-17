"""Checks the add-on's render region (cmake/addon_test.cmake, MODE region): run with
`Blender -b --python-exit-code 1 --python tools/check_region.py -- FULL CROP PASTE X0 Y0 X1 Y1`.

FULL is the whole frame, CROP the region with Crop to Render Region, PASTE the region pasted
into the frame (black outside). The region's pixels, as Cycles counts them (int(fraction *
size), blender/camera.cpp get_buffer_params), must be FULL's to the bit.
"""

import sys

import numpy as np
import OpenEXR

argv = sys.argv[sys.argv.index("--") + 1:]
full_p, crop_p, paste_p = argv[:3]
bx0, by0, bx1, by1 = map(float, argv[3:7])


def rgb(path):
    with OpenEXR.File(path, separate_channels=True) as f:
        ch = f.channels()
        return np.stack([np.array(ch[c].pixels, np.float32) for c in "RGB"], -1)


full, crop, paste = rgb(full_p), rgb(crop_p), rgb(paste_p)
h, w = full.shape[:2]
x0, y0 = int(bx0 * w), int(by0 * h)
rw, rh = int(bx1 * w) - x0, int(by1 * h) - y0
top = h - (y0 + rh)   # EXR rows run top-down; Blender's y bottom-up
want = full[top:top + rh, x0:x0 + rw]
errors = []
if crop.shape != want.shape:
    errors.append(f"cropped image is {crop.shape[1]}x{crop.shape[0]}, the region {rw}x{rh}")
elif not np.array_equal(crop, want):
    errors.append(f"cropped image differs from the full frame's region (max {np.abs(crop - want).max()})")
if paste.shape != full.shape:
    errors.append(f"pasted image is {paste.shape[1]}x{paste.shape[0]}, the frame {w}x{h}")
else:
    if not np.array_equal(paste[top:top + rh, x0:x0 + rw], want):
        errors.append("pasted region differs from the full frame's region")
    outside = paste.copy()
    outside[top:top + rh, x0:x0 + rw] = 0
    if np.any(outside):
        errors.append("pasted image is not black outside the region")
print("@@REGION " + ("; ".join(errors) if errors else "ok"))
sys.exit(1 if errors else 0)
