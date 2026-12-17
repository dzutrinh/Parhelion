# Parhelion

A Cycles-class physically-based path tracer for Apple Silicon. The goal is a faster, equally accurate drop-in replacement for Cycles in Blender on Apple Silicon Macs: it reads a scene's Cycles settings, matches Cycles' images, and reports any setting it cannot follow instead of ignoring it. The renderer is written for Metal only. Parhelion is a work in progress. The plan is in [docs/PLAN.md](docs/PLAN.md). The project was previously called Helios and was renamed Parhelion on 11 December 2026; older notes and commits may still use the old name.

![The M4 production still](docs/images/production.png)

## Features

- [x] Metal hardware ray tracing on Apple Silicon, with a CPU build of the same kernel for checking results
- [x] Blender add-on (Blender 5.3): final renders, the interactive viewport and texture baking, from the scene's own Cycles settings
- [x] Cycles' shader nodes for surfaces, volumes, the world and lights: every BSDF, texture, input and utility node, Bump, true displacement and adaptive subdivision (OpenSubdiv)
- [x] Principled BSDF ported from Cycles: metal, glass, coat, sheen, anisotropy, thin film, dispersion, random-walk subsurface
- [x] Point, spot, area, sun, mesh and world lights, with size, spread, IES and node-graph emission; light tree, light and shadow linking, light groups
- [x] Hair (particle hair and Curves objects, as ribbons or 3D curves) with Cycles' hair BSDFs; point clouds
- [x] Homogeneous and heterogeneous volumes: OpenVDB grids, smoke domains, world volumes
- [x] Motion blur: camera (rolling shutter, shutter curve), object and deformation motion on meshes, curves, hair and point clouds
- [x] Perspective, orthographic and panoramic cameras (all seven Cycles projections), clip planes, lens shift, non-square pixels, depth of field with blades and an anamorphic ratio (focus on an object or bone), stereo 3D and multi-view (spherical stereo with pole merge)
- [x] Caustics as Cycles renders them: Filter Glossy, sample clamping, shadow caustics (MNEE)
- [x] Cycles' render passes: light, data, AOV, Cryptomatte, light-group and shadow-catcher passes; Film Transparent, holdouts
- [x] Adaptive sampling, blue-noise Sobol sampling and Cycles' pixel filters; denoising (Open Image Denoise, MetalFX or a plugin)
- [x] AgX and Standard views, EDR viewer, multi-layer EXR output
- [x] Scene-specialised kernels and a wavefront integrator (shader graphs optionally compiled to Metal code); faster than Cycles on every reference scene
- [x] Matched against Cycles reference renders in the test suite (about 250 tests)
- [ ] CPU device on a par with Metal: it lacks the extended passes, baking and volume motion blur (each reported)
- [ ] Optional caustic integrators from pbrt-v4: bidirectional path tracing, photon mapping (SPPM)

The gaps that remain against Cycles are listed, each with the warning Blender
shows, in [docs/PLAN.md](docs/PLAN.md) section 3.15.

On the reference scenes in `tests/scenes/`, Parhelion is 1.05x (thin film)
to 5x faster than Cycles, 3x on the M4 production still
(docs/benchmarks.md), and matches it within noise (docs/PLAN.md
section 10).

## Gallery

Reference scenes from `tests/scenes/`, rendered by Parhelion with adaptive
sampling and Open Image Denoise (the command is under Run).

| | |
|---|---|
| ![Cornell box](docs/images/cornell.png) | ![Principled material grid under an HDRI](docs/images/material_grid.png) |
| Diffuse Cornell box | 36 Principled spheres: metallic, roughness, transmission, coat |
| ![HDRI-lit spheres](docs/images/hdri_spheres.png) | ![Car-paint flakes](docs/images/carpaint.png) |
| HDRI lighting with importance sampling | Car paint: coat over metallic flakes |
| ![Random-walk subsurface](docs/images/subsurface.png) | ![Volumes](docs/images/volumes.png) |
| Random-walk subsurface scattering | Fog, absorbing and scattering glass, emissive smoke |

The final scenes of Peter Shirley's *Ray Tracing in One Weekend* books
(CC0), rebuilt in Blender and matched against Cycles:

| | | |
|---|---|---|
| ![Ray Tracing in One Weekend](docs/images/rtiow_cover.png) | ![Ray Tracing: The Next Week](docs/images/rtnw_final.png) | ![Ray Tracing: The Rest of Your Life](docs/images/rtrol_cornell.png) |
| *In One Weekend* | *The Next Week* | *The Rest of Your Life* |

Third-party demo scenes, converted with `tools/make_demo_scenes.py` and
matched against Cycles:

| | |
|---|---|
| ![4060.b Spaceship](docs/images/spaceship.png) | ![Coffee Maker](docs/images/coffee_maker.png) |
| *4060.b Spaceship* by thecali (CC0) | *Coffee Maker* by cekuhnen ([CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)) |

Both come from Benedikt Bitterli's rendering resources, as converted to glTF in
[ErfanMo77/gltf-research-scenes](https://github.com/ErfanMo77/gltf-research-scenes).

## Build

Needs an Apple Silicon Mac, Command Line Tools, CMake, Ninja and SDL3
(`brew install cmake ninja sdl3`). Full Xcode is not required.

```bash
cmake -S . -B build -G Ninja
cmake --build build
```

The CPU device's ray queries use Embree 4 when it is installed
(`brew install embree`), else PARHELION's own BVH. To choose at build
time, pass `-DPARHELION_CPU_BVH=embree` (Embree required) or
`-DPARHELION_CPU_BVH=builtin` (Embree not linked); the default is `auto`.
A build with Embree runs the built-in BVH with `PARHELION_CPU_BVH=builtin`
in the environment. Embree is CPU-only on a Mac (it has no Metal backend);
the GPU device uses Metal's ray tracing.

The Blender add-on (`blender/parhelion`, Blender 5.3) installs with one
command, with Blender closed:

```bash
tools/install_addon.sh
```

It finds the newest Blender 5.3 or later and the renderer (this
checkout's `build/parhelion`, `$PARHELION_BINARY`, or `parhelion` on the
PATH or in Homebrew), installs and enables the add-on, and records the
renderer's path in it, so a rebuilt renderer is used without
reinstalling. `--blender` and `--renderer` override what it finds;
`--bundle` copies the renderer into the add-on instead.

To make a zip to install elsewhere (Edit > Preferences > Get
Extensions > Install from Disk), with the renderer inside:

```bash
tools/package_addon.sh
```

It writes `build/addon/parhelion-<version>.zip`. Pass `--no-binary` to
leave the renderer out (then set its path in the add-on's preferences or
`$PARHELION_BINARY`).

## Run

| Program | What it does |
|---|---|
| `build/parhelion-view [scene.glb] [--edr]` | Interactive viewer. Drag to orbit, wheel to dolly, `R` restart, `S` save `render.png`, `+`/`-` exposure, `V` AgX/Standard view, `E` EDR on/off, Esc quit |
| `build/parhelion [scene.glb]` | Command-line render to PNG and/or EXR |
| `build/parhelion scene.blend [--reexport]` | Renders a `.blend` with its own Cycles settings: headless Blender exports it (`tools/blend_to_parhelion.py`, with a progress bar) into `~/Library/Caches/parhelion/blend/`, reused while the file is unchanged. Settings Parhelion cannot follow are reported as warnings. `PARHELION_BLENDER` / `PARHELION_CACHE` override the paths (app/blend.h) |
| `build/parhelion --batch a.json b.glb ... --out-dir dir [--png]` | Renders each manifest or glTF file to `dir/<name>.exr` (and `.png`) |
| `build/parhelion-diff a.exr b.exr [--block N] [--max-mean X] [--max-block X] [--heatmap d.png]` | Compares two renders (image and block means; see docs/PLAN.md 5.1); exits non-zero past the limits. `--layer`/`--ref-layer` compare pass layers, with `--max-abs`, `--gltf-to-blender` and `--ignore-above` (tools/exrdiff.cpp) |
| `... --json report.json` (or `--json -`) | `parhelion` and `parhelion-diff` also write their numbers as one JSON object: settings, timings, samples, GPU errors and outputs for a render; means, block error and pass/fail for a diff. `-` puts it alone on standard output and the usual text on standard error |
| `build/parhelion-denoise in.exr out.exr [--denoiser NAME]` | Denoises an EXR written with `--passes denoise` (or `--color/--albedo/--normal/--output` files) |
| `build/parhelion-probe` | Prints GPU capabilities (ray tracing, Metal 4, MetalFX) |
| `build/parhelion-tables [out.inc]` | Recomputes the BSDF lookup tables in `scene/bsdf_tables.inc` (about 2.5 min) |
| `build/parhelion --serve socket` | The render server the Blender add-on talks to (app/serve.h) |
| `ctest --test-dir build -LE slow` | CPU-vs-GPU and integrator agreement, Cycles reference, `.blend`, add-on, pass, bake, adaptive and denoiser tests (`-L slow` for the long ones; run one at a time, `-j1`) |

Scene options, shared by `parhelion` and `parhelion-view`:

| Option | Meaning |
|---|---|
| `scene.glb` / `scene.gltf` | glTF 2.0 scene; without one, a built-in demo scene |
| `--manifest tests/scenes/cornell.json` | Scene, resolution, samples, world and per-material Blender inputs from a reference manifest |
| `--hdri env.exr`, `--hdri-strength x` | Equirectangular environment (scanline EXR, NONE/ZIP compression) |
| `--world r,g,b` | Constant world colour |
| `--camera-view NAME` | One view of a stereo or multi-view `.blend` (`left`, `right`, or the scene's view names) |
| `--width`, `--height`, `--spp`, `--bounces`, `--seed` | Render settings; `--bounces` counts as in Cycles |
| `--volume-bounces N` | Volume scattering bounces, as Cycles' Volume bounces (0 = single scattering; default 0, or the manifest's) |
| `--adaptive-threshold x`, `--adaptive-min-samples N` | Adaptive sampling with Cycles' noise estimate (0.01 is Cycles' default; minimum 0 = automatic) |
| `--light-tree` | Picks lights for next-event estimation with a light tree instead of by power (slower per sample; docs/PLAN.md 3.6) |
| `--view agx\|standard\|filmic`, `--exposure x` | Display view for the window and PNGs (default AgX, or the scene's view); `filmic` is Hejl and Burgess-Dawson's curve, as Tungsten's renders use; EXR is always linear |
| `--agx-lut file.cube` | AgX LUT; by default read from the installed Blender (or `$PARHELION_AGX_LUT`) |
| `--materials auto\|graph\|svm\|gltf\|compare` | Where materials come from when the manifest has node graphs: `auto` (default) takes a material's graph through the fixed Principled path when it can, else compiles it to bytecode, else uses glTF; `graph` fails on a graph neither can render; `svm` tries bytecode first; `compare` keeps glTF and prints how each graph material differs |
| `--closure-list` | Shade every material through the kernel's closure list instead of the fixed Principled lobes. Same image (within float rounding), slower; it tests the list that node closures use |
| `--distribution ggx\|multiggx` | Microfacet model for every material (default: the manifest's, else Multiscatter GGX as in Blender) |
| `--integrator auto\|wavefront\|mega` | Metal integrator; `auto` (the default) is the wavefront, as Cycles on Metal, except where a feature needs the megakernel (light passes, baking, light linking, Fast GI, MNEE, shadow catchers); `mega` forces the megakernel |
| `--blur-glossy X`, `--clamp-direct X`, `--clamp-indirect X`, `--caustics all\|none\|reflective\|refractive` | Cycles' Filter Glossy, sample clamping and caustics settings |
| `--device metal\|cpu`, `--out x.png`, `--exr x.exr` | `parhelion` only |
| `--passes depth,position,normal,denoise\|all` | `parhelion` only: extra EXR layers (Depth, Position, Normal, Denoising Albedo, Denoising Normal), as Cycles names them |
| `--denoiser oidn[:lib]\|metalfx\|plugin:lib.dylib\|cmd:command` | `parhelion` only: denoises the image; the EXR keeps the input as "Noisy Image" |
| `--denoise-quality high\|balanced\|fast`, `--denoise-prefilter accurate\|fast\|none`, `--denoise-guides albedo_normal\|albedo\|color` | Cycles' denoising Quality, Prefilter and Passes (defaults: the first of each) |

Environment variables for measurement (docs/benchmarks.md):

| Variable | Effect |
|---|---|
| `PARHELION_VERBOSE=1` | Prints pipeline specialisation times and thread limits |
| `PARHELION_GENERIC=1` | Uses kernels compiled for all features instead of the scene's |
| `PARHELION_WF_PROFILE=1` | Prints wavefront GPU time per stage (slower) |
| `PARHELION_WF_SORT=1` | Sorts paths by material class before shading |
| `PARHELION_WF_POOL=N` | Wavefront paths in flight (default 2097152) |
| `PARHELION_WF_LAYOUT=aos` | Array-of-structures path state |
| `PARHELION_WF_FUSED=1` | Traces and shades in one wavefront kernel |
| `PARHELION_SYNC_COMPILE=1` | Waits for the scene's specialised kernels instead of starting with the generic ones |
| `PARHELION_SVM_GEN=1` | Runs shader graphs as generated Metal code instead of the interpreter |

Materials come from glTF (`KHR_materials_*` for transmission, IOR,
specular, clearcoat, sheen, iridescence, anisotropy, emissive strength).
Inputs glTF cannot carry come from a manifest's `material_records`, the
format `tools/make_reference_scenes.py` writes:
- Blender Principled inputs by name (`inputs_set`), e.g. "Subsurface
  Weight", "Subsurface Radius", "Thin Film Thickness", "Coat Tint";
- `parhelion_flakes`: car-paint flakes (`scale`, `density`, `spread`,
  `roughness`, `color`), built in Blender from Voronoi nodes
  (`add_flakes`);
- `parhelion_volume`: a Principled Volume (`color`, `density`,
  `absorption_color`, `anisotropy`, `emission_color`,
  `emission_strength`), with `no_surface` for media with no surface
  shader, and an optional `grid` (raw float32 file, `dims`,
  `world_to_index`) for a density grid.

Manifests also carry Blender's node graphs (`graphs`: every material, the
world, and lights with nodes), written by `tools/export_scene.py`: groups
flattened, reroutes and muted nodes removed, Blender's node and socket
identifiers (docs/PLAN.md 3.10). In M5 step 1 a graph that is a Principled
BSDF (and Principled Volume) with glTF-style image textures replaces the
glTF material. Since step 3 other graphs compile to bytecode for the
kernel's interpreter (input and utility nodes, Image and Environment
Texture, Normal Map; docs/PLAN.md 3.10); graphs with nodes not yet
supported, such as the flake paints' Voronoi, still use glTF and
`material_records`. To add graphs to a manifest from a saved scene:

```bash
/Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup tests/scenes/blend/cornell.blend \
    --python tools/export_scene.py -- --manifest tests/scenes/cornell.json
```

Denoisers (`--denoiser`, `parhelion-denoise`):
- `oidn`: Open Image Denoise, loaded at run time from `$PARHELION_OIDN`, else
  the installed Blender's library, else Homebrew; `oidn:/path/lib.dylib`
  picks one.
- `metalfx`: Apple's MetalFX denoiser; previews only (docs/PLAN.md 3.8).
- `plugin:lib.dylib`: a library exporting `parhelion_denoise_v1`
  (film/parhelion_denoise.h).
- `cmd:command`: a shell command run on EXR files, with `{color}`,
  `{albedo}`, `{normal}` and `{output}` replaced by their paths.

A production render, end to end:

```bash
build/parhelion --manifest tests/scenes/production.json --adaptive-threshold 0.01 \
    --denoiser oidn --passes all --exr production.exr --out production.png
```

`tools/bench.py [--cycles]` measures speed on the reference scenes, with
Cycles' steady-state rate from headless Blender.

`tools/pbrt_to_blend.py` converts a pbrt-v4 scene into a `.blend` that
Cycles and Parhelion both render (what is approximate or skipped is
printed as `@@WARN`; docs/PLAN.md 5.2):

```bash
/Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python-exit-code 1 \
    --python tools/pbrt_to_blend.py -- scene.pbrt out/scene.blend
build/parhelion out/scene.blend --spp 64
```

`tools/analysis.py` measures noise and bias from seed pairs: variance,
squared bias and firefly share against a reference, per block or named
region, optionally with fireflies clamped; `pairs` renders seed pairs for
several builds and compares them. It needs numpy and OpenImageIO, which
Blender's Python has:

```bash
PY=/Applications/Blender.app/Contents/Resources/5.3/python/bin/python3.13
$PY -I tools/analysis.py pairs tests/scenes/volume_grid.json --build new=build/parhelion \
    --build old=../old/build/parhelion --out-dir /tmp/pairs --spp 64
```

Example, reproducing a Cycles reference and comparing:

```bash
build/parhelion --manifest tests/scenes/cornell.json --exr cornell.exr
build/parhelion-diff cornell.exr tests/scenes/cornell_cycles.exr --heatmap diff.png
```

Reference scenes are regenerated with headless Blender 5.3:

```bash
/Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python tools/make_reference_scenes.py
```

Each run also saves the Blender scenes, with their Cycles settings, to
`tests/scenes/blend/*.blend`. Add `-- --blend-only` to save only those
and leave the exported scenes and references alone, `-- --no-render` to
skip the Cycles render, and `-- --scenes a b` to build only some. The
scenes:

| Scene | Contents |
|---|---|
| `cornell`, `hdri_spheres`, `lights` | Diffuse Cornell box; HDRI-lit spheres; point and spot lights in a closed room |
| `material_grid`, `textures` | 36 Principled spheres; textures, normal map, alpha cutout, emission texture |
| `dense` | 96 objects, 18 materials in a closed room (the wavefront benchmark) |
| `advanced`, `sheen`, `carpaint`, `subsurface` | Thin film, anisotropy and coat; sheen; car-paint flakes; random-walk subsurface |
| `many_lights` | 338 small lights (the light-tree test) |
| `volumes`, `volume_grid` | Fog, absorbing and scattering glass, emissive smoke; an OpenVDB grid |
| `production` | The M4 still: all of the above in one hazy room, 1280x720 |
| `rtiow_cover`, `rtnw_final`, `rtrol_cornell` | Final scenes of the *Ray Tracing in One Weekend* books (raytracing.github.io, CC0); no defocus or motion blur, generated textures instead of the books' image files |
| `nodes_inputs` | 133 emission probes, one per output of the M5 step 3 nodes |

Scenes that only make sense as `.blend` files (the glTF path cannot carry
a panoramic camera) come from `tools/make_blend_tests.py`, which saves each
to `tests/scenes/blend/` and renders its full and half-size Cycles
references: one per panoramic projection (`pano_equirect`,
`pano_equidistant`, `pano_equisolid`, `pano_polynomial`,
`pano_mirrorball`, `pano_cubeface`, `pano_cylindrical`), a panorama's depth
of field with an anamorphic polygon aperture (`pano_dof`), orthographic
cameras (`ortho` with Window coordinates, `ortho_fit`, `ortho_dof`), the
clip planes of perspective and panoramic cameras (`clip_persp`,
`pano_clip`), area lights with Multiple Importance off (`light_nomis`),
lens shift and non-square pixels (`cam_shift`, `cam_shift_ortho`,
`cam_pixel_aspect`), depth of field focused on a bone (`dof_bone`), stereo
3D (`stereo_offaxis`, `stereo_toe`, `stereo_spherical`, `stereo_pano`) and
multi-view (`multiview`), each view its own reference
(`<name>_cycles_<view>.exr`), camera, object and deformation motion blur,
hair, point clouds, displacement and subdivision, passes, light linking,
shadow catchers, MNEE, shadow node evaluation (`shadow_nodes`) and more;
the tool's docstring lists every scene:

```bash
/Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python-exit-code 1 --python tools/make_blend_tests.py -- [scene ...]
```

Third-party demo scenes live in `tests/scenes/demo/`, built by
`tools/make_demo_scenes.py` (same options) from the downloads in
`external/scenes/` (git-ignored; sources and licences in
docs/scene-sources.md). Depth of field is turned off and the reference
settings replace the files' own:

| Scene | Contents |
|---|---|
| `spaceship`, `coffee_maker` | Bitterli's scenes via glTF: metal, glass, coated plastic, emissive-mesh lights; tested against Cycles |
| `bmw27`, `classroom` | Blender benchmark scenes, converted with Cycles references; used for timing, no test yet |

## Layout

```
kernel/   shared kernel headers; compile as MSL and as C++ (kernel/compat.h)
device/   cpu/ reference device and BVH, metal/ GPU device
scene/    scene model, packing for the kernel, JSON and glTF loading
film/     PNG and EXR output, EXR input, display views, denoisers
app/      viewer, command-line renderer, shared options
blender/  parhelion/: the Blender add-on (render engine, viewport, baking, exporter)
subd/     adaptive subdivision (Cycles' DiagSplit and EdgeDice on OpenSubdiv)
tools/    device probe, image diff, BSDF table generator, Blender reference-scene script, benchmarks
tests/    CPU vs. GPU test; scenes/ holds the Cycles references, scenes/blend/ the .blend files
cmake/    flattens kernel/ into one MSL string at build time
```

## Third-party code

- `scene/sheen_ltc_table.inc`: Cycles' sheen LTC table, copied unchanged
  from Blender 5.2 (`intern/cycles/scene/shader.tables`). Copyright
  2011-2022 Blender Foundation, Apache License 2.0
  (https://www.apache.org/licenses/LICENSE-2.0). The sheen code in
  `kernel/bsdf.h` follows Cycles' `bsdf_sheen.h` (same licence).
- `scene/sky_hosek_data.inc`: the Hosek-Wilkie sky model's fitted XYZ
  datasets, numbers unchanged from Blender's `intern/sky` (the authors'
  sample implementation 1.4a). Copyright 2012-2013 Lukas Hosek and
  Alexander Wilkie, BSD 3-Clause licence (in the file).
- Embree 4 (optional, CPU ray queries; Apache License 2.0), linked from
  Homebrew when found.
- SDL3 (viewer only), system zlib and Apple frameworks, linked from the
  system.

## References

Renderers and books studied while building Parhelion. Code ported from
one of them carries its licence notice and names the file it follows;
the rest were read for their methods.

- **Blender / Cycles** (Apache 2.0),
  https://projects.blender.org/blender/blender (`intern/cycles`): the
  reference Parhelion matches. Its closures, shader nodes, light tree,
  sampling patterns, render scheduler and Metal device code are ported.
- **pbrt-v4** (Apache 2.0), https://github.com/mmp/pbrt-v4: the
  volume majorant grid, and the bidirectional integrators.
- **Tungsten** (zlib), https://github.com/tunabrain/tungsten: its
  integrators (`src/core/integrators/`) and filmic tonemap.
- **Ray Tracing in One Weekend** series (CC0),
  https://github.com/RayTracing/raytracing.github.io: the books' final
  scenes are test scenes.
- **Mitsuba 3** (BSD 3-Clause), https://github.com/mitsuba-renderer/mitsuba3:
  `volpathmis` and the environment-map MIS compensation.
- **Falcor** (BSD 3-Clause), https://github.com/NVIDIAGameWorks/Falcor:
  ReSTIR PT and the layered BSDF (`LayeredBSDF.slang`), implemented from
  the papers.
- **appleseed** (MIT), https://github.com/appleseedhq/appleseed: its
  SPPM.
- **LuxCoreRender** (Apache 2.0), https://github.com/LuxCoreRender/LuxCore:
  the caustic cache and hybrid light tracing.
