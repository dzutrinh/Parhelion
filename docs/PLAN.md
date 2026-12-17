# Metal path tracer: project plan

Name: **Parhelion** (a sun dog; renamed from the working title HELIOS on 11-Dec-26, D18). Written 9-Dec-2026.

A standalone, Cycles-class unidirectional path tracer for Apple Silicon,
written against Metal only. It is not a port of Cycles and shares no code
with it; Cycles is the reference for image correctness and the baseline for
speed.

Metal API details in this plan come from memory plus a short documentation
check (section 9). Section 8 lists what must be confirmed in M0 before any
design depends on it.

---

## 1. Goals and non-goals

**Goals**

1. Render the same surface-heavy scenes as Cycles to the same image, within
   noise, on the same Mac.
2. Beat Cycles' own Metal backend on samples per second for those scenes
   (target in section 5.3). If M3 shows no gain, the project's premise is
   wrong and the plan is revisited there.
3. An interactive viewport: progressive refinement that stays responsive
   while the camera, lights and materials change.
4. A CPU reference build of the same kernel, used for debugging and tests.

**Non-goals**

- Any GPU API other than Metal, any OS other than macOS, Intel Macs.
- Feature parity with Cycles. Volumes, hair and subsurface arrive late (M4,
  M6) and are the first things cut.
- Bidirectional methods, photon mapping, spectral rendering, OSL.
- A scene editor. The standalone app loads, renders and inspects.

---

## 2. Decisions

| # | Decision | Notes |
|---|---|---|
| D1 | Standalone first; Blender render engine is M5 | Owner's decision, 9-Dec-26 |
| D2 | C++20, Objective-C++ only at the Metal boundary, MSL for kernels | Matches MERIDIAN's toolchain |
| D3 | Apple Silicon only; M4 Pro is the tuning baseline | M3 and later have hardware ray tracing; M1/M2 must still run |
| D4 | Minimum macOS 26 | Revisit only if a wanted API needs newer |
| D5 | Classic Metal API first; Metal 4 command model is an M0 probe | Classic API is the better documented path |
| D6 | Kernel headers compile as both MSL and C++ | Gives the CPU reference build (3.2) |
| D7 | glTF 2.0 is the only scene format through M4 | USD and `.blend` wait for M5 |
| D8 | SDL3 for window and input, Dear ImGui for UI | SDL3 hands back a `CAMetalLayer`; no AppKit code to maintain |
| D9 | CMake + Ninja; kernel compiled from MSL source at start-up | Only Command Line Tools installed, no offline `metal` compiler. Offline `.metallib` and binary archives wait for full Xcode (M3) |
| D10 | Linear Rec.709 working space, AgX display transform | Same defaults as Blender, so comparisons are direct. Amended 10-Dec-26: Blender's colour-management files carry no licence, so the AgX LUT is not copied into the repo; PARHELION reads `AgX_Base_sRGB.cube` from the installed Blender (or `$PARHELION_AGX_LUT`) and falls back to Standard without it |
| D11 | No downloaded third-party code so far: own JSON, glTF and EXR code, system zlib and ImageIO | Decided 10-Dec-26 while building M1, to avoid fetching sources. EXR support is scanline NONE/ZIPS/ZIP only; PIZ and DWA files (common in HDRI libraries) need tinyexr or OpenEXR later. Amended 10-Dec-26: Cycles' sheen table is the one exception (D14) |
| D12 | BSDF lookup tables are computed by PARHELION's own code (`tools/precompute_tables.cpp`), not copied from Cycles | Decided 10-Dec-26 with D11. Same grid and lookup as Cycles 5.2 (linear mu axis). Blender does not ship Cycles' table data, so values were not compared directly; the material grid matching Cycles is the evidence. Cycles' sheen table is a fitted dataset we cannot regenerate the same way, so sheen waits. Resolved by D14 |
| D13 | Node graph and MSL generator move from M3 to M5; M3 specialises kernels with Metal function constants instead | Owner's decision, 10-Dec-26. glTF materials have no node graphs, and specialising shading per material class gave no gain over one scene-specialised kernel (docs/benchmarks.md, H1). Graphs arrive with Cycles node translation in M5, where H1 is retested on real node trees |
| D14 | Cycles' sheen LTC table is imported unchanged (`scene/sheen_ltc_table.inc`, Apache-2.0, Blender Foundation), and sheen uses Cycles' microfiber model | Owner's decision, 10-Dec-26, closing the M4 sheen gap. Downloaded from Blender 5.2's `intern/cycles/scene/shader.tables` (projects.blender.org, `blender-v5.2-release`) with the owner's permission; only `table_sheen_ltc` was copied, with its SPDX notice. PARHELION's own Charlie sheen and its `SHEEN_E` table were removed |
| D15 | M5 is the node graph and every Cycles shader node that applies to meshes; the Blender add-on, hair and motion blur move to M6 | Owner's decision, 10-Dec-26, after asking for "all the missing shaders from Cycles", node graph first |
| D16 | Node graphs run as bytecode in the shared kernel (an interpreter like Cycles' SVM), not as generated MSL first | 10-Dec-26. One evaluator for CPU and Metal keeps the CPU build the arbiter; function constants drop node groups a scene does not use. Generated MSL is the last M5 step and stays only if it beats the interpreter (H1) |
| D17 | Node and closure code is ported from the Cycles 5.2 kernel bundled with Blender (Apache-2.0), as in M2 to M4; the graph compiler, exporter, sky and IES code are PARHELION's own | 10-Dec-26. Blender bundles only Cycles' `kernel/` and `util/`, not `scene/` (graph compiler, sky model, IES parser). Ported files say what they follow; README lists the licence |
| D18 | The renderer is named Parhelion (binary `parhelion`, namespace and macros `PARHELION`); it was HELIOS | Owner's decision, 11-Dec-26: github.com/diharaw/helios is an established GPU path tracer with the same name. Parhelion, Aphelion, Halation, Candela and Gallium were checked on GitHub; Candela collides with swr06/Candela (a path-traced engine) and Gallium with Mesa's Gallium3D |
| D19 | pbrt-v4 (Apache-2.0) may be read and ported for volume stage B: majorant grids with DDA, null-scattering MIS, ratio-tracking transmittance | Owner's decision, 11-Dec-26. Shallow clone of github.com/mmp/pbrt-v4 at `20e41fd` in `external/pbrt-v4` (git-ignored, not built). Ported code carries pbrt-v4's Apache-2.0 notice and says which file it follows; README lists the licence. Other pbrt-v4 code still needs the owner's OK |
| D20 | The target is Cycles 5.3 (the installed Blender 5.3.1), not 5.2: references are re-rendered with 5.3 and 5.3's kernel changes are ported | Owner's decision, 11-Dec-26, after the dragon_50 and bathroom comparisons showed 5.3 differences: the Principled coat lost its energy compensation (+1.1% at coat roughness 0.67, +2.3% at 0.9 with the 5.2 port) and has OpenPBR's tint at angle; image-texture bump differs (open). The 5.2.3 references are kept outside the repo in `~/Developer/scenes/parhelion-refs-5.2.3`. Supersedes D17's version: code is ported from the Cycles 5.3 kernel bundled with Blender 5.3.1 |
| D21 | Approved by the owner 12-Dec-26: the Blender add-on drives a separate `parhelion` process (a render server), not a module inside Blender | A renderer bug or GPU fault cannot take Blender and unsaved work down with it; Blender 5.3 bundles no `Python.h`, so a Python module would be tied to headers from elsewhere; the server is the CLI binary, so the standalone app and the tests share it (D1); the add-on's Python (which imports `bpy`, so GPL) stays separate from the renderer. Cost: a small protocol and shared memory. In reserve if step 4's latency needs it: a C-ABI `libparhelion.dylib` called through `ctypes` (no headers; Blender turns library validation off) |
| D22 | Approved by the owner 12-Dec-26: `.blend` scenes reach the renderer through a direct binary export of the evaluated depsgraph, not glTF | The glTF exporter is slow on large scenes, flattens instances and has no curves or motion steps. Mesh, curve and instance arrays come out through `foreach_get` into numpy, written as raw arrays. Node graphs keep `export_scene.py`'s JSON. Used by the add-on and by `parhelion scene.blend`; glTF stays for glTF files and the glTF-based reference scenes |
| D23 | Approved by the owner 12-Dec-26: the add-on reads Cycles' own settings and shows Cycles' panels for the PARHELION engine, plus one panel of its own | The same `.blend` should render the same in both engines, which is what the comparisons rely on. Cycles' panels gain PARHELION in their `COMPAT_ENGINES` at register; settings PARHELION does not follow are reported, as `blend_warnings` are now |
| D24 | Proposed 12-Dec-26, for the owner: licences | The add-on's Python is GPL-3.0-or-later (Blender's rule for code that imports `bpy`), in its own directory. The repository has no LICENSE yet; the owner picks the renderer's. extensions.blender.org refuses bundled binaries without source, so the add-on is distributed outside it, or the source goes with it |

Third-party code in use: SDL3 (viewer only), system zlib, Apple frameworks,
and Cycles' sheen table (Apache-2.0, `scene/sheen_ltc_table.inc`, D14).
Open Image Denoise (M4) is not linked or bundled: it is loaded at run time
from the installed Blender (or `$PARHELION_OIDN`, or Homebrew), as the AgX LUT
is (D10). Still planned: Dear ImGui; cgltf, stb_image and tinyexr only if
the in-house readers fall short. Nothing else without a recorded reason.

---

## 3. Architecture

### 3.1 Layout

```
parhelion/
  kernel/      shared headers: integrator, BSDFs, lights, sampling (MSL + C++)
  device/      metal/ (GPU driver)   cpu/ (reference driver)
  scene/       scene graph, glTF import, BVH inputs, light tree build
  shader/      node graph, MSL code generator, pipeline cache
  film/        accumulation, passes, tone mapping, denoise
  app/         window, viewport, UI, CLI
  tests/       unit tests, reference images, benchmarks
  docs/
```

### 3.2 Shared kernel

MSL is a restricted C++ dialect: no recursion, no function pointers, no
virtual calls, and address-space qualifiers on pointers and references. The
kernel is written inside those limits, with a small macro layer for the
qualifiers and for buffer access, so the same headers build as MSL and as
ordinary C++.

The CPU build runs the kernel across threads with its own BVH. It exists for
correctness, not speed: step through a pixel in a debugger, run sanitizers,
and diff against the GPU image in tests.

### 3.3 Ray tracing

- One primitive acceleration structure per mesh, one instance acceleration
  structure for the scene. Instances carry transform, visibility mask and
  material offset.
- Refit for deforming meshes; rebuild the instance structure on transform
  changes. Compact static structures after build.
- Intersection function tables for alpha cutouts, and later for curves and
  motion blur.
- Opaque triangles take the fast path with no intersection function. The
  importer marks geometry opaque wherever the material allows it.
- Shadow rays use any-hit termination and their own, smaller payload.

### 3.4 Integrator

Two stages, sharing the kernel functions:

1. **Single kernel** (M0 to M2). One compute dispatch per sample: generate,
   trace, shade, sample lights, loop to max depth. Simple, and the reference
   for the next stage.
2. **Wavefront** (M3). Path state lives in structure-of-arrays buffers. Each
   bounce runs as separate kernels: intersect closest, shade surface,
   intersect shadow, accumulate. Between them, active paths are compacted
   and sorted by material so each shade dispatch runs coherent code.

Samples per dispatch adapt to measured frame time so the viewport and the
window server never stall behind a long compute pass.

### 3.4.1 Volumes (M4)

`kernel/volume.h`. Cycles' Principled Volume inside closed meshes:
homogeneous, or scaled by a dense density grid (trilinear, values at integer
index coordinates as in OpenVDB).

- **Volume stack.** Up to four media per path, two `uint`s. A ray enters or
  leaves a medium by crossing a volume-only boundary (no surface shader;
  instance mask `K_MASK_VOLUME`) or by refracting through a surface that has
  a volume. Overlapping media add up.
- **Distance sampling.** Weighted delta tracking against the sum of the
  media's majorants. Real and null collisions are chosen with spectral
  tracking's throughput-weighted probabilities, so coloured media need no
  hero wavelength. Emission is added at every tentative collision.
- **Scattering vertex.** Henyey–Greenstein phase function, with next-event
  estimation and MIS as at surfaces.
- **Shadow rays.** Shadow rays walk the volume-only and alpha boundaries with
  closest hits. Transmittance is exact in homogeneous media, ratio-tracked
  otherwise.
- **Bounce limits.** `--volume-bounces` (manifest `volume_bounces`) uses
  Cycles' semantics: 0 is single scattering. Volume scattering also counts
  as a bounce.
- **Stage B (heterogeneous media, in progress 11-Dec-26).** Port of
  Cycles 5.3's null-scattering integrator (`integrator/shade_volume.h`,
  D17), with pbrt-v4's majorant grid (D19) in place of Cycles' octree,
  whose builder is host code not in the bundled source:
  - *Majorant grid* per grid or graph medium over its objects' world
    bounds, up to 32 cells per axis, each cell storing the max and min of
    max-channel sigma_t (and emission, as Cycles' extrema). Grid media:
    exact, the max of the voxels whose trilinear support meets the cell,
    at most one cell per two voxels along the longest axis. Graph media: the lattice the global majorant already evaluates,
    dilated one point, times 1.5, at least 2% of the global majorant.
    Outside the grid, the global majorant. Overlapping media: the kernel
    finds each medium's cell from the position (no traversal state), the
    segment ends at the nearest cell face, majorants add up.
  - *Tracking* (`volume_integrate_heterogeneous`): weighted delta tracking
    with one scalar majorant per segment, the exponential's random number
    reused across segments, Cycles' majorant fix-up where sigma_t exceeds
    it, deterministic null events in absorption-only media, Russian
    roulette below throughput 0.05. Direct light as in stage A: one light
    per segment, equiangular or distance picked with probability 1/2 and
    weighted by the power heuristic over the null-scattering path pdfs
    (Miller et al. 2019); distant lights use distance sampling.
  - *Shadow rays* (`volume_transmittance`): Misso et al. 2022's debiased
    ray-marching estimator over majorant segments merged until their
    density range times length reaches one, in place of ratio tracking.
  - *Homogeneous graph media.* A volume graph whose closure inputs all
    fold to constants (`K_MATF_VOL_CONST`) takes the homogeneous path,
    evaluated once per segment, as Cycles does for shaders without
    `SD_HETEROGENEOUS_VOLUME`. Without this, 4 of `nodes_volumes`' 10
    media went through tracking and the scene's variance rose 1.7×.
  - Not in stage B: VSPG (Cycles guides camera rays' scatter probability
    from denoised passes), spectral majorants.
  - *Next (added 11-Dec-26, after Mitsuba 3's `volpathmis`):*
    per-wavelength null-scattering MIS (Miller et al. 2019, section 5):
    the channels' free-flight pdfs combined by MIS instead of one scalar
    majorant over the max channel, for media whose extinction differs
    strongly by colour (skin-like scattering, coloured smoke), where
    stage B wastes null collisions in the low channels. Mitsuba also
    picks a hero channel per path (`volpath`). Gate: lower variance on a
    chromatic-extinction probe, Cycles tests within noise.
  - *CPU checks* (half size, `--device cpu`). `volumes` and `cornell`
    are byte-identical to the stage A build. `volume_grid`: 0.32% block
    vs Cycles at 64 spp (stage A 0.34%). `volumes` forced through
    tracking (a scratch build), the only point-light check of
    equiangular sampling and Misso transmittance: at 1024 spp, 0.20% vs
    Cycles against 0.21% seed noise (unbiased); noise 1.3× the analytic
    path. `nodes_volumes`: no bias, variance 5.6 against stage A's 5.1
    (Cycles 1.5), within seed noise; most of it is a few fireflies in
    the Fournier-Forand and Mie boxes, as before. `production`: new vs
    old 1.0–1.3% block against 9.3% seed noise, same speed.
  - *Open: CPU cost on `volume_grid`* (measured on battery, so
    provisional). Stage B takes about 1.7x the time of stage A for 0.78x
    the variance, about 1.3x worse at equal time, though it makes 6x
    fewer density lookups. The time goes into the tracking loop's own
    bookkeeping and the majorant walk, plus a light-tree pick per
    segment (`vol_direct_setup`, as Cycles; about 10%). Done so far:
    neighbouring cells whose majorants are within 1.25x make one segment
    (`vol_majorant_segment`, as a node of Cycles' octree would), and the
    walk takes the scene by reference; images unchanged in mean and
    noise. The cell evaluated to find where a segment ends is kept for
    the next segment (`VolLook`): 29% fewer cell evaluations on
    `volume_grid`, 27% on `production`, 9% on `nodes_volumes` (counted
    on CPU, 8 spp), images identical to the bit. Tried and dropped:
    collapsing a medium whose cells are all within 1.25x to one bound;
    no test medium qualifies (empty regions sit at the 2% floor). Next,
    on mains power: time it again, on Metal too.
  - *Metal* (11-Dec-26, on battery). Full ctest: 128 of 132 passed. The
    megakernel and wavefront integrators no longer agree to the bit on
    heterogeneous media: the two kernels round a few operations
    differently, which flips tracking decisions (majorant cell, real or
    null collision) in about 1% of pixels (`volume_grid` at 16 spp:
    0.025% block). At 1024 spp both match Cycles within noise (block
    0.11% and 0.12% against seed noise 0.10%), and same-seed they differ
    by a fifth of the seed noise, so it is not bias. The
    `wavefront_volume_grid`, `_production` and `_nodes_volumes` tests
    now allow 0.05% mean and 0.1% block; the other scenes stay at
    1e-5. The fourth failure, `wavefront_lights_tree`, was lost GPU work
    (5.1), not stage B. Majorant cells for grids: at most one per two
    voxels along the longest axis.
- **Not supported.** The camera starting inside a medium; emission on grid
  volumes. Cycles emits over the grid's active voxels; PARHELION would emit
  over the whole boundary box.
- **Generator.** Both scenes come from `tools/make_reference_scenes.py`.
  - `volumes`: fog cube, absorbing glass, emissive smoke, milky glass,
    spot through the fog, 4 volume bounces.
  - `volume_grid`: a coarse 20×16×20 checkered `.vdb` written with Blender's
    `openvdb` module, plus the same values as raw float32 for PARHELION.

| Scene (4096 spp) | Block vs Cycles | PARHELION 16384 spp vs Cycles | PARHELION time | Cycles (GPU) |
|---|---|---|---|---|
| `volumes` | 0.23% | 0.12% | 62 s* | 203 s |
| `volume_grid` | 0.11% | 0.10% | 61 s* | 229 s |

\* Run while Cycles was rendering on the same GPU. These times are an upper
bound.

The checker's sharp steps match Cycles, so the voxel positions agree:
OpenVDB's index→world transform with values at integer index coordinates and
no half-voxel offset. Scenes without volumes keep their speed: specialised
kernels drop the code, e.g. `cornell` 96.7 and `material_grid` 257
Msamples/s.

### 3.5 Materials

- One uber-material first: the Principled BSDF as Blender 4.x defines it
  (diffuse, metallic, specular, transmission, coat, sheen, emission, thin
  film last).
- A node graph on the CPU side from M5 (D13; design in 3.10). Amended
  10-Dec-26 (D16): the graph first runs as bytecode in the shared kernel;
  the generated-MSL back end below is M5's last step, kept only if faster.
  As first planned, two evaluation back ends:
  - **Generated MSL**: each distinct graph becomes a function, constants
    folded, textures bound by index.
  - **Generic fallback**: the uber-material with baked parameters, used
    while a generated pipeline is still compiling.
- Pipelines compile asynchronously and are stored in a binary archive keyed
  by graph hash, so a second launch of the same scene compiles nothing.

Added in M4 (kernel/shading.h, kernel/bsdf.h, kernel/subsurface.h), each
with its own `K_FEAT_*` bit so scenes without it keep their speed:
- **Random-walk subsurface**, ported from Cycles 5.2: Random Walk and
  Random Walk (Skin), with radius, scale, anisotropy and IOR. Walk rays
  query only the entered object's own acceleration structure, like
  Cycles' local BVH query (docs/benchmarks.md).
- **Thin film** on dielectric, metal and glass (Cycles' Airy summation
  with the F82 metal mapped to n, k).
- **Anisotropy** on metal and dielectric specular, from the mesh tangent.
- **Sheen:** Cycles' microfiber model (Zeltner, Burley and Chiang 2022)
  through Cycles' fitted LTC table (D14). It replaced the Charlie model,
  which was 0.27% mean / 2.6% block from Cycles on `sheen`; now 0.0008% /
  0.03%.
- **Car-paint flakes** (PARHELION extension, manifest `parhelion_flakes`):
  Voronoi cells in object space; a cell below the density is a metal flake
  with its own normal, colour and roughness, under a coat that keeps the
  smooth normal. The lattice uses Blender's Z-up axes so that the same
  Voronoi node setup in Blender (`add_flakes` in the scene script) gives
  the same flakes, which is how `carpaint` is checked against Cycles.
- Christensen-Burley subsurface, thin-wall glass and diffuse roughness
  (Oren-Nayar) came in M5 step 4, for node graphs only (the glTF +
  manifest path has no fields for them). Not implemented: lights with a
  size.

### 3.6 Sampling and lights

- Next-event estimation with multiple importance sampling at every bounce.
- HDRI importance sampling (2D alias table or hierarchical warping).
- Area, point, spot and sun lights; emissive triangles as lights.
  Point, spot, sun and area lights with a size (M5 step 8): spheres and
  rectangles sampled by solid angle (cone, spherical rectangle), as
  Cycles; emissive triangles are still sampled by area (roadmap item 2).
- Light tree for many-light scenes (M4). Done as an option
  (`--light-tree`; scene/light_tree.cpp builds it, kernel/light_tree.h is
  Cycles' surface traversal; triangles are bounded by a sphere). Off by
  default: lights are picked by power. Measured on M4 Pro (2026-12-10):
  - cornell (one quad): 100 vs 53 Msamples/s; the cost scales with the
    number of traversals, and neither memory loads, inlining nor register
    pressure explained it.
  - many_lights (338 lights): 3.4x slower per sample. Lower error at equal
    samples (block 1.6% vs 4.6% at 64 spp), but at equal time power
    selection matches or beats it (RMSE vs 8192 spp: 0.060 vs 0.062 at
    ~8 s).
  Revisit when a scene shows a clear equal-time gain (lights spread over a
  large space, most of them far away or facing away).
- Blue-noise-scrambled Sobol sequence (done 11-Dec-26: Cycles' Blue-Noise
  Pure pattern, `kernel/sample_pattern.h`; `--sampler pcg` keeps the old
  generator); Russian roulette after a minimum depth; path-space clamping options matching Cycles' names.
- Adaptive sampling per pixel with a noise threshold (M4).
- *Environment-map MIS compensation* (added 11-Dec-26, after Mitsuba 3's
  `envmap`): Karlik et al. 2019, "MIS Compensation: Optimizing Sampling
  Techniques in Multiple Importance Sampling". The importance map used
  for light sampling has its mean subtracted (clamped at zero), so light
  samples go where the HDRI is brighter than average and BSDF samples,
  weighted by MIS, cover the rest. Cheap (a change to the map bake);
  needs the same map in the MIS weight of BSDF hits on the environment.
  Gate: lower error at equal time on the HDRI scenes, Cycles tests within
  noise.
- *ReSTIR* (added 11-Dec-26, after Falcor). Resampled importance sampling
  with reuse across pixels and frames:
  1. ReSTIR DI (Bitterli et al. 2020): at the camera hit, M candidate
     lights (from the light tree or power) resampled into a reservoir,
     reused from neighbours (spatial) and the previous frame (temporal,
     viewer only), with the visibility-aware bias correction of the
     paper (or unbiased with its MIS weights, at more cost). Replaces
     NEE at the first hit when on; later hits keep NEE.
  2. ReSTIR PT (Lin et al. 2022, "Generalized Resampled Importance
     Sampling"): whole paths reused through shift mappings (random
     replay, reconnection), for indirect light.
  Implemented from the papers. Falcor (BSD-3) has ReSTIR PT
  (`USE_RESTIRPT`); NVIDIA's RTXDI SDK has its own licence. Gate: lower
  equal-time error on `many_lights` and `lights_sized`; in final renders
  (no temporal reuse) the spatial passes cost a frame-wide barrier, so it
  must beat the light tree at equal time to be on by default. Cycles has
  no equivalent.

### 3.7 Memory

Unified memory is treated as a design input, not a detail:

- Scene buffers are shared-storage and written once by the importer in
  their final GPU layout. No second host copy.
- Textures are block-compressed (ASTC or BC7) at import, with mipmaps.
  Float HDRIs stay uncompressed.
- Path state is packed (16-bit normals, half-float throughput where the
  error is measured and acceptable).
- A memory report in the UI: geometry, acceleration structures, textures,
  path state.

### 3.8 Film, display, denoise

- Accumulate in 32-bit float. Passes (M4, kernel/passes.h, `--passes`):
  Depth, Position, Normal, Denoising Albedo and Denoising Normal, named as
  in Cycles and checked against Cycles' own passes on `textures`
  (`passes_textures`). Denoising Albedo differs slightly on textured metal;
  it only guides the denoiser.
- Display through the `CAMetalLayer` in extended dynamic range, AgX by
  default, Standard and Khronos PBR Neutral as options.
- Final frames: Open Image Denoise on its Metal device, fed albedo and
  normal passes.
- Viewport: Open Image Denoise at a reduced rate first; MetalFX denoising
  evaluated in M4 (section 8).
- Done in M4 (film/denoise.h): `--denoiser oidn[:path] | metalfx |
  plugin:lib.dylib | cmd:command`, plus `parhelion-denoise` for existing EXRs.
  OIDN is loaded at run time (no download, nothing bundled): $PARHELION_OIDN,
  else the installed Blender's libOpenImageDenoise (2.5 in Blender 5.2),
  else Homebrew. Albedo and normal are prefiltered as Cycles' "Accurate"
  does. Plugins use the C ABI in film/parhelion_denoise.h.
  Cornell box, RMSE against Cycles:

  | Input | Noisy | OIDN | MetalFX |
  |---|---|---|---|
  | 16 spp | 0.045 | 0.029 | 0.145 |
  | 256 spp | 0.011 | 0.010 | 0.133 |

  On `textures` at 32 spp, OIDN takes RMSE from 0.084 to 0.023. MetalFX
  run once with no history is blotchy and darkens the ceiling light by
  20-30%, so it is for previews only. Tried without improvement:
  - view-space normals;
  - other roughness and albedo inputs;
  - auto exposure;
  - a reversible tone map.
- Output: EXR (multi-layer) and PNG.

### 3.9 Scene input

glTF 2.0 with the PBR extensions that map onto the Principled BSDF
(transmission, clearcoat, sheen, IOR, specular, emissive strength, volume
as thin-walled only), `KHR_lights_punctual`, cameras, and an HDRI given on
the command line. Participating media come from the manifest's
`material_records[...].parhelion_volume` (Principled Volume inputs, optional
raw density grid with its world→index transform), since glTF has none. Blender exports all of these, which keeps the comparison
loop short.


### 3.10 Node graphs (M5)

**Input.** A Blender-side exporter (`tools/export_scene.py`, run in
headless Blender; the M6 add-on reuses it) writes the glTF geometry as
now, plus a node graph per material, for the world and for volumes, in
the manifest:

```
"graph": {
  "nodes": [{"id": 3, "type": "ShaderNodeTexNoise",
             "props": {"noise_dimensions": "3D", "normalize": true},
             "inputs": {"Scale": 5.0, "Detail": 2.0}}],
  "links": [[3, "Fac", 7, "Base Color"]],
  "output": 9
}
```

Node types and socket names are Blender's own identifiers. Groups are
flattened, reroutes and frames removed, and muted nodes replaced by their
internal links on export. Images keep their file, colour space,
interpolation, extension and projection. Meshes keep every UV map and
colour attribute the graph names (glTF carries `TEXCOORD_n` and
`COLOR_n`; if Blender's exporter drops any, the exporter writes them
beside the glTF). Materials without a graph, and glTF files from other
tools, keep today's Principled path.

**Compiler (CPU).** Graph → validated DAG → constant folding and dead-node
removal (Cycles' `ShaderGraph` simplifications, re-implemented) →
bytecode: a flat `uint` array per shader with a float stack, like Cycles'
SVM. A graph that is one Principled BSDF with image textures compiles to
the existing fixed Principled setup, so the M4 scenes do not change.

**Kernel.**
- `kernel/svm/`: the interpreter and one header per node group, ported
  from Cycles 5.2 (D17). Function constants list the groups a scene uses,
  so unused nodes compile out (`K_FEAT_*`, as now).
- Closures go into a list (`ClosureList`, a `Closure` array of
  `K_MAX_CLOSURES`) beside the fixed Principled lobes, which stay: moving
  them into the list cost 11 to 43% (step 2). The list is picked after
  the fixed lobes, with the same one-sample MIS code, and compiles out
  without `K_FEAT_CLOSURE_LIST`. Gate: the M4 scenes keep their images
  within noise, and no scene gets more than 3% slower.
- Bump needs position differentials (Cycles evaluates the height input at
  dP-offset points); ray differentials are added for this and for texture
  filtering.
- AO, Bevel and Raycast nodes trace rays from inside shading; they run in
  the shade kernel with the same intersector as shadow rays.

**Nodes, in build order.** Each step ends with its probe scene matching
Cycles and the full test suite passing.

| Step | Nodes | Probe scene |
|---|---|---|
| 1 | Exporter, graph JSON, loader; Principled-only graphs to the fixed path | All reference scenes re-exported with graphs: images unchanged |
| 2 | Closure list in the kernel; Principled through it (`--closure-list`) | M4 scenes: images within noise, speed within 3% |
| 3 | Interpreter and compiler; Value, RGB, Math, Vector Math, Mix (float, vector, colour), Clamp, Map Range, Separate/Combine (XYZ, colour), Convert, Texture Coordinate, Geometry, Attribute, UV Map, Color Attribute, Object Info, Image Texture, Environment Texture, Mapping, Normal Map, Normal, Tangent, RGB to BW (Geometry's Pointiness and Random Per Island move to step 6) | `nodes_inputs`: emission quads showing each output |
| 4 | Diffuse, Glossy, Glass, Refraction, Metallic, Translucent, Transparent, Emission, Background, Holdout, Toon, Sheen, Subsurface Scattering, Ray Portal BSDFs; Mix and Add Shader; Principled diffuse roughness (Oren-Nayar), thin-wall glass and Christensen-Burley subsurface | `nodes_closures`: HDRI-lit sphere grid, as `material_grid` |
| 5 | Noise, Voronoi, Wave, Magic, Gabor, Brick, Checker, Gradient, White Noise textures, Radial Tiling; Color Ramp, RGB/Vector/Float Curves, Hue/Saturation/Value, Gamma, Brightness/Contrast, Invert, Blackbody, Wavelength, Vector Rotate, Vector Transform | `nodes_textures`: emission quads, then the same textures driving BSDF inputs |
| 6 | Light Path, Fresnel, Layer Weight, Bump, Ambient Occlusion, Bevel, Wireframe, Raycast, Camera Data, Scene Time; AOV Output | `nodes_context`: inputs that depend on the path or on nearby geometry |
| 7 | World graphs (Background, Sky, Environment); volume graphs: Volume Absorption, Volume Scatter (Henyey-Greenstein, Rayleigh, Draine, Fournier-Forand, Mie), Volume Coefficients, Principled Volume with textured density, blackbody emission from grids | `nodes_world`, `nodes_volumes` |
| 8 | Sized lights: point and spot radius, sun angle, area lights (rectangle, disk, ellipse) with spread; IES Texture; light node trees (emission strength and colour) | `lights_sized` |
| 8b | Sky Texture, Multiple Scattering (Blender's default sky; see Risks): Cycles' own sky table and sun disc, baked by the exporter; a fitted approximation without a bake | `nodes_sky_ms`: four Multiple Scattering skies and spheres lit by one |
| 9 | MSL generator: each distinct graph as a function, compiled in the background, cached in a binary archive; kept only if faster than the interpreter (H1) | `production_nodes`: a node-heavy still, also the speed test |

**Checks.** Probe scenes come from `tools/make_reference_scenes.py`.
Value nodes are tested through an Emission shader on camera-facing quads
under the Standard view, so the image is the node output and only
anti-aliasing noise remains: mean 0.1%, block 0.5%. Closures are tested
like `material_grid`. Every probe runs on CPU and Metal, megakernel and
wavefront, as the M4 scenes do.

**Not in M5.** True displacement (needs subdivision; Bump works),
Point Density, Particle Info and Hair Info (M6 with hair), OSL
(non-goal), light linking.

**Risks.**
- The Sky texture's Single and Multiple Scattering models are precomputed
  on the CPU by Blender's `intern/sky`, which Blender does not bundle.
  Options: re-implement the published model, or download Blender's source
  (needs the owner's permission, D11). Preetham and Hosek-Wilkie need
  Hosek's dataset, which has the same problem.
  **Decided 11-Dec-26 (owner): re-implement from the papers, no download.**
  Single Scattering: Nishita et al. 1993 (Rayleigh and Mie single
  scattering with ozone), precomputed into the same kind of sky texture on
  the CPU at load; Multiple Scattering: the published multiple-scattering
  extension; Preetham: Preetham et al. 1999's analytic formulas (Cycles'
  kernel part, `svm/sky.h`, is bundled). Each must match Cycles on a probe
  scene; atmosphere constants and integration steps are found by matching
  Cycles' renders. Hosek-Wilkie needs the paper's fitted dataset: still
  needs the owner's permission to download, so it stays unsupported until
  then.
  **Hosek-Wilkie done 12-Dec-26** (owner: port it from Blender's
  repository): see 3.14, Classroom.
  **Multiple Scattering, 11-Dec-26 (owner):** it is not a paper's model.
  Blender's is based on F. Garcia Linan's blog post "Real-time spectral
  rendering of the atmospheric medium" (https://fgarlin.com/blog/spectral-sky/);
  the owner allowed the post's text only (no ShaderToy or other code, no
  Blender source) and fitting the rest. The post covers only its spectral
  method (four fitted wavelengths and weights, CIE 1931, on top of
  Hillaire's EGSR 2020 and Bruneton's frameworks), so after the sky step's
  probes the owner moved it to step 8b. What the probes found (sky step
  record, M5 below): the same 512 x 256 sky texture and kernel lookup as
  Single Scattering, mirrored about the sun; at low air density the sky is
  Rayleigh single scattering at about Bruneton's coefficient
  (1.24062e-6 / lambda^4, lambda in um; 1.09-1.18 times ours per XYZ
  channel) plus a nearly isotropic blue term that stays at low density and
  grows with sun elevation, best matched by Hillaire's multiple-scattering
  term psi_ms with a fixed ground albedo near 0.3 (the node's Ground Albedo
  has no effect); aerosols are a different model from Single Scattering
  (wavelength-dependent, a much flatter phase, another height profile).
  Best fit so far: 0.5% rms on air-only skies with constants refitted per
  sun elevation, about 7% with one set of constants: the structure is not
  yet right. An exact match may take a day or more of probing; a fitted
  approximation would land around 1-5% with a looser test threshold.
  **Step 8b, 11-Dec-26 (owner): ship a fitted approximation** (5-10%
  against Cycles, sunsets below the horizon left out); the owner also
  allowed reading Hillaire's EGSR 2020 paper, the Blender manual's Sky
  Texture page and A. Pavanello's blog post. Done; see the step 8b record
  (M5 below).
  **Bake from Cycles, 12-Dec-26 (owner):** the exporter renders Cycles'
  own sky table and sun disc for each Multiple Scattering node (headless
  Blender already runs for every export), so the sky matches Cycles
  exactly; the fitted model stays as the fallback. See the step 8b
  update (M5 below).
- Noise, Voronoi and Gabor must match Cycles' hash and gradient tables
  exactly, or patterns differ entirely rather than by noise. The ports
  follow the kernel code line by line, and the probe scenes catch any
  difference.
- The closure list may cost registers in the shade kernel. Mitigation:
  the list size is per scene, and Principled-only scenes keep the fixed
  path if the list is slower.

### 3.11 Caustics (MC)

Requested 10-Dec-26: PARHELION is to serve as an external Blender renderer
on macOS, and more realistic caustics than Cycles' are one reason to
use it. Order:

1. **Cycles' biased controls** (ported from Blender 5.2's bundled Cycles,
   D17). *Filter Glossy*: the path keeps `min_ray_pdf`, the smallest
   BSDF or phase pdf so far (transparent pass-throughs excluded); at each
   hit with `blur_pdf = min_ray_pdf / blur_glossy < 1`, every microfacet
   lobe's alpha becomes `max(alpha, sqrt(1 - blur_pdf) / 2)` after setup,
   without recomputing its energy terms (Cycles' `bsdf_blur`).
   *Clamping*: each contribution is scaled so the sum of its RGB
   magnitudes is at most `sample_clamp_direct` (light reaching the first
   hit) or `sample_clamp_indirect` (later). *Caustics toggles*: when the
   ray arrived by a diffuse bounce, Reflective Caustics off drops the
   coat, metal and specular lobes and Refractive Caustics off drops
   glass refraction, with the layering weights unchanged. Manifest keys
   `blur_glossy`, `sample_clamp_direct`, `sample_clamp_indirect`,
   `caustics_reflective`, `caustics_refractive`; CLI flags of the same
   names. All default to off (the reference scenes keep their images).
2. **MNEE** (Cycles' manifold next-event estimation, `kernel/integrator/
   mnee.h`): sharp shadow caustics through refractive casters onto
   receivers, with Cycles' object and light flags.
3. **Opt-in integrators** after pbrt-v4: bidirectional path tracing and
   stochastic progressive photon mapping (`--integrator bdpt|sppm`).
   Porting pbrt-v4 code (Apache-2.0) needs the user's go-ahead and an
   attribution notice; implementing from the published algorithms does
   not. LuxCore's caustic cache and Mitsuba's specular manifold sampling
   are later candidates.
   *References studied 11-Dec-26:* appleseed's SPPM (MIT,
   `src/appleseed/renderer/kernel/lighting/sppm/`) traces photons per
   pass into a photon map looked up at importons (camera-path visible
   points), a layout that suits a GPU pass structure; Tungsten (zlib)
   has photon mapping, progressive photon mapping, BDPT and three
   Metropolis variants (Kelemen primary-sample MLT, multiplexed MLT,
   reversible-jump MLT) in `src/core/integrators/`. MLT is a candidate
   after BDPT (it needs BDPT's strategies for multiplexed MLT); on the
   GPU, primary-sample MLT with many independent chains is the usual
   form. Porting either needs the owner's go-ahead and attribution.
   *BDPT's MIS weights* (added 11-Dec-26, owner): the recursive form of
   Georgiev's "Implementing Vertex Connection and Merging" (2012
   technical report; also SmallVCM). Each subpath vertex carries two
   running sums (dVC, dVCM) updated at every bounce from the pdfs of that
   bounce, so each connection's balance-heuristic weight over all (s, t)
   strategies comes from its two end vertices alone. No stored paths and
   no walk back along them: fixed per-vertex state, which suits the
   wavefront kernels and also gives SPPM's merging weights (the
   "M" terms) if both share the subpaths. Seen in SORT
   (`src/integrator/bidirpath.cpp`, GPL-3.0: the design only, no code);
   implemented from the report. Unlike SORT's, ours must cover media
   (the null-scattering pdfs of 3.4.1 in the sums) and subsurface.
4. **Tungsten's integrators** (added 12-Dec-26, owner), opt-in like
   step 3, from Tungsten's `src/core/integrators/` (Bitterli; zlib
   licence to be confirmed before any download, which needs the
   owner's permission; porting its code needs attribution, otherwise
   implemented from the papers). Each one is one `--integrator` value
   and a Blender setting, compiled out when unused:
   | Integrator | What it adds | Source |
   |---|---|---|
   | Light tracer (`light`) | Paths from the lights connected to the camera: caustics seen directly, the BDPT strategy t = 1 alone | Veach 1997 |
   | Progressive photon mapping (`ppm`) | Hachisuka's original PPM (fixed visible points, shrinking radii), next to step 3's SPPM | Hachisuka, Ogaki and Jensen 2008 |
   | Volumetric photon mapping: points, beams, planes (`photon`) | Photon points, beams (1D) and planes (2D) for media, with the point, beam and plane estimators: volume caustics and light shafts Cycles cannot converge | Jarosz et al. 2011 (beams); Bitterli and Jarosz 2017, "Beyond Points and Beams" (planes) |
   | Primary-sample MLT (`pssmlt`) | Kelemen's Metropolis over the path tracer's or BDPT's random numbers: many independent chains on the GPU, normalised by a BDPT estimate of the image's brightness | Kelemen et al. 2002 |
   | Multiplexed MLT (`mmlt`) | PSSMLT whose state also chooses the BDPT (s, t) strategy, so it mutates towards the strategy that carries a path | Hachisuka, Kaplanyan and Dachsbacher 2014 |
   | Reversible-jump MLT (`rjmlt`) | MMLT with jumps between strategies that keep the path (inverse mapping), so a chain no longer loses its path when it changes strategy | Bitterli et al. 2017 |
   Order: the light tracer and PPM with step 3 (they share its light
   subpaths and photon pass); the MLT family after BDPT, PSSMLT first;
   photon beams and planes after the volume work they need. Done
   when: each converges to the path tracer's image (on its own, without
   Filter Glossy or clamping) on the caustic, volume-caustic and
   indirect-lit scenes, and an equal-time comparison against the path
   tracer and BDPT says where it wins.

---

### 3.12 Cycles parity on Metal (MP)

Requested 10-Dec-26: every Cycles feature a Blender user can switch on
should render in PARHELION too, done the Metal way. M5 covers the nodes,
sized lights and IES; M6 covers the add-on, hair and motion blur; MC and
PG cover caustics and path guiding. This milestone is the rest. Each item
matches Cycles on a probe scene, as everything else does.

| Step | Feature | Cycles behaviour to match | Metal approach |
|---|---|---|---|
| 1 | Depth of field | Thin lens: aperture size or f-stop, focus distance or object, blades and rotation, aperture ratio | Lens sample in `path_init` from two sampler dimensions (after the Sobol sampler, which fixes the dimension layout) |
| 1 | Orthographic and panoramic cameras | Orthographic scale; equirectangular, equiangular, equidistant and equisolid fisheye, mirror ball, central cylindrical; sensor fit, shift, clipping | Per-pixel ray generation in `path_init` |
| 1 | Pixel filters | Box, Gaussian, Blackman-Harris (default 1.5 px) by importance sampling | Cycles' filter table; roadmap item 3 |
| 1 | More camera models (added 11-Dec-26) | Fisheye lens polynomial; stereoscopy and multiview (left/right, spherical stereo with pole merge); render region (border) and crop | Per-pixel ray generation in `path_init`; one render per view; the region as a pixel rectangle of the film |
| 2 | Light-path limits | Per-type bounces (diffuse, glossy, transmission, transparent, volume), min light bounces, light threshold, transparent shadows | Counters in the path state (bits in `tp_info.w`) |
| 2 | Per-object visibility | Ray visibility (camera, diffuse, glossy, transmission, volume scatter, shadow), holdout, shadow terminator offsets | Metal instance masks (8 bits) for ray types; holdout in film alpha |
| 2 | Film transparency | Transparent background and transparent glass, alpha output | Alpha channel in the film; the background miss writes alpha |
| 2 | Shadow catcher | Split path at the catcher, shadow catcher pass and its compositing | A second path state for the catcher split, as Cycles does |
| 2 | Per-light and per-material settings (added 11-Dec-26) | Light: cast shadow, multiple importance on/off, max bounces. Material: emission sampling (Auto, Front, Back, Both, None), displacement method (Bump only, Displacement only, both), volume interpolation (Linear, Cubic) | Light and material flags in the packed scene; emission sampling decides which mesh lights enter the light list and their sides |
| 2 | Sampling and scene controls (added 11-Dec-26) | Time limit; Fast GI approximation (AO bounces, Replace or Add); Simplify (max subdivision, texture size limit, camera and distance culling) | Time limit in the render loop; Fast GI as an AO lookup after N bounces in `path_shade`; Simplify applied by the exporter, culling at load |
| 2 | Image textures (added 11-Dec-26) | UDIM tiles; image sequences and movie textures (frame offset, cyclic) | UDIM: one texture per tile and a tile lookup from UV; sequences: the exporter writes the frame's image (movies decoded through Blender) |
| 3 | Render passes | Diffuse, glossy, transmission and volume direct/indirect/colour, emission, environment, AO, mist, object and material index, UV, vector, sample count | Pass slots per light-path category, accumulated in the wavefront; compiled out when unused (`K_FEAT_PASSES`) |
| 3 | AOVs, light groups, Cryptomatte | AOV Output node, light groups, Cryptomatte object/material/asset (ranks) | AOV and light-group slots; Cryptomatte as per-pixel ID coverage with top-N merge |
| 3 | View layers (added 11-Dec-26) | Indirect Only and Holdout collections, material and world overrides, per-layer samples and passes | Indirect Only and holdout through instance masks and film alpha; overrides and samples applied by the exporter per layer |
| 3 | Colour management (added 11-Dec-26) | Filmic, False Color, Looks, white balance, curves; HDR and wide-gamut displays (Rec.2100 PQ/HLG, Display P3) | View transforms as 3D LUTs baked from Blender's OCIO config by the exporter (as the AgX LUT); EDR output for HDR displays |
| 4 | Light and shadow linking | Receiver and blocker collections per light | Per-light receiver bitmasks; blockers through instance masks when few sets, else an intersection function |
| 4 | Portals | Area lights marked as portals sample the environment through them | Portal sampling in the environment light |
| 5 | OpenVDB volumes | Volume objects from `.vdb`, density, temperature, colour, flame grids | Sparse bricks (8^3 leaves, as NanoVDB) written by the exporter through Blender's `openvdb` module; the majorant grid (roadmap 6) built from the bricks; NanoVDB itself needs the owner's permission (D11) |
| 5 | Volume Info node and world volumes (added 11-Dec-26) | Volume Info (Color, Density, Flame, Temperature of volume objects); a volume shader on the world (global fog, camera inside it) | Volume Info reads the object's grids through the SVM; a world medium on every path's volume stack, which needs the camera inside a medium (3.4.1) |
| 5 | Curves Info, Point Info, instancer attributes (added 11-Dec-26) | Curves Info (intercept, length, thickness, tangent, random), Point Info (position, radius, random; done 15-Dec-26 with point clouds); Attribute node's Instancer and View Layer types | With hair (M6) and point clouds; instancer attributes stored per instance, view-layer attributes as constants from the exporter |
| 5 | Point clouds (done 15-Dec-26) | Spheres per point, radius attribute | Bounding-box primitives with a sphere intersection function. Done: K_MESH_POINTS meshes (xyz centre, w radius; one "triangle" (i, i, i) per point), a bounding-box BLAS per cloud (Cycles' build_BLAS_pointcloud); with K_FEAT2_POINTS the kernel traces with Metal intersection queries and tests each box's sphere (Cycles' point_intersect_test: the front only; a ray skips the point it leaves). CPU: world-space spheres beside the curve segments (built-in BVH and Embree). Point Info (Position, Radius, Random = hash_uint2_to_float(i, 0)), point attributes, first material slot for every point (as Cycles), radius 0.01 without the attribute. Test blend_points (Geometry Nodes points with Point Info, random radii and a stored attribute, glass points): 0.30%, as much as two Parhelion renders differ. Motion blur (done 15-Dec-26): Metal's intersection queries take no motion tags, so the motion library links Cycles' way, an intersection function (kernel.metal k_isect_point, as __intersection__point) into each tracing pipeline, with an intersection function table per pipeline bound at buffer 14 (kernel `accel` carries it: K_ACCEL_PARAM / K_ACCEL_INIT). Test blend_motion_points (sliding, spinning and still clouds): 0.10%. Not yet: deformation and velocity motion of point clouds (sampled per step; warned only when the points move), Gaussian splats (warned, drawn as spheres) |
| 5 | Gaussian splats (added 11-Dec-26) | Point clouds of type `GAUSSIAN_SPLAT` (Blender 5.3; glTF `KHR_gaussian_splatting` import): per-splat rotation, scale, opacity and spherical-harmonic radiance, read through the Attribute node; motion blur | Port of Cycles 5.3's splat code (D17): `gsplat_intersect.h` (3DGRT 2024, Sun et al. 2025), `motion_gsplat.h`, `types_spherical_harmonics.h`; built on the point-cloud primitives and compiled out when unused (Cycles' `KERNEL_FEATURE_GSPLATS`); the exporter passes the splat attributes through |
| 5 | True displacement and adaptive subdivision (done 15-Dec-26) | Displacement node, dicing rate in pixels | Subdivision and dicing on the CPU at load, displacement evaluated by the SVM in a compute pass, then the acceleration structure. Adaptive subdivision done: subd/subd.cpp ports Cycles' scene/mesh_subdivision.cpp, subd/ (DiagSplit, EdgeDice, OsdPatch, attribute interpolation) and Camera::world_to_raster_size onto OpenSubdiv 3.8 (Homebrew; CMake option PARHELION_OPENSUBDIV). The exporter (export.py adaptive_subsurf) sends the cage, read by setting the evaluated object's last Subdivision Surface to level 0 for one to_mesh (Blender applies its deferred subdivision to every Python accessor), with face sizes, smooth flags, edge and vertex creases (Use Creases), scheme, boundary and UV smoothing, the dicing rate (pixel or object space, Max Subdivisions) and the dicing camera (index `dicing`, at the size rendered); blend_data.cpp dices at load (UV maps smooth face-varying, Generated smooth, other point attributes linear). Without OpenSubdiv (`parhelion --features`; PARHELION_OPENSUBDIV for the exporter), the exporter uses Blender's subdivision at one level that brings the longest cage edge to the dicing rate, warned. Tests blend_subdivision_adaptive (Suzanne with a UV checker, a creased cube with Generated, a Simple-subdivided cylinder with n-gon caps): 0.11%; blend_subdivision_adaptive_no_opensubdiv passes too. True displacement done: scene/displace.cpp ports Cycles' GeometryManager::displace (mesh_displace.cpp) and kernel_displace_evaluate. The compiler makes the Displacement output a program of its own (Cycles' SHADER_TYPE_DISPLACEMENT; Displacement Only drops the bump from displacement, Displacement and Bump keeps it between K_SVM_ENTER_BUMP_EVAL and K_SVM_LEAVE_BUMP_EVAL on the undisplaced position and normal, Cycles' NODE_ENTER_BUMP_EVAL). After the materials are compiled (load_cli_scene), the scene is packed up to its instances (pack_scene shading_only) and the kernel's interpreter runs each program on the host, once per Cycles vertex (Mesh::source_vertex: the weld splits Blender vertices), at its first corner of a displaced triangle, smooth shading forced, on the mesh's first instance; offsets go to object space, motion steps too. Normals as Cycles: corner normals (export.py face_smooth for the Corner domain) get the vertex normals' change, flat faces the face normal; vertex normals become the face average for Displacement Only; vertices split where corners now differ. Generated coordinates and the automatic texture space stay undisplaced. Test blend_displacement (a diced plane with Wave in object space, a sphere with Noise in world space, Suzanne with Auto Smooth and Displacement and Bump): 0.14%. Deviations, warned or noted: Cycles evaluates on its device (here the host, the same kernel code); tangents are made again per vertex (Lengyel), not MikkTSpace; the bump's filter width under Displacement and Bump is the ray's, not the undisplaced position's differentials; motion-step normals take the centre's change. The viewport dices for the 3D view (17-Dec-26, Cycles' sync_view): export.py view_dicing_record takes the view's matrix and window (camera-view zoom and offset included) at the region's full size, or the scene's Dicing Camera at that size, marked `view` so blend_data.cpp keeps its size over the render size; it applies at each viewport export (as Cycles, which dices again only when geometry syncs again, not while the view moves), and a change of preview dicing rate, Max Subdivisions, Dicing Camera or Offscreen Dicing Scale exports again. Checked: a view built from the camera gives the camera's record (perspective and orthographic with lens shift, 1e-7) and the same dicing; twice the region size dices finer (Suzanne scene 5160 to 9510 triangles). Not yet: deformation motion of adaptive meshes (warned; object motion is followed) |
| 6 | Baking | Combined, diffuse, glossy, normal and other bake types to images | Rays from texel positions; later, only if the add-on needs it |

DOF comes first, right after the Sobol sampler (both change camera
sampling). The other steps follow M5.

Rows marked "added 11-Dec-26" are the Cycles features the plan had not
listed (owner's request, 11-Dec-26). Rolling shutter goes with motion blur
in M6. Freestyle lines and the compositor run in Blender after the render,
so the M6 add-on gets them on PARHELION's output without work here.

**Step 1, depth of field: done 11-Dec-26.** Cycles' thin lens in
`path_init` (disk or polygon aperture, rotation, ratio), its lens values
in the camera's spare `w` components, set from the manifest's `dof_*` keys
(written by `tools/make_reference_scenes.py camera_dof`, which also serves
`parhelion scene.blend`) or `--aperture`, `--focus-distance`, `--blades`,
`--blade-rotation`, `--aperture-ratio`. Aperture radius = focal length /
(2 f-stop); focus object = distance along the view axis. Probes `dof`
(round, f/0.2) and `dof_blades` (5 blades, ratio 1.6, focus object) match
Cycles (block 0.15%), also through the `.blend` wrapper
(`blend_dof_blades`).

### 3.13 Materials beyond Cycles (MB)

Requested 11-Dec-26 (owner), after studying SORT: BSDFs Cycles does not
have. None is a Blender node, so Cycles cannot be the reference: each is
checked against its paper or a reference implementation, plus the
generic BSDF tests (white furnace, reciprocity, a chi-square test that
sampling matches evaluation). In Blender they appear as PARHELION shader
nodes from the M6 add-on (Cycles renders them as a fallback Principled);
in manifests as a material type. They go in the closure list
(`K_FEAT_*` per type, compiled out when unused).

| BSDF | What it is | Data and sources | Kernel |
|---|---|---|---|
| Ashikhmin-Shirley | Anisotropic Phong-like specular (exponents nu, nv) over a diffuse base whose energy follows the specular Fresnel; Ashikhmin and Shirley 2000, "An Anisotropic Phong BRDF Model" | Analytic; from the paper | Closed-form evaluation and half-vector sampling |
| DreamWorks fabric | DreamWorks' cloth specular around the fibre (thread) direction, with its sheen-like retro-reflection; Deshmukh, Xie and Tabellion, "Physically Based Shading at DreamWorks Animation" (SIGGRAPH 2017 course) | Analytic; from the course notes. MoonRay (Apache-2.0) has the production code: porting it needs the owner's go-ahead and attribution | Fibre direction from tangent or a thread-direction input |
| MERL measured | The 100 isotropic BRDFs Matusik et al. measured (2003), tabulated over half and difference angles | The MERL database (research licence) or the RGL database (Dupuy and Jakob 2018, adaptive parameterisation, with sampling built in): either download needs the owner's permission | Tables in half precision in a texture array (MERL: about 9 MB each); sampling by the RGL warp, or by a tabulated CDF for MERL |
| Fourier tabulated | Layered BSDFs as Fourier series in azimuth for each pair of elevations; Jakob et al. 2014, "A Comprehensive Framework for Rendering Layered Materials" | `.bsdf` files from layerlab or pbrt-v3's scenes: downloading either needs the owner's permission; our own generator from the paper does not | Coefficient tables in a buffer; evaluation and sampling as in the paper (Catmull-Rom over elevations, Fourier CDF in azimuth) |
| Position-free layered BSDF (added 11-Dec-26, after Falcor) | Any BSDF over any other with a scattering medium between them, evaluated by a stochastic random walk between the layers; Guo, Hasan and Zhao 2018, "Position-Free Monte Carlo Simulation for Arbitrary Layered BSDFs" | Analytic layers; from the paper. Falcor's `LayeredBSDF.slang` (BSD-3) is a reference (its sample pdf is approximate) | Unbiased but stochastic eval and pdf: MIS needs the paper's pdf estimate; a cap on walk depth (Falcor: 64) |

Order: the two analytic models first (no data), then RGL/MERL and
Fourier once data sources are approved. Not scheduled against M6 or MP;
the owner sets when.

### 3.14 Blender add-on, hair, instancing, motion blur (M6)

Planned 12-Dec-26 at the owner's request, after M5 (H1 still waits for
timings). M6 brings PARHELION into Blender as a render engine, then adds
the three features Blender scenes need that the standalone path lacked:
hair, nested instances and motion blur. The owner approved D21 to D23
on 12-Dec-26; D24 (licences) is open.

What exists: `parhelion scene.blend` runs `tools/blend_to_parhelion.py` in
headless Blender, which writes glTF geometry (Blender's glTF exporter)
and a manifest with node graphs, and the `blend_` tests cover it. The
pipeline cache (roadmap item 5), which the roadmap wanted before the
add-on, is done: a scene's kernels load from their archive in
milliseconds. The SDK on this Mac has everything the later steps use:
round and flat curves (Catmull-Rom, B-spline), motion triangles, curves
and instances with component (quaternion) transforms, and multi-level
instancing (`MTLIntersectionFunctionSignatureMaxLevels`). Cycles 5.3's
bundled kernel has the code to port: `bsdf_hair.h`,
`bsdf_principled_hair_chiang.h`, `bsdf_principled_hair_huang.h`,
`geom/curve_intersect.h`, `geom/motion_*.h`, `camera/camera.h` (rolling
shutter).

| Step | What | Check |
|---|---|---|
| 1 | Direct export (D22): a Python package `blender/parhelion/` whose exporter reads the evaluated depsgraph: meshes (loop triangles, corner normals, UV maps, colour and generic attributes the graphs read, tangents), instances from `object_instances` (flattened, as now), lights, camera, world, volumes and node graphs (`export_scene.py`). Raw arrays plus a JSON index, read by a new loader. `parhelion scene.blend` switches to it | Every `blend_` scene and the `.blend`-based reference scenes give the same image as through glTF (geometry identical, else within noise); export time against the glTF route on `bathroom` and `dragon_50` |
| 2 | Render server (D21): `parhelion --serve` on a Unix socket. Commands: load a scene, apply updates, render N samples, cancel, read passes, quit. The film lives in a shared-memory file the client maps | A Python test client renders the CLI's image exactly; a killed server is noticed and restarted; a cancel stops within one dispatch |
| 3 | Add-on, final render: a Blender extension (`blender_manifest.toml`) registering the PARHELION `RenderEngine`. `render()` exports, starts or reuses the server, renders with progress (`update_result` every few samples, `test_break` cancels), and writes Combined and the passes PARHELION has into the render result. Settings and panels from Cycles (D23) | ctest renders `blend_` scenes with `blender -b scene.blend -E PARHELION -f 1` (the add-on registered by a script, not installed): same image as `parhelion scene.blend`, and Cycles within the usual thresholds; animation (`-a`) and cancel work. This meets M6's "a `.blend` renders from inside Blender" |
| 4 | Viewport: `view_update` turns depsgraph updates into server updates (camera each draw from the 3D view; transforms rebuild the instance structure only; material edits recompile that graph and repack; lights, world; edited meshes re-export alone). `view_draw` draws the newest frame from shared memory as a texture through `bind_display_space_shader`, so Blender's view transform applies. The device gains incremental updates (today `set_scene` rebuilds everything) | Latency on `bathroom`: camera orbit frame rate, and time from a transform, material or light edit to the first new frame. Measured in a GUI Blender session, so with the owner (or a separate Blender window, with the owner's OK; the owner's open Blender is never driven) |
| 5 | Hair (roadmap 22): export of Curves objects (particle hair after), Metal curve geometry (round for Cycles' 3D Curves, flat for Rounded Ribbons, Catmull-Rom as Cycles), a port of Cycles' curve intersector for the CPU build, curve shading data (intercept, length, thickness, random) for Curves Info and Hair Info, and the Hair, Principled Hair Chiang and Huang BSDFs | Probes against Cycles: a fur ball in each curve shape, each hair BSDF, the Curves Info and Hair Info outputs; CPU and Metal agree |
| 6 | Multi-level instancing (roadmap 21): the exporter keeps the instance hierarchy (collection instances, and geometry-node instances through `persistent_id`), nested instance acceleration structures, a per-level transform stack, and Object Info Random per leaf as Cycles computes it. Flattening stays as the fallback and the CPU reference | The same image as the flattened scene; memory and build time on a forest of about a million leaf instances |
| 7 | Motion blur: the exporter samples motion steps (subframes: object transforms, deforming meshes whose topology holds, the camera); Metal motion instances with component transforms (Cycles decomposes and interpolates rotation as a quaternion) and motion triangles and curves; ray time from the sampler; shutter position, shutter curve and rolling shutter (type and duration) as in Cycles' `camera.h` | Probes against Cycles: a spinning object, a moving camera, a deforming mesh, rolling shutter |

Order: 1, 2, 3, then 4. Steps 5 to 7 each need step 1's exporter and are
otherwise independent of each other and of the viewport.

Tests: `addon_` tests run headless Blender as the `blend_` tests do, so
ctest covers steps 1 to 3 and 5 to 7. The viewport (step 4) needs a
window and is checked by hand, with numbers recorded here.

Risks:

- The viewport draws through Python: the frame is copied into a `gpu`
  buffer and a texture every redraw (about 33 MB at 1080p in float). Its
  cost cannot be measured headless. If it is too slow: half floats, a
  lower resolution while navigating, redraws capped at the display rate,
  and then the `ctypes` library (D21).
- Metal interpolates motion instances in hardware. If its quaternion
  interpolation differs from Cycles', more motion steps are exported, or
  the transform is interpolated in the kernel. (13-Dec-26: it matches;
  Cycles uses the same Metal motion instances.)
- Python export time for scenes with many objects, worst for motion
  steps (one `frame_set` per step). Measured in step 1 and step 7.
- Hair intersection precision: Metal's curves against Cycles' (the
  references render on Cycles' CPU, through Embree). Thresholds may need
  a per-scene limit, as other scenes have.
- Incremental device updates touch `set_scene`, which every test goes
  through: the full suite runs after each step.

Not in M6: baking (3.12 step 6), MetalFX viewport denoising (roadmap 18),
PARHELION's own material previews (`bl_use_preview` stays off; Blender
draws previews itself), particle hair beyond a first version.

Step 1 (12-Dec-2026). `parhelion scene.blend` now exports through
`blender/parhelion/export.py`; the glTF route stays behind
`PARHELION_BLEND_EXPORT=gltf` (cached apart, `-gltf` directory).
- *Render depsgraph from a script.* `export_render_geometry` registers an
  engine whose `render()` only exports, and runs `bpy.ops.render.render`
  once (5 ms): the geometry is evaluated for final render (render
  visibility and modifier levels), which the glTF exporter's viewport
  depsgraph was not. The add-on's engine (step 3) calls
  `export_geometry` with the depsgraph Blender hands it.
- *Format.* One binary file of Blender's own arrays as `foreach_get`
  reads them (positions, corner vertices, normals in Blender's
  `normals_domain`, loop triangles and their faces, face material slots,
  the active render UV map, MikkTSpace tangents on it, the attributes
  the graphs read), and a JSON index in the manifest (`blend_data`):
  materials (names and viewport colours, the fallback), meshes,
  instances (matrices, Object Info colour, pass index, random: Cycles'
  name hash, or the depsgraph's `random_id` for instances), camera. The
  exporter converts nothing. `scene/blend_data.cpp` converts axes, flips
  v and welds corners into vertices where every value matches. A mesh
  is one evaluated mesh with one set of slot materials.
- *Differences from the glTF route,* all Cycles' behaviour: the default
  UV map is the active render map (glTF: the first); texture space comes
  from the evaluated mesh; zero-area triangles are kept (bathroom: 91
  more triangles); curve, surface, text and metaball objects go through
  `to_mesh`; depsgraph instances (collections, geometry nodes) are
  flattened with their own random values. n-gons without MikkTSpace
  tangents get per-vertex tangents in the loader.
- *Same image.* All 34 `.blend` test scenes, direct against glTF at
  64 spp with one seed: same triangle and instance counts (bathroom
  aside), block differences 0.001-0.71% where two seeds of one route
  differ by 0.8-13% (nodes_volumes 0.71% against 1.95%, production 0.40%
  against 13.2%).
- *Export time* (headless Blender start to manifest, including the
  file load): `contemporary-bathroom` 1.5 s against 2.1 s through glTF
  (geometry 0.58 s; scene load in PARHELION 137 ms against 224 ms);
  `dragon_50` (7.2 M triangles) 3.0 s against 3.6 s (geometry 1.95 s;
  load 456 ms against 725 ms). The cache is larger than the GLB
  (dragon_50 319 MB against 165 MB: corner and triangle arrays are not
  welded); sending vertex indices straight away for meshes with no
  corner data would halve it, for the viewport's updates (step 4).
- Tests: full ctest 154/154 (677 s, `-j1`); the `blend_` tests now go through the direct export.

Step 2 (12-Dec-2026). `parhelion --serve SOCKET [--device metal|cpu]`
(`app/serve.h` has the protocol; `blender/parhelion/server.py` is the
client, without `bpy`, for the add-on and the tests).
- *Protocol.* JSON lines on a Unix socket: `ping`, `load` (the CLI's
  scene options, so a manifest, a glTF or a `.blend` through step 1),
  `update` (camera as Blender's `matrix_world` plus field of view, film
  size, seed; clears the samples), `render` (n samples, progress events
  every t ms), `cancel` (while rendering; stops after the dispatch in
  flight), `save` (EXR and PNG through the CLI's own code), `quit`. One
  client; the server exits when the connection closes, so a crashed
  Blender leaves no server behind.
- *Film.* A file beside the socket, mapped by both: a 64-byte header
  (size, samples, target, a generation count written last) and float32
  RGBA, top row first, already divided by the samples.
- *Same image.* The server dispatches 16 samples at a time as the CLI
  does (`chunk` changes it): accumulating in other groupings rounds
  differently (up to 2e-6 apart, which `compare_files` sees).
  `render_job`'s output helpers moved to `app/render_output.cpp` for
  both; `OrbitCamera::from_xform` places a camera from a matrix without
  the scene.
- Tests `server_cornell` (glTF manifest) and
  `server_blend_nodes_textures` (`tools/server_test.py`): the server's
  EXR equals the CLI's byte for byte, and so does the film; the `.blend`'s
  exported camera sent through `update` gives the same image; a resized
  film renders; a cancel at the first progress event is answered 4.5 ms
  and 21 ms later, against 4.4 ms and 20.9 ms dispatches; a server
  killed with SIGKILL mid-render is noticed (`ServerDied`), restarted
  with its scene, and renders the CLI's image again.
- Not yet: passes other than combined in the film (step 3 reads them
  for the render result), denoising through the server, incremental
  scene updates (step 4).
- Tests: full ctest 156/156 (679 s, `-j1`).

Step 3 (12-Dec-2026). `blender/parhelion/` is a Blender extension
(`blender_manifest.toml`, GPL-3.0-or-later by Blender's rule, D24;
validates and builds to a 28 KB zip; the renderer is not bundled: the
add-on's preferences, else `$PARHELION_BINARY`, else `bin/parhelion`
inside it). Owner's requests, 12-Dec-26: `tools/install_addon.sh`
finds the newest Blender 5.3+ and the renderer (this checkout's build,
`$PARHELION_BINARY`, PATH, Homebrew), records the renderer's path in the
add-on (`install.json`, read after `$PARHELION_BINARY`) and installs and
enables it (refused while Blender runs: it would save its own
preferences on quit); `tools/package_addon.sh` makes a zip with the
renderer inside as `bin/parhelion` (the add-on restores its executable
bit: Blender's installer unzips without file modes). It registers the `PARHELION` engine, adds itself to every
panel shown for Cycles (D23), and has one panel of its own (device,
renderer found or not).
- *Render.* `render()` exports the depsgraph it is handed
  (`scene_export.py`, 10-40 ms on the test scenes), loads it into the
  server (started once per Blender session, restarted if it died),
  renders with the image and progress updated at every progress event
  (`test_break` sends `cancel`), and fills Combined and the passes the
  view layer asks for (Depth, Normal, Position, Denoising Albedo and
  Normal: the server saves an EXR, the engine reads it). With Cycles'
  denoising on, the server denoises as the CLI does (OIDN, Blender's own
  library); OptiX is reported as not supported. Settings PARHELION does
  not follow are reported as warnings (pixel filter, per-type bounces,
  region, non-perspective camera, hair).
- *Export inside a render.* A render callback may not make datablocks or
  start renders, which the graph exporter did. `graphs.py` (moved from
  `tools/export_scene.py`, which is now a front for it) gains
  `render_safe`: packed and generated images are written from their
  pixels (PNG through zlib, float EXR through Blender's `OpenEXR`), and
  Multiple Scattering skies are baked by a headless Blender
  (`sky_bake.py`) into `$PARHELION_CACHE/sky/<key>`, shared by later
  renders (4.3 s for nodes_sky_ms's five skies on a cold cache). Volume
  boundaries are boxes the geometry exporter adds itself, not scene
  objects; matrices and light settings come from the evaluated
  depsgraph, so animation follows. `parhelion scene.blend` exports
  through the same code (`export.run_in_render`), so the two cannot
  drift.
- *Same image.* The add-on's image equals the CLI's, pixel for pixel,
  also denoised. The CLI's images are unchanged by the refactor (RMSE 0
  on 8 of 9 checked scenes; nodes_volumes 6e-5, its seed noise is 2%).
- *Found:* Normal, Denoising Albedo and Denoising Normal (sums over
  samples) differ in the last bits between two identical CLI runs, up
  to 5e-4 on albedo; Combined, Depth and Position do not. The add-on
  tests compare those three within 1e-3. Cause not looked into.
- *Blender 5.3:* a multilayer output file holds only Combined, for
  Cycles too, so the passes are checked in the render result.
- Tests: `addon_hdri_spheres`, `addon_caustics_clamp`, `addon_nodes_sky`,
  `addon_nodes_sky_ms`, `addon_nodes_world`, `addon_dof_blades`
  (`cmake/addon_test.cmake`, `tools/addon_render.py` registers the
  add-on from the checkout): image equal to the CLI's and within the
  Cycles thresholds, passes equal to the CLI's.
  `addon_animation`: `-a` over two frames of a keyframed camera (frame 1
  equals a still of frame 1, frame 2 differs), and a render of a
  million samples cancelled after 16 ends and saves its image.
- Tests: full ctest 163/163 (980 s, `-j1`; the 7 `addon_` tests take 183 s).

Step 4, code (12-Dec-2026; the GUI measurements are still to do).
`view_update` and `view_draw` (`blender/parhelion/engine.py`), with a
`ViewportSession` per 3D view (`viewport.py`, no `bpy`): its own server, and
a worker thread that applies the newest state the main thread posted
(scene, camera, film size, samples) and renders; a post cancels the render
in flight. The cancel is sent under the same lock as the render request, so
it never arrives first and is lost. `view_draw` takes the camera from the
3D view (inverse view matrix; field of view from the window matrix), maps
the film file and draws it as a float texture with
`bind_display_space_shader`, so Blender's view transform applies, and
redraws itself while the session is busy.
- *Edits.* Any depsgraph update with geometry, transform or shading
  changes (or to a material, world, light, node tree, image, mesh or
  collection) re-exports the scene and sends `edit`, a load that keeps the
  camera, film size and seed. Unchanged work is skipped at three levels:
  the exporter (`export.MeshFiles`) writes each mesh to a file of its own
  and keeps it while its geometry stands (known by the data's
  `session_uid`: the original mesh's without modifiers, dropped on a
  geometry update; else the evaluated mesh's, which Blender makes anew on
  each evaluation); the server's loader keeps meshes read from unchanged
  files (`BlendMeshCache`); the Metal device reuses the acceleration
  structure of a mesh with the same triangles (a hash of positions and
  indices; `keep_mesh_structures`, on in the server only).
- *Film file.* The server never shrinks it now: a viewport reading the
  mapping while the film is resized would otherwise get SIGBUS.
- *GPU Hang Error* (the owner's first GUI run, bathroom): one dispatch of
  16 samples at a Retina viewport's size (3000x1700) took 4.3 s, and
  macOS killed the command buffer while Blender's drawing waited. Now:
  the viewport renders at Blender's viewport Pixel Size (Automatic: the
  UI scale, so half resolution each way on Retina, as Cycles), the server
  sizes dispatches to a time (`target_ms`: 20 ms in the viewport, from 1
  sample up; 100 ms for a final render with Blender's window open; the
  CLI's 16 samples headless, for identical images), and a failed command
  buffer clears the samples and the viewport renders again (3 tries).
  At full Retina size even one bathroom sample takes 274 ms. After the fix the
  owner's GUI run renders bathroom in the viewport without errors.
- *Headless numbers* (`tools/viewport_test.py`, 160x90, no drawing):
  | | nodes_textures (81 meshes) | bathroom (874 meshes) |
  |---|---|---|
  | first export | 55 ms | 798 ms |
  | export after a transform or mesh edit | 23-24 ms | 25 ms |
  | server `edit` (of which reading the scene) | 28 ms (27) | 121 ms (110) |
  | upload and structures | 3 ms | 10 ms |
  | camera move during a long render, post to first frame | 27 ms | 33 ms |
  Bathroom's 110 ms is the manifest, its node graphs and its textures read
  again; caching those (as meshes are) is the next saving.
- *Not yet:* viewport denoising; images and volume grids are written again on every export.
- *Display path, ported from Cycles (15-Dec-2026; the owner saw Cycles'
  viewport draw faster).* Before, each new frame was read back to the CPU,
  divided by the sample count there, written to the film file as float32,
  then copied twice in Python (numpy, a row flip) and uploaded as a new
  RGBA16F texture. Now, as Cycles' film convert and `BlenderDisplayDriver`:
  the server's `k_film_convert_half` (its own small library; the path
  tracing kernels' cache stays) writes half4 RGBA, rows bottom first,
  straight into a shared display buffer (`<socket>.display`: a 16 KiB
  header page and two slots sized for the whole film, frames alternating
  between them; the reader checks the generation after copying), and
  `blender/parhelion/display.py` wraps the slot in a `gpu.types.Buffer`
  without a copy, updates a `GPUStorageBuf` (Cycles' pixel buffer) and
  unpacks it with a compute shader into an RGBA16F texture kept per frame
  size (Cycles' texture update from the pixel buffer), drawn through the
  display space shader as before. Denoised frames and devices without
  `write_display` are converted on the CPU into the same buffer. Only
  renders that ask for it (`"display": true`, the add-on's viewport) use
  it; final renders and the float film are unchanged. Headless benchmark
  (classroom, 1640x930 film at Pixel Size 2, a simulated orbit): Blender's
  main thread per full-size frame 3.5 ms to 1.1 ms (median), per
  navigation frame 0.17 to 0.08 ms; navigation frames (328x186, 4 samples)
  13 ms on the server, at most about 53 new frames per second with the
  camera posted every 4 ms, the same on both paths, so the server's
  render loop, not the copy, sets the headless navigation rate. The GUI
  frame rate against Cycles is still to be measured with the owner
  (`PARHELION_VIEWPORT_STATS=1`). Test: `viewport_nodes_textures` checks
  the display frame against a fresh server's film (half precision) and
  that Blender's texture holds it exactly.
- Test `viewport_nodes_textures`: load, a camera move, a transform edit, an
  in-place mesh edit, a material colour, a resize; each film equals a
  fresh server's for the same export, and the edits write, read and
  rebuild only the edited mesh.
- To do with the owner: the latency check in a GUI Blender session on
  `bathroom` (orbit frame rate; transform, material and light edits to
  the first new frame), and how the frame draws (colour management,
  orientation, high-DPI regions).
- Tests: full ctest 164/164 (964 s, `-j1`).
- *White skin* (the owner's GUI run on a character file): the skin
  materials are assigned by geometry nodes (Set Material), and no
  object's material slot holds them, so their graphs were never exported
  and they rendered in viewport colours. `export_graphs` now also exports
  the materials the evaluated meshes use. Those graphs (84 nodes, a Bump
  over a procedural wet-skin height) then needed more than 255 stack
  slots: the Bump's two offset copies of the height graph now give their
  slots back once each height is moved below them (Cycles frees slots
  after their last use). The skin then matches Cycles in hue, 3-4%
  darker (not investigated). The headless CLI also showed the character
  without her outfit: its visibility drivers read a property that a user
  add-on registers, and the CLI runs Blender with `--factory-startup`,
  so headless Cycles does the same. Full ctest 164/164 (1076 s, `-j1`).
- *Slow switch to Parhelion* (same file, 400 images): the first export
  took 16.4 s, 10 s of it reading `Image.file_format`, which makes
  Blender decode the whole image. Size and format are now recorded only
  for images already in memory (the renderer reads neither): 6.5 s, of
  which 4.9 s is Blender evaluating the hair mesh's subdivision on first
  access (Cycles pays it too). The renderer loads the export in 1.7 s.
- *Reported by the owner (12-Dec-26, evening), fixed the same day*
  (scene: san_miguel): the viewport made Blender's UI flash white and
  parts of macOS turn pink. One sample of San Miguel takes 0.4 s at
  1640x930 and 1.5 s at the Retina size 3280x1860, and the viewport's
  pacing (render target_ms, 20 ms) could only go down to one sample per
  command buffer, so the GPU was held for up to 1.5 s and macOS could not
  draw any window meanwhile (9.4 GB peak memory, not the cause). Now
  `Device::set_dispatch_splits` splits a sample into command buffers: the
  megakernel by bands of rows, adaptive sampling by slices of the active
  list, the wavefront by bounce iteration over ranges of at least 512k
  pixels (140 small ranges per sample made a sample 1.9x slower; whole
  iterations cost nothing). app/serve.cpp steers the count by the device's
  longest command buffer. San Miguel at 3280x1860: longest command buffer
  1.5 s to 31 ms, sample time unchanged (1.55 s).
  - *Still flashing, second report:* a 1024-sample final render held
    the GPU in 227 ms command buffers, and the whole render was queued
    at once. Ported Cycles' submission rule (device/metal/queue.mm
    synchronize after every kernel step): `next_command_buffer` commits
    and waits, so nothing of ours waits queued on the GPU and macOS's
    drawing gets it between our buffers. Against keeping one buffer
    queued it costs San Miguel 12% in the Retina viewport (6.5 to
    7.3 s for 4 samples) and 6% in final renders (8.5 to 9.0 s for 16). Splits also fall between the wavefront's shade and shadow
    stages, with ranges of at least 256k pixels, and serve.cpp keeps
    splitting while a sample is longer than the target. San Miguel:
    viewport (3280x1860) longest buffer 18 ms; final render (1920x1080,
    target 100 ms) 32 ms.
  - *Memory:* the Metal device kept a full host copy of the packed
    scene (1.3 GB for San Miguel) after uploading it. It now keeps
    only `PackedSceneInfo` and the small arrays it reads later
    (meshes, instances, lights, bytecode); vertices and indices are
    read from the shared buffers. Peak 9.3 to 8.4 GB in the CLI,
    4.9 GB in the server (Cycles: 14.5 GB). PARHELION_MEM=1 prints
    the footprint at each step.
- *Reported by the owner (12-Dec-26, evening), fixed the same day*
  (scene: the Amy model): the final render never started. The file has
  a render region, so Blender's result was the region's size while the
  add-on sent the whole frame; setting the pass raised and the render
  ended. The add-on now crops to the region (pixels as Cycles'
  get_buffer_params) and warns that the whole frame is rendered;
  addon_region checks the cropped and pasted regions against the
  whole frame, bit for bit. Rendering only the region stays in CA3.
  - *Then slow, and closing the render window hung Blender:* the
    add-on set each pass with `rect = array`, which Blender converts
    value by value (1.8 s for 1080x1920 RGBA). Progress events come
    every 250 ms, so the add-on fell ever further behind, and after a
    cancel it still worked through hundreds of queued events. Now
    `_set_rect` uses `rect.foreach_set` (under 1 ms), and
    Server.request passes on only the latest of the progress events
    already read. Final renders in Blender's window now batch samples as Cycles'
    render scheduler (get_num_samples_to_path_trace): 1 first, then
    one display update's worth (1 s below 32 samples, then 2 s),
    rounded to a power of two (`render` request `batch_updates`);
    splitting keeps each command buffer short, and the megakernel and
    active list take a split batch one sample at a time. Amy, 64
    samples at 1080x1920: 16 updates instead of 63, longest command
    buffer 48 ms, same time.
- *Viewport scheduler ported from Cycles (12-Dec-26, at the owner's
  request to follow Cycles on Metal):* the viewport's render requests
  are `interactive` (app/serve.cpp), as Cycles' render scheduler:
  - Navigation: a fresh image (after any change) starts with one frame
    at 1/d of the window's resolution with min(d / pixel size, 4)
    samples (get_num_samples_during_navigation), d chosen so it takes
    about 1/30 s with 40% slack by the last image's first full-size
    sample, never below 128 pixels on the long axis
    (update_start_resolution_divider); 8 pixel sizes before any timing.
    Past 8 pixel sizes, one more frame at 4. That frame is not split
    (the full size's splits made it wait ~150 times: 190 ms to 55 ms).
  - Then samples in batches sized for the display's update interval:
    0.1 s in the first second, then 0.25, 0.5, 1 and 2 s
    (guess_display_update_interval_in_seconds), one display update per
    batch.
  - Pixel Size Automatic is 2 above a UI scale of 1.5, as
    blender/sync.cpp (it rounded before).
  San Miguel in a 3280x1860 Retina viewport (1640x930 film): first image
  after a change 450-550 ms to 55-75 ms (a 252x143 frame of 4 samples);
  64 samples 28 s either way, 29 display updates instead of 63. Not
  ported: Cycles adds the display's own update time to the first
  sample's time; Parhelion does not measure Blender's drawing.
- *Reported by the owner (12-Dec-26, night): orbiting flashed black and
  was not smooth.*
  - Black: a render cancelled before its first full-size sample (every
    camera move cancels) still wrote its empty accumulation to the
    film. Now the film keeps the image shown (the navigation frame or
    the last one) when no full-size sample was done.
  - Latency: a change was noticed only between batches, so San Miguel
    finished a 430 ms sample first. As Cycles (is_cancel_requested
    between kernel steps), the viewport's renders check for requests
    after every command buffer (`Device::set_abort_check`,
    `RenderAborted`; the partial sample is dropped by a reset). Cancel
    430 ms to 3-5 ms.
  - Sampling: Cycles' Sampling Pattern is exported
    (`sampling_pattern`). Automatic is Blue-Noise (first) in the
    viewport and Blue-Noise (pure) in final renders, as blender/sync.cpp;
    Blue-Noise (first) is ported from kernel/sample/pattern.h
    (blue_noise_indexing: sample 0 is a 1-sample sequence of its own,
    seed 0x0cd0519f, the rest (sample - 1) + rng_pixel * length;
    K_PATH_SOBOL_FIRST, KernelParams::sobol_first, the branched AO and
    Bevel numbers too). Other patterns warn and use pure. nodes_textures
    at 1 sample: low-frequency error (2-pixel blur) 12% lower than pure;
    the total error is the same (blue noise moves noise to high
    frequencies, it does not remove it).
  - Seen while testing: a freshly compiled server (every pipeline
    rebuilt) hung the GPU on its first unsplit 16-sample command buffer
    with the generic kernel; not seen with cached pipelines. Headless
    renders are not split (bit-exact with the CLI), unlike Cycles,
    which syncs after every kernel step everywhere.
- *Reported by the owner (12-Dec-26, late): the viewport ignored the
  render region (Ctrl B), and its Denoise setting did nothing.*
  - Render region, as Cycles' BufferParams (full_x, full_y, full_width,
    full_height): KernelParams `full_*` place the image in the frame;
    rays, the rolling shutter and the random numbers use frame pixels,
    so a region is bit-identical to the same pixels of the whole frame
    (checked at three regions, edges included). The server's "update"
    takes `region`; final renders render only the region (no more
    crop); the viewport sends its border (BKE_camera_view_render_border:
    the view's own, or the scene's region in the camera view) and draws
    the image there only.
  - Viewport denoising, as Cycles (blender/sync.cpp get_denoise_params,
    integrator/render_scheduler.cpp work_need_denoise): Automatic is
    OIDN; its Quality (Balanced), Prefilter (Fast), Passes (Albedo) and
    Start Sample are used; navigation frames are denoised too; an update
    is skipped past 4 s and 20 samples when the last one is under 1 s
    old; the last sample is always denoised. Final renders now follow
    the scene's Quality, Prefilter and Passes as well (they were always
    High, Accurate, Albedo and Normal: Cycles' defaults).
  - OIDN filters and buffers are kept between calls, as Cycles'
    denoiser_oidn.cpp: a new filter compiled its network every call.
    San Miguel viewport (820x465): 113 ms per denoise to 21 ms; 64
    samples 10.7 s without denoising, 12.1 s with it (the guiding
    passes 0.9 s of that).
- *Cycles settings audit (13-Dec-26, owner: "I don't remember all the
  settings that we should follow").* docs/CYCLES_SETTINGS.md lists all
  170 settings of Cycles' add-on with their status. Two gaps affected
  scenes left at Cycles' defaults, both ported:
  - Shadow terminator geometry offset (default 0.1; Cycles' kernel/light/
    sample.h shadow_ray_offset and shadow_ray_smooth_surface_offset):
    shadow rays from smooth-shaded triangles near the terminator start
    on the curved surface the vertex normals describe. KInstance::pad1
    holds the offset; Cycles reads Blender's own Object property (the
    add-on's object.cycles one is left over). A coarse sphere: RMSE
    against Cycles 0.017 before, 0.0012 (noise) now at 0.1 and at 0.
    Test blend_terminator (offsets 0.1, 0, 1). glTF scenes carry no Blender
    object settings and use 0 (their Cycles references are rendered at
    0, tools/make_reference_scenes.py); Blender exports give every
    object its value (unnamed instances: Blender's default 0.1).
  - Viewport adaptive sampling: the viewport used the final render's
    threshold (0.01); now the viewport's (render "adaptive"; default
    0.1). San Miguel 64 samples 11.0 s, now 6.6 s.
  - Every other unfollowed setting that changes the image now warns when
    changed from Cycles' default (scene_export.warn_unfollowed).
  - Six more settings followed (13-Dec-26):
    - Film > Exposure scales the image when it is resolved and adaptive
      sampling's error (KernelParams film_exposure);
    - Use Animated Seed (Cycles' hash_uint2 of the frame and seed, in
      scene_export.render_seed); each view of a multi-view render gets
      its own seed, as Cycles' session.cpp;
    - view layer Samples with Use / Bounded / Ignore;
    - Time Limit for final renders (the server's render "time_limit";
      batches end at the limit; then the denoise);
    - the viewport's Pause (nothing renders and the image stays); the
      viewport's samples are now a total, so the render resumes to it;
    - the world's ray visibility Camera. Diffuse, glossy, transmission
      and scatter: done 13-Dec-26 (see Six more).
    Test blend_film_world (exposure 1.6, world hidden from the camera)
    passes against Cycles.
  - Six more (13-Dec-26):
    - Russian roulette as Cycles' (q = min(sqrt(max |throughput|), 1),
      after Min Light Bounces; was q = min(max, 0.95) from bounce 3);
    - Sample Subset (final renders: sample indices start at the offset);
    - Simplify's camera and distance culling (export.ObjectCulling, a
      port of blender/object_cull.cpp; the viewport uses the scene camera);
    - Simplify's Texture Limit and Texture Resolution (apply_texture_limit,
      Cycles' power-of-two box filter);
    - the shading terminator offset (shift_cos_in in eval and sample; the
      per-instance value in KInstance.pad2's upper 16 bits).
    Found by reading Cycles' native reads: Film > Transparent (alpha) was
    not supported. Done the same day (Cycles' PATH_RAY_TRANSPARENT_BACKGROUND):
    transparency in the albedo slot's w, alpha = 1 - T/samples (noisy alpha,
    denoised colour), Transparent Glass, the Holdout closure, object and
    collection holdouts (also without Film Transparent, as Cycles). Test
    blend_film_alpha compares colour and alpha (parhelion-diff --layer A).
    The CPU device has no alpha: it warns. Seen on the way: rough glass
    (roughness 0.4) reads about 1% brighter than Cycles, with or without
    Film Transparent; not yet looked into.
    Then ray visibility by ray type (Cycles' PATH_RAY_VISIBILITY_* and
    SHADER_EXCLUDE_*) for objects, lights, emissive meshes and the world:
    K_EXCL_* bits in KInstance.pad2 and world_lamp; the ray type comes from
    the Light Path state (K_FEAT2_LIGHT_PATH, turned on when anything
    excludes a ray type); a hidden object is passed straight through (as
    Cycles' traversal skips it), a hidden light or world gives nothing, and
    light samples leave out the excluded closures by Cycles' classes but
    keep their pdf. Instances AND their instancer's visibility; Indirect
    Only collections hide from the camera. Test blend_ray_visibility; each
    exclusion alone moves it past the limit. Volume Scatter follows the
    same rule but no test covers it.
- *Reported by the owner (12-Dec-26), fixed the same day* (scene:
  junkshop, the character with a colander on her head):
  - *Slow switch to Parhelion:* the export took 51 s, of which 49.6 s
    went to decoding the 144 packed textures and encoding them again as
    PNG (41.7 s in zlib). Packed PNG, JPEG and EXR files are now written
    as their own bytes (graphs.py _packed; a 16-bit PNG, found from its
    header, still goes out as float EXR, and Image.is_float is not read
    because it decodes the image). The renderer then decoded them on one
    thread; GraphImages::preload now decodes every image of the graphs on
    all cores before the materials compile, and files are read in one
    call. Junkshop: export 51 s to 1.7 s (viewport) and 54.6 s to 5.2 s
    with Blender's start (final render); load 6.9 s to 1.35 s; images
    bit-identical. The first run on a new feature set also compiles
    specialised kernels (22 s), cached afterwards.
  - *Face white-grey:* Blender loaded an add-on installed at 08:51 that
    labelled 16-bit (float) textures written as EXR with their sRGB colour
    space; the renderer refused that for the Face (and Furniture)
    materials, which fell back to their viewport colours, and the refusal
    reached only the server's log. The current exporter labels such
    pixels linear; tools/install_addon.sh reinstalled it. The load reply
    now carries such fallbacks ("warnings"): a final render reports them
    and the viewport's stats line counts them. The face now matches
    Cycles where Cycles' hair does not cover or shade it. The particle
    hair now renders (section 3.14, step 5, particle hair).
- *Two one-off test failures, not reproduced (12-Dec-26):*
  `addon_nodes_sky_ms` once (other Blender jobs running at the same time;
  log lost) and `cycles_caustics_clamp` once in a full run (mean 0.308%
  off Cycles against the usual 0.0138%; 12 reruns all 0.0138%). Same
  input, different image: a rare nondeterminism to look for if either
  comes back. Full ctest after the clean-up: 163/164, that one.

Real-file gaps (12-Dec-2026), from the production benchmark scenes
(`docs/benchmarks.md`); each checked against Cycles on a probe:
- *Packed or generated float images in sRGB:* Blender holds their pixels
  in scene linear, so the EXR the exporter writes is linear; it is now
  labelled so (`graphs.py`).
- *Random Walk (Legacy) subsurface* (`K_SSS_METHOD_LEGACY`): the walk
  with radius / 4 pi, Christensen's albedo remap and anisotropy clamped
  to 0.9, as Cycles' `bssrdf_setup_radius` and the walk's type encoding.
  Probe patch mean 198.6 against Cycles' 198.7.
- *More than one Principled BSDF in a closure tree*
  (`K_FEAT2_PRINCIPLED_N`): the first keeps the fixed lobes; each further
  one is a closure op with all its inputs inline, set up there by
  `principled_setup` and moved into the closure list (alpha to the tree's
  transparency, emission to the tree's). Subsurface in a further one is
  refused. Monster 3 → 18 of 19 materials, Junk Shop 33 → 36 of 37.
- *View settings:* the CLI read none. AgX, Standard and exposure (stops)
  now come from the scene; anything else (Filmic, Looks, gamma, curves,
  other displays) is baked by Blender into a 49³ LUT at export
  (`scene_export.bake_view_lut`, `K_VIEW_LUT`). Standard probe 230.0
  against 230.3; Monster (Filmic, High Contrast) now has Cycles' colours.
- *Pixel filters:* Cycles' importance table (`filter_table`,
  `util_cdf_inverted`, its last-entry quirk kept) in the LUT buffer at
  `K_LUT_FILTER`, written by the device from the settings. Box ignores
  the width, as in Cycles. Emissive checker at 64×48, 2048 spp: RMS 0.4
  (box), 0.7 (Blackman-Harris 1.5), 1.1 (Gaussian 3) of 255.
- *Per-type bounce limits* (`K_FEAT2_BOUNCES`, only when a limit is below
  Max Bounces): diffuse, glossy and transmission depths in the path
  state, the path ends past a limit as Cycles' `path_state_next` (whose
  host adds 1 to each limit). Transparent bounces are exported too.
- *Geometry Pointiness and Random Per Island* (owner's list, 12-Dec-26):
  the exporter computes them as Cycles' Blender sync does
  (`attr_create_pointiness`, `attr_create_random_per_island`; that code
  is not in the bundled source, so from Cycles' published algorithm) and
  writes them as hidden attributes (`graphs.GEOMETRY_EXTRAS`) the compiler
  reads like any attribute. Pointiness welds vertices that round to the
  same 1e-4 grid point (Cycles: closer than sqrt(FLT_EPSILON)); Random
  Per Island runs Cycles' union-find in edge order in Python, so the
  island values are Cycles' own. Probe (subdivided Suzanne, 9 cubes in
  one mesh), 64 spp: RMS 0.62 and 0.67 of 255.
- *Classroom* (owner's request, 12-Dec-26: "find the cause"; it rendered
  at a fifth of Cycles' brightness, mean 20 against 102 at 1920x1080).
  Six causes, each probed against Cycles:
  - The window portal's Sky Texture is Hosek-Wilkie, which was not
    supported, so the whole material fell back to an opaque viewport
    colour and walled the windows. First a bake (Cycles rendered the sky
    over the sphere on export); then, with the owner's permission to take
    the model from Blender's repository (github.com/blender/blender,
    `intern/sky`), a native port so new settings or Blender versions need
    no bake: the authors' XYZ datasets (`scene/sky_hosek_data.inc`,
    BSD-3-Clause, numbers unchanged), their parameter blend
    (`sky_hosek`, scene/sky.cpp) and Cycles' `sky_radiance_hosek`
    (`K_SKY_HOSEK`). Six probes (turbidity 1 to 10, albedo 0 to 1, sun
    from the zenith to below the horizon; world and a Reflection-driven
    surface), 16 spp: means within 0.03 of 255, RMS 0.53 (noise).
  - Seven materials have Bump Only displacement (Blender's default
    method), which fell back the same way. Now Cycles'
    `bump_from_displacement`: dot(displacement, N) at the point and the
    two dP offsets into a bump of distance 1, `K_SVM_SET_NORMAL` sets the
    shading normal before the surface graph, which compiles afresh after
    it; the Displacement node (`K_SVM_DISPLACEMENT`, object or world
    space). Probe: mean within 0.06, RMS 2.7 (noise at 16 spp). The
    Displacement and Both methods still fall back (MP step 5).
  - Object ray visibility (roadmap 2, camera and shadow so far): the
    portal and the lamp globes are hidden from shadow rays, the portal
    from the camera. `K_VIS_*` per instance, turned into instance masks
    (`instance_mask`, kernel/types.h); camera rays (bounce 0) and shadow
    rays leave the hidden ones out. Diffuse, glossy, transmission and
    volume scatter: done 13-Dec-26 (see Six more).
  - Lights inside collection instances were dropped (the exporter walked
    `scene.objects`): each ceiling lamp holds a point light. Now
    `graphs._light_instances` (the depsgraph's instances in the add-on,
    a walk of collection instances with their offsets in the CLI), light
    data keyed by full name (linked data can share a local name).
  - Light Max Bounces: Cycles 5.3 drops a light's samples past it (NEE
    only, `light_select_reached_max_bounces`); bits 16-31 of the lamp
    flags. Lamp probe 57.0 against 56.6.
  - Light picking. Each lamp's point light sits inside a glass globe
    hidden from shadow rays only, so light samples reach it and BSDF rays
    do not, and the BSDF rays' MIS share of it is lost (in Cycles too).
    That share depends on how often NEE picks the light: ours picked by
    power, which knew nothing of the light's node strength, so the lamps
    came out 15% darker (grey materials, lamps only, direct light, linear,
    stable from 64 to 512 spp; our light tree gave -0.3%). Scenes whose
    Cycles has the light tree off (manifest `use_light_tree`) now pick as
    Cycles' light distribution does: emissive triangles by area in one
    half, other lights and the world uniformly in the other (`pack_scene`
    cycles_pick). Lamps-only: exact.
  Glossy blur and clamping were checked too: their code is Cycles' (the
  clamp is the sum of the channels against 3 times the setting) and
  turning either off in both renderers moved the gap by under 0.5%.
  Comparisons are in linear EXR: noise lowers an 8-bit image's mean
  (gamma, clipping), which had made the gap look larger and hid the
  clamp's role. Result at 480x270, 64 spp, CPU, the scene's own settings:
  linear mean within 0.4% of Cycles (each third of the frame within
  0.5%); display mean 103.8 against 103.8 (20 against 103 before).
  With clamping off (not the scene's setting) Cycles was 18.6% brighter,
  all of it in about 1,000 pixels of the top-right windows, where camera
  rays pass the transparent portal to the eaves outside. Not caustics:
  `exterior_fillLight`, an area light with Multiple Importance off. Such
  a light is never hit by other rays, so its light sample takes the
  whole weight (Cycles sets the BSDF pdf to 0, surface_shader_bsdf_eval);
  ours applied the usual MIS weight (about 0.001 for this large light
  with a small pick probability) and lost nearly all of it. Fixed
  12-Dec-26 (LightSample::no_mis, surface and volume light samples):
  unclamped within 0.2% of Cycles, clamped still 0.3%. Probes on the way,
  each matching Cycles in linear: a point light inside a glass globe
  hidden from shadow rays, and the window-portal material (Hosek sky by
  the reflection vector, curves, strength 20) on a sphere.
- *Embree for the CPU device* (owner's request, 12-Dec-26, after the
  qualitative comparison): Embree 4.5.0 from Homebrew, an optional
  dependency. CMake `PARHELION_CPU_BVH` = auto (Embree if found), embree
  (required) or builtin (not linked); a build with it runs the built-in
  BVH with `PARHELION_CPU_BVH=builtin` in the environment.
  `device/cpu/embree_bvh.cpp` instances one Embree scene per mesh, as
  Cycles' CPU device does, with the instance masks as Embree ray masks;
  curves stay world-space user geometry through the ported Cycles
  intersector, so their hits are the built-in BVH's; subsurface's local
  queries trace the mesh's scene in object space. Same images (linear
  means equal to 4 decimals on the classroom and a fur ball). Embree has
  no Metal backend (CPUs, and Intel GPUs through SYCL), so the GPU device
  keeps Metal's ray tracing. Per-sample cost, Msamples/s (two sample
  counts, 4 and 36, so export and BVH build cancel):
  | Scene | Built-in BVH | Embree | Cycles CPU | PARHELION Metal |
  |---|---|---|---|---|
  | bmw27, 480x270 | 2.45 | 4.55 | 5.60 | 23.4 |
  | classroom, 1920x1080 | 0.59 | 1.05 | 2.12 | 4.16 |
  Embree makes our CPU 1.8 times faster; Cycles' CPU stays 1.2 to 2
  times ahead, so the rest is shading and integration, not traversal.
- *Panoramic cameras* (owner's request, 12-Dec-26; the window-portal
  probe had silently rendered as perspective): all seven of Cycles'
  projections, ported from kernel/camera/projection.h and
  camera_sample_panorama into kernel/camera.h, both ways (Window texture
  coordinates use the inverse), with the panorama's depth of field: the
  aperture across each ray, to the sphere of focus. Camera, Window,
  Vector Transform and Camera Data use Cycles' panorama camera space (x
  ahead, y left, z up; the mirror ball looks along -y); the depth pass is
  the distance. The add-on's exporter computes the kernel's values from
  Blender's settings as Cycles' camera sync does (export.py panorama:
  equirectangular and cylindrical ranges, the fisheyes' sensor fit), each
  convention checked against Cycles in linear EXR: 13 probes within 0.22%
  (means), differences only noise. Anamorphic bokeh (aperture ratio) was
  already there for perspective cameras and holds for panoramas: blades
  and ratio turn with each ray's direction from the view axis, as in
  Cycles, so at the image centre the shape averages to a disc. Tests:
  blend_pano_* and blend_pano_dof (tools/make_blend_tests.py).
- *Orthographic cameras and clipping* (owner's request, 12-Dec-26):
  Cycles' camera_sample_orthographic. Rays run along the view axis from
  the pixel's point on the near-clip plane (a probe showed Cycles starts
  them at Clip Start, not twice it as its projection maths suggests); the
  view's height is Orthographic Scale across the fitted side (export.py
  ortho_height, as blender_camera_viewplane); depth of field from an
  aperture of radius 1 / (2 f-stop) scene units, blades and ratio as for
  perspective; ray differentials a pixel's size with no spread. Window
  coordinates are linear in the image plane; for the world a camera ray
  takes its origin and any other ray its direction as a point, as Cycles.
  Clip Start and Clip End now hold for every camera: the near clip moves
  the ray's origin (also making Light Path Ray Length count from there,
  as in Cycles), and a camera ray, through pass-through surfaces too,
  ends at the far plane (a sphere for a panorama: camera_clip_tmax) and
  sees the world beyond. The add-on's viewport renders orthographic views
  and clips as Blender's view: the height and clip planes come from the
  view's window matrix, checked against Blender's camera projection for
  each sensor fit. Five scenes match Cycles in linear EXR (means within
  0.02%, the rest noise): blend_ortho, blend_ortho_fit, blend_ortho_dof,
  blend_clip_persp, blend_pano_clip.
- *The rest of Cycles' cameras* (owner's request "add all camera supports
  from Cycles", 12-Dec-26). The kernel camera gained an image window
  (Cycles' viewplane), spherical stereo values and camera motion
  (kernel/types.h Camera, 224 bytes); the camera record is parsed in one
  place (scene/blend_data.h parse_camera_record) for the .blend loader
  and the server's `update`, which now takes a whole record with the
  dof_* keys.
  - Lens shift and non-square pixels: the window moved by the shift in
    units of the fitted side (export.py camera_window, as
    blender_camera_viewplane); Window coordinates follow it. Checked
    against Blender's own shifted projection for 24 fit, aspect and shift
    cases (to 1e-6).
  - Depth of field focused on a bone's head (focus_subtarget), and on a
    stereo eye's own position.
  - Viewport: the camera view's zoom and offset come from the window
    matrix's off-centre terms; the camera view has the camera's depth of
    field, other views none (as Cycles); a panoramic camera is seen
    through in camera view (the view's part of the camera frame, Cycles'
    pano_viewplane).
  - Stereo 3D (off-axis, parallel, toe-in; pivots left, right, centre)
    and multi-view (suffix cameras): each view its own camera record,
    rendered one after another by the add-on into the render result's
    views (`--camera-view NAME` on the CLI). Eye matrices and shifts equal
    RenderEngine.camera_model_matrix and camera_shift_x exactly for all 9
    mode and pivot pairs; the suffix cameras equal camera_override.
    Spherical stereo per ray (Cycles' spherical_stereo_transform, pole
    merge) for perspective and panoramic cameras; the add-on sets
    bl_use_spherical_stereo.
  - Camera motion blur: the camera at shutter open, centre and close
    (Motion Position moves the whole scene's frame, as Cycles), slerp and
    linear translation, a perspective camera's zoom, the shutter curve's
    inverted CDF (K_LUT_SHUTTER), the rolling shutter. Each setting alone
    matches Cycles (block error 0.1 to 0.25%).
  - Object motion blur (13-Dec-26, M6 step 7 first stage): the exporter
    samples each object's transform at Cycles' motion times (motion_steps,
    the instancer's settings, missing steps as Object::update_motion);
    scene/pack.cpp decomposes the keys (transform_decompose,
    transform_motion_decompose); Metal builds a motion instance structure
    with component transforms (Cycles' bvh.mm with use_pcmi), intersected
    at the ray's time by a kernel variant compiled with K_MOTION (Cycles'
    __METALRT_MOTION__: cmake embeds a second preprocessed source). Shading
    and light sampling interpolate the instance at the ray's time
    (geometry.h instance_at, nlerp as Cycles' GPU path). Test
    blend_motion_object (rotation, a curved path with 2 steps, scale, an
    emitter, a collection instance, motion blur off): block error 0.19%.
    Known gaps: volume shading at the shutter centre, the CPU device
    (warned), and the decomposition runs in renderer axes, so only sheared
    moving objects can differ from Cycles.
  - Deformation motion blur (13-Dec-26, M6 step 7 second stage): the
    exporter samples a deforming mesh's positions and normals at its
    object's motion steps (Cycles' sync_mesh_motion: none without real
    motion, off with a warning when the topology changes); the loader welds
    them as the centre's; Metal builds a motion triangle structure per
    deforming mesh (Cycles' bvh.mm: one vertex buffer per step, clamped),
    intersected with primitive_motion (the K_MOTION kernel); shading, light
    sampling on emissive triangles, the terminator offset and node-graph
    triangle reads interpolate positions and normals at the ray's time
    (geometry.h mesh_time, Cycles' motion_triangle.h). Test
    blend_motion_deform (Wave, shape keys, an animated Simple Deform on a
    moving object with 2 steps, a deforming emitter, Deformation off):
    block error 0.10%. Gaps: the
    CPU device (warned), deforming meshes are rebuilt on every viewport
    update (not kept).
  - Curves deformation motion blur (13-Dec-26, M6 step 7 third stage): the
    exporter samples a Curves object's keys and radii at its motion steps
    (Cycles' export_hair_curves_motion); the packer repeats each step's
    control points in the layout of the centre's (motion_verts); Metal
    builds a motion curve structure (Cycles' bvh.mm build_BLAS_hair: one
    control point and radius keyframe per step); the curve shading, ribbon
    rules and Curves Info Thickness read keys at the ray's time
    (geometry.h curve_key_at, Cycles' motion_curve.h). Test
    blend_motion_curves (strands swaying and growing in radius under
    Geometry Nodes driven by the frame, and swaying with Deformation off):
    block error 0.10% (0.60% with the curve motion left out).
  - Particle hair deformation motion blur (13-Dec-26, M6 step 7 fourth
    stage): the exporter samples the particle hair strands (the same path
    cache read as the centre) at the emitter's motion steps, as Cycles'
    sync_particle_hair / ExportCurveSegmentsMotion (a change above 1e-5
    counts as motion). For both Curves objects and particle hair, a strand
    whose key count changed is resampled to the centre's count, strands past
    the step's keep the centre, and motion starts at the first step with
    all keys and a change (Cycles' export_hair_motion_validate_attribute).
    Test blend_motion_particle_hair (hair riding a Wave modifier, curled
    children with an animated kink amplitude, Deformation off): block error
    0.42% at half size (0.61% with the motion left out); the rest is thin
    hair noise, the static strands differ as much.
  - Kernel compile time (13-Dec-26, owner's request): the 18 pipelines of a
    feature set compile at the same time, at most the Metal compiler
    service's concurrent task count less one (Cycles' kernel.mm compile
    threads), and a pipeline missing from the archive is compiled once,
    then added (Cycles' order; it was added, then compiled again). A cold
    compile of the generic set: 403 s before, 158 s after (M4 Pro, 11 at
    once).
  - Tests (tools/make_blend_tests.py, all against Cycles): blend_cam_shift,
    blend_cam_shift_ortho, blend_cam_pixel_aspect, blend_dof_bone,
    blend_stereo_{offaxis,toe,spherical,pano}_{left,right},
    blend_multiview_{left,right}, blend_motion, blend_motion_rolling.
  - Not ported: the Custom (OSL) camera. It needs an OSL runtime, and
    Cycles itself runs OSL only on the CPU and OptiX, not Metal.
  - Known gap: with motion blur and a far clip plane, the clip uses the
    frame's camera, not the moved one.
- Left for later milestones: displacement and Both methods (MP step 5).
- *Filmic view* (owner's request, 12-Dec-26, after comparing Tungsten's
  renders of the coffee maker and spaceship): our linear output equals
  Cycles' (coffee maker mean 0.14757 against 0.14759); Tungsten's PNGs
  look brighter in the highlights because they go through Hejl and
  Burgess-Dawson's filmic curve, not Standard's clip (fit: RMS 5.3 of
  255 against 12.4 for Standard, which clips 3.7% of pixels).
  `--view filmic` (`K_VIEW_FILMIC`) applies that curve; the viewer's V
  key cycles AgX, Standard and Filmic. Not a Blender view, so a scene's
  own view settings never select it.

Step 5, hair (12-Dec-2026; Curves objects, particle hair later). Curves
are a mesh kind (`K_MESH_CURVES`, ribbon and linear flags; `KCurve` per
curve) on Metal curve geometry and, on the CPU, a port of Cycles'
`curve_intersect.h`. Curves Info and Hair Info read intercept (per key,
written on pack), length, thickness, tangent normal and random. Ported
BSDFs: Principled Hair Chiang (absorption, melanin or colour
parametrisation) and Hair (reflection, transmission); Huang was refused
with a message until CA7 (done 15-Dec-26, below). `bsdf_sample` reports the
lobe (reflect, transmit) so bounce counts and Light Path types follow
Cycles' labels. Two faults found by the probes: instances of meshes with
no triangles were skipped at pack, which dropped every curve object; and
the per-curve Random was `hash_uint(i)` where Cycles uses
`hash_uint2(i, 0)` (measured on 16 curves). Fur ball (1500 strands, 64
spp, RMS is noise), mean of 255, Parhelion against Cycles:
| Case | Ribbons | 3D curves |
|---|---|---|
| Curves Info Random | 118.4 / 118.4 | 119.2 / 119.2 |
| Chiang, colour | 87.1 / 88.6 | 88.3 / 88.8 |
| Chiang, melanin | 61.4 / 62.7 | 61.9 / 61.6 |
| Hair (old) | 129.2 / 130.9 | 131.0 / 132.7 |
CPU and Metal agree (Curves Info, before the Random fix: 119.70 / 119.69).

Particle hair (12-Dec-2026, owner's request after junkshop rendered without
the character's hair). Ported from Cycles 5.3.1's own source
(`intern/cycles`, downloaded with the owner's permission: blender/curves.cpp,
device/metal/bvh.mm, kernel/device/metal): each Hair system drawn as Path,
modifier enabled for render or viewport, not in edit modes, becomes curves of
the emitter (export.py write_particle_hair): co_hair keys (every key kept; past
a strand's cache the previous key, as Cycles), children instead of parents,
the viewport's Display Amount, radius by length along the strand with Radius
Scale halved (Cycles treats it as a diameter), shape, close tip, the system's
material slot, Random numbered across systems. Kernel rules found missing on
the way, all now as Cycles: a ray ignores every segment of the curve it leaves
(`RaySelf`; Cycles' self primitive for curves is the whole curve), ribbon hits
nearer than 2 r are passed on Metal too, hits on Catmull-Rom end caps are
passed, linear curves get sphere caps, a Curves object whose first curve is
poly is linear thick curves, and on curves each closure samples with its own
normal as Ng with no bump term (ribbons were 5 to 12% dark in indirect light
without it). Tests `blend_particle_hair` (ribbons, 0.2% limits) and
`blend_particle_hair_thick` (3D curves: Cycles' own CPU and Metal differ by
0.54% there, so 0.4% / 0.6% limits; Parhelion 0.20% / 0.50%). Per-strand UV,
vertex colour and Generated attributes from the emitter followed in CA6
(15-Dec-26, test blend_particle_hair_attributes).

### 3.15 Cycles coverage audit (CA, 12-Dec-2026)

Owner's rule: Parhelion must be a drop-in Cycles replacement on macOS, and a
setting it can't follow must be reported, never ignored. Four read-only passes
compared Cycles 5.3.1's sync code (`intern/cycles/blender`: sync.cpp,
object.cpp, mesh.cpp, curves.cpp, light.cpp, shader.cpp, camera.cpp) and
properties.py with what the add-on exports and the renderer reads. Each gap is
listed once, in the batch that fixes it, most-used first within a batch.

Two plumbing faults found on the way:
- Renderer warnings outside material compilation (lights in app/cli.cpp
  `unsupported()`, world failures, IES, light graph failures) go to stderr,
  i.e. server.log only, and never reach Blender. They must go into
  `load_notes`.
- `scene_export.settings()` takes `warn` and never calls it.

**CA1. Wrong today, small fixes (do first).**
| Gap | Cycles | Fix |
|---|---|---|
| Adaptive threshold not ×5; 0 means automatic (1/samples); auto min samples formula | scene/integrator.cpp:494-525 | done |
| Light temperature colour | blender/light.cpp:52-56 | done (test ca1_lights) |
| World Max Bounces, Cast Shadow exported but not read | blender/light.cpp:137,142 | done: read, applied to world light samples as Cycles. Matches since CA5 (15-Dec-26): a constant world is not a light in Cycles |
| Spot cone with non-uniform object scale | scene/light.cpp:186-195 | done for X = Y scale (test ca1_lights, 0.009%); X != Y warned (elliptical in Cycles) |
| Linear colour spaces other than Rec.709 read as Rec.709 | shader.cpp:926 | done in CA7 (15-Dec-26): the export converts through OCIO |
| Spurious spot `use_square` warning | not synced | done |
| Render region | | done (12-Dec-26): only the region is rendered (KernelParams full_*), in final renders and in the viewport (Ctrl B, or the scene's region in the camera view) |
| Denoising Quality, Prefilter, Passes; viewport denoising | | done (12-Dec-26): `--denoise-quality/-prefilter/-guides`; the viewport's denoiser from its start sample, as Cycles' render scheduler. Use GPU and OptiX/DLSS: not applicable on a Mac (OIDN picks the Metal GPU) |
| Point-cloud warning given twice | | done |
| Renderer warnings outside materials reach only server.log | | done: lights, world, light graphs, IES and colour-space notes go to Blender |

**CA2. Missing and silent: warn now, implement in the batches below.** Every
item in CA3-CA7 gets a warning in the same change that lists it, until it is
implemented: passes enabled but not produced, film transparent, holdout and
indirect-only, shadow catcher, light/shadow linking, light groups, AOVs,
cryptomatte, world volume (a world with only a volume renders black with no
message; deformation motion is done for meshes, Curves objects and particle hair, 13-Dec-26),
adaptive subdivision (done 15-Dec-26), smoke domains, dispersion, `from_instancer`, animated
seed, time limit, view-layer overrides and per-layer samples and denoise,
material settings (done 15-Dec-26, emission_sampling too), Fast GI, custom OSL camera (n/a, warned 15-Dec-26), curves-object attributes. Shadow catcher, dispersion and `from_instancer` done 15-Dec-26.

**CA3. Film and passes.** Done 16-Dec-26 on Metal (docs/CYCLES_SETTINGS.md, "View layer
passes"): the light, data, AOV, Cryptomatte and light-group passes are a strided film
(`KernelParams::pass_stride`, K_FEAT2_PASSES), written as Cycles' light_passes.h / data_passes.h
and read as pass.cpp. blend_passes compares 24 passes with Cycles' multilayer EXR (most
under 0.4% mean; Glossy Direct, Transmission Indirect follow Combined's own small
differences); addon_passes checks the add-on's render result is the CLI's, bit for bit.
Vector, Shadow Catcher and Render Time followed 16-Dec-26 (test blend_passes_motion; Vector
through Cycles' MOTION_PASS export: frames -1 and +1, no blur). Gaps, warned: Volume
Scatter/Transmit/Majorant (Cycles debug passes of its volume guiding); CPU device (no
extended passes); volume emission in light groups. The film is
reached through the scene table's pointer, so the encoder must `useResource` it: kernels
specialised without the fixed passes otherwise lost most writes (0.25x at 1024 spp).
Film Transparent and transparent glass: done 13-Dec-26 (Metal). Passes: Mist, Vector, Object/Material Index, Emission, Environment, AO, the
diffuse/glossy/transmission/volume direct/indirect/colour passes, Shadow
Catcher, Sample Count; AOV output node and view-layer AOVs; light groups;
cryptomatte; pass_alpha_threshold; Cycles film exposure; animated seed; time
limit; view-layer denoise toggle, denoiser input passes / prefilter / quality;
viewport denoising and viewport adaptive settings.

**Wavefront shadows: split into search and shading (17-Dec-26).** In the viewport (wavefront
integrator, no passes) Amy's face showed magenta, yellow and rainbow streaks where the hair cards
(alpha-textured Principled, transmittance 1 - alpha, grey by construction) shadow it; final renders
(megakernel) matched Cycles. Isolated to the single `k_wf_shadow` as compiled for the scene's
feature set (traversal and the whole node interpreter inlined in one loop): the generic build of
that kernel, the same set's `k_render`, and generated shader code all rendered it right; buffer
fills and a zeroed SVM stack changed nothing; no source error found, so treated as a Metal compiler
fault. A first workaround ran the generic `k_wf_shadow` (5 to 10% slower). Lasting fix, following
Cycles' `intersect_shadow` / `shade_shadow`: shadow rounds of `k_wf_shadow_isect` (opaque test,
then the next K_WF_SH_HITS = 4 transparent hits, Cycles' INTEGRATOR_SHADOW_ISECT_SIZE_GPU, stored
unshaded) and `k_wf_shadow_shade` (crosses them in order with the media between, through
`shadow_walk_hit` / `shadow_walk_miss` in integrator.h, the same steps as the megakernel's
`shadow_transmittance(_volumes)`); rays that go on are queued to the next round, the last round
finishes them in place. Rounds: ceil((transparent bounces + volume bounds + 2) / 4), at most 16;
scenes without alpha or media run round 0's search only. Memory: 104 bytes a path more (about
210 MB at the 2M-path pool), only for scenes with alpha or media. Amy, specialised kernels: clean
(chroma error against the megakernel 0.0067; broken 0.0225, generic workaround 0.0080), and
faster (960x540, 64 spp: 2.48 to 2.62 s against 2.77 s before, 2.92 to 3.05 s with the
workaround). Shadow node mask (Cycles' KERNEL_FEATURE_NODE_MASK_SURFACE_SHADOW, kernel/svm/types.h
K_NODE_MASK_SHADOW): shadow rays evaluate graphs without the RAYTRACE group (AO gives 1, Bevel
the normal, Raycast no hit) and write no AOVs. `k_wf_shadow_shade` builds the interpreter with
that mask (template argument NM of material_eval_call, svm_run, svm_step), so it carries no
tracing nodes; the megakernel keeps one full interpreter for all its off-path evaluations and
generated code is shared, so both also skip those nodes at run time for K_LP_SHADOW paths.
Before, Parhelion traced them for shadow rays. Test blend_shadow_nodes (tools/make_blend_tests.py
shadow_nodes): spheres made transparent by AO and Raycast cast no shadow, 0.003% (mean) and
0.03% (blocks) from Cycles. No Amy regression test (the scene is the
user's; small alpha-card scenes did not reproduce it); the wavefront tests check the split
against the megakernel.

**Baking.** Done 16-Dec-26 on Metal (docs/CYCLES_SETTINGS.md, "Baking"). The add-on's
`RenderEngine.bake` reads Blender's BakePrimitive/BakeDifferential/BakeSeed passes and writes
them as a texel file. The server bakes it (`--bake FILE --bake-type T --bake-filter N
--bake-object NAME --bake-size W H [--bake-camera] [--bake-seed]`): film pixel = texel. The kernel
(`bake_start` in integrator.h, Cycles' init_from_bake) jitters the barycentrics, converts
Blender's barycentrics to Cycles' and starts the path at the target's triangle (t = 1, from above the surface or
toward the camera). Position and Normal (without SD_HAS_BUMP, `K_MATF_HAS_BUMP`) take the fast path. The filters
are Cycles' filter_closures at the texel (no direct light, no emission, closure classes,
transparency to alpha). The readout (render_output.cpp `bake_image`) is each type's pass in
Blender's Z-up axes. Adaptive subdivision is off while baking, as Cycles. Test addon_bake
(tools/bake_test.py): 25 cases against Cycles' bakes of the same scene, each within Cycles' own
seed-to-seed noise. Gaps: CPU device (error), no denoise of bakes (warned), vertex-colour
seeds' sample pattern.

**CA4. Object flags.** Done 15-Dec-26 (AO distance with CA5's Fast GI).
Shadow terminator geometry and shading offsets, holdout (object and
collection), indirect-only collections, camera and distance culling, ray
visibility for objects, lights and world, instance visibility ANDed with the
instancer's, volume objects' visibility and Object Info: done (13-Dec-26 and
before). Shadow catcher (done 15-Dec-26): Cycles' path split; a camera path
that still sees the transparent background splits at its first catcher, the
main path writes Combined (and the matte before the split), the copy sees only
catchers (K_PATH_CATCHER_PASS, shadow rays skip non-catchers) and writes the
catcher sum, shading the background first under an opaque film; the host
composes as Cycles' film_get_pass_pixel_shadow_catcher, approximate unless the
Shadow Catcher pass is on (the viewport always approximate). Catchers force
the single-kernel integrator; the CPU device warns and renders them as
ordinary objects. Tests blend_shadow_catcher 0.19%/0.45%,
blend_shadow_catcher_alpha RGB 0.34%/1.91% (looser limits: black background),
alpha 0.16%/0.36%. AO distance: read only by Fast GI, so it waits for CA5
(warned).

**CA5. Lights and world.** Done 16-Dec-26 (MNEE added)
- Light and shadow linking: Blender's depsgraph light-linking cache ported
  (`blender/parhelion/light_linking.py`; receiver and blocker sets, 64 emitter
  collections); per-instance KLink table; light samples skip unlinked lights,
  BSDF rays skip them past the camera; shadow rays ignore non-blockers; Cycles'
  shadow-linking pass adds shadow-linked emitters met by BSDF rays. A
  restarted shadow ray could overshoot its mesh-light target (33% loss): the
  emitter itself at the ray's end counts as reached, as Cycles' light-prim
  self skip. Tests blend_light_linking 0.06%, blend_shadow_linking. Gaps:
  media receive as the default set (warned); no per-set light trees (noise).
- World volume (tests blend_world_volume, blend_world_volume_graph;
  noise-limited, thresholds 1.2% block, 0.4% mean); world ray visibility
  (done 13-Dec-26).
- World sampling: a world that does not vary with direction is not a light,
  as Cycles' has_surface_spatial_varying (judged from the baked map). This
  fixed the world's Cast Shadow off (+5.3%) and Max Bounces 1 (-0.35%) to
  0.008%, and Fast GI with an AO distance (6.7% to 0.009%).
- View-layer world override and Environment filter (tests
  blend_world_override, blend_environment_off). Gap: the glTF path ignores
  the override.
- Fast GI Replace and Add with world AO factor and distance and the object
  AO distance (tests blend_fast_gi, blend_fast_gi_add). Linking and Fast GI
  run on the single render kernel; its shadow rays (NEE, AO, linking pass)
  share one trace call site (three inlined copies tripled the Metal compile
  to 11+ min).
- Shadow caustics (16-Dec-26): Cycles' MNEE ported (`kernel/mnee.h` from
  `kernel/integrator/mnee.h`): object Cast/Receive and light/world Shadow
  Caustics flags, the manifold walk at receivers replacing NEE for caustic
  lights, Filter Glossy off after a walk, caustic lights culled for rays
  leaving casters after a receiver. Single render kernel (K_FEAT2_MNEE) and
  the CPU device. Test blend_mnee: 0.63% mean / 2.95% blocks, inside Cycles'
  own seed spread (without MNEE: 9.7% / 65%). Gaps: the walk's shader
  evaluation sees approximate Light Path bounce state; no dispersion; a
  textured light shader is evaluated at the original sample point.

**CA6. Geometry and attributes.** Done 15-Dec-26 (gaps in
docs/CYCLES_SETTINGS.md: velocity blur keeps mesh normals; smoke colour and
velocity grids; subdivided meshes' named-map tangents). Velocity blur, Curves
and particle hair attributes, edge/quaternion attributes, named-map
MikkTSpace, smoke domains and the camera's motion toggle and steps landed
15-Dec-26 with tests blend_velocity_blur, blend_curve_attributes,
blend_particle_hair_attributes, blend_mesh_attribute_domains,
blend_tangent_uvmaps, blend_smoke_domain, blend_camera_motion_steps and
blend_camera_motion_off (all under 0.22% block). The camera's extra steps
use the megakernel (wavefront off while they are present).
Generated coordinates from undeformed ORCO (done 13-Dec-26: the add-on
exports the positions before shape keys and modifiers, as the
`.parhelion_orco` attribute, for deformed meshes whose materials read
Generated: the evaluated mesh's rest_position when Add Rest Position is on,
else the original vertices when the vertex count holds, else a warning; the
kernel's svm_generated reads it. Test blend_generated_orco: bent cube,
shape-keyed sphere, waved and subdivided grid with Add Rest Position: block
error 0.09%, 1.0% without. Gap: a changed vertex count without Add Rest
Position follows the deformed surface, warned); deformation motion blur
(done 13-Dec-26), velocity motion blur; attributes on Curves objects and
particle hair (UV, colour, Generated, generic); mesh edge-domain and
quaternion/matrix attributes; MikkTSpace for non-render UV maps; adaptive
subdivision with dicing rate (done 15-Dec-26); smoke domains (Mantaflow grids); camera object
motion toggle and steps.

**CA7. Shading.** Done 15-Dec-26 (gaps noted per item).
Principled dispersion; `from_instancer` UV and Generated; material
use_transparent_shadow, use_bump_map_correction, volume interpolation,
step rate, sampling (done 15-Dec-26: Cycles' shader flags as K_MATF_OPAQUE_SHADOW,
K_MATF_NO_BUMP_CORR, K_MATF_VOL_CUBIC and K_MATF_VOL_DISTANCE/EQUIANGULAR;
Transparent Shadows off makes shadow hits opaque unless the material has a
volume; Bump Map Correction off drops bump_shadowing_term's diffuse part and
maybe_ensure_valid_specular_reflection; Cubic reads grids with
kernel_image_interp_3d's tricubic B-spline (grid_sample_cubic), pads the
volume bounds by 2 voxels as scene/volume.cpp and widens the majorant
footprint; Volume Sampling picks the direct-light method per medium and ORs
them over the stack as volume_stack_sample_method, distant lights always
distance; step rate is n/a, only biased ray marching reads it. Test
blend_material_settings: 0.05% mean, 0.32% block. The blend path also now
gives named-grid Volume objects to the SVM volume compiler, where the fixed
Principled path dropped the grid and rendered uniform density); emission_sampling
(done 15-Dec-26: Automatic light-samples an emitter only when its estimate exceeds
0.5, as Shader::estimate_emission; None is left to BSDF hits with no MIS; Front and
Back mark the triangle light one-sided (bits in KLight e2.w), sample it only from
its emitting side, give it a one-sided cone in the light tree and MIS only from
that side, as triangle_light_sample and SD_MIS_FRONT/BACK; glTF scenes keep
Front and Back for every emitter. Test blend_emission_sampling, every mode and a
mirrored Front panel: 0.13%/0.23%; it guards against bias, not the side choice,
which only moves noise. Gap: Cycles' 0.1 scale for Emission nodes from automatic
conversion); Principled dispersion (done 15-Dec-26: Cycles' bsdf_glass_ior at a
sampled wavelength with dispersion_throughput_weight, once per path; test
blend_dispersion 0.05%/0.18%, 1.17% block without dispersion); `from_instancer`
UV and Generated (done 15-Dec-26: per-instance dupli columns; test
blend_instancer_info 0.02%/0.18%, which also covers Particle Info, Volume Info and
negative emission, now added as Cycles adds it); nodes that make a whole
material fall back while Cycles evaluates them: Integer/Boolean Math, Get
Vector Component, vector/bool/int inputs, repeat and closure zones, Menu
Switch (Cycles inlines these; done 15-Dec-26: the exporter runs a port of
Blender's inline_shader_node_tree, blender/parhelion/inline.py, as Cycles'
sync does, with repeat zones never preserved: groups, reroutes and muted
nodes flatten as before; Switch, Index Switch, Menu Switch and Enable Output
pick their input when the selector is constant and become Mix nodes (a chain
for Index Switch) when it varies; repeat zones unroll; closure zones,
Evaluate Closure and Combine/Separate/Join Bundle resolve; Implicit
Conversion vanishes; constants convert as Blender's DataTypeConversions, the
linked conversions to Boolean as Math > 0; nodes with constant inputs fold
where Blender folds them (Value, the Integer/Boolean/Vector/String inputs,
Math, Integer and Boolean Math, Get Vector Component, Combine/Separate XYZ,
Clamp, string nodes) and the short circuits (And/Or with a constant, Mix
Shader at 0 or 1, products with zero) apply; the inliner's errors and the
Warning node's message go to the graph's "notes", printed as render
warnings. The compiler gains Cycles' int socket type (ints stored as their
bits, NODE_CONVERT FI/IF/IV/CI/VI) and the Integer Math, Boolean Math and Get
Vector Component nodes (K_SVM_INTEGER_MATH, K_SVM_BOOLEAN_MATH,
K_SVM_GET_VECTOR_COMPONENT, ports of integer_math.h, boolean_math.h and
sepcomb_vector.h), and the Integer, Boolean and Vector input nodes. Test
blend_node_inlining (eight materials, one per feature): 0.01% mean, 0.29%
block. Gaps: Python folds no trigonometric, logarithmic or smooth Math
operations, nor Vector Math, Map Range, Mix or textures, so a switch on such
a constant becomes a Mix node (the same image) and a repeat count from one
reports an error; Find in String, Match String and Format String report
an error instead of evaluating; Material Output nodes inside node groups and
AOV outputs are not collected; Warning nodes inside groups and zones report
only when their output is used), Particle/Volume Info (done 15-Dec-26 with Point Info: per-instance particle columns, Volume Info as Attribute nodes), Attribute
object/instancer/view-layer (done 15-Dec-26: the add-on resolves them as
Blender's BKE lookup does, measured against Cycles: a custom property, then an
RNA path; the object before its data; for Instancer a Geometry Nodes
instance attribute, then the instancer, then the object; for View Layer the
view layer, the scene, then the world; scalars become (v, v, v, 1), arrays of
1-4 fill (0, 0, 0, 1), anything else is not found. OBJECT and INSTANCER
values go per instance into a table read by K_SVM_OBJECT_ATTR, VIEW_LAYER
folds to constants; Fac is the average, Alpha w. Test blend_attribute_types:
0.01% mean, 0.13% block. Gaps: only top-level Geometry Nodes instance
attributes (nested instances read the instancer's), no particle-system
specifics, lights read zeros), UDIM/sequence/movie images (done 15-Dec-26: UDIM
tiles as kernel_image_udim_map, a table after the image op; the sequence frame's
file as image_user_file_path; a movie's first frame only, warned for any other.
Gap: Cycles' final renders load only the tiles the UV corners fall in
(Attribute::get_uv_tiles), Parhelion every tile. Test blend_image_tiles
0.09%/0.26%), image colour spaces (done 15-Dec-26: the export converts any space
but sRGB, Linear Rec.709 and Non-Color to scene linear through Blender's OCIO
config, byte images rounded to half as Cycles stores them; a file Blender never
decoded has an empty colour space, which Cycles reads as scene linear, and so does
Parhelion. Test blend_image_colorspaces 0.03%/0.03%), texture mapping panel
(done 15-Dec-26: Cycles' TextureMapping as remapped axes and a Mapping transform,
on every texture node; test blend_texture_mapping 0.01%/0.11%), Vector Displacement (done 15-Dec-26: K_SVM_VECTOR_DISPLACEMENT, Cycles' svm_node_vector_displacement in tangent, object and world space; tangent space uses the default UV map's tangents, or the triangle's dPdu without them, as Cycles; test blend_vector_displacement 0.08%; under Displacement and Bump the bump reads the displaced mesh's tangents, Cycles the undisplaced ones), true displacement (done 15-Dec-26), Huang hair (done 15-Dec-26: K_CL_HAIR_HUANG, a port of bsdf_principled_hair_huang.h with near and far field, elliptical cross-sections and the R/TT/TRT lobe weights; the add-on computes Blender's curve normals, which Python can't read, with a port of its minimum-twist, Z-up and free normals and tilt (blender/parhelion/curve_normals.py, within 3e-5 of Blender's), only when a material needs them; particle hair has none, as in Cycles; as Cycles, hits outside the ellipse are transparent for path rays but not for shadow rays; the model's extra random numbers come from a per-closure LCG seed rather than Cycles' sd->lcg_state; tests blend_hair_huang 0.16%/0.49% and blend_hair_huang_ribbons 0.06%/0.34%); EEVEE-only nodes
(Shader to RGB, Specular) where Cycles leaves them unlinked instead of
dropping the material (done 15-Dec-26: parse_graph drops the node types Cycles' sync never
creates, the EEVEE-only, light-loop, line-style and Squeeze nodes, with their links, and a
Material Output with nothing in Surface renders black as in Cycles instead of falling back;
test blend_eevee_nodes 0.01%); missing images (done 15-Dec-26: an Image or Environment
Texture whose file is gone, or that has no image, renders Cycles' IMAGE_MISSING_RGBA,
magenta with alpha 1, with a warning, instead of the export failing on the image's empty
pixels or the material falling back; seen in tests/scenes/demo/blend/classroom.blend, whose
texture paths go one directory too far up: it now renders as Cycles, all magenta); custom OSL
camera (n/a, warned 15-Dec-26: Parhelion has no OSL; Cycles itself runs it on CPU and
OptiX only); generated images (done 15-Dec-26: the export already wrote their pixels, the
compiler now takes them as Cycles takes builtin images; Blender sets a generated image's colour
space only when it builds the pixels, so the export reads it after saving them, and an empty
colour space is Cycles' auto, sRGB for byte images and linear for float ones; the demo
classroom's coat now matches Cycles, 0.42% mean over the frame at 256 spp; test
blend_image_sources: byte UV grid, float colour grid, blank, a missing file and no image,
0.02% mean, 0.12% block).

**Defaults that already match (no work, listed so they aren't re-audited):**
sampling pattern (Blue-Noise Pure = Automatic for final), pixel jitter,
scrambling distance, min light/transparent bounces, light sampling threshold,
direct light sampling type, volume ray-marching settings, path guiding (CPU
only in Cycles), device and performance settings.

Done when: each item is implemented or, where Parhelion can't follow,
reported in Blender, and a test scene per batch renders against Cycles.
Audit notes: scratch `audit/*.md` (12-Dec-2026).

## 4. Where a Metal-only design can beat Cycles

Cycles already has a tuned Metal backend, including scene-specialised
kernels. Each item below is a hypothesis with the measurement that settles
it. None is assumed.

| # | Hypothesis | Measured by |
|---|---|---|
| H1 | Per-material generated MSL beats Cycles' specialised bytecode interpreter | M3: same scene, generated vs. fallback pipeline, then vs. Cycles |
| H2 | Zero-copy shared buffers cut scene load time and peak memory | M1: time to first sample and peak footprint vs. Cycles |
| H3 | A path-state layout tuned for one GPU family raises wavefront throughput | M3: samples/sec across layout variants |
| H4 | Direct use of Metal ray tracing features (opaque fast path, small shadow payload) lowers trace cost | M2: rays/sec on shadow-heavy scenes |
| H5 | Presenting straight to the layer gives a faster viewport than Blender's | M2: time from camera move to first denoised frame |

H1 is the largest bet and the least certain: Cycles' "full" specialisation
already strips unused node types from its shading kernels.

---

## 5. Validation

### 5.1 Correctness

- **CPU vs. GPU**: same scene, same seeds, images must agree to a tight
  tolerance. Runs in CI on every kernel change.
- **Cycles reference**: a fixed scene set rendered once in Cycles at high
  sample counts, stored as EXR (`tests/scenes/`, regenerated by
  `tools/make_reference_scenes.py` in headless Blender). Per-pixel RMSE
  mostly measures noise, so `parhelion-diff` compares averages instead:
  - **mean rel**: worst channel's relative difference of image means;
    threshold 0.2%;
  - **block rel**: RMS of 16x16 block-mean luminance differences, over the
    reference mean luminance; threshold 0.5%.

  Noise floor at the test sample counts (PARHELION against itself, two seeds,
  Cornell 4096 spp): 0.007% mean, 0.15% block. The thresholds leave about
  3x headroom and catch the grazing-shadow bug found in M1 (0.28% / 1.26%).
  Exception: `dense` (M3) has a block noise floor of about 1.1% at 2048
  spp (PARHELION 2048 vs. 16384 spp: 0.88%; against Cycles: 1.04%), so its
  block threshold is 2.5%. It caught a 11.7% difference from faces
  coplanar with the floor (fixed in the scene, docs/benchmarks.md).
- **Half-size test renders** (11-Dec-26): the ctest comparisons render at
  `--resolution-percentage 50` against `<scene>_cycles_half.exr`, which
  `tools/make_test_references.py` renders from the saved reference
  `.blend` (all 35 in about 4.5 min of Cycles, against 25 min at full
  size). Each 16x16 block still averages 256 pixels at the same samples per
  pixel, so the noise floor and the thresholds are unchanged (Cornell: 0.111%
  block at half size, 0.113% at full); only detail finer than two pixels
  goes unchecked. The full-size references stay for the benchmarks; rerun
  the tool whenever a reference is regenerated.
- **GPU resets fail the render, not the image** (11-Dec-26): a Metal
  command buffer that faults, or is discarded because another process's
  work reset the GPU ("victim of GPU error"), used to drop its samples
  silently, so a test failed with a block error and an unchanged binary
  passed on rerun (`wavefront_nodes_volumes`, `cycles_lights_sized`). It
  happens: macOS logged GPU restarts today from `avconferenced` (three)
  and from our own processes (a "CDM Kill timeout" and a page fault at
  address 0, in /Library/Logs/DiagnosticReports/gpuEvent-*). Every
  command buffer is now watched; `finish()` throws `GpuError`, the CLI
  renders again once when the error is not our own fault (page fault,
  stack overflow) and exits 1 otherwise, and the viewer restarts its
  accumulation. The first full ctest with it (-j4) retried three renders
  (one GPU hang, two victims) and they passed. Not yet found: which
  kernel read address 0 (one report, under four concurrent cold
  compiles; Metal shader validation did not finish compiling the kernel
  in 30 min). Also open: one `wavefront_subsurface` mismatch under load
  (0.0125% block, no GPU error), not repeated in 24 runs under load.
- **GPU work lost without an error (open, 11-Dec-26).** In the stage B
  full ctest (-j4, on battery), `wavefront_lights_tree`'s megakernel
  render came out 19% dark: a band of the image (about x 480-640, rows
  30-479 of 640x480) had no samples at all, while the rest matched to the
  bit. No command buffer reported an error and no gpuEvent was logged.
  That render had waited 2.3 s for its specialised kernels (cold compile
  under load); rerun alone it is exact. So some threadgroups of a
  dispatch never wrote, silently. Likely the same cause as the
  `wavefront_subsurface` mismatch above. Next: check each command
  buffer's status and the dispatch sizes after kernel swaps, and add a
  check that every pixel's sample weight equals the samples rendered
  (cheap, catches it in every render).
- **Analytic tests**: white furnace (energy conservation per lobe),
  furnace with each light type, reciprocity checks for BSDFs.

### 5.2 Scene set

Cornell box; a material grid (each Principled input swept); an HDRI-lit
object; a many-light interior; and Blender's public benchmark scenes that
survive glTF export with their look intact.

**pbrt-v4 scenes (local only, downloaded 11-Dec-26).** Six folders of
`mmp/pbrt-v4-scenes`, fetched by sparse clone to
`~/Developer/scenes/pbrt-v4-scenes/` (764 MB with git data). Never
committed to this repo. Removed 12-Dec-26 at the owner's request: the
textures the converted scenes use were copied into each
`converted/<scene>/textures/` and relinked relatively, so only the
converted scenes remain (converting again needs a new sparse clone).
All but `bmw-m6` then moved to `external/scenes/<scene>/` (12-Dec-26);
`bmw-m6` and the Cycles 5.2.3 references (`parhelion-refs-5.2.3`) were
deleted, and `~/Developer/scenes/` is gone. `tools/pbrt_to_blend.py` (11-Dec-26) converts
them in headless Blender (1 to 4 s each) to `~/Developer/scenes/converted/`;
Cycles renders the reference from the converted `.blend` and PARHELION
renders the same file. Mapping: pbrt's left-handed world mirrored in x
when the camera needs it, face winding by pbrt's normal rules,
equal-area environment maps resampled to equirectangular (32-bit float),
materials to Cycles nodes (coated ones as Principled coat, conductors
with physical eta/k, subsurface as random walk with the albedo inverted
through Cycles' remap), homogeneous media as Volume Coefficients. NanoVDB
media through their OpenVDB originals (below). Not converted: measured BSDFs (grey fallback), curves,
cropwindow, dispersion.

First comparisons (25%, 64 spp) found three PARHELION bugs that no test
scene exercised:
- *Rolled cameras* rendered with the wrong roll: the render camera was
  rebuilt as an orbit camera about +Y. Fixed (`OrbitCamera::up`; level
  cameras unchanged to the bit).
- *Non-finite environment pixels* (a half-float EXR whose sun exceeds
  65504) turned the whole image into NaN. Fixed: such pixels are black,
  as in Cycles.
- *Coated diffuse* (`bmw-m6` car paint) looked about 10% darker than in
  Cycles at 64 spp: noise, not a bug. Probes (a sphere with the paint and
  four variants, under white light, a sun and the scene's map) match
  Cycles to 0.4% or better; at 1024 spp the car matches in the mean
  (0.3%), but two seeds of one renderer differ by 3% in the mean and
  21% per block. The map's sun (radiance up to 77 000) dominates:
  three directly visible pixels hold 10-17% of a probe image's light,
  and the sharp coat reflects it only through BSDF samples. Sun energy
  in those pixels: Cycles 580 +- 34, PARHELION 598 +- 73 (4 seeds).
  Comparisons on this scene need the sun clipped or far more samples.
`crown` (3.6 M triangles, 12 area lights, gems with absorbing media) and
`head` (textured random-walk skin, depth of field) match Cycles by eye;
the depth of field matches by a measured background gradient.

Against Cycles 5.3 (11-Dec-26, D20; 10% size, 1024 spp, two seeds each):
`dragon_50` within 0.16% of Cycles in the mean (was +1.3%) and
`contemporary-bathroom` within 0.02% (was +0.6%), blocks within the
seed spread. Found and fixed on the way:
- *Ray offset stepped over thin glass.* The Wächter-Binder offset used
  256 ulps (about 0.1 mm at a few metres) and skipped the bathroom lamp
  globes' 0.1 mm walls: light from the 7000 W filaments arrived as
  direct light, unclamped, through one refraction instead of two
  (pixels up to 1256 where Cycles has 15). Now 16 ulps
  (`offset_component`); the hit point comes from barycentrics with its
  own error bound, so the larger margin was not needed.
- *Bump on a coated material bumped the coat.* Cycles links an unlinked
  Coat Normal to the geometry normal, so a bump on Normal leaves the
  coat smooth; PARHELION used the bumped normal for the coat (the
  bathroom's tiled floor 15% dark next to the tub). The sheen normal
  now leans to the coat normal for every material, as Cycles' does.
- *Cycles 5.3 kernel changes ported:* the coat has no energy
  preservation and tints at angle by `pow(tint, ior / cos_t)`; layer
  attenuation is per channel, `clamp(w - albedo, 0, w)`, with the
  specular layer's albedo taken as its largest channel; thin glass
  transmission roughness drops the square root; the Oren-Nayar
  multiple-scattering term uses the albedo once (5.2 squared it).
- *Smooth thin glass off camera rays* (5.3's
  `bsdf_thin_glass_transmission_setup`): a Transparent closure
  (`K_CL_TRANSPARENT_PASS`): shadow rays cross it with its transmittance
  (thin-walled meshes are now alpha geometry for shadow rays,
  `K_MATF_THIN_GLASS`), bounced paths pass through without a bounce, and
  past the bounce limit paths still pass, as with Cycles'
  terminate-after-transparent. Probes (a smooth thin pane over a floor;
  sun, point and area light; caustics on and off) match Cycles 5.3 to
  0.01%; before, the floor under the pane was 21-65% dark. A rough pane
  (roughness 0.2) is unchanged and matches too.

| Scene | Tests | Licence, credit |
|---|---|---|
| `contemporary-bathroom` | interior speed; one RGL measured `.bsdf` (satin) | CC0, Mareck via Blend Swap 13303 |
| `bmw-m6` | coat, car paint, environment light | CC0, tyrant monkey via Blend Swap (licence file in the folder) |
| `head` | skin subsurface | CC-BY 2.0, Infinite Realities; environment CC0 (Poly Haven) |
| `sssdragon` | subsurface at three densities (`dragon_10/50/250.pbrt`) | Stanford 3D Scanning Repository dragon (Stanford's own terms, not checked yet); environment by Bernhard Vogl (terms not checked) |
| `crown` | caustics through gems, gold | none stated; model by Martin Lubich (loramel.net) |
| `explosion` | heterogeneous emissive volume (`fire.nvdb`) | none stated; from the OpenVDB sample volumes, whose `.vdb` original Blender can read |

`explosion` goes through the OpenVDB original, `fire.vdb` (downloaded
11-Dec-26 from the OpenVDB website's sample models, 28 MB; deleted
12-Dec-26, since both renderers read the baked `fire_cycles.vdb` instead; same grids, bounds and voxel
count as `fire.nvdb`; no NanoVDB reader needed): `pbrt_to_blend.py --vdb
DIR` makes a Blender volume object in World space whose material is
Volume Coefficients over Attribute nodes, with pbrt's emission (sigma_a
times a peak-normalised blackbody) baked per voxel into three grids of a
new `.vdb`. `blend_to_parhelion.py` now exports volume objects: float
grids as raw files, the volume material's graph on a box around them.
At 1024 spp PARHELION matches Cycles (whole image 0.5%, fire 1%, smoke
2% against a 3.7% seed spread), but takes 168 s on Metal where Cycles
takes 14 s on the CPU: a stage B speed item.

Found on the way:
- *Volume space.* Blender's default Object space makes Cycles rescale a
  volume object's coefficients by its scale; PARHELION does not (18-21%
  more emission in Cycles on this object, scaled 1.6 on one axis). The
  converter uses World space, as pbrt's coefficients are; the exporter
  warns on Object space with a scale other than 1.
- *Graph media over grids: majorants below the density* (fixed). A
  graph medium's majorant came from its graph on a 49^3 lattice; a grid
  finer than that has peaks between lattice points (here 89 of 3255
  occupied cells, up to 6.5 times below the true density). Graph media
  that read grids now also evaluate the graph at every voxel of those
  grids, with cells sized as for a density grid (`volume_majorant_grid`).
  It did not change this scene's mean beyond noise.

### 5.3 Speed

Samples per second and time to a fixed noise level, against Cycles (Metal,
hardware ray tracing on, full specialisation) on the same machine and
resolution. Target: at least 1.5x Cycles on the surface scenes by the end
of M3. Numbers are recorded per milestone in `docs/benchmarks.md`.

---

## 6. Milestones

| | Deliverable | Done when |
|---|---|---|
| M0 | Repo, build, window, compute kernel, progressive accumulation, orbit camera, analytic spheres, CPU reference build, section 8 probes answered | Converged image; CPU and GPU images match |
| M1 | Triangle meshes through Metal ray tracing, instancing, glTF load, diffuse, direct-light sampling with MIS, HDRI, EXR/PNG output | Cornell box matches Cycles within threshold. **Done 10-Dec-26** (section 10) |
| M2 | Principled BSDF, textures, normal maps, alpha cutouts, all light types, AgX and EDR display, CLI batch render | Material grid matches Cycles; H2, H4, H5 measured. **Done 10-Dec-26** (section 10); sheen deferred |
| M3 | Scene-specialised kernels, wavefront integrator with compaction and material sorting, background kernel compilation, a dense many-material test scene | Speed target in 5.3 met or the premise is reviewed; H1, H3 measured, H4 retested. Re-scoped 10-Dec-26 (D13). **Done 10-Dec-26** (section 10) |
| M4 | Light tree, adaptive sampling, denoising, render passes, homogeneous and heterogeneous volumes, random-walk subsurface; added 10-Dec-26: thin film, anisotropy, sheen, car-paint flakes | A production still renders end to end from the CLI. **Done 10-Dec-26** (section 10) |
| M5 | Node graphs from Blender (3.10): every Cycles shader, texture, input and utility node that applies to meshes, world and volume graphs, the missing Principled options and sized lights; MSL generator tested against the interpreter (H1). Approved 10-Dec-26 (D15) | Every node in 3.10 matches Cycles on its probe scene; the M4 scenes keep their images and speed; a node-heavy still renders end to end from the CLI |
| M6 | Blender add-on (`RenderEngine`, final and viewport), hair as native Metal curves with the hair BSDFs (roadmap 22), multi-level instancing (roadmap 21), motion blur with rolling shutter (moved from M5, D15). Planned 12-Dec-26 (3.14); D21 to D23 approved 12-Dec-26, D24 (licences) open; steps 1 (direct export), 2 (render server) and 3 (add-on, final render) done 12-Dec-26 | A `.blend` renders from inside Blender (3.14 step 3); viewport latency measured (step 4); hair, instancing and motion blur match Cycles on their probes |
| MC | Caustics (3.11), requested 10-Dec-26 alongside M5: Cycles' Filter Glossy, sample clamping and caustics toggles; Cycles' MNEE shadow caustics; then pbrt-v4's BDPT and SPPM as opt-in integrators; then Tungsten's light tracer, PPM, volumetric photon beams and planes, and Metropolis (PSSMLT, multiplexed, reversible-jump; 3.11 step 4, added 12-Dec-26). **Step 1 done 10-Dec-26:** Filter Glossy, clamping and both toggles match Cycles (tests `cycles_caustics*`); Cycles multiplies the clamp values by 3 internally. **Priority** (10-Dec-26): next after M5 step 4 and the sampler work; MNEE gains the unbiased completion option, and LuxCore-style hybrid light tracing, VCM (SmallVCM MIS) and a photon caustic cache join the opt-in set (docs/renderer-study-notes.md) | Each Cycles feature matches Cycles on its scene; the opt-in integrators converge to the path tracer's image on caustic scenes without Filter Glossy or clamping |
| MP | Cycles parity on Metal (3.12), requested 10-Dec-26: depth of field and other cameras, filters, light-path limits, visibility, film transparency, shadow catcher, passes, AOVs, light groups, Cryptomatte, light and shadow linking, portals, OpenVDB, point clouds, Gaussian splats, displacement, baking. DOF first, after the Sobol sampler; DOF done 11-Dec-26 | Each feature matches Cycles on its probe scene; scenes that do not use a feature keep their speed (compiled out) |
| PG | Path guiding on the GPU, requested 10-Dec-26 as a priority with MC: Cycles guides only on the CPU (Open PGL), so its Metal backend has none. Learned directional distributions (Practical Path Guiding SD-trees, or a hash grid of von Mises-Fisher mixtures), trained progressively during the render, MIS-combined with BSDF sampling; surfaces first, then volumes. Prototype on the CPU device, then Metal (docs/performance-roadmap.md) | Unbiased: Cycles tests pass with guiding on; lower error than unguided at equal time (equal-time benchmark) on interior, indirect-lit and caustic scenes; no loss on simple scenes |
| MB | Materials beyond Cycles (3.13), requested 11-Dec-26: Ashikhmin-Shirley, DreamWorks fabric, MERL measured BRDFs, Fourier tabulated BSDFs | Each matches its paper or reference implementation and passes white furnace, reciprocity and chi-square tests; scenes without them keep their images and speed |
| RS | ReSTIR (3.6), requested 11-Dec-26: ReSTIR DI at the camera hit, then ReSTIR PT for indirect light; environment-map MIS compensation alongside | Lower error than the light tree at equal time on `many_lights` and `lights_sized`; unbiased mode matches Cycles within noise |

M0 to M3 are the core. M4 and M5 items are independent of each other and
can be reordered or dropped. MC and PG are the priority quality work
(10-Dec-26): they are what Cycles on Metal lacks.

---

## 7. Risks

| Risk | Mitigation |
|---|---|
| Shader compile time stalls the first render | Async compile, generic fallback, binary archive (3.5) |
| Long dispatches freeze the UI | Adaptive samples per dispatch (3.4) |
| No gain over Cycles after wavefront | M3 gate; fall back to goals 1, 3 and 4 as a learning renderer, or stop |
| Kernel headers drift so only one target builds | CPU vs. GPU test in CI from M0 |
| Matching Cycles exactly consumes the schedule | Per-scene RMSE thresholds, not pixel identity; document known differences |
| Scope growth in M4/M5 | Each item ships alone or is cut |
| Metal driver or compiler bugs | Keep the CPU build as the arbiter; minimal repro cases filed early |
| GPU resets from other processes drop samples | Command buffers watched; CLI retries once, fails loudly otherwise (5.1) |

---

## 8. To confirm in M0

Answered 9-Dec-2026 from `parhelion-probe` on the M4 Pro (macOS 27.2.1) and
from the macOS SDK headers (Command Line Tools SDK). Open items move to
the milestone that needs them.

| # | Question | Answer | Status |
|---|---|---|---|
| 1 | Curves and motion in acceleration structures | Curve and motion-curve geometry descriptors: macOS 14. Motion triangles, motion instances: macOS 12. Indirect motion instances: macOS 14. M4 Pro reports Apple9 and `supportsRaytracing`. Limits not yet measured | Limits: M5 |
| 2 | MetalFX temporal denoised scaler | Classic `MTLFXTemporalDenoisedScaler` is macOS 26 and does **not** need the Metal 4 command model (a separate `MTL4FX` variant exists). Supported on the M4 Pro, input scale 1.0 to 3.0. Inputs: color, depth, motion, diffuse and specular albedo, normal, roughness; optional specular hit distance. M4: run once on a still with no history it is blotchy and darkens lights by 20-30% (3.8) | Previews only; viewport retest with history: M5 |
| 3 | Metal 4 command model | `MTLGPUFamilyMetal4` supported on the M4 Pro. Benefit for compute not measured; D5 unchanged (classic API) | Moved to M5 (not measured in M4) |
| 4 | Buffer and dispatch limits | Recommended working set 17.8 GiB, max single buffer 13.3 GiB (24 GB machine). The viewer adapts samples per dispatch to a 12 ms GPU target; no stalls seen at 2560x1440 | Path-state sizing: M3 |
| 5 | Binary archives with function constants | Not tested. Offline `.metallib` builds need full Xcode (see D9) | Moved to M5 (not tested in M4) |
| 6 | Open Image Denoise Metal device | Metal device since 2.2.0, macOS 13+. M4 uses Blender 5.2's OIDN 2.5 at run time with the default device; input is copied, not shared | Answered; zero-copy input not tested |
| 7 | M1/M2 software traversal cost | No M1/M2 machine available | Open |

Other facts found on the way:

- `MTLCompileOptions.mathMode` (macOS 15+) replaces `fastMathEnabled`. The
  kernel is compiled with `MTLMathModeSafe` so it tracks the CPU build.
- Only Command Line Tools are installed, which has no `metal` compiler.
  The kernel is therefore compiled from source at start-up (see D9).

---

## 10. Results

### M5 (in progress)

**Step 1 (10-Dec-2026): graphs exported and loaded.**
- `tools/export_scene.py` (headless Blender) writes the graphs of every
  material, the world and lights with nodes into a manifest's `graphs`.
  Sockets are keyed by identifier, since names repeat (the Mix node has
  `A_Float`, `A_Vector` and `A_Color`). Color Ramp and curve nodes also
  carry the 256-entry tables Cycles bakes, evaluated by Blender. All 14
  reference manifests now have graphs (`make_reference_scenes.py` writes
  them too); the glTF files and Cycles references are unchanged.
- `scene/graph.cpp` parses graphs and maps a Principled-only graph onto the
  fixed path: constant inputs, plus the glTF texture layouts (base colour
  and its alpha, emission, roughness and metallic as green and blue of one
  image, tangent-space normal map, UV tangent), and Principled Volume.
  `--materials auto` (the default) uses it per material and falls back to
  glTF otherwise; `compare` prints field differences.
- Result: 145 of 148 materials come from graphs; the three flake paints
  fall back (their Coat Normal is linked). Every graph material equals its
  glTF + manifest material, and renders are bit-identical on 13 scenes;
  `many_lights` differs by at most 1e-6, because glTF stores emission as
  a rounded factor times strength. `graph_<scene>` tests check both.
- Found on the way: the older `.blend` files hold Subsurface Scale 0.005
  where the scene script now sets 0.05. It has no effect (Subsurface Weight
  is 0), so the comparison ignores inputs of lobes whose weight is 0.

**Step 2 (10-Dec-2026): closure list in the kernel.**
- `kernel/bsdf.h` has a closure list, `ClosureList` (8 closures), next to
  the fixed Principled lobes. `bsdf_eval`, `bsdf_sample`, the subsurface
  pick and the denoising passes cover both: the fixed lobes first, then
  the list, under one sample-weight sum and one MIS sum. The list compiles
  in only with `K_FEAT_CLOSURE_LIST`, so scenes without it keep the M4
  kernel. `--closure-list` moves every Principled lobe into the list
  (`K_MATF_CLOSURE_LIST`), which tests the list on all scenes.
- What was tried first: Principled on the list alone, fixed lobes
  removed. That was 11 to 43% slower (diffuse-only `cornell` worst): a
  run-time-indexed array lives in stack memory on the GPU, and each lobe's
  type is no longer known at compile time. Unrolled loops with constant
  indices were slower still. So the plan's fallback applies: Principled
  keeps the fixed path, and the list serves the node closures of step 4.
- The list is a separate struct passed by reference. Inside `Bsdf`, which
  is passed by value, every call copied the array (list mode 20x slower);
  passing `Bsdf` by reference cost the fixed path 6% on `advanced`.
- Images: the default path is bit-identical to M4 on all 14 scenes; list
  mode matches within 1e-4 (float sums in another order), also in the
  Denoising Albedo, Denoising Normal and Normal passes and on the CPU.
  `closure_list_<scene>` tests check it.
- Speed, default path against M4, alternating runs of both binaries:
  within 1% on every scene checked. List mode, at 1024 spp:

  | Scene | fixed | `--closure-list` | ratio |
  |---|---|---|---|
  | `cornell` | 109.8 | 71.4 | 0.65x |
  | `hdri_spheres` | 265.9 | 201.6 | 0.76x |
  | `material_grid` | 248.4 | 220.4 | 0.89x |
  | `textures` | 155.6 | 145.7 | 0.94x |
  | `lights` | 90.9 | 55.7 | 0.61x |
  | `dense` | 49.8 | 42.6 | 0.86x |
  | `advanced` | 174.6 | 165.4 | 0.95x |
  | `sheen` | 940.3 | 893.9 | 0.95x |
  | `carpaint` | 417.0 | 365.6 | 0.88x |
  | `subsurface` | 103.1 | 102.9 | 1.00x |
  | `many_lights` | 268.2 | 250.1 | 0.93x |
  | `volumes` | 93.3 | 89.0 | 0.95x |
  | `volume_grid` | 112.4 | 112.2 | 1.00x |
  | `production` | 19.6 | 19.3 | 0.98x |

  (Msamples/s.) The list costs most where shading is most of the work
  (simple diffuse scenes). Node graphs pay it; Principled graphs do not.
- `parhelion-diff --layer -` now names the main image, as `--ref-layer -`
  did.

**Step 3 (10-Dec-2026): interpreter, compiler, input and utility nodes.**
- `kernel/svm/` holds the bytecode format (`types.h`), the pure node
  functions ported from Cycles 5.2 (`math.h`, D17) and the interpreter
  (`svm.h`, `K_FEAT_SVM`). Per material: a constant table, then nodes;
  operands are 16-bit stack slots or constants. Values are in Blender
  axes. A Principled BSDF node writes the fixed path's inputs plus normal,
  coat normal and tangent overrides, so graphs that feed Principled keep
  the fixed lobes (step 2).
- `scene/svm_compiler.cpp` compiles a graph, with Cycles' implicit
  conversions, folding of constant subgraphs (run on the host through the
  same interpreter) and Cycles' node deduplication where it changes
  results (two equal Image Texture nodes share "Alpha linked").
  Order under `--materials auto`: fixed path, then bytecode, then glTF;
  `--materials svm` tries bytecode first.
- Nodes: everything in the table row, plus Tangent and RGB to BW.
  Geometry's Pointiness and Random Per Island fail to compile (not done
  in step 6: Blender computes them in its sync code);
  Attribute supports the Geometry type; image texture mapping must be
  identity. Float images load from EXR.
- Geometry data: the exporter copies UV maps, colour and generic
  attributes to `_HX_<n>` float attributes for the glTF export
  (`export_attributes`) and records their names, the render UV and colour
  attribute, texture spaces, and per object its colour, pass index,
  random number (Cycles: `hash_uint2(hash_string(name), 0)`) and matrix.
  Named UV maps or tangents a mesh lacks fall back to the glTF ones; other
  UV maps get Lengyel tangents (MikkTSpace stays on the render UV).
- `nodes_inputs`: 133 emission probes (quads and non-uniformly scaled
  spheres, 1800x800, 256 spp). Against Cycles: 0.0018% mean, 0.08% block;
  every probe within 1.2% (texel-edge anti-aliasing). The probe found:
  missing normalisation after object normal transforms (Normal coordinate,
  normal maps), MIRROR extension clamped instead of folded, Object Info
  Random, and that Cycles premultiplies straight-alpha byte images in 8
  bits with truncation (`texel_rgba8_premul`, now also on the fixed path).
- Default path: bit-identical on all 14 scenes, same speed (`cornell`
  111.8, `textures` 154.1, `advanced` 175.8 Msamples/s). `svm_<scene>`
  tests check that bytecode renders the fixed path's image (1e-5); 93 of
  93 tests pass.
- Speed of bytecode, first version against the fixed path (`--materials
  svm` against the default, 1024 spp): 0.43x on `cornell`, 0.73x on
  `textures`, 0.89x on `advanced`. Throwaway experiments on `cornell`
  split the gap: running the graph for every light sample (48 to 66
  Msamples/s), the whole interpreter compiled in although the scene
  uses two opcodes (66 to 93), and the Principled op loading all 29
  inputs (93 to 117, the fixed path's speed). The stack size (255 or 32
  floats) made no difference. Changes:
  - Node groups are kernel features (`K_FEAT_SVM_UTIL`, `_COORD`,
    `_IMAGE`, `_NMAP`, and `_IMAGE_X` for Closest, Cubic, Box, Sphere and
    Tube), set from the opcodes a program keeps after folding.
  - The Principled op carries only inputs that vary (a mask, then their
    refs); constants are packed into the material, which the kernel
    starts from. A program left with nothing to run is dropped: the
    material is then the fixed path's. This also makes `--multiscatter`
    apply to bytecode materials.
  - Light samples run the graph only when emission or alpha vary
    (`K_MATF_SVM_LIGHT`), shadow rays only when alpha varies
    (`K_MATF_SVM_ALPHA`); constants come from the packed material.
  - Bilinear images wrap each axis once and test the texel format once,
    as `texture_lookup` does; in-range indices skip the integer modulo.
    Default UV and position are computed once per program, and constant
    Principled inputs no longer fill the constant table.
- Result (best of three interleaved runs, Msamples/s; other sessions'
  renders were waited out):

  | Scene | fixed | bytecode | ratio | bytecode materials |
  |---|---|---|---|---|
  | `textures` | 155.3 | 142.5 | 0.92x | 5 of 5 |
  | `advanced` | 177.4 | 171.2 | 0.97x | 6 of 24 |
  | `production` | 20.5 | 18.5 | 0.90x | 2 of 13 |

  The other ten M4 scenes have only constant graphs, so every material
  takes the fixed path and runs at its speed (1.00x within noise). Images
  are unchanged: `nodes_inputs` against Cycles as before, the default
  path bit-identical on all 14 scenes, 96 of 96 tests pass. What is left
  on `textures` is mostly image sampling (stubbing the lookups gives
  0.96x). Because constant graphs no longer run bytecode, the `svm_<scene>`
  tests now exercise the interpreter only on `textures`, `advanced` and
  `production`; step 4's `nodes_closures` probe covers the Principled op
  with linked inputs.

**Step 4 (10-Dec-2026): closure nodes, Mix and Add, Principled extras.**
- Closure trees compile to `K_SVM_CLOSURE` ops (`kernel/svm/closure.h`,
  `K_FEAT_SVM_CLOSURE`), ported from Cycles 5.2's `svm/closure.h` (D17).
  Mix and Add Shader fold into per-closure weights at compile time
  (Cycles' `w*(1-fac)`, `w*fac`, with varying factors on the stack). The
  BSDF nodes append closures to the closure list of step 2; Emission,
  Background, Transparent, Holdout, Ray Portal and Subsurface Scattering
  accumulate into `SvmClosureOut`. A Principled BSDF in the tree keeps
  the fixed lobes, scaled by its weight.
- New closures (`K_FEAT_CL_EXTRA`, `kernel/bsdf.h`): GGX and Beckmann
  refraction, thin-wall glass transmission, Lambert and rough
  translucent, Oren-Nayar (EON), diffuse and glossy toon, velvet
  (Ashikhmin) and Ashikhmin-Shirley. Beckmann microfacets (D, lambda,
  VNDF sampling) and the physical conductor Fresnel (n, k) join the GGX
  code. Glossy, Glass, Refraction and Metallic take every distribution
  Blender offers.
- Transparency in trees: transparent, portal and the Principled's
  `1 - alpha` share one pass-through probability against the other
  closures' sample weights. Shadow rays see the transparent colour
  (transmittance is now RGB); portals block them, as in Cycles.
- Principled extras: Diffuse Roughness (Oren-Nayar in the list), Thin Wall
  (Cycles' thin glass Fresnel series and transmission roughness, thin
  subsurface as diffuse reflection and transmission) and
  Christensen-Burley subsurface (`K_FEAT_BURLEY`, `kernel/subsurface.h`):
  disk-projection probes along the three frame axes with MIS, a random
  subset of at most four hits and resampling by weight, as Cycles'
  `subsurface_disk.h`. It runs as a one-step walk, so the wavefront
  subsurface stage needs no change. After a diffuse bounce Burley becomes
  diffuse (Cycles' fallback; `K_PATH_DIFFUSE_ANCESTOR`).
- `nodes_closures`: 48 node-graph spheres under the HDRI (900x1080,
  2048 spp), one per closure setup: every BSDF node and distribution,
  conductors, thin film, Mix and Add (constant and varying factors),
  emission, transparency, holdout, ray portal, the Subsurface Scattering
  falloffs and the Principled extras. Against Cycles: 0.0075% mean, 0.61%
  block (PARHELION is 0.53% from itself with another seed: sun highlights in
  sharp lobes); every sphere's mean within 0.41% of Cycles.
- Default path: bit-identical on all 14 scenes (the new code compiles in
  only with its feature bits) and the same speed (best of three
  interleaved runs against the step-3 build, Msamples/s: `cornell` 106.8
  vs 107.2, `textures` 157.8 vs 157.1, `advanced` 178.3 vs 178.2,
  `subsurface` 106.1 vs 106.0). CPU and GPU agree on `nodes_closures`.
  104 of 104 tests pass (`cycles_nodes_closures` is new).
- Limits: one Principled BSDF and one Subsurface Scattering node per tree;
  smooth thin-wall glass stays a singular closure, so unlike Cycles it is
  not transparent to shadow rays; light-sample emission of a Principled
  in a tree ignores coat and sheen attenuation (as on the fixed path).
  The glTF + manifest path has no fields for the extras, so they need
  node graphs.

**Step 5 (10-Dec-2026): procedural textures, colour and vector nodes.**
- Textures (`K_FEAT_SVM_TEX`, opcodes 26-35), ported from Cycles 5.2
  (D17): Noise (1D-4D, all five fractal types, distortion) and White
  Noise (`svm/noise.h`), Voronoi (every feature and metric, fractal
  detail; `svm/voronoi.h`), Gabor (`svm/gabor.h`), Radial Tiling
  (`svm/radial_tiling.h`), and Wave, Magic, Brick, Checker and Gradient
  (`svm/textures.h`), on Cycles' hashes (`svm/hash.h`, now shared with the
  car-paint flakes). Unlinked texture vectors are generated coordinates;
  White Noise and Radial Tiling read their socket value, as Cycles.
  Texture mapping must be the identity (it is hidden in Blender's UI).
- Colour and vector nodes (`K_FEAT_SVM_UTIL`; Vector Transform under
  `K_FEAT_SVM_COORD`): Color Ramp and RGB, Vector and Float Curves read the
  exporter's 256-entry tables, written after the node's operands (ops can
  now be variable-length); Hue/Saturation/Value, Gamma,
  Brightness/Contrast, Invert, Blackbody (Cycles' fitted curves),
  Wavelength (CIE table from the host, `scene/cie_table.h`, XYZ to
  Rec.709 with Blender's OCIO matrix), Vector Rotate and Vector Transform
  (world, object, camera). Constant inputs fold on the host as before.
- `K_FEAT_SVM_TEX` takes bit 31, the last free feature bit: step 6 needs
  a wider feature set (a second function constant).
- `nodes_textures`: 67 emission probes (each node, type and option,
  default vectors) and 10 Principled spheres under the HDRI with textures
  on base colour, roughness, metallic, coat, sheen, emission,
  transmission and subsurface (1200x700, 1024 spp). Against Cycles:
  0.009% mean, 0.18-0.22% block by seed (PARHELION is 0.34% from itself);
  every emission probe within 0.9% (edges only), every sphere's mean
  within 0.2%. CPU and GPU agree (0.004% block).
- Car paint graphs with Voronoi flakes (`carpaint`, `production`) now
  run as bytecode instead of falling back to the fixed flake model: same
  algorithm, but rounding differs, so those two scenes are no longer
  bit-identical to step 4 (`carpaint` 2e-5 RMSE; a few divergent paths
  in `production`), and `graph_production` compares within a tolerance.
  The other 12 default scenes stay bit-identical. Speed unchanged (best
  of three, 1024 spp, Msamples/s, step 5 vs step 4): `cornell` 105.5 vs
  106.8, `textures` 157.7 vs 157.8, `advanced` 180.1 vs 178.3,
  `subsurface` 108.1 vs 106.1. 107 of 107 tests pass.
- Limits: Cycles allows negative emission and PARHELION clamps it (probes
  avoid it); texture mapping and colour mapping are not supported.

**Step 6 (11-Dec-2026): nodes that read the path and the geometry around the point.**
- Ported from Cycles 5.2 (D17) into `svm/context.h` (Light Path, Wireframe,
  Bump, Ambient Occlusion, Bevel, Raycast) and `svm/textures.h` (Fresnel,
  Layer Weight); Camera Data and Scene Time (constants from the exporter's
  `scene_time`) in the interpreter. Opcodes 47-56, all under
  `K_FEAT_SVM_COORD`.
- A second feature word, `k_features2` (function constant 2; pipeline keys
  are 64-bit): `K_FEAT2_LIGHT_PATH` (ray type and per-type depths in the
  path state), `K_FEAT2_DIFF` (ray differentials: Bump, Wireframe pixel
  size), `K_FEAT2_TRACE` (AO, Bevel and Raycast trace rays from the
  interpreter). LIGHT_PATH and DIFF keep 16 bytes per path in a wavefront
  `ctx` array, allocated only when used: other scenes' wavefront traffic
  is unchanged.
- Path context (`SvmPath`): Sobol index and dimension, bounce, per-type
  depths, transparent depth, ray type, ray length, dP and min_ray_pdf.
  Light-sample emission is evaluated with no ray type (Cycles' visibility
  NONE) and Ray Depth one further; shadow rays are Is Shadow Ray. Cycles
  goes on through transparent and volume-only surfaces by raising tmin, so
  Ray Length counts from the last real bounce: the path keeps that offset
  (`tofs`, packed above the ray type in `ctx`).
- Differentials: Cycles' compact dP/dD, dD from the pinhole camera (also
  with depth of field), dP carried along the path; dD is not widened after
  bounces (Cycles' `bsdf_widen_dD` is not ported).
- Bump: the Height subgraph is compiled three times, the copies with the
  point, barycentrics, UV and tangents moved by dP x Filter Width
  (`K_SVM_BUMP_OFFSET`), as Cycles' bump copies. A linked Filter Width
  fails to compile.
- AO and Bevel: only on path vertices (not shadow or emission
  evaluations), as in Cycles; Bevel is skipped on blurry indirect rays
  (min_ray_pdf < 8). Their N samples at a vertex are Sobol indices
  sample x N + i of the pixel's sequence (Cycles' path_branched_rng_2D):
  stratified together, which changes the mean of Bevel's normalised sum,
  not only its noise (independent seeds per sample put Bevel probes 1-3%
  from Cycles at the edges). Bevel takes up to 4 hits per probe ray in
  order, not Cycles' random subset past 4.
- AOV Output nodes compile and leave Combined unchanged; the AOV passes
  come with MP phase 3.
- `nodes_context` (1200x620, 1024 spp): 28 emission probes (Fresnel, Layer
  Weight, Camera Data, Scene Time, Wireframe, AO including only-local and
  inside, Bevel, Raycast, Bump with UV, attribute, chained, inverted and
  wireframe heights), Light Path quads seen directly, in a mirror, through
  glass and behind two Transparent BSDFs, and Principled BSDFs with Bump,
  Bevel and AO and an object hidden from shadow rays (Is Shadow Ray).
  Against Cycles: 0.03% mean, 0.40% block (PARHELION is 0.27% from
  itself by seed, Cycles 0.17%); every probe but Bevel within 0.2%, the
  Principled spheres within noise. Bevel probes (4 and 8 samples) are
  0.4-1.4% from Cycles in thin lines at the creases: with 64 samples in
  both, 0.02%, so the remaining gap is how a vertex's few samples are
  drawn, not the integrand; not found yet. CPU and GPU agree (0.016%
  block).
- Speed and default scenes, baseline the merged Sobol build of 11-Dec-26
  00:30 (Parhelion session's `bin2`; it already carries step 6's first
  Fresnel, Layer Weight and Camera Data ops, which no default scene uses):
  images byte-identical on `cornell`, `hdri_spheres`, `material_grid`,
  `textures`, `lights`, `dense`, `advanced`, `subsurface` and
  `nodes_textures`, and speed equal (best of three, 1024 spp, Msamples/s,
  step 6 vs baseline): `cornell` 95.3 vs 95.2, `lights` 75.5 vs 75.5,
  `dense` 48.5 vs 48.5, `advanced` 170.7 vs 170.6, `subsurface` 106.2 vs
  106.4, `textures` 148.1 vs 149.7. 113 of 113 tests pass (new:
  `cycles_`, `specialise_` and `device_nodes_context`).
- The generic Metal pipeline (all features; it renders the first samples
  while specialised kernels compile) reads the `ctx` array for every
  path, so `ctx` is allocated for the pipeline in use as well as for the
  scene.
- Not done: Bevel with few samples (4-8) is 0.4-1.4% from Cycles at
  creases (above); Raycast's
  sampled attributes; Ray Depth on shadow rays is 1 (Cycles: the path's
  bounce + 1), which would need a field in the wavefront's shadow rays.

**Step 7 (11-Dec-2026): world graphs and volume graphs.**
- World: the world's graph compiles to bytecode (`compile_svm_material`
  with `world`, output `ShaderNodeOutputWorld`) into a hidden material;
  `KernelParams::world_material` selects it and `K_FEAT2_WORLD` (feature
  word 2, bit 8) gates it. Background and Environment Texture, every
  texture, colour and vector node, Light Path and Texture Coordinate
  (Camera and Window through `K_TEXCO_BACKGROUND`) work as in Cycles'
  `shader_setup_from_background`: P = D, N = -D, no object. A world with only a constant Background stays
  `Environment::constant`. Missed camera and BSDF rays evaluate the graph
  with the path's state plus `PATH_RAY_EMISSION` (Ray Depth one further, as
  Cycles); light samples with no ray type. Light sampling uses a 1024x512
  map baked from the graph on the CPU (`scene/world_bake.cpp`, Cycles'
  default world map resolution); the map only steers samples, the graph
  gives the value. Nodes that need an object or geometry fail to compile.
- Volumes: a material's Volume output compiles to a second program
  (`KMaterial::vol_svm`, `K_FEAT2_VOLUME`, bit 16) with one opcode,
  `K_SVM_VOLUME` (57), for Principled Volume, Volume Absorption, Volume
  Scatter, Volume Coefficients, Emission and grid Attribute reads. Ported
  from Cycles 5.2 (D17): `kernel/phase.h` (Henyey-Greenstein, Rayleigh,
  Draine, Fournier-Forand, Mie as HG + Draine; closures mixed as Cycles:
  light samples evaluate the weighted mixture, forward samples pick one
  closure and use its pdf) and `kernel/svm/volume.h`. The graph runs at
  each tracking point (P, N = -D, the medium's object for Object and
  Generated coordinates). Principled Volume's blackbody emission with a
  temperature grid averages the 8 voxels' emission with trilinear weights,
  which is the mean of Cycles' stochastic one-tap grid read. Grids are
  named in the manifest (`parhelion_volume.grids`).
- A Principled Volume with constant inputs (no blackbody or colour
  attribute, density from the `density` grid if any) keeps the fixed
  medium even under `--materials svm`: same coefficients, exact tracking,
  no program per point, and `svm_volumes`, `svm_volume_grid` and
  `svm_production` stay bit-identical. The manifest's single `grid` is
  the `density` grid for graph media.
- `kernel/volume.h`: tracking and transmittance take the scene
  (`KG_PARAMS`) and read sigma_t through `vol_point` (the graph, or the
  constant medium as before); graph media are never homogeneous; grid
  reads moved to `kernel/grid.h`. The sampling is unchanged. A graph
  medium's majorant is the largest sigma_t on a 49^3 lattice over its
  objects' bounds, times 1.5 (`volume_majorant`); a graph whose density
  peaks between lattice points by more than that would be biased.
- Random numbers: no new dimensions. The phase closure pick reuses
  `K_DIM_PHASE`'s first number by rescaling, as Cycles does.
- Volume programs' texture features join every material class's features,
  since any kernel that tracks through the medium runs them (found with
  the CPU vs GPU test: 53% block before).
- `nodes_world` (1000x600, 1024 spp): 15 tiles seen by camera rays
  (Window coordinates) of texture, Light Path and vector nodes, and a
  rotated HDRI plus a sun lobe from Mapping and Math nodes lighting four
  spheres. Against Cycles: 0.001% mean, 0.06% block; every tile within
  0.01%. CPU and GPU agree (0.0007% block).
- `nodes_volumes` (1000x560, 1024 spp): ten 1 m media over a floor:
  Principled with noise and Generated density, Absorption + Scatter,
  Rayleigh, Draine, Fournier-Forand, Mie, Coefficients, a Mix with
  Emission, and a VDB with density and temperature grids (blackbody).
  Against Cycles: 0.17% mean, 3.5% block, the noise of dense media at
  1024 spp (PARHELION is 3.5% from itself by seed). Means per medium,
  luminance, two seeds of each renderer averaged: all within 0.15% but
  Mie (+0.44%) and Fournier-Forand (+0.71%), where the two Cycles seeds
  differ by 0.35% and 0.39%; the phase ports integrate to 1 and sample
  their pdfs to 0.1% (tested apart). CPU and GPU agree (0.012% block).
- Default scenes and speed, baseline the step 6 build of 11-Dec-26 01:26
  (`build/parhelion`): images byte-identical on `cornell`, `hdri_spheres`,
  `material_grid`, `textures`, `lights`, `dense`, `advanced`,
  `subsurface`, `nodes_textures`, `volumes`, `volume_grid`,
  `nodes_context`, `production`, `carpaint` and `sheen` (CPU and Metal for
  `production`); speed equal (best of three, 1024 spp, Msamples/s, step 7
  vs step 6): `cornell` 93.8 vs 93.8, `lights` 75.4 vs 75.4, `dense` 48.5
  vs 48.5, `advanced` 171.2 vs 170.5, `volumes` 91.5 vs 91.4,
  `volume_grid` 111.1 vs 111.3, `production` 16.0 vs 15.8. 121 of 121
  tests pass (new: `cycles_`, `specialise_`, `device_` and `wavefront_`
  for `nodes_world` and `nodes_volumes`).
- Constant media keep their sums in single expressions in `volume_track`
  and `vol_extinction`: routed through `vol_point`, the compiler stopped
  fusing the multiply-adds of overlapping media and `production` moved by
  up to 4e-7.
- Not done: Sky Texture (Preetham and Single Scattering since the sky
  step below, Multiple Scattering approximately since step 8b;
  Hosek-Wilkie prints that the type is not supported and renders black). In
  volumes: Light Path, Camera Data, Fresnel, Layer Weight and Camera or
  Window coordinates fail to compile; grids are scalar (no colour or
  vector grids, so Principled Volume's Color Attribute naming a grid
  fails); a graph medium shared by several objects uses the first one's
  Object coordinates (a warning); attribute reads other than grids give 0.

**Step 8 (11-Dec-2026): sized lights, IES Texture, light node trees.**
- Lights come from the manifest (`graphs.light_objects`, written by
  `tools/export_scene.py` for every light object: type, colour, power,
  exposure, normalise, world matrix, radius, soft falloff, spot size and
  blend, sun angle, area shape, size and spread, camera and MIS
  visibility). `app/cli.cpp` (`apply_graph_lights`) replaces the glTF
  punctual lights with them; under `--materials gltf` and `compare` the
  glTF lights stay. Each light gets a frame `KInstance` (no geometry,
  after the geometry instances: `num_geometry_instances` builds the
  acceleration structures) for the graph's Object and Normal coordinates.
- Ported from Cycles 5.2 (D17; `kernel/lights.h`, note in the file):
  `light/point.h`, `spot.h`, `distant.h`, `area.h` and the helpers they
  use. Point and spot lights with a radius are spheres (Cycles 5.x), or
  disks facing the point with Soft Falloff; spots keep Cycles' smoothstep
  with width (1 - cos half) x blend. Suns with an angle are cones.
  Rectangle, square, disk and ellipse area lights, with spread
  (Cycles' attenuation and its normalisation 1/(tan h - h)).
  `K_LIGHT_AREA` (4) is new; `K_FEAT2_LIGHTS` (bit 32 of word 2) gates all
  of it, so scenes without sized lights compile none of it.
- Light sampling by solid angle, as roadmap item 2 asks: spheres sample
  the cone they subtend (Cycles' `sample_uniform_cone`; inside the
  sphere, uniform or cosine as Cycles), rectangles and squares sample the
  spherical rectangle (Urena et al. 2013, Cycles'
  `area_light_rect_sample`), and spread clamps the rectangle to the part
  that can reach the point. Disks, ellipses and soft-falloff points
  sample their area, as Cycles does (Cycles has no solid-angle sampler
  for them). Emissive triangles are unchanged: roadmap item 2's triangle
  half is still to do.
- Random numbers: no new dimensions. Sized lights use `K_DIM_LIGHT`'s
  second and third numbers for the point on the light, as Cycles uses its
  two light numbers.
- Lights seen by rays (camera, BSDF and volume scatter rays) work as in
  Cycles' `shade_light`: the path tracks media up to the light, adds its
  emission with MIS against light sampling, counts a transparent bounce
  and continues from the hit point, skipping that light on the next
  segment (one light per segment; the far side of a sphere light is not
  counted twice unless another light sits inside it). Suns with an angle
  are added on misses, camera rays included. Visible to camera off works
  (in the probe); Multiple Importance off (rays other than camera rays
  skip the light) is implemented but not probed. The probe sets every
  other light visible to the camera: Blender 5.2 creates new lights
  hidden from it.
- Units as Cycles: point and spot intensity = power / (4 pi) W/sr, divided
  by the disk area pi r^2 when sized (multiplied back with Normalize off);
  sun irradiance; area radiance = power / (pi A) (A = pi/4 u v for disks
  and ellipses; Normalize off: power / pi).
- IES Texture (`K_SVM_IES`, 58): PARHELION's own LM-63 parser
  (`scene/ies.cpp`, D17), Internal (Text datablock, written by the
  exporter to `texts/`) and External files. Cycles' rules: photometric
  type C only (B and A give 0), candela x multiplier x ballast x
  photometric factor x 0.07066508, horizontal symmetries (one plane, 0-90,
  0-180, 90-270, missing 360), vertical 0-90, 0-180 or 90-180; a missing
  file gives 100, as Cycles. Lookup and cubic interpolation ported from
  `util/ies.h`. Checked against Cycles on 1344 directions over 15 files:
  0 mismatches. An unlinked Vector is the incoming direction in object
  space (measured: the light's Normal gives the wrong lobe).
- Light node trees: a light's graph compiles like a material's (output
  `ShaderNodeOutputLight`) into a hidden material; a constant Emission
  folds into the light's colour. The graph runs at light samples and at
  hits with the shading point on the light (P, N facing the point, the
  frame's Object coordinates). Light Falloff (`K_SVM_LIGHT_FALLOFF`, 59:
  quadratic, linear, constant, with smooth) reads the ray length; suns
  skip it, as Cycles.
- `lights_sized` (1000x600, 1024 spp, caustics off): sphere point, soft
  falloff point, sphere spot, rectangle, rectangle with 40 degrees
  spread, disk, ellipse, a rectangle hidden from the camera, a 20 degree
  sun, an IES point light (Internal text, Fac x 8) and a graph point
  light (Light Falloff Linear with smooth, colour from Normal, rotated),
  over a Lambert floor and wall with a mirror ball, a rough gold ball and
  a post. Against Cycles: 0.012% mean, 0.84% block (Metal; CPU 0.91% at
  512 spp). Each light alone (64 spp PARHELION vs 256 spp Cycles, one
  render per light): mean within 0.03% for every light but IES and the
  graph light (0.08%), block 0.09-0.40% (IES 1.07%, graph 0.65%). CPU and
  Metal agree to 0.002% (block) per light.
- Metal compile time: each inlined `material_eval` copies the whole node
  interpreter, and Metal's compile time grows faster than the copies (the
  volume graphs of step 7 multiply it). The generic `k_render` (all
  features, cold cache) took 433 s with the light graph inlined at its
  sites; step 6 took 25.5 s. Now `material_eval_call` (`K_NOINLINE`,
  kernel/compat.h) is one out-of-line copy for lights and the world met
  by rays and for shadow-ray transparency; the surface hit and light
  samples keep it inlined: 56 s. (Light samples as a call too: 43 s, but
  `nodes_context` and `nodes_textures`, whose emission graphs are sampled
  at every vertex, ran 8% slower. With the volume rework (11-Dec-26):
  77 s while it had a second light sample in `path_shade`; 68 s on the
  final source, which centres equiangular sampling without one.) Measured by bisecting feature bits: without SVM, step 7's
  `K_FEAT2_VOLUME` alone takes it from 2.4 s to 33 s.
- Wavefront: `tp_info` keeps 8 bits of path flags, so the light a ray
  just went through is kept in a new `lamp` array (4 bytes per path,
  allocated like `ctx` when the scene or the pipeline has
  `K_FEAT2_LIGHTS`). Found on Metal: without it, rays met the same
  sphere light again (sphere light 296% from Cycles).
- Default scenes and speed, baseline the step 6 build (`bin6`, the binary
  of the step 6 report): the step 7 binary was not kept, and step 7 was
  byte-identical to step 6 on these 15 scenes. Images
  byte-identical on `cornell`, `hdri_spheres`, `material_grid`,
  `textures`, `lights`, `dense`, `advanced`, `subsurface`,
  `nodes_textures`, `volumes`, `volume_grid`, `nodes_context`,
  `production`, `carpaint` and `sheen`; speed equal (best of three,
  Msamples/s, step 8 vs step 6, GPU otherwise idle): `cornell` 95.2 vs
  95.3, `hdri_spheres` 259.9 vs 259.3, `material_grid` 252.5 vs 252.4,
  `textures` 151.6 vs 150.5, `lights` 75.3 vs 75.9, `dense` 48.3 vs 48.4,
  `advanced` 170.6 vs 170.4, `subsurface` 103.2 vs 103.5,
  `nodes_textures` 51.0 vs 51.6; the last six scenes ran while another
  session used the GPU and vary by up to 20% between runs of the same
  binary, with no consistent loss. Tests: 126 (new: `cycles_`,
  `specialise_`, `device_`, `wavefront_` and `wavefront_..._tree` for
  `lights_sized`): 126 of 126 pass, also on the source with the volume
  rework and its light-tree changes (ctest, 11-Dec-26). Images and speed
  measured before the volume rework of the Parhelion session
  (11-Dec-26, which changes media images by design).
- Fixed on the way (older than step 6): with `PARHELION_WF_SORT`, the
  per-key shade kernels lacked the render settings' features
  (`K_FEAT_PASSES`, `K_FEAT_CAUSTICS`), so caustics controls were
  ignored at sorted vertices (`caustics_off` 6.7% from the megakernel;
  now 0). `wavefront_lights_sized` tests it.
- Not done: colour temperature (a warning; the colour alone is used),
  Cast Shadow off, per-ray-type visibility other than camera, square
  spots, non-uniform spot scale, portals (skipped with a warning), light
  linking. The light tree bounds area lights as points facing the
  shading point. Re-exporting an older reference scene switches it to
  manifest lights.

**Sky step (11-Dec-2026): Sky Texture, Preetham and Single Scattering.**
Re-implemented from the papers (owner's decision 11-Dec-26, Risks in 3.10).
- Kernel: `kernel/svm/sky.h`, a port of Cycles 5.2 `kernel/svm/sky.h`
  (Apache-2.0, D17); op `K_SVM_SKY` (60), gated by `K_FEAT_SVM_TEX`
  (Single Scattering also `K_FEAT_SVM_IMAGE`: its LUT is a float scene
  image, linear, Extend).
- Host: `scene/sky.cpp`, PARHELION's own. Preetham: Preetham, Shirley,
  Smits 1999, Appendix A (zenith xyY and Perez coefficients from
  turbidity). Single Scattering: Nishita et al. 1993, Rayleigh and Mie
  single scattering with ozone absorption in 21 wavelengths, then CIE
  1931 XYZ.
- Measured on headless Cycles renders (LUT texels read back through a
  camera whose rays hit chosen LUT coordinates): LUT 512 x 256 XYZ; row j
  (from the bottom) at latitude sign(v) pi/2 v^2, v = (j - 128) / 128;
  the upper half ray-marched at longitudes 2 pi x / 512 - pi and mirrored
  about the sun; the lower half the horizon row times
  max(0, 1 + 2.5 sin lat)^3 (exact to 1e-5). Sunlight Planck 5778 K at
  1 AU (scales 0.99935 for the sky, 0.998065 for the disc); Rayleigh
  1/lambda^4 at 1.236e-5 per metre at 550 nm (n = 1.0002926,
  N = 2.504e25), scale height 8 km; Mie 2e-5, extinction 1.11 times,
  1.2 km, Cornette-Shanks g = 0.76; ozone a 10-25-40 km tent; Earth
  6360 km, atmosphere top 6420 km; 32 view steps (optical depth including
  the current step), the sun ray integrated exactly (Gauss-Legendre).
  The disc: unattenuated by ozone, sunlight through Rayleigh and Mie at
  the disc's bottom and top elevation (clamped at 0) over the disc's
  solid angle; hidden below -acos(R / (R + altitude)).
- Cycles quirks matched: `sun_rotation` turns the sky the other way from
  the bundled kernel's formula (the compiler negates it); with the sun
  disc on, Single and Multiple Scattering ignore a linked Vector.
- Ozone absorption spectrum: fitted to ten Cycles probes (ozone 0-10,
  air 0-10, sun elevation 0.05-1.2, altitude 0.1-30 km). It leaves a
  0.3-0.5% rms residual with ozone on that no tested change explained
  (profile shape, view-only or sun-only ozone, coarse sun-ray steps,
  21 free values). Without ozone Single Scattering matches to 0.02%.
- Probes (CPU, world-only, vs Cycles, box filter): Preetham 0.0002%
  (block); Single Scattering 0.015% without ozone, 0.27% with the default
  ozone; the disc's total within 0.11%. `nodes_sky` (half size, CPU):
  0.34% block, 0.11% mean (PARHELION is 0.15% from itself).
- `tools/blend_to_parhelion.py`: a world it cannot express as a colour or
  an HDRI now leaves the world graph to the app (it rendered black with a
  stale "not supported yet" warning). `tools/make_reference_scenes.py`:
  `PARHELION_REF_CPU=1` renders references on the CPU.
- Metal: the new op compiles (generic kernel 1.6 s); `nodes_sky` on the
  GPU is 0.34% (block) from Cycles and 0.01% from the CPU.
- Default scenes and speed, baseline a pre-step build (today's tree with
  the `K_SVM_SKY` case, the `sky.h` include and the Sky dispatch removed,
  built beside it in the scratchpad): images byte-identical on Metal on
  `cornell`, `hdri_spheres`, `material_grid`, `textures`, `lights`,
  `dense`, `advanced`, `subsurface`, `nodes_textures`, `volumes`,
  `volume_grid`, `nodes_context`, `production`, `carpaint`, `sheen`,
  `nodes_world` and `lights_sized` (also on the CPU at 8 spp); speed equal
  (best of three, Msamples/s, sky step vs pre-step, mains power, GPU
  otherwise idle): `cornell` 94.0 vs 94.2, `hdri_spheres` 255.1 vs 253.9,
  `material_grid` 247.2 vs 248.5, `textures` 148.9 vs 149.7, `lights`
  73.4 vs 73.2, `dense` 47.9 vs 47.3, `advanced` 171.3 vs 171.9,
  `subsurface` 96.2 vs 97.5, `nodes_textures` 52.4 vs 51.5, `volumes`
  64.4 vs 64.4, `volume_grid` 107.8 vs 106.8, `nodes_context` 81.4 vs
  82.4, `production` 6.3 vs 6.3, `carpaint` 228.4 vs 226.7, `sheen` 957.4
  vs 946.6, `nodes_world` 41.3 vs 41.8, `lights_sized` 95.5 vs 97.3. Tests:
  130 (new: `cycles_`, `specialise_`, `device_` and `wavefront_` for
  `nodes_sky`): 130 of 130 pass (ctest, 11-Dec-26).
- Caught on the way: a pre-step copy whose op-to-feature table lost the
  texture group's `K_FEAT_SVM_TEX` rendered graph scenes wrong only in
  specialised Metal kernels (generic and CPU were right) and looked
  faster. `specialise_` tests compare specialised with generic output of
  the same build, so they would catch it in the real tree.
- Not done: Multiple Scattering (Blender's default; moved to step 8b by
  the owner, 11-Dec-26, with the probe findings in Risks above; done
  approximately in step 8b below); Hosek-Wilkie (dataset), which fails to
  compile with a message.

**Step 8b (11-Dec-2026): Sky Texture, Multiple Scattering (approximate).**
Blender's default sky now renders, as a fitted approximation of Cycles'
(the owner's choice once an exact match proved out of reach without
Cycles' constants).

- Sources (owner-approved, no code read): S. Hillaire, "A Scalable and
  Production Ready Sky and Atmosphere Rendering Technique" (EGSR 2020);
  F. Garcia Linan, https://fgarlin.com/blog/spectral-sky (text only);
  A. Pavanello's blog notes on Blender PR 140480; the Blender manual's Sky
  Texture page. Cited in `scene/sky.cpp`.
- Host: `scene/sky.cpp` (`sky_multiple_scattering_lut`,
  `sky_multiple_scattering_sun`), PARHELION's own. Hillaire's method in
  21 wavelengths: a 64 x 256 transmittance table; his 32 x 32 table of
  Psi_ms = L_2nd-order / (1 - f_ms) (isotropic phase, 0.3-albedo diffuse
  ground, 72 directions, 20 steps), built once from the default
  atmosphere (air 1, no aerosols or ozone) whatever the node's densities,
  which fits Cycles best (at low density Cycles' multiple-scattered light
  does not fade); 40 view steps adding sigma_s Psi_ms to single
  scattering; sun rays through the planet see ground-level density and no
  shadow; rays below the horizon are traced to the (black) ground, as
  Cycles does (Single Scattering fades the horizon row instead). Earth
  6360 km, atmosphere top 6460 km, altitude up to 100 km. Same LUT layout,
  kernel op and compiler path as Single Scattering (no kernel change).
- Fitted constants (25 Cycles 5.3.1 probes: air 0-3, aerosol 0-3, ozone
  0-5, sun elevation 0.05-0.9, altitude 0.1-20 km; error measured in
  linear RGB, low suns weighted 3x, the upper half and rows down to about
  -20 degrees): Rayleigh 0.9481 times Hillaire's 5.802e-6 at 680 nm as
  lambda^-4, 8 km; Mie scattering 27.09e-6 and absorption 0.32e-6 at
  550 nm, Angstrom 1.107, 840 m, Cornette-Shanks g = 0.743; ozone 1.242
  times the Single Scattering spectrum; per-XYZ-channel scales on the
  single- (1.014, 1.036, 1.051) and the multiple-scattered light (0.917,
  0.821, 1.157). Fitting in XYZ first hid 20-30% red errors (R is about
  3.24 X - 1.54 Y - 0.50 Z).
- The sun disc follows Garcia Linan's four-wavelength scheme, fitted to
  21 Cycles discs (centre and edges through a tiny-FOV camera): 645, 534,
  471 and 398 nm, a 3 x 4 matrix to XYZ, Rayleigh 1.063 times Hillaire's,
  Mie extinction 20.0e-6 at 550 nm (Angstrom 1.19, 941 m), ozone 1.22
  times; within 0.5% rms (log) of Cycles, also for 0.1 and 0.2 rad discs.
- Accuracy against Cycles (rms over the sky texture, linear RGB): 5-10%
  on everyday skies (air 1, aerosols 0-2, ozone 0-2, sun 0.05-0.9 rad,
  altitude up to 2 km); 10-18% in very thin air, aerosol-only skies and at
  high ozone with a low sun; 25% at 20 km. Not fitted: 60 km (Cycles is
  about 7 times darker: its air thins faster above about 20 km than an
  8 km scale height) and a sun below the horizon (Cycles goes almost
  black; this model is 30-80% off).
- `nodes_sky_ms` (Blender's default sky, a high sun, a low sun at 2 km in
  thicker air, a large sun disc; spheres lit by a Multiple Scattering sky
  with a 0.2 rad disc): 7.7% mean (worst channel) and 12.7% block from
  Cycles at half size, on the CPU and on Metal; tile means within 12% per
  channel, the lit spheres within 6%. Its `cycles_` test allowed 10% mean
  and 16% block until the bake (step 8b update below).
- Default scenes, baseline a pre-step build (today's tree with the
  compiler rejecting Multiple Scattering again, built in the scratchpad):
  images byte-identical on the CPU (8 spp, quarter size) and on Metal
  (8 spp, half size) on `cornell`, `hdri_spheres`, `material_grid`,
  `textures`, `lights`, `dense`, `advanced`, `subsurface`,
  `nodes_textures`, `volumes`, `volume_grid`, `nodes_context`,
  `production`, `carpaint`, `sheen`, `nodes_world`, `lights_sized` and
  `nodes_sky`. No kernel code changed. Speed: not timed (the owner has
  deferred speed timings); the kernels are unchanged.
- Tests: 136 of 136 pass (ctest -j1, 11-Dec-26, with the Cycles 5.3 kernel ports in the tree; new: `cycles_`, `specialise_`, `device_` and
  `wavefront_` for `nodes_sky_ms`).

**Step 8b update (12-Dec-2026): Multiple Scattering baked from Cycles.**
The fitted model was 7.7% from Cycles on `nodes_sky_ms`, mostly in red:
the aureole around a large sun disc 10-28% short within 30 pixels of the
sun, and the low-sun, thick-air tile 13% short in red. The kernel lookup
was not at fault (Single Scattering uses the same op and matches to
0.015%). The owner chose to bake Cycles' output instead of refining the
model.

- Exporter (`tools/export_scene.py`, `bake_sky`): for each Sky Texture
  of type Multiple Scattering, a temporary scene renders a copy of the
  node (sun rotation 0, no disc) on the CPU, 1 spp, 0.01-pixel box
  filter, through an OSL custom camera that aims one ray at each texel
  centre of Cycles' 512 x 256 table (x the azimuth from the sun, y the
  square-root elevation mapping of `svm/sky.h`). The table goes to
  `sky/ms_<hash>.exr` next to the manifest (RGB, half float, ZIP; the hash
  covers the node settings except the rotation, and Blender's version, so
  re-exports reuse it); the node's props carry
  `cycles_bake: {file, size, sun_bottom, sun_top, sun_fit_residual}`.
- Sun disc: 16 points along the disc's vertical diameter, rendered with
  and without the disc (32-bit), divided by intensity and Cycles' limb
  darkening, give `mix(bottom, top, y)`; bottom and top are fitted by
  least squares (residual 5e-5 on the probes: the model is exact). Points
  below the horizon are left out.
- Compiler (`node_sky`): with a bake, the table and disc colours are
  converted back to XYZ through the inverse of the kernel's XYZ to Rec.709
  matrix, so the kernel (unchanged) gives back Cycles' RGB. Without one
  (a graph exported without a directory) it uses the fitted model.
- Camera conventions found by probing: at the identity, Cycles' camera
  space is world space with z negated, and raster y runs up. Blender
  renders at least 4 x 4 pixels. The custom camera's property update
  compiles the shader only when the context scene uses Cycles, so the bake
  calls Cycles' `osl.update_custom_camera_shader` itself and fails if no
  bytecode comes out.
- Validated: a table baked at rotation 0 and looked up with PARHELION's
  formula reproduces a perspective Cycles render at another rotation to
  0.02% mean (0.05% max) above the horizon.
- Limit: Cycles clamps negative RGB before writing the image, so where a
  channel of the sky or disc is negative (a deep-red sun at the horizon)
  the bake sees the clamp; the error is far below the other channels.
- `nodes_sky_ms`: 0.032% mean (worst channel) and 0.092% block from
  Cycles at half size (was 7.7% and 12.7%); its `cycles_` test is back to
  the default 0.2% mean and 0.5% block. `specialise_`, `device_` and
  `wavefront_` for `nodes_sky_ms` and the `blend_` tests pass.
  Five tables in `tests/scenes/sky/` (650 KB).
- `.blend` input also bakes. `tools/blend_to_parhelion.py` rendered a
  world with more than one Background node, a linked Strength, or an
  Environment Texture with a linked Vector or mirror-ball projection
  black (or ignored the Vector); all of these now go to the app as the
  world graph. The colour and HDRI shortcuts are kept only for a
  Background linked straight to the active output. Of the 33 test
  `.blend` files only `nodes_sky`, `nodes_sky_ms` and `nodes_world`
  change (black before), now 0.34%, 0.09% and 0.18% block from Cycles;
  new `blend_` tests for the three.
- Tests: 139 of 139 pass (ctest -j1, 12-Dec-26, 1713 s).

**Step 9 (12-Dec-2026; H1 waits for timings): MSL generator; `production_nodes`.**
The owner asked to go on with the next step of M5. Speed timings are still
deferred (11-Dec-26), so the generator is built and checked for
correctness first (generated code must give the interpreter's images);
whether it stays (H1: faster than the interpreter) is decided when timings
resume.

- `production_nodes` (`tools/make_reference_scenes.py`,
  `build_production_nodes`): a terrace corner in the afternoon, every
  material a procedural graph: a planked deck (Brick, distorted Wave,
  Noise into Map Range, Bump), glazed wall tiles (Brick, Hue/Saturation,
  Mix Shader with a diffuse grout, coat), a marble plinth (Noise-warped
  Wave, Color Ramp, Layer Weight coat), a rusted ball (Voronoi and Noise
  mask, Mix Shader of a Metallic and a Diffuse BSDF, Bump), a glazed vase
  (Magic, RGB Curves, Fresnel Mix Shader of Diffuse and Anisotropic), a
  woven cushion (Checker of two Waves, Gamma, Brightness/Contrast,
  Principled sheen), a paper lantern (Translucent plus Emission from
  Blackbody, Gradient and Invert), five blocks coloured by Object Info
  Random and White Noise, roughness from Gabor, and a poster (Vector
  Rotate, Mapping, Image Texture, Separate/Combine HSV). World: a
  Multiple Scattering sky (no disc, strength 0.04) and a sun lamp along
  the sky's sun (0.05 rad). 1280 x 720, 1024 spp, caustics off.
- The first version (a 0.0095 rad sun, sharper glazes) was 1.4% (block)
  from Cycles and 1.2% from itself between seeds: glints of the tiny sun
  on bumped glossy edges. With the softer sun and rougher glazes: 0.13%
  block and 0.016% mean from Cycles at half size, 0.15% from itself.
  New tests: `cycles_`, `specialise_`, `device_` and `wavefront_` for
  `production_nodes`.
- The interpreter's loop body is now one function, `svm_step`
  (kernel/svm/svm.h), which takes the op word and operand words w1 to w4
  as parameters; `svm_run` reads them from the program and calls it.
  Programs end in K_SVM_END and four zero words, so w1 to w4 can be read
  for any op. `svm_node_ext` takes the same words. Images were
  byte-identical before and after on 14 scenes (CPU, Metal single kernel,
  wavefront).
- Generator (scene/svm_msl.cpp, `svm_generate_msl`): one function,
  `svm_gen_run`, with a case per program (by its start), a local stack
  sized to the program, and a straight-line call of `svm_step` per op,
  with the op and its words w1 to w4 written in as literals. Constants,
  tables and data words after w4 stay reads of the program buffer: a
  literal float would let Metal fold arithmetic that the interpreter does
  at run time. Generated code and the interpreter run one definition of
  every op, so their images must be identical, not merely close. The
  compiler records where each op starts (`Material::svm_ops`,
  `PackedScene::svm_programs`).
- The first version called a plain `svm_step` at each op: Metal inlined
  the whole op switch (Principled, closures, every texture) at each of
  `nodes_textures`' 504 call sites before folding it, and its compiler
  passed 5 GB and 10 minutes. Now the op is also a template parameter
  (`svm_step<OPC>`, K_SVM_DISPATCH for the interpreter). A switch on a
  constant makes clang emit only the matching case when it generates
  code, before any inlining, so each call carries only its own op. The
  generated library for `nodes_textures` then built in 22 s. Principled,
  closure and volume ops go through `svm_step_call<OPC>`, a real call
  with one compiled copy per opcode. As a result the stack of a program
  with such an op stays in memory rather than in registers. Whether that
  matters is for H1.
- Metal: the base library is the kernel plus a stub `svm_gen_run` that
  returns false. With `PARHELION_SVM_GEN=1`, the first render after a
  scene or feature change builds a per-scene library (the kernel plus the
  generated code) and its specialised kernels synchronously, with
  function constant 3 (`k_svm_gen`) on. If the build fails, it says so
  and the interpreter stays. `PARHELION_SVM_GEN_DUMP=file` writes the
  generated code. Build times at 8 spp: 4 to 35 s, and 125 s for
  `nodes_volumes`; the interpreter's specialised set for the same scenes
  was not timed (timings deferred).
- Results: generated code gives byte-identical images on all 14 scenes,
  with both integrators. The check found a bug: the CLI's copy of a
  volume-only material dropped the program's op list (app/cli.cpp), so
  its generated case ran nothing. The generator now skips a program whose
  op list does not start at its first op. New tests: `svmgen_` for
  `nodes_inputs`, `nodes_closures`, `nodes_textures`, `nodes_context`,
  `nodes_world`, `nodes_volumes`, `lights_sized` and `production_nodes`.
  Each test fails if the run did not generate code for every program.
  Tests: 151 of 151 pass (ctest -j1, 12-Dec-26, 2887 s). Of that,
  `svmgen_nodes_volumes` alone took 520 s, mostly kernel builds.
- Background build (later on 12-Dec-26): the per-scene library and its
  kernels now build on a background queue, starting at the first render
  after a scene or feature change. They replace the interpreter's
  specialised kernels for that scene. Until they are ready the generic
  kernels run (or the feature set's interpreter kernels, if this process
  already built them), and the images are identical either way. Only if
  the build fails are the interpreter's specialised kernels built, so the
  two compiles never run at once. A build started for an earlier scene or
  feature set is discarded. `PARHELION_SYNC_COMPILE` still builds it on
  the spot. `PARHELION_SVM_GEN_FAIL` forces a compile error, to test the
  fallback.
- Pipeline archives (device/metal/metal_device.mm, `PipelineArchive`):
  every compute pipeline, interpreter or generated, is looked up in an
  `MTLBinaryArchive` or compiled into it. There is one archive per
  library source and specialisation (features, data layout), named by a
  hash of the source, GPU and macOS version, in
  `~/Library/Caches/parhelion/pipelines`. `PARHELION_PIPELINE_CACHE` sets
  the directory, or turns the cache off with 0. The directory is capped at
  4 GB (`PARHELION_PIPELINE_CACHE_MB`), oldest archives deleted first; an
  unreadable archive is replaced. macOS keeps its own cache of compiled
  shaders, but it had evicted kernels built an hour earlier (14 to 19 s to
  rebuild). From an archive, `nodes_textures` starts in 1 s instead of
  14 s. Archives: 58 MB for the generic set, about 11 MB for a scene's
  specialised set. The images are byte-identical.
- New tests: `svmgen_async_nodes_inputs` (background build),
  `svmgen_fail_nodes_inputs` (fallback) and `pipeline_archive` (the second
  run loads every pipeline from the archives the first saved, with the
  same image). Tests: 154 of 154 pass (ctest -j1, 12-Dec-26, 1306 s, down
  from 2887 s; this run filled the archives: 100 files, 507 MB).
- Shared code: programs whose ops, op positions and operand words w1 to
  w4 match now share one generated function. They may differ in
  constants, tables and the words after w4, which the kernel reads at run
  time; each call passes the program's own constant base and code start.
  The check found no op whose length depends on run-time data (closures
  skipped at weight 0 still return their length), so straight-line code
  stays exact. A shared function is a real call; one with a single use is
  inlined. The probe scenes rarely repeat a graph: `nodes_inputs` 133
  programs in 131 functions, `nodes_closures` 42 in 36, `nodes_context`
  35 in 33. The gain is in scenes with copies of a material. The 14 scenes
  are still byte-identical with both integrators, and the `svmgen_` and
  `pipeline_archive` tests pass.
- Step 9 is done apart from H1. Once timings resume, H1 decides whether
  generated code stays (and whether it becomes the default).

### M4 (10-Dec-2026)

Done: a production still renders end to end from the CLI (below). Every
M4 item shipped; the light tree ships off by default. Thin film,
anisotropy, sheen and car-paint flakes were added to M4 on the owner's
request.

| Item | Where | Check |
|---|---|---|
| Render passes | kernel/passes.h, `--passes` | Against Cycles' passes on `textures` (`passes_textures`) |
| Adaptive sampling | `--adaptive-threshold` | Cycles' noise estimate; error vs Cycles unchanged (docs/benchmarks.md) |
| Light tree | scene/light_tree.cpp, `--light-tree` | Unbiased (`cycles_*_tree`); slower at equal time, so off (3.6) |
| Denoising | film/denoise.h, `--denoiser`, `parhelion-denoise` | OIDN, MetalFX, plugin and command back ends (3.8) |
| Subsurface, thin film, anisotropy, sheen, flakes | kernel/shading.h (3.5) | Scenes below |
| Volumes | kernel/volume.h (3.4.1) | Scenes below |

Against Cycles (`parhelion-diff`, PARHELION at the reference sample count; the
thresholds in CMakeLists.txt follow each scene's noise floor):

| Scene | Contents | Mean rel | Block rel |
|---|---|---|---|
| `advanced` | thin film on dielectric, metal, glass; coat; anisotropy | 0.017% | 0.61% |
| `carpaint` | three flake paints under a coat | 0.001% | 0.38% |
| `subsurface` | Random Walk and Random Walk (Skin), backlit | 0.021% | 2.2% |
| `sheen` | microfiber sheen, Cycles' table (D14; Charlie before: 0.27% / 2.6%) | 0.0008% | 0.03% |
| `many_lights` | 338 lights | 0.012% | 0.54% |
| `volumes` | fog, absorbing and scattering glass, emissive smoke | 0.012% | 0.23% |
| `volume_grid` | OpenVDB grid | 0.028% | 0.11% |
| `production` | all of the above in one room (1024 spp) | 0.034%\* | 2.1%\* |

The larger block errors are noise. Block error of PARHELION at the test
count against PARHELION at 4x the samples: `subsurface` 2.0%, `many_lights`
0.5-0.6%; `advanced`'s 0.61% is the 0.4% noise of each of the two
renders. PARHELION at 4x the samples is 0.6% (`subsurface`) and 0.3%
(`many_lights`) from Cycles. `sheen` was the one real difference until
Cycles' table was imported (D14).

**Speed** (docs/benchmarks.md, M4): 1.7x to 3.2x Cycles on the M3
scenes, unchanged from M3; 3.0x on `production` and 1.9x to 5.1x on most
M4 scenes. `subsurface` (0.57x at first) and `advanced` (0.90x) were then
profiled and sped up: now 1.26x and 1.05x, with unchanged images (docs/benchmarks.md, "`subsurface` and `advanced`").

**Production still** (`tests/scenes/production.json`, made by
`tools/make_reference_scenes.py`): a hazy room with a sun shaft through a
window, a car-paint Suzanne, a wax candle (subsurface) with a flame and a
VDB smoke plume, an amber glass ball (absorbing volume), thin-film and
brushed-metal balls, 18 emissive bulbs, a textured floor and HDRI fill;
32.5K triangles, 9 material classes, 1280x720.

\* Pixels above 5 excluded (sun glints, emitters); the whole-image mean is
0.41%. The glints on the 0.03-roughness coat are a few pixels of value 100
to 1000 whose estimate varies by about 20% between runs in both
renderers, so they dominate the block metric. Outside them PARHELION against
itself at 4x the samples is 2.05%, the same as against Cycles.

![Production still](images/production.png)

```bash
build/parhelion --manifest tests/scenes/production.json --adaptive-threshold 0.01 \
    --denoiser oidn --passes all --exr production.exr --out production.png
```

| Step | Result |
|---|---|
| Load, BVH build | 31 ms, 16.5 ms (32.5K triangles; 4560 emissive triangles and a sun) |
| Render, 1024 spp | 56.9 s (16.6 M samples/s, wavefront) |
| Adaptive sampling | stopped no pixel: the haze keeps every pixel above 0.01 |
| OIDN | 0.6 s; RMSE against Cycles (pixels above 5 excluded) 0.051 to 0.034 |
| Whole run | 59 s wall, 561 MB peak memory |
| Cycles, same still | 173 s (`render()` on Metal, sync and kernel load included) |

OIDN lowers the image mean by 2.7% because it flattens the glints, as
denoisers do with isolated bright pixels. The `production` test checks the
whole chain: the EXR layers, the PNG, the noisy image against Cycles (whole
mean, and blocks without the glints) and the denoised image's error.

Found by this scene: Blender's glTF exporter omits
`clearcoatRoughnessFactor` when it equals Blender's default 0.03, and
glTF's default is 0, so every coat at 0.03 (`material_grid` row 5,
`advanced`, `carpaint`, this Suzanne) loaded as a mirror. Under HDRI
lighting a 0.03 coat and a mirror look alike, so the tests passed; the
sun's glint on Suzanne was missing (2.7% of the image mean). PARHELION now
applies the manifest's "Coat Roughness", and the scene script reports the
gap. Lesson: every material input glTF may lose should come from the
manifest, and each reference scene needs at least one delta light on its
glossy materials.

### M3 (10-Dec-2026)

Speed target met: PARHELION is 1.77x to 2.95x Cycles' steady-state rate on
all six reference scenes (target 1.5x on surface scenes, section 5.3).
Full tables in docs/benchmarks.md.

| Scene | Integrator | PARHELION / Cycles |
|---|---|---|
| `cornell` | megakernel | 2.75x |
| `hdri_spheres` | megakernel | 2.75x |
| `material_grid` | wavefront | 1.77x |
| `textures` | wavefront | 2.17x |
| `lights` | megakernel | 2.95x |
| `dense` | wavefront | 2.00x |

Correction to M2: the M2 timings included Cycles' kernel specialisation.
Measured steady-state (`tools/bench_cycles.py`), Cycles is about 2x
faster than M2 reported, and the M2 megakernel was slower than Cycles on
`material_grid` (0.82x).

What M3 built:
- **Scene-specialised kernels:** Metal function constants (`K_FEAT_*`,
  kernel/features.h) remove unused material and light code. That is 2x on
  single-class scenes and 14% on `dense`, with output identical to the
  generic kernels (`specialise_*` tests). The specialised set compiles in
  the background (60 to 240 ms), and rendering starts on the generic
  kernels (`wait_for_kernels`).
- **Wavefront integrator** (kernel/wavefront.h): the same path stages as
  the megakernel over compacted queues, with SoA state, 2M paths in
  flight and pixel ranges for large images. Its output matches the
  megakernel (`wavefront_*` tests). It is used when a scene has more
  than one material class: 2.05x the megakernel on `dense`, but 10 to
  20% slower on single-class scenes. Camera rays are made in the first
  iteration, and ended paths store only radiance; together +15%.
- **Material sorting** (histogram and scatter by material class, optional
  per-class shade kernels): implemented, measured, off by default
  (`PARHELION_WF_SORT=1`).
- **`dense` reference scene**, and `.blend` copies of all test scenes in
  `tests/scenes/blend/`.

Hypotheses:
- **H1 (per-material generated code):** not supported so far. Shade
  kernels specialised per material class are 0 to 5% faster than one
  scene-specialised kernel when paths are sorted, and sorting itself
  costs 18 to 25%. The node graph and MSL generator move to M5 (D13),
  where Cycles node trees give real per-material code to test.
- **H3 (path-state layout):** structure-of-arrays is 0 to 6% faster than
  array-of-structures. What moved throughput was writing less state:
  skipping the init pass and the dead-path stores gave +15%, more than
  any layout change.
- **H4 (Metal ray tracing fast paths), retested on `dense`:** any-hit
  shadow rays are 3.7% faster in the megakernel and 1% in the wavefront.
  The effect is real but small at 34K triangles; a production-size scene
  (M5) is the next test.

Found while building `dense`: faces coplanar with the floor made the hit
order inside glass implementation-defined. PARHELION and Cycles broke the
tie differently (11.7% block difference). Objects now sit 1 mm above the
floor. Real scenes will contain such ties; M4 should consider a
consistent rule (for example, prefer the surface being exited).

Viewer (H5) on `dense` at 2560x1440: the first frame after a camera
move takes 70 ms with the wavefront and 138 ms with the megakernel; the
light scenes stay at 16 to 22 ms. Heavy scenes need a lower-resolution
first frame while the camera moves (M4).

Not done in M3: an MTLBinaryArchive pipeline cache (needs a check that
runtime-built archives work without full Xcode, section 8 item 5), and
Metal 4 command encoding (section 8 item 3).

### M2 (10-Dec-2026)

The Principled BSDF, ported from Cycles 5.2 so the expected values agree:
- **Lobes:** GGX with height-correlated masking and VNDF sampling; coat,
  F82-tint metal, generalised-Schlick glass and specular, Lambert diffuse.
- **Mixing and correction:** Cycles' albedo-scaled layering, multiscatter
  energy compensation, specular-normal correction and the bump-terminator
  term.

Also in M2:
- **Textures and alpha:** base colour, metal/roughness, normal (tangent
  space) and emission textures, filtered the way Cycles filters 8-bit
  images. glTF alpha BLEND/MASK passes paths through and attenuates
  shadow rays.
- **Lights:** point, spot and sun lights, with glTF units converted as
  Blender's exporter writes them (cd / 683 = W/sr, lux / 683 = W/m²).
- **Display:** AgX matches Blender to 4e-5; EDR presentation in the
  viewer.
- **CLI:** batch rendering.

New references come from `tools/make_reference_scenes.py`. Every material
uses plain GGX, as set in the manifest. Where glTF cannot carry a Blender
input, PARHELION takes it from the manifest's `material_records`:
- IOR without transmission (R6C6, IOR 2.0, would otherwise import as 1.5);
- Specular IOR Level above 0.5;
- coat IOR and coat tint.

| Check | Result |
|---|---|
| `material_grid` vs. Cycles (36 spheres, 960x540, 2048 spp) | mean rel 0.015%, block rel 0.33%: **PASS**. Every sphere's mean within 0.35%, which is the noise level measured between two PARHELION seeds |
| `textures` vs. Cycles (checker, metal/rough, normal map, alpha cutout, emission texture, sun + HDRI) | mean rel 0.005%, block rel 0.27%: **PASS** |
| `lights` vs. Cycles (point + spot in a closed room) | mean rel 0.002%, block rel 0.11%: **PASS** |
| `cornell`, `hdri_spheres` (M1 scenes, now through the Principled code) | **PASS** |
| CPU vs. GPU, all six scenes | mean diff up to 0.013%, at least 99.99% of pixels within tolerance: **PASS** |

**Render times.** PARHELION here is the render loop. Cycles is the whole
`render()` call on GPU (Metal); its BVH build and kernel load add a few
seconds.

| Scene | PARHELION | Cycles |
|---|---|---|
| `cornell` | 26.6 s | 28.9 s |
| `hdri_spheres` | 4.1 s | 6.7 s |
| `material_grid` | 14.0 s | 19.5 s |
| `textures` | 11.4 s | 16.7 s |
| `lights` | 39.8 s | 42.2 s |

`cornell` was 8.6 s in M1, so the Principled megakernel costs about 3x on
a diffuse-only scene. Most of that is register pressure from code the
scene never runs:
- An early version kept closures in an indexed array in thread memory and
  was another 3x slower. The fixed per-lobe fields used now (`kernel/bsdf.h`)
  avoid that.
- Removing texture code alone gains about 15%, and removing microfacet
  code another 15%.
- Per-material specialisation is M3's job (H1, H3).

**Hypotheses:**
- **H2 (scene load and memory):** `hdri_spheres` at 1 spp.
  - PARHELION: 0.12 to 0.23 s for the whole process, 88 MB peak RSS, upload
    plus acceleration build 8 to 20 ms.
  - Cycles: `render()` takes 1.8 s warm and 8.1 s cold, with an 845 MB
    Blender process.
  - **Supported:** load is an order of magnitude faster and the footprint
    about 10x smaller. This partly compares a standalone tool with an
    application; the M5 add-on is the like-for-like test.
- **H4 (Metal ray tracing fast paths):** `lights` has 8.75 rays per
  sample, 46% of them shadow rays, so PARHELION traces about 280 M rays/s
  there (counted on the CPU path, which has the same distribution).
  - Shadow rays as any-hit with forced opacity, as plain closest-hit, and
    closest-hit without forced opacity all ran at 31 to 37 M samples/s,
    within run-to-run noise.
  - **Not supported at this scene size:** the BVH is too shallow for
    early-out to matter. Retest on a dense production scene in M3.
- **H5 (viewport latency):** `parhelion-view --smoke` at 2560x1440 times from
  a camera move to the end of the first frame, including the wait for a
  drawable. Median 16.3 ms with AgX (max 28.7 ms); median 22.9 ms with
  EDR.
  - Blender's viewport was not measured, and there is no denoiser before
    M4, so the comparison is still open.

Known differences from Cycles, all documented in the kernel:
- No sheen. Cycles uses a fitted table (D12); PARHELION warns on load.
  (M4 added sheen; Cycles' table since D14.)
- No subsurface, anisotropy, thin film, thin-wall glass or Oren-Nayar.
  (M4 added subsurface, anisotropy and thin film.)
- Lights have no size: a sun with an angle or a point light with a radius
  renders as a delta light.
- An emissive triangle sampled as a light ignores coat attenuation of its
  emission. Hits from BSDF rays include it.
- Rough glass under Multiscatter GGX: up to 3.4% brighter than Cycles
  (`material_grid` row 4 at roughness 0.7 and 1.0; every other sphere is
  within 0.4%).
  - Cause: Cycles' glass evaluation is not consistent with its sampling
    (it does not check the refraction configuration; see the TODO in its
    `bsdf_microfacet_eval`), and PARHELION keeps it to match Cycles. So the
    light-sampled part of the result depends on the light-sampling pdfs,
    which differ between the two renderers. Multiscatter's energy scale,
    about 2x inside rough glass, makes the gap large enough to see.
  - Evidence (white furnace, sphere centres at roughness 1):
    - With pure BSDF sampling, PARHELION matches Cycles exactly with plain
      GGX (0.392).
    - When both light-sample the world, both show the same over-unity
      energy: 1.100 vs. 1.097 with Multiscatter, 0.432 vs. 0.435 with GGX.
  - The reference scenes use plain GGX, so the tests are not affected.

### M1 (10-Dec-2026)

Triangle meshes through Metal ray tracing (one compacted primitive
structure per mesh, one instance structure), glTF 2.0 loading, Lambertian
and mirror materials, next-event estimation with MIS over emissive
triangles and an importance-sampled HDRI, EXR output. Cycles 5.2.3 on the
same M4 Pro for the references.

| Check | Result |
|---|---|
| `cornell` vs. Cycles (512x512, 4096 spp, 8 bounces) | mean rel 0.006%, block rel 0.11%: **PASS** |
| `hdri_spheres` vs. Cycles (640x360, 2048 spp) | mean rel 0.008%, block rel 0.10%: **PASS** |
| CPU vs. GPU (demo, cornell, hdri_spheres) | mean diff 0.00006% to 0.0004%, 100% of pixels within tolerance: **PASS** |
| Render time, `cornell` | PARHELION 8.6 s; Cycles 28.9 s |
| Render time, `hdri_spheres` | PARHELION 1.5 s; Cycles 6.7 s |
| Demo scene, 45k triangles, 9k emissive | 253 M samples/s at 960x540; accel build 15 ms, 2.1 MB compacted (4.2 MB before) |
| Kernel compile | 163 ms cold, under 1 ms from Metal's cache |
| Viewer smoke test, glTF + HDRI | 2560x1440, 256 spp, 256 frames, 0 dropped |

The render times are not a fair speed comparison yet: Cycles' figure is the
whole `render()` call (scene sync, kernel load, light tree), and PARHELION
renders only diffuse surfaces. Hypothesis H1 to H5 measurements stay with
M2 and M3 (section 4).

Bugs the Cycles comparison found, both fixed:

1. `atan2(0, 0)` returns NaN on Metal (0 on the CPU). A cosine sample with
   u1 = 0 on a level floor points straight up and hit it: a few NaN pixels
   per image, GPU only. Fixed in `kernel/env.h`.
2. Shadow rays to area lights aimed from the offset origin along a
   direction computed from the un-offset point. At grazing angles they hit
   the emitter's own plane short of the sample, so the ceiling beside the
   Cornell light got no direct light through the 5 mm gap (CPU and GPU
   agreed, so only Cycles exposed it). Fixed by offsetting both ends of
   the shadow ray (`light_visible` in `kernel/integrator.h`).

### M0 (9-Dec-2026)

All on the M4 Pro, analytic sphere scene, max depth 8, BSDF sampling only.

| Check | Result |
|---|---|
| CPU vs. GPU, 160x120, 64 spp, split 5 + 59 | mean relative difference 0.00009%; 100% of pixels within tolerance; 77.5% bit-identical; **PASS** |
| Metal, 960x540, 1024 spp | 0.197 s, 2.69 G samples/s |
| CPU reference (12 threads), 960x540, 64 spp | 0.387 s, 86 M samples/s (GPU is 31x faster) |
| Kernel compile from source | 0.5 ms on a warm Metal shader cache; cold time not measured |
| Viewer smoke test (`parhelion-view --smoke`) | 2560x1440, 260 spp in 38 presented frames, 0 dropped |

The 1024-spp image still shows noise because the emitter is small and found
only by BSDF sampling. Next-event estimation in M1 fixes that.

---

## 9. Sources checked (9-Dec-2026)

- Open Image Denoise has had a Metal device since 2.2.0 and needs
  macOS 13 or newer:
  <https://github.com/RenderKit/oidn/blob/master/CHANGELOG.md>
- Curve geometry descriptors are available from macOS 14:
  <https://developer.apple.com/videos/play/wwdc2023/10128/>
- Cycles' Metal backend compiles scene-specialised kernels (off,
  intersect, full) on Apple Silicon:
  <https://developer.blender.org/rBda4ef05e4df>,
  <https://developer.blender.org/T101931>
- Cycles' Metal ray tracing support and its limits:
  <https://projects.blender.org/blender/blender/issues/92212>
- MetalFX denoised scaler: the Metal 4 variant is listed from macOS 26;
  the classic variant's availability was not confirmed (item 2 above):
  <https://developer.apple.com/documentation/metalfx/mtl4fxtemporalscaler>
