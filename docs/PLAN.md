# Metal path tracer: project plan

Working title: **HELIOS** (placeholder; rename freely). Written 9-Dec-2026.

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
| D10 | Linear Rec.709 working space, AgX display transform | Same defaults as Blender, so comparisons are direct. Amended 10-Dec-26: Blender's colour-management files carry no licence, so the AgX LUT is not copied into the repo; HELIOS reads `AgX_Base_sRGB.cube` from the installed Blender (or `$HELIOS_AGX_LUT`) and falls back to Standard without it |
| D11 | No downloaded third-party code so far: own JSON, glTF and EXR code, system zlib and ImageIO | Decided 10-Dec-26 while building M1, to avoid fetching sources. EXR support is scanline NONE/ZIPS/ZIP only; PIZ and DWA files (common in HDRI libraries) need tinyexr or OpenEXR later. Amended 10-Dec-26: Cycles' sheen table is the one exception (D14) |
| D12 | BSDF lookup tables are computed by HELIOS's own code (`tools/precompute_tables.cpp`), not copied from Cycles | Decided 10-Dec-26 with D11. Same grid and lookup as Cycles 5.2 (linear mu axis). Blender does not ship Cycles' table data, so values were not compared directly; the material grid matching Cycles is the evidence. Cycles' sheen table is a fitted dataset we cannot regenerate the same way, so sheen waits. Resolved by D14 |
| D13 | Node graph and MSL generator move from M3 to M5; M3 specialises kernels with Metal function constants instead | Owner's decision, 10-Dec-26. glTF materials have no node graphs, and specialising shading per material class gave no gain over one scene-specialised kernel (docs/benchmarks.md, H1). Graphs arrive with Cycles node translation in M5, where H1 is retested on real node trees |
| D14 | Cycles' sheen LTC table is imported unchanged (`scene/sheen_ltc_table.inc`, Apache-2.0, Blender Foundation), and sheen uses Cycles' microfiber model | Owner's decision, 10-Dec-26, closing the M4 sheen gap. Downloaded from Blender 5.2's `intern/cycles/scene/shader.tables` (projects.blender.org, `blender-v5.2-release`) with the owner's permission; only `table_sheen_ltc` was copied, with its SPDX notice. HELIOS's own Charlie sheen and its `SHEEN_E` table were removed |
| D15 | M5 is the node graph and every Cycles shader node that applies to meshes; the Blender add-on, hair and motion blur move to M6 | Owner's decision, 10-Dec-26, after asking for "all the missing shaders from Cycles", node graph first |
| D16 | Node graphs run as bytecode in the shared kernel (an interpreter like Cycles' SVM), not as generated MSL first | 10-Dec-26. One evaluator for CPU and Metal keeps the CPU build the arbiter; function constants drop node groups a scene does not use. Generated MSL is the last M5 step and stays only if it beats the interpreter (H1) |
| D17 | Node and closure code is ported from the Cycles 5.2 kernel bundled with Blender (Apache-2.0), as in M2 to M4; the graph compiler, exporter, sky and IES code are HELIOS's own | 10-Dec-26. Blender bundles only Cycles' `kernel/` and `util/`, not `scene/` (graph compiler, sky model, IES parser). Ported files say what they follow; README lists the licence |

Third-party code in use: SDL3 (viewer only), system zlib, Apple frameworks,
and Cycles' sheen table (Apache-2.0, `scene/sheen_ltc_table.inc`, D14).
Open Image Denoise (M4) is not linked or bundled: it is loaded at run time
from the installed Blender (or `$HELIOS_OIDN`, or Homebrew), as the AgX LUT
is (D10). Still planned: Dear ImGui; cgltf, stb_image and tinyexr only if
the in-house readers fall short. Nothing else without a recorded reason.

---

## 3. Architecture

### 3.1 Layout

```
helios/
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
- **Not supported.** The camera starting inside a medium; emission on grid
  volumes. Cycles emits over the grid's active voxels; HELIOS would emit
  over the whole boundary box.
- **Generator.** Both scenes come from `tools/make_reference_scenes.py`.
  - `volumes`: fog cube, absorbing glass, emissive smoke, milky glass,
    spot through the fog, 4 volume bounces.
  - `volume_grid`: a coarse 20×16×20 checkered `.vdb` written with Blender's
    `openvdb` module, plus the same values as raw float32 for HELIOS.

| Scene (4096 spp) | Block vs Cycles | HELIOS 16384 spp vs Cycles | HELIOS time | Cycles (GPU) |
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
- **Car-paint flakes** (HELIOS extension, manifest `helios_flakes`):
  Voronoi cells in object space; a cell below the density is a metal flake
  with its own normal, colour and roughness, under a coat that keeps the
  smooth normal. The lattice uses Blender's Z-up axes so that the same
  Voronoi node setup in Blender (`add_flakes` in the scene script) gives
  the same flakes, which is how `carpaint` is checked against Cycles.
- Not implemented: Christensen-Burley subsurface, thin-wall glass,
  diffuse roughness (Oren-Nayar), lights with a size.

### 3.6 Sampling and lights

- Next-event estimation with multiple importance sampling at every bounce.
- HDRI importance sampling (2D alias table or hierarchical warping).
- Area, point, spot and sun lights; emissive triangles as lights.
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
- Blue-noise-scrambled Sobol sequence; Russian roulette after a minimum
  depth; path-space clamping options matching Cycles' names.
- Adaptive sampling per pixel with a noise threshold (M4).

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
  plugin:lib.dylib | cmd:command`, plus `helios-denoise` for existing EXRs.
  OIDN is loaded at run time (no download, nothing bundled): $HELIOS_OIDN,
  else the installed Blender's libOpenImageDenoise (2.5 in Blender 5.2),
  else Homebrew. Albedo and normal are prefiltered as Cycles' "Accurate"
  does. Plugins use the C ABI in film/helios_denoise.h.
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
`material_records[...].helios_volume` (Principled Volume inputs, optional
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
- Noise, Voronoi and Gabor must match Cycles' hash and gradient tables
  exactly, or patterns differ entirely rather than by noise. The ports
  follow the kernel code line by line, and the probe scenes catch any
  difference.
- The closure list may cost registers in the shade kernel. Mitigation:
  the list size is per scene, and Principled-only scenes keep the fixed
  path if the list is slower.

---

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
  mostly measures noise, so `helios-diff` compares averages instead:
  - **mean rel**: worst channel's relative difference of image means;
    threshold 0.2%;
  - **block rel**: RMS of 16x16 block-mean luminance differences, over the
    reference mean luminance; threshold 0.5%.

  Noise floor at the test sample counts (HELIOS against itself, two seeds,
  Cornell 4096 spp): 0.007% mean, 0.15% block. The thresholds leave about
  3x headroom and catch the grazing-shadow bug found in M1 (0.28% / 1.26%).
  Exception: `dense` (M3) has a block noise floor of about 1.1% at 2048
  spp (HELIOS 2048 vs. 16384 spp: 0.88%; against Cycles: 1.04%), so its
  block threshold is 2.5%. It caught a 11.7% difference from faces
  coplanar with the floor (fixed in the scene, docs/benchmarks.md).
- **Analytic tests**: white furnace (energy conservation per lobe),
  furnace with each light type, reciprocity checks for BSDFs.

### 5.2 Scene set

Cornell box; a material grid (each Principled input swept); an HDRI-lit
object; a many-light interior; and Blender's public benchmark scenes that
survive glTF export with their look intact.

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
| M6 | Blender add-on (`RenderEngine`, final and viewport), hair curves with the hair BSDFs, motion blur (moved from M5, D15) | A `.blend` renders from inside Blender |

M0 to M3 are the core. M4 and M5 items are independent of each other and
can be reordered or dropped.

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

---

## 8. To confirm in M0

Answered 9-Dec-2026 from `helios-probe` on the M4 Pro (macOS 27.2.1) and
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
- `helios-diff --layer -` now names the main image, as `--ref-layer -`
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
  Geometry's Pointiness and Random Per Island fail to compile (step 6);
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
| Denoising | film/denoise.h, `--denoiser`, `helios-denoise` | OIDN, MetalFX, plugin and command back ends (3.8) |
| Subsurface, thin film, anisotropy, sheen, flakes | kernel/shading.h (3.5) | Scenes below |
| Volumes | kernel/volume.h (3.4.1) | Scenes below |

Against Cycles (`helios-diff`, HELIOS at the reference sample count; the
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

The larger block errors are noise. Block error of HELIOS at the test
count against HELIOS at 4x the samples: `subsurface` 2.0%, `many_lights`
0.5-0.6%; `advanced`'s 0.61% is the 0.4% noise of each of the two
renders. HELIOS at 4x the samples is 0.6% (`subsurface`) and 0.3%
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
renderers, so they dominate the block metric. Outside them HELIOS against
itself at 4x the samples is 2.05%, the same as against Cycles.

![Production still](images/production.png)

```bash
build/helios --manifest tests/scenes/production.json --adaptive-threshold 0.01 \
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
sun's glint on Suzanne was missing (2.7% of the image mean). HELIOS now
applies the manifest's "Coat Roughness", and the scene script reports the
gap. Lesson: every material input glTF may lose should come from the
manifest, and each reference scene needs at least one delta light on its
glossy materials.

### M3 (10-Dec-2026)

Speed target met: HELIOS is 1.77x to 2.95x Cycles' steady-state rate on
all six reference scenes (target 1.5x on surface scenes, section 5.3).
Full tables in docs/benchmarks.md.

| Scene | Integrator | HELIOS / Cycles |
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
  (`HELIOS_WF_SORT=1`).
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
order inside glass implementation-defined. HELIOS and Cycles broke the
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
input, HELIOS takes it from the manifest's `material_records`:
- IOR without transmission (R6C6, IOR 2.0, would otherwise import as 1.5);
- Specular IOR Level above 0.5;
- coat IOR and coat tint.

| Check | Result |
|---|---|
| `material_grid` vs. Cycles (36 spheres, 960x540, 2048 spp) | mean rel 0.015%, block rel 0.33%: **PASS**. Every sphere's mean within 0.35%, which is the noise level measured between two HELIOS seeds |
| `textures` vs. Cycles (checker, metal/rough, normal map, alpha cutout, emission texture, sun + HDRI) | mean rel 0.005%, block rel 0.27%: **PASS** |
| `lights` vs. Cycles (point + spot in a closed room) | mean rel 0.002%, block rel 0.11%: **PASS** |
| `cornell`, `hdri_spheres` (M1 scenes, now through the Principled code) | **PASS** |
| CPU vs. GPU, all six scenes | mean diff up to 0.013%, at least 99.99% of pixels within tolerance: **PASS** |

**Render times.** HELIOS here is the render loop. Cycles is the whole
`render()` call on GPU (Metal); its BVH build and kernel load add a few
seconds.

| Scene | HELIOS | Cycles |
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
  - HELIOS: 0.12 to 0.23 s for the whole process, 88 MB peak RSS, upload
    plus acceleration build 8 to 20 ms.
  - Cycles: `render()` takes 1.8 s warm and 8.1 s cold, with an 845 MB
    Blender process.
  - **Supported:** load is an order of magnitude faster and the footprint
    about 10x smaller. This partly compares a standalone tool with an
    application; the M5 add-on is the like-for-like test.
- **H4 (Metal ray tracing fast paths):** `lights` has 8.75 rays per
  sample, 46% of them shadow rays, so HELIOS traces about 280 M rays/s
  there (counted on the CPU path, which has the same distribution).
  - Shadow rays as any-hit with forced opacity, as plain closest-hit, and
    closest-hit without forced opacity all ran at 31 to 37 M samples/s,
    within run-to-run noise.
  - **Not supported at this scene size:** the BVH is too shallow for
    early-out to matter. Retest on a dense production scene in M3.
- **H5 (viewport latency):** `helios-view --smoke` at 2560x1440 times from
  a camera move to the end of the first frame, including the wait for a
  drawable. Median 16.3 ms with AgX (max 28.7 ms); median 22.9 ms with
  EDR.
  - Blender's viewport was not measured, and there is no denoiser before
    M4, so the comparison is still open.

Known differences from Cycles, all documented in the kernel:
- No sheen. Cycles uses a fitted table (D12); HELIOS warns on load.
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
    `bsdf_microfacet_eval`), and HELIOS keeps it to match Cycles. So the
    light-sampled part of the result depends on the light-sampling pdfs,
    which differ between the two renderers. Multiscatter's energy scale,
    about 2x inside rough glass, makes the gap large enough to see.
  - Evidence (white furnace, sphere centres at roughness 1):
    - With pure BSDF sampling, HELIOS matches Cycles exactly with plain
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
| Render time, `cornell` | HELIOS 8.6 s; Cycles 28.9 s |
| Render time, `hdri_spheres` | HELIOS 1.5 s; Cycles 6.7 s |
| Demo scene, 45k triangles, 9k emissive | 253 M samples/s at 960x540; accel build 15 ms, 2.1 MB compacted (4.2 MB before) |
| Kernel compile | 163 ms cold, under 1 ms from Metal's cache |
| Viewer smoke test, glTF + HDRI | 2560x1440, 256 spp, 256 frames, 0 dropped |

The render times are not a fair speed comparison yet: Cycles' figure is the
whole `render()` call (scene sync, kernel load, light tree), and HELIOS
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
| Viewer smoke test (`helios-view --smoke`) | 2560x1440, 260 spp in 38 presented frames, 0 dropped |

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
