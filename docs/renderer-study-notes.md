# What LuxCore, Mitsuba 3 and appleseed could bring to PARHELION

Technical review, 10-Dec-2026, a companion to `docs/pbrt-v4-notes.md`.
Sources were read from GitHub (raw files and the REST API). None was cloned
or saved, and no code was copied into PARHELION. "Verified" means the point
was read in the source. "Inferred" marks a judgement.

| Project | Licence (verified) | Status | Use for PARHELION |
|---|---|---|---|
| LuxCore (LuxCoreRender) | Apache-2.0 | active | algorithms; a port needs the owner's go-ahead and attribution (D11) |
| BlendLuxCore | GPL-3.0 | active | design patterns only |
| Mitsuba 3, specular-manifold-sampling | BSD-3 plus an "Enhancements" clause | active; 3.9.0 (Aug 2026) has a **Metal backend** | algorithms, Metal engineering |
| drjit-core | BSD-3 | active | Metal pipeline and caching practice |
| mitsuba-blender | BSD-3 | active (Sep 2026) | Blender add-on patterns |
| Mitsuba 0.6 | GPLv3 | old | study only (BDPT, SPPM, manifold exploration) |
| appleseed | MIT | mostly dormant (last commit Jun 2026) | SPPM, light tracing |
| blenderseed | MIT | dead (Blender 2.80-2.92 only) | add-on lessons, mostly what to avoid |

As in the pbrt notes, "Cycles conflict" means the change would move the
expected image away from Cycles' and break the `parhelion-diff` tests. A
change that alters only noise does not conflict.

---

## Ranked summary

| # | Technique | Source | Benefit | Metal cost / risk | Cycles conflict | Priority |
|---|---|---|---|---|---|---|
| 1 | Unbiased caustic completion of MNEE: when a BSDF-sampled path reaches a light through a caster, re-run MNEE from the receiver and add the hit only if MNEE cannot reproduce it | SMS `src/integrators/path_sms_ss.cpp` (MNEE-mode branch) | Removes the energy Cycles' MNEE culls (`PATH_MNEE_CULL_LIGHT_CONNECTION`) | Low-medium: one extra solve on such hits | Yes: opt-in, off for tests | **High** (with MC step 2) |
| 2 | Angle-difference constraint for the manifold Newton solver | SMS `src/librender/manifold_ss.cpp` `compute_step_anglediff` | Better convergence through refraction and fewer false solutions | Low: 2x2 maths | Changes which paths converge: opt-in | **High** (MNEE option) |
| 3 | Hybrid back/forward light tracing: light subpaths carry E-D-S+-L, eye paths skip them | LuxCore `slg/engines/pathtracer.cpp`, `utils/pathinfo.cpp` | Unbiased caustics on diffuse surfaces seen directly | Medium: light-path wavefront stage, atomic film splats | Same expectation; must be off with Filter Glossy or clamping | **High** |
| 4 | SPPM with one global shrinking radius, ray-traced direct light, environment photons from a disk | appleseed `renderer/kernel/lighting/sppm/` | The simplest SPPM to run on a GPU | Medium: photon buffer, hash grid, gather stage | Opt-in integrator | **High** (MC step 3) |
| 5 | SmallVCM recursive MIS (dVCM/dVC/dVM) | LuxCore `slg/engines/bidircpu/`, `bidirvmcpu/` | O(1) MIS per connection with no stored subpaths, which suits the GPU; BDPT and VCM share it | Medium | Opt-in integrator | **High** (MC step 3) |
| 6 | Metal pipeline practice: `shouldMaximizeConcurrentCompilation`, an own binary-archive cache, `FailOnBinaryArchiveMiss` | drjit-core `src/metal_core.mm` | Faster, repeatable variant builds; Metal's own cache saturates around 1 GB | Low | None | **High** |
| 7 | Blender add-on patterns (see the last section) | BlendLuxCore, mitsuba-blender, blenderseed | A proven structure for the add-on | Python only | None | **High** (add-on phase) |
| 8 | PhotonGI caustic cache | LuxCore `slg/engines/caches/photongi/` | Shadow caustics through any specular chain, from any light including the sun and environment | Medium: shares SPPM's photon pass and grid | Biased: opt-in | Medium-high |
| 9 | Unbiased / biased specular manifold sampling (several solutions per caster, mirror casters) | SMS `manifold_ss.cpp`, `path_sms_ss.cpp` | Caustics MNEE misses: metal casters, casters off the line to the light | High: unbounded Bernoulli loop, needs its own queue | Opt-in | Medium-high (after MNEE) |
| 10 | DLS cache: light-pick distribution per region that accounts for occlusion | LuxCore `slg/lights/strategies/dlscacheimpl/` | Less noise with many mostly-occluded lights | Low-medium: prepass plus a nearest-entry lookup | Noise only (2.5% floor keeps it unbiased) | Medium |
| 11 | Environment visibility cache (automatic portals) | LuxCore `slg/lights/visibility/envlightvisibilitycache.cpp` | Large gain for interiors lit through windows | Medium: 2D tables per entry | No floor, so bias risk; Cycles uses portals | Medium |
| 12 | Light tracer splatting to the film | Mitsuba 3 `src/integrators/ptracer.cpp`; appleseed `lighttracing/` | BDPT's t=1 strategy; caustic debugging | Atomic splats | Opt-in | Medium |
| 13 | Metal RT setup: compaction before the instance build, instance masks for ray visibility | Mitsuba 3 `src/render/metal_accel.mm` | Cycles' visibility flags map onto masks | Low | None | Medium |
| 14 | Spectral MIS in chromatic media | Mitsuba 3 `volpathmis.cpp` | Less noise in coloured media | Low-medium | Possibly | Low-medium |
| 15 | Importons (cull stored photons not seen by the camera) | appleseed `sppm/sppmimportonmap.*` | Less photon memory in big scenes | Medium | Opt-in | Low-medium |
| - | Not worth taking: appleseed's light tree (no orientation cones), Mitsuba samplers (fixed counts clash with adaptive sampling), spectral/polarised rendering, PATHOCL's state machine (PARHELION's queues are stronger) | | | | | Skip |

---

## Caustics

### Specular manifold sampling (Mitsuba 2 research code, verified)

`SMSConfig` (`manifold.h`): `biased`, `twostage`, `halfvector_constraints`,
`mnee_init`, `max_iterations = 20`, `solver_threshold = 1e-5`,
`uniqueness_threshold = 1e-4`, `max_trials`, `bounces`. Cycles-style MNEE
is the special case `mnee_init, biased, max_trials = 1, halfvector`.

Per receiver point: pick one marked emitter and a point on it, then make
one estimate per caster shape. Rough casters sample an offset normal from
an isotropic Beckmann distribution and divide by its pdf.

Solver: the seed is a uniform area sample on the caster, or the straight
line to the light (`mnee_init`). Each step solves the 2x2 system for the
constraint, proposes a point, and projects it back by tracing from the
receiver. A miss or another shape halves the step (beta), success doubles
it up to 1. Solutions whose side does not match the material are
rejected (a dielectric must refract, a conductor must reflect).

- Half-vector constraint: the tangent-plane projection of the generalised
  half-vector minus the offset normal (Cycles' choice).
- Angle-difference constraint: reflect or refract wi about the normal, take
  the spherical (theta, phi) difference to wo, with phi wrapped. Inferred
  risk: a pole at the world z axis.
- Contribution: receiver BSDF x specular reflectance (Fresnel, with eta^2
  for transmission) x the generalised geometry term (always the half-vector
  Jacobian) x light weight.
- Unbiased 1/p: after a solution, re-run with fresh seeds until the same
  direction appears again; the count is geometric with mean 1/p.
  `max_trials` caps it (a slight bias).
- Biased variant: M solves, deduplicated, each counted with p = 1.
- On Metal this needs its own wavefront queue (receiver, light sample,
  caster), not inline code in the shade kernel (inferred).

What SMS adds over Cycles' MNEE (Cycles checked in `integrator/mnee.h`):
unbiasedness or several solutions per caster, reflective casters, seeds
that do not need the caster on the line to the light, the angle-difference
constraint, glints. Multi-bounce SMS (`manifold_ms.cpp`, block-tridiagonal
solve) adds little: Cycles already chains up to six refractions.

### Hybrid back/forward (LuxCore, verified)

Settings: `path.hybridbackforward.enable` (off by default), `partition`
(0.8: the share of eye samples), `glossinessthreshold` (0.05).

- A vertex is nearly specular if its event is specular, or glossy with
  glossiness at most the threshold.
- Eye side: a path is a caustic path when its first bounce is not nearly
  specular and every later one is (E-D-S+). On such paths it drops
  emitter hits and environment misses, and skips NEE through the nearly
  specular vertices.
- Light side: pick a light by power, emit, and at every vertex connect to
  the camera (skip delta BSDFs). Only samples whose earlier bounces were
  all nearly specular are added (`IsCausticPath`); they are splatted with
  the pixel filter and normalised by the total light path count.
- No MIS: a hard split of path space, unbiased because both sides classify
  vertices the same way. Caustics seen through glass (E-S-D-S-L) stay with
  the eye paths.
- LuxCore runs the light side on CPU threads even for GPU renders. PARHELION
  would run it as a wavefront stage with an atomic splat buffer.

### PhotonGI caustic cache (LuxCore, verified)

1. Visibility particles from camera paths (radius check plus 10 degree
   normal check) mark where caustics can be seen.
2. Photons are stored only after one or more nearly-specular bounces, on
   surfaces that are diffuse enough and near a particle. Budget 100K
   stored, adaptive Metropolis photon tracing by default
   (Hachisuka-Jensen 2011), uniform as an option.
3. Lookup at an eye vertex: photons within r (0.15 scene units by default),
   same side, normals within 10 degrees; each adds flux x f / |cos|; the sum
   is divided by N x pi r^2.
4. Every 8 spp the map is re-traced with a smaller radius, and the film
   averages the passes.
5. When the cache was used, later emitter hits on that caustic path are
   discarded. LuxCore also always drops emitter hits after a diffuse then
   glossy bounce: a biased firefly hack, **not to copy**.

### SPPM (appleseed, verified)

- Defaults: 1M light and 1M environment photons per pass, initial radius
  0.1% of the scene diameter, alpha 0.7, at most 100 photons per lookup.
- Direct-light mode: ray-traced NEE (`rt`, the useful one), photons, or off.
  With `rt`, photons carry indirect light and caustics only.
- Environment photons: sample a direction from the environment map, then a
  point on a disk of the scene's bounding radius facing it. Optional
  "photon target" objects narrow the disk (the code does not scale by the
  number of targets: a likely bug).
- Camera pass: a path tracer that stops at diffuse vertices and gathers
  there (Epanechnikov kernel, normal and side checks).
- One global radius per pass: r <- r sqrt((i + alpha) / (i + 1)).
- GPU notes (inferred): with a global radius, a hashed uniform grid with
  cell size r, built by sorting photons on cell keys, replaces the k-d tree
  and the kNN heap. Sort photons by (cell, emitter index) so tests stay
  deterministic. Run the gather as its own wavefront stage. The photon pass
  needs adjoint BSDFs (shading-normal correction, no eta^2 on radiance), so
  every closure needs an importance-transport mode.

### Light tracers (Mitsuba 3 and appleseed, verified)

Both connect every non-delta vertex to the camera, evaluate the BSDF in
importance mode with the shading-normal correction, and splat to the film.
Mitsuba scales each splat by crop pixels / (spp x film pixels). Neither is
MIS-weighted with a path tracer. appleseed's "caustics off" means different
things in its light tracer and path tracer; PARHELION should give every
integrator Cycles' semantics.

---

## Engine and GPU lessons

- **Mitsuba 3 / Dr.Jit run a megakernel by default** ("symbolic" mode, state
  in registers). Their wavefront-like "evaluated" mode is for debugging,
  because of its memory traffic. Shader execution reordering
  (`jit_reorder`) exists only on CUDA. On Apple GPUs a hand-written
  wavefront with compaction is the only reordering option, and must be
  measured against the megakernel per scene, as PARHELION already does.
- **Dr.Jit's Metal backend** (`src/metal_*.mm`): inline intersectors with
  tags chosen from the scene's geometry, visible function tables for
  virtual calls, MSL 3.2 with Metal 4 features gated at run time,
  `MTLMathModeSafe` with explicit `fast::` per instruction. It keeps its own
  binary-archive cache because Metal's cache saturates around 1 GB.
- **LuxCore PATHOCL** runs ten micro-kernels over every task each
  iteration (no queues, no compaction) and interprets materials as
  bytecode, like SVM. Its first compile takes 15-30 minutes. Worth taking:
  in-place regeneration of finished samples, and adapting iterations per
  command buffer to keep the viewport responsive.

## Light sampling

- **DLS cache** (LuxCore): per visibility-particle entry, estimate each
  light's received luminance with shadow rays, normalise, floor at 2.5%,
  store a 1D distribution. NEE and the MIS pdf look up the nearest entry.
  Off in the viewport.
- **Environment visibility cache** (LuxCore): per entry, a tiled lat-long
  visibility map from hemisphere shadow rays, blurred, times the
  environment luminance. No floor, so a bias risk.
- appleseed's fractional light-sample counts and low-light threshold change
  semantics against Cycles: skip.

## Blender add-on lessons

Take:
- **Engine lifecycle:** `RenderEngine` instances are not persistent. Keep
  the session on the engine and stop it in `__del__`. Register passes in
  `update_render_passes`. Combined must be RGBA, and passes have 1, 3 or 4
  channels.
- **Viewport:** `view_update` turns `depsgraph.updates` into change flags
  (camera, object, material, visibility, world, config) and applies them
  as one scene edit. Recheck the camera in `view_draw`, because navigation
  alone does not trigger `view_update`. Debounce resizes, and denoise when
  the viewport pauses.
- **Instance keys:** `obj | parent | persistent_id[0]`. Group
  `depsgraph.object_instances` by `original.as_pointer()` and send them in
  one call.
- **Colour:** output linear and draw through Blender's display-space shader
  (OCIO), with a `gpu` texture, not `bgl`.
- **Meshes:** `foreach_get` into numpy with exact dtypes, from
  `loop_triangles` and `corner_normals`.
- **Rendering:** render on a worker thread while the main thread polls
  `test_break()`. Cancelling keeps the partial image.
- **Materials:** compile Cycles node trees directly (PARHELION's SVM). Never
  abort on an unsupported node: show an error colour and warn. Never fail
  on a missing image (magenta).
- **Settings:** generate add-on properties and engine parameters from one
  schema, and reject unknown keys. blenderseed silently ignored three SPPM
  settings after a rename.
- **Light cross-check:** mitsuba-blender's `cycles_lights.py` reproduces
  Cycles point and spot lights with radius (disk facing the shading point,
  smoothstep spot falloff, IES).

Avoid (why blenderseed died, inferred):
- a CPython extension tied to Blender's Python ABI; use a C-ABI dylib loaded
  with ctypes;
- reading Blender's internal mesh structs through `as_pointer()`;
- `bgl` and raw OpenGL (Blender on macOS draws with Metal);
- restarting the render from zero on every edit;
- per-tile pixel copies in Python.
