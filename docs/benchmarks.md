# Benchmarks

Samples per second on the reference scenes (`tests/scenes/`), Apple M4 Pro
(16-core GPU), at each scene's reference resolution and sample count.
Target: at least 1.5x Cycles by the end of M3 (PLAN.md section 5.3).

How the numbers are taken:
- **PARHELION:** `tools/bench.py` gives the median over several runs of the
  render-loop rate `parhelion` prints. Scene load and acceleration build are
  excluded (they take 10 to 20 ms).
- **Cycles:** `tools/bench_cycles.py` measures Blender 5.2.3 on Metal with
  hardware ray tracing and kernel optimisation FULL. It renders each scene
  at N/4 and N samples and divides the time difference by the extra
  samples, so scene sync, BVH build and kernel load cancel out. Rounds
  repeat until Cycles' background-specialised kernels are in use (two
  rounds within 3%).
- **Noise:** PARHELION rates vary by up to about 30% between sessions
  (GPU clocks), so compare runs from the same session.

The M2 timings in PLAN.md section 10 compare against Cycles' whole
`render()` call, which includes kernel specialisation. They understate
Cycles; use this file instead.

## Benchmark scene set (12-Dec-2026)

Kept for timing; clean-ups leave these alone.
- **Reference scenes**, `tests/scenes/` (36, each with Cycles references):
  the per-feature scenes the tables below use.
- **Well-known demo scenes**, `tests/scenes/demo/` (converted `.glb`,
  `.json`, `.blend` and Cycles references), originals in `external/scenes/`:
  `bmw27` and `classroom` (Blender's benchmark scenes; no test yet),
  `spaceship` and `coffee_maker` (Bitterli's set; `cycles_demo_*` tests).
  Both also as `external/scenes/<name>/<name>.blend` (copies of the
  test conversions: the glTF with the reference Cycles settings). The
  glTF originals were deleted 12-Dec-2026; `tools/make_demo_scenes.py`
  now rebuilds these two from the `.blend` copies.
- **pbrt-v4 scenes**, converted to `.blend`, each in its own
  `external/scenes/<name>/` folder (git-ignored, never committed; textures
  and volumes next to the file, relative paths): `contemporary-bathroom`,
  `crown`, `dragon_50` (sssdragon), `head`, `explosion` (OpenVDB fire).
  (`bmw-m6` was deleted 12-Dec-2026.) Parhelion and Cycles render the
  same `.blend`, so these time the whole Blender path as well.
- **Timing the `.blend` set:** `tools/bench.py --blend [NAME|PATH ...]
  [--percentage P] [--samples N] [--cycles]` (names in its `BLENDS`;
  all of them by default). Adaptive sampling and denoising are off in
  both renderers; the table adds Parhelion's export and load times.
  Not run yet.
- **Production scenes** (downloaded 12-Dec-2026 with the owner's approval,
  in `external/scenes/`, git-ignored, rendered from `.blend` directly;
  `tools/bench.py` does not read `.blend` yet). First Parhelion renders
  (25%, 16 spp unless noted):

  | Scene | File | Size | Export / load | Parhelion gaps |
  |---|---|---|---|---|
  | Junk Shop (Blender benchmark, CC-BY) | `junkshop/main.blend` | 6.8M tris, 125 textures | 55 s / 7.1 s | 5 of 37 materials in viewport colours: legacy random-walk SSS, a packed float image in sRGB, Hair BSDF in a Mix; 2 particle-hair systems skipped |
  | Barcelona Pavilion (Blender benchmark, CC-BY) | `barcelona_pavilion/main.blend` | 55M tris (20,726 instances) | 2 s / 0.4 s | displacement (grass, leaves); a BSDF on a Volume output |
  | Monster Under the Bed (Metin Seven, CC-BY) | `monster/monster_under_the_bed_sss_demo_by_metin_seven.blend` | 1.7M tris | 6.5 s / 0.5 s | 16 of 19 materials in viewport colours: two Principled BSDFs in one Mix, legacy random-walk SSS, packed float images in sRGB, displacement |
  | Bugatti Chiron (Bob Kimani / Kimz Auto; credit required, no licence stated; added by the owner) | `bugatti/bugatti.blend` | 5.2M tris, 41 materials | 2.8 s / 0.3 s | none beyond the pixel filter and per-type bounces |
  | San Miguel 2.1 (McGuire archive) | `san_miguel/san_miguel.blend` | 10.0M tris, 270 textures | 8.4 s / 2.6 s | 1 material (a normal map in sRGB). 50%, 64 spp: 2.9 s, matches Cycles by eye |

  San Miguel was converted here from `san-miguel.obj` (5 s import; the OBJ
  files were deleted afterwards, so rebuilding needs a new download):
  Windows paths in the MTL fixed, base-colour alpha linked on the 95
  materials whose PNGs carry a matte, a courtyard camera (20 mm at
  eye height), a sun and a Multiple Scattering sky, Cycles 1280x720.
  Its archive licence reads "free for research and educational use with
  attribution" (the download page says CC BY 3.0): local benchmarking
  only, never published.

## M3 baseline (10-Dec-2026): M2 megakernel

| Scene | PARHELION M samples/s | Cycles M samples/s | PARHELION / Cycles |
|---|---|---|---|
| `cornell` | 49.7 | 44.3 | 1.12x |
| `hdri_spheres` | 143.6 | 107.9 | 1.33x |
| `material_grid` | 109.0 | 155.3 | 0.70x |
| `textures` | 102.8 | 78.5 | 1.31x |
| `lights` | 39.2 | 32.5 | 1.21x |

## M3 step 1 (10-Dec-2026): megakernel specialised by scene features

`k_render` is compiled per K_FEAT_* set (`kernel/features.h`), so code for
material lobes, textures, alpha and light types a scene does not use is
removed. Output is byte-identical to the generic pipeline (`specialise_*`
tests). Compiling a specialisation takes 60 to 240 ms. Metal caches the
result across launches.

| Scene | Features | PARHELION M samples/s | Cycles M samples/s | PARHELION / Cycles |
|---|---|---|---|---|
| `cornell` | multiscatter | 97.8 | 44.3 | 2.21x |
| `hdri_spheres` | env | 266.5 | 107.9 | 2.47x |
| `material_grid` | all lobes, env, point lights | 127.3 | 155.3 | 0.82x |
| `textures` | all textures, alpha, env, sun | 113.8 | 78.5 | 1.45x |
| `lights` | point and spot lights | 79.6 | 32.5 | 2.45x |

`material_grid` is where the megakernel still loses. All 36 materials are
in one dispatch, so SIMD groups mix lobes after the first bounce. The
wavefront integrator with material sorting is the next step.

## M3 step 2 (10-Dec-2026): wavefront integrator

`kernel/wavefront.h` runs the same path stages as the megakernel
(`path_init`, `path_shade`, shadow rays) as separate dispatches over
compacted queues, with up to 2M paths in flight. Images agree with the
megakernel to float rounding (`wavefront_*` tests). `--integrator auto`
(the default) used the wavefront when a scene had more than one material
class (distinct K_FEAT_* set), otherwise the megakernel; since 13-Dec-2026
it is always the wavefront (section "13-Dec-2026: wavefront by default").

Default settings, Cycles measured in the same session:

| Scene | Integrator | PARHELION M samples/s | Cycles M samples/s | PARHELION / Cycles |
|---|---|---|---|---|
| `cornell` | megakernel | 123.8 | 45.1 | 2.74x |
| `hdri_spheres` | megakernel | 300.0 | 109.7 | 2.74x |
| `material_grid` | wavefront | 228.4 | 157.7 | 1.45x |
| `textures` | wavefront | 149.6 | 80.1 | 1.87x |
| `lights` | megakernel | 97.4 | 32.7 | 2.97x |

Variants at 512 spp (M samples/s, one session):

| Variant | `material_grid` | `textures` | `cornell` |
|---|---|---|---|
| Megakernel | 130 | 118 | 121 |
| Wavefront, 256K paths | 186 | - | 103 |
| Wavefront, 1M paths | 215 | 144 | 99 |
| Wavefront, 2M paths (default) | 223-236 | 153 | 99 |
| Wavefront, 4M paths | 241 | - | 98 |
| Sorted by material class, one uber shade kernel | 171 | 129 | - |
| Sorted, shade kernel specialised per class | 170 | 132 | - |
| Fused trace + shade kernel | 224 | 145 | 112 |
| Array-of-structures path state (2M) | 227 | 143 | 97 |

Findings:
- **Wavefront vs. megakernel:** the gain is from per-bounce compaction on
  scenes where paths end at different depths: +75% on `material_grid`,
  +30% on `textures`. On scenes with one simple material class the extra
  memory traffic costs 15 to 20%.
- **Sorting** by material class costs more (sort pass plus one shade
  dispatch per class) than it saves. Without sorting, queue order follows
  screen order, which is already coherent here.
- **H1, per-material specialisation:** specialising the shade kernel per
  material class gives no measurable gain over one scene-specialised
  shade kernel (170 vs. 171). Scene-level specialisation is what pays:
  2x on single-class scenes (step 1). See PLAN.md section 10.
- **H3, path-state layout:** structure-of-arrays is 0 to 6% faster than
  array-of-structures. Pool size matters more than layout.
- **Stage profile** (`PARHELION_WF_PROFILE=1`, `material_grid`): shade 45%,
  intersect 28%, shadow 11%, init 6%, sort 5%.

## M3 step 3 (10-Dec-2026): less path-state traffic, `dense` scene

Two changes cut memory traffic in the wavefront, which the per-iteration
profile (`material_grid`) showed was a large share of the time:
- **No init pass:** camera paths are made where the first iteration uses
  them (`wf_load_or_init`), not written by `k_wf_init` and read back
  (+9% on `material_grid`).
- **Ended paths store only radiance** (`wf_store_shaded`; +6%).

`dense` (tools/make_reference_scenes.py): a closed room with 96 objects
(UV spheres, icospheres, boxes, cylinders), 18 materials in 6 material
classes at random, an emissive ceiling panel and a point light; 34K
triangles, 960x540.

Final M3 table, default settings, Cycles measured in the same session
(`tools/bench.py --runs 3 --cycles`):

| Scene | Integrator | PARHELION M samples/s | Cycles M samples/s | PARHELION / Cycles |
|---|---|---|---|---|
| `cornell` | megakernel | 122.1 | 44.3 | 2.75x |
| `hdri_spheres` | megakernel | 296.7 | 107.9 | 2.75x |
| `material_grid` | wavefront | 274.2 | 154.7 | 1.77x |
| `textures` | wavefront | 169.5 | 78.3 | 2.17x |
| `lights` | megakernel | 96.3 | 32.6 | 2.95x |
| `dense` | wavefront | 53.3 | 26.7 | 2.00x |

`dense` variants at 256 spp (M samples/s, two runs each agreed within 1%):

| Variant | M samples/s |
|---|---|
| Megakernel | 25.6 |
| Wavefront (default: SoA, 2M paths, unsorted) | 52.6 |
| Wavefront, 4M paths | 53.4 |
| Wavefront, generic kernels (no specialisation) | 46.0 |
| Wavefront, array-of-structures state | 50.0 |
| Wavefront, fused trace + shade | 44.5 |
| Sorted by material class, uber shade kernel | 41.2 |
| Sorted, shade kernel specialised per class | 43.3 |
| Shadow rays as closest-hit (megakernel / wavefront) | 24.5 / 52.5 |

Stage profile (`dense`, wavefront): shade 61%, intersect 25%, shadow 14%.

Findings:
- **Wavefront:** 2.05x the megakernel on `dense`, where paths end at
  very different depths.
- **Sorting** still loses (-18 to -22%) with 6 classes interleaved on
  screen. Per-class shade kernels gain 5% over the sorted uber kernel,
  but both are slower than not sorting (**H1**: no case found yet).
- **Scene specialisation** is worth 14% on `dense` (46.0 to 52.6).
- **H3:** structure-of-arrays is 5% faster than array-of-structures.
- **H4:** any-hit shadow rays with forced opacity are 3.7% faster than
  closest-hit in the megakernel and 1% in the wavefront. Real but small
  at 34K triangles.

## M4 (10-Dec-2026): adaptive sampling

`--adaptive-threshold 0.01` (Cycles' default) with automatic minimum
samples (40). Cycles' error estimate: the full estimate against twice the
even-sample half, per pixel, every 16-sample chunk, then the neighbour
filter. Unconverged pixels are listed in 8x4 tile order and rendered from
the list by both integrators. Errors are against the non-adaptive Cycles
reference (`parhelion-diff` mean rel / block rel).

| Scene | spp | Full: time, error | Adaptive: time, samples taken, error |
|---|---|---|---|
| `cornell` | 4096 | 11.2 s, 0.009% / 0.12% | 11.0 s, 89%, 0.017% / 0.13% |
| `hdri_spheres` | 2048 | 2.05 s, 0.005% / 0.10% | 1.92 s, 66%, 0.005% / 0.10% |
| `material_grid` | 2048 | 5.32 s, 0.015% / 0.33% | 4.55 s, 31%, 0.014% / 0.33% |
| `textures` | 2048 | 8.00 s, 0.005% / 0.27% | 7.78 s, 60%, 0.006% / 0.27% |
| `lights` | 4096 | 17.3 s, 0.002% / 0.11% | 17.6 s, 100%, 0.003% / 0.11% |
| `dense` | 2048 | 31.2 s, 0.014% / 1.04% | 32.0 s, 100%, 0.014% / 1.04% |

- Error against Cycles is unchanged: stopping converged pixels adds no
  visible bias.
- Time falls less than samples, because the pixels that converge first are
  the cheap ones: sky and flat diffuse areas. In `material_grid` the sky
  stops early while the glass and metal spheres keep sampling.
- The list path costs nothing by itself: with a threshold no pixel reaches
  (1e-9), `material_grid` runs at 195 against 193 M samples/s.
- `lights` and `dense` never reach 0.01 within their sample counts.

## M4 (10-Dec-2026): all reference scenes

`tools/bench.py --cycles --runs 3`. The six M3 scenes at their reference
sample counts; the M4 scenes with `--samples 256` for both renderers (the
rate does not depend on the count, and the volume scenes take minutes at
theirs). Cycles' rate is steady-state, as above.

| Scene | PARHELION M samples/s | Cycles M samples/s | PARHELION / Cycles | M3 |
|---|---|---|---|---|
| `cornell` | 112.3 | 42.7 | 2.63x | 2.75x |
| `hdri_spheres` | 289.6 | 99.0 | 2.92x | 2.75x |
| `material_grid` | 237.5 | 141.8 | 1.68x | 1.77x |
| `textures` | 150.0 | 72.4 | 2.07x | 2.17x |
| `lights` | 89.2 | 27.6 | 3.23x | 2.95x |
| `dense` | 46.4 | 22.0 | 2.11x | 2.00x |
| `advanced` | 145.0 | 161.4 | **0.90x** | |
| `sheen` | 880.3 | 450.8 | 1.95x | |
| `carpaint` | 412.1 | 128.1 | 3.22x | |
| `subsurface` | 39.1 | 68.9 | **0.57x** | |
| `many_lights` | 265.2 | 76.3 | 3.47x | |
| `volumes` | 93.0 | 33.3 | 2.79x | |
| `volume_grid` | 111.8 | 21.9 | 5.11x | |
| `production` | 16.3 | 5.4 | 3.02x | |

- The M3 scenes keep their speed (within the session-to-session noise noted
  above): the M4 features compile out of scenes that do not use them.
- `subsurface` is the one large loss. Not yet profiled; candidates are the
  random walk restarting past other objects with full closest-hit rays
  (Cycles queries only the entered object's BVH) and register pressure in
  the shade kernel.
- `advanced` (thin film, anisotropy) is 10% slower; the iridescence
  Fresnel runs per channel in every evaluation.
- `sheen` and `carpaint` render in 0.1 to 0.2 s at 256 samples, so their
  rates are less precise.

## M4 (10-Dec-2026): `subsurface` and `advanced`

`tools/bench.py --cycles --samples 256 --runs 3 --scenes subsurface advanced`.
Cycles' steady-state rate came out higher today than in the table above
(78.4 to 84.0 against 68.9 on `subsurface`), so the ratios are against
today's runs.

| Scene | Before | Walk stage | + local query | Cycles | PARHELION / Cycles |
|---|---|---|---|---|---|
| `subsurface` | 39.1 | 75.1 | 106.1 | 84.0 | **1.26x** (was 0.57x) |
| `advanced` | 145.0 | 176.9 | 178.2 | 169.4 | 1.05x (was 0.90x) |

Images are unchanged: wavefront and megakernel still agree bit for bit,
and `advanced` renders byte-identical EXRs to the old code on Metal and
CPU.

**`subsurface` (2.7x).** Not the restarts past other objects: counted
on the CPU device, a walk never meets another object in this scene. The
cost was SIMD divergence. Walks take 14 bounces on average, but 4.5% take
over 64 and about 1% take 128 to 256, so each 32-lane group waited for its
longest walk while the rest of its lanes idled. Also, `auto` chose the
megakernel here (one shade class), which measured 39.1; the wavefront was
not much better (41.7) because the walk ran inside its shade kernel.
- `path_shade` now only starts the walk (`subsurface_walk_setup`,
  K_PATH_SSS_WALK). The walk keeps its position, direction and throughput
  in the path's own ro / rd / throughput, plus an `SssWalk`.
- A wavefront stage, `k_wf_sss`, runs after the shadow rays in rounds of
  8, 8, 16, 32 and 64 bounces, then the rest, with unfinished walks
  compacted between rounds. Finished walks join the live queue. The
  megakernel runs the same `subsurface_walk_steps` in one call.
- `auto` picks the wavefront for scenes with subsurface.
- Cost: 3 float4 + 2 uint arrays per path when the scene has subsurface
  (112 MB at the default 2M-path pool). The walk state reuses `hit`.
- The round schedule barely matters (70 to 75 M samples/s from 2-bounce
  to 32-bounce first rounds). Loading only the fields the walk uses
  gained nothing.
- After the stage, the walk was 74% of GPU time, and about 65% of that was
  ray traversal (a duplicate ray per step added 700 of 1070 ms).
- Local query (75.1 to 106.1): walk rays now go into the instance's object
  space and against its mesh's own primitive structure
  (`intersect_local`, kernel/intersect_metal.h), as Cycles' local BVH
  query does, instead of the scene's instance structure with restarts
  past other objects. `KernelScene::mesh_as` holds each mesh's
  MTLResourceID. The CPU device filters its flattened BVH by instance.
  The image is byte-identical to the instance-structure version.
- The megakernel uses the same query: 39.1 before, 37.5 with the walk
  moved after `path_shade`, 56.9 with the local query. `auto` uses the
  wavefront for subsurface scenes.

**`advanced` (1.22x).** `microfacet_fresnel` called the thin-film
Fresnel once per colour channel, and each call redid the channel-free
work: the effective film IOR, both polarised interface Fresnels (the
film-substrate one too, for a dielectric substrate) and the OPD. Within a
channel, the s and p Airy sums each read the same sensitivity table
entries. Now `iridescence_film` runs once per evaluation, and
`iridescence_channel` sums both polarisations with one set of reads per
order (36 table reads down to 18). Upper bound for comparison: one
channel's worth of thin film for all three gives 201 M samples/s.

## Equal-time error against Cycles (11-Dec-2026): Sobol sampler

`tools/equal_time.py` (method in its docstring): PARHELION and Cycles render
each scene for the same render-loop time (1 s and 4 s; Cycles' time per
sample measured as in `tools/bench_cycles.py`, so scene sync, BVH build and
kernel load are left out for both). The error is relMSE against two
independent PARHELION references at 16 times the 4 s sample count, with the
references' own noise subtracted. "Equal quality" = Cycles relMSE / PARHELION
relMSE: above 1, PARHELION is ahead, and that is about how much longer
Cycles would need for PARHELION's error. M4 Pro, idle GPU, one seed per
render.

| Scene | PARHELION spp (4 s) | Cycles spp (4 s) | Equal quality 1 s | Equal quality 4 s | Sobol vs PCG, noise per sample (4 s) |
|---|---|---|---|---|---|
| `cornell` | 1392 | 665 | 1.57x | 1.53x | 1.30x lower |
| `hdri_spheres` | 4120 | 1843 | 1.26x | 1.36x | 3.57x lower |
| `material_grid` | 1883 | 1131 | 1.39x | 1.93x | 1.36x lower |
| `textures` | 1214 | 637 | 0.97x | 1.88x | 1.45x lower |
| `lights` | 961 | 418 | 1.83x | 1.75x | 1.75x lower |
| `dense` | 373 | 209 | 2.38x | 1.88x | 1.43x lower |
| `many_lights` | 1927 | 627 | 0.87x | 2.57x | 1.94x lower |
| `subsurface` | 1084 | 812 | 2.03x | 0.40x | (fireflies) |
| `volumes` | 704 | 269 | 0.65x | 0.63x | 1.57x lower |
| `production` | 69 | 25 | 4.21x | 0.72x | (fireflies) |
| `caustics` | 1427 | 792 | 1.70x | 1.71x | 1.15x lower |

- PARHELION takes 1.3 to 3 times as many samples as Cycles in the same time,
  and is ahead at equal time on 8 of the 11 scenes, by 1.4 to 2.6x.
- `volumes` is behind at both budgets: PARHELION's samples there are 4x
  noisier than Cycles'. Cycles' volume sampling (equiangular and distance
  sampling with MIS, its majorant grid) is the gap; roadmap item 6.
  Update below: the homogeneous rework brings it to 0.85x.
- `subsurface`, `production` and `textures` at 1 s swing between runs:
  relMSE is dominated by a few fireflies at these sample counts. Several
  seeds per render, or an outlier-robust metric, would make them stable.
- The first run (10-Dec-26, PCG sampler) was taken while two test suites
  shared the GPU; its timings are void. Its per-sample comparison showed
  PARHELION 1.2 to 6x noisier per sample than Cycles.
- Sobol against PCG (same binary, `--sampler pcg`): 1.15 to 3.6 times less
  noise per sample (largest under the environment map and many lights),
  for 0 to 10% fewer samples per second (the scrambling and the table
  walk of the third dimension). Default since 11-Dec-26.

### Homogeneous volume rework (11-Dec-2026)

Homogeneous media are now integrated as Cycles 5.2 does (port of
`volume_integrate_homogeneous`, D17; `kernel/integrator.h`,
`volume_homogeneous_segment`): analytic transmittance and emission;
a separate direct-light point per segment, sampled by distance or
equiangular sampling (one-sample MIS, power heuristic) with its own
shadow ray; scatter-or-transmit picked per channel with probability
1 - T. Heterogeneous media (grids, node graphs) keep delta tracking.
Same tool and method as above; idle GPU.

| Scene | PARHELION spp (4 s) | Cycles spp (4 s) | Equal quality 1 s | Equal quality 4 s | Before (1 s / 4 s) |
|---|---|---|---|---|---|
| `volumes` | 598 | 276 | 0.85x | 0.85x | 0.65x / 0.63x |
| `volume_grid` | 917 | 197 | 2.93x | 2.44x | (not measured) |

- `volumes`: about 1.6x less noise per sample (relMSE x spp) for 15% fewer
  samples per second; Cycles' samples are still 2.5x less noisy. Left:
  the light-visible segment for equiangular sampling (Cycles'
  `volume_valid_direct_ray_segment`), light picking for a segment rather
  than a point, and Cycles' guided scatter probability (VSPG).
- Against the Cycles reference at 4096 spp the block error drops from
  0.23% to 0.13%. Scenes without media are byte-identical (the segment's
  sampler dimensions are hashed apart from the vertex's).

## 13-Dec-2026: wavefront by default

The megakernel had fallen behind: since the 12-Dec sky step it lost up to
35% (cornell 94 to 58 Msamples/s), while the wavefront integrator kept its
speed and now leads on every default scene. `--integrator auto` therefore
always runs the wavefront, as Cycles does on Metal (it has no
megakernel); `--integrator mega` still runs the megakernel.

M4 Pro, 1024 spp, Msamples/s; old = the build of 11-Dec 22:53:

| Scene | Old mega | Old wavefront | New mega | New wavefront |
|---|---|---|---|---|
| cornell | 87.6 | 102.7 | 58.3 | 104.7 |
| hdri_spheres | 247.2 | 263.8 | 179.0 | 241.0 |
| material_grid | 118.8 | 250.7 | 111.1 | 226.3 |
| textures | 106.5 | 148.3 | 112.2 | 145.9 |
| lights | 73.4 | 70.8 | 46.4 | 65.7 |
| dense | 24.2 | 48.7 | 21.3 | 50.4 |
| carpaint | 226.0 | 294.3 | 228.6 | 278.2 |

At 1, 4 and 16 spp (viewport-sized passes) the wavefront is ahead or level
on cornell, hdri_spheres and lights (hdri_spheres at 4 spp: 13 vs 10 ms).
Open: the megakernel's own loss since 12-Dec.

The wavefront's own loss (5 to 10%, all in the shade stage) came from code
the 12 and 13-Dec features added to every shading point. It now compiles out
where a scene does not use it, as the other feature bits (no change in what
is rendered): K_FEAT2_TERMINATOR (shadow terminator offsets, about 8% of
material_grid's shade stage), K_FEAT2_LIGHT_OPTS (light and world Cast
Shadow, MIS, Max Bounces, ray visibility, Camera visibility of the world),
K_FEAT2_HOLDOUT (holdouts and Film > Transparent: the transparent-background
path flag), and the hair test in the BSDFs (K_FEAT2_HAIR). Best of 3, same
session:

| Scene | 11-Dec wavefront | Now |
|---|---|---|
| hdri_spheres | 270 | 280 |
| cornell | 88 | 94 |
| dense | 45 | 47 |
| material_grid | 251 | 244 |
| lights | 70 | 68 |
| carpaint | 284 | 277 |

The rest on material_grid, lights and carpaint (2 to 3%) is not located.
Not the cause: Cycles' Russian roulette (the old rule put back: no speed
change), motion blur (already compiled out without K_FEAT2_MOTION).

