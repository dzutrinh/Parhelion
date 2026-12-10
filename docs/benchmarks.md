# Benchmarks

Samples per second on the reference scenes (`tests/scenes/`), Apple M4 Pro
(16-core GPU), at each scene's reference resolution and sample count.
Target: at least 1.5x Cycles by the end of M3 (PLAN.md section 5.3).

How the numbers are taken:
- **HELIOS:** `tools/bench.py` gives the median over several runs of the
  render-loop rate `helios` prints. Scene load and acceleration build are
  excluded (they take 10 to 20 ms).
- **Cycles:** `tools/bench_cycles.py` measures Blender 5.2.3 on Metal with
  hardware ray tracing and kernel optimisation FULL. It renders each scene
  at N/4 and N samples and divides the time difference by the extra
  samples, so scene sync, BVH build and kernel load cancel out. Rounds
  repeat until Cycles' background-specialised kernels are in use (two
  rounds within 3%).
- **Noise:** HELIOS rates vary by up to about 30% between sessions
  (GPU clocks), so compare runs from the same session.

The M2 timings in PLAN.md section 10 compare against Cycles' whole
`render()` call, which includes kernel specialisation. They understate
Cycles; use this file instead.

## M3 baseline (10-Dec-2026): M2 megakernel

| Scene | HELIOS M samples/s | Cycles M samples/s | HELIOS / Cycles |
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

| Scene | Features | HELIOS M samples/s | Cycles M samples/s | HELIOS / Cycles |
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
(the default) uses the wavefront when a scene has more than one material
class (distinct K_FEAT_* set), otherwise the megakernel.

Default settings, Cycles measured in the same session:

| Scene | Integrator | HELIOS M samples/s | Cycles M samples/s | HELIOS / Cycles |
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
- **Stage profile** (`HELIOS_WF_PROFILE=1`, `material_grid`): shade 45%,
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

| Scene | Integrator | HELIOS M samples/s | Cycles M samples/s | HELIOS / Cycles |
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
reference (`helios-diff` mean rel / block rel).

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

| Scene | HELIOS M samples/s | Cycles M samples/s | HELIOS / Cycles | M3 |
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

| Scene | Before | Walk stage | + local query | Cycles | HELIOS / Cycles |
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
