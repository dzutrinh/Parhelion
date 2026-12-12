# Faster at equal quality: proposals for PARHELION

Proposals, 10-Dec-2026. Based on the measurements in `docs/benchmarks.md`
and `docs/PLAN.md` section 10, a new wavefront profile of `dense`, and the
two source studies (`docs/pbrt-v4-notes.md`, `docs/renderer-study-notes.md`).
Goal: make PARHELION a convincing replacement for Cycles on Apple Silicon.
That means less time to a clean image, not just more samples per second.

## Where PARHELION stands

- **Speed:** samples per second are 1.05x (`advanced`) to 5x
  (`volume_grid`) Cycles' on all 14 reference scenes, and 3x on
  `production`.
- **Quality per sample is below Cycles'.** PARHELION uses PCG white noise, a
  box filter and uniform-area light sampling. Cycles 5.2 uses Sobol-Burley
  with blue-noise pixel ordering, Blackman-Harris filtering and
  solid-angle triangle sampling. So the samples-per-second ratio overstates
  PARHELION's lead at equal noise. **Nobody has measured the equal-time error
  yet.**
- **Wavefront profile on `dense`** (6 material classes, 64 spp): shade 62%,
  intersect 24%, shadow 13%. Shading, not ray traversal, is the
  bottleneck.
- **Known slow spots:**
  - the closure list (0.61x to 0.95x of the fixed path);
  - the light tree (3.4x slower per sample, so it is off by default while
    Cycles has its tree on);
  - node-graph bytecode (0.90x to 0.97x of the fixed path).
- **Measured dead ends** (do not retry without a new reason):
  - sorting by material (-18 to -22%);
  - per-material specialised shade kernels (H1, no gain);
  - array-of-structures path state (-5%);
  - fused trace plus shade (-15%);
  - the closure list replacing the fixed Principled lobes (11 to 43%
    slower).

## Step 0: measure what users see

Add an **equal-time error benchmark** to `tools/bench.py`:
1. Render a converged reference once (PARHELION at 64K spp, checked against
   Cycles' mean).
2. Render PARHELION and Cycles for the same wall time, for example 5 s, 20 s
   and 60 s.
3. Report RMSE and relative MSE against that reference, and the time each
   needs to reach a fixed error.

Every item below is judged on this number, plus the existing
`parhelion-diff` tests, which keep the expected image equal to Cycles'.

---

## Tier 1: next, high confidence

| # | Change | Kind | Expected effect | Cost | Cycles tests |
|---|---|---|---|---|---|
| 1 | **Sobol-Burley sampler with Morton/blue-noise pixel ordering**, as in Cycles' `sample/pattern.h` (pbrt notes #1) | fewer samples | Lower error at equal spp, largest for direct light and the first bounces; adaptive sampling stops earlier; same noise character as Cycles | Low: integer ALU, CPU and GPU stay bit-exact | Unaffected (noise only) |
| 2 | **Solid-angle sampling of emissive triangles, spherical rectangles for quad lights**, switching on as Cycles' `light/triangle.h` does (pbrt #4) | fewer samples | Much less noise near large emitters (panels, windows, Cornell light) | Low-medium | Unaffected |
| 3 | **Pixel filter importance sampling** (Blackman-Harris 1.5 px, Cycles' table; pbrt #2) | parity | Needed to match any default Blender scene; smoother anti-aliasing | Trivial | New tests at Blender's default filter |
| 4 | **Path regeneration in the wavefront**: when the live queue falls below a threshold, start new camera samples in the freed slots (Cycles does this; LuxCore restarts in place) | throughput | The last iterations of each pass run few paths on an idle GPU; regeneration keeps the GPU full. Hypothesis: +10 to 30% on scenes with long tails (`dense`, `production`) | Medium: per-slot sample index, film writes when a path ends | Unaffected (same samples) |
| 5 | **Own pipeline cache** (`MTLBinaryArchive` on disk, keyed by source hash and feature set) plus `shouldMaximizeConcurrentCompilation` (Dr.Jit) | latency | Time to first specialised frame in the Blender viewport stays at milliseconds across launches; Metal's own cache saturates around 1 GB | Low | Unaffected |
| 6 | **Majorant grid with DDA** for heterogeneous volumes (pbrt #3; Cycles uses an octree) | throughput | Large gains on sparse VDBs (smoke, clouds): far fewer null collisions | Medium, feature-gated | Unaffected |

Items 1 and 2 are the biggest equal-time wins and bring PARHELION's per-sample
quality to Cycles' level. Then the samples-per-second lead becomes an
equal-quality lead.

## Tier 2: throughput, measure first

| # | Change | Expected effect | Notes |
|---|---|---|---|
| 7 | **Profile the shade kernel with Xcode GPU counters** (occupancy, register spills, ALU vs memory limiter) on `dense`, `production` and a node-graph scene | Says which of 8 to 11 pays | Cheap. Do it before any of them. On M3 and later, Dynamic Caching changes the cost of register pressure, so recheck old conclusions on M4 |
| 8 | **Split shade into stages**: surface evaluation, then light sampling, then BSDF sampling, as Cycles splits `shade_surface` from `shade_shadow` | Smaller kernels with fewer live registers; NEE for all classes runs as one coherent stage | Medium. Only if item 7 shows occupancy or spill limits |
| 9 | **Images as Metal textures read with `read()`, not as buffers** | Twiddled layout and the texture cache, while keeping PARHELION's exact Cycles filtering maths (four reads, 8-bit premultiply) | Hardware `sample()` filtering has limited weight precision, so keep it out of the test path |
| 10 | **Light tree with compact 32-byte nodes and single-bound importance** (pbrt #5) | Makes the tree pay at equal time, so PARHELION can turn it on by default as Cycles does | Medium. The noise then matches Cycles' on many-light scenes |
| 11 | **Path-state compression**: octahedral normals, half-float throughput where the error is measured | Less memory traffic per bounce (the wavefront's main overhead) | PLAN 3.7 already plans it. Measure each field |
| 12 | **Stochastic Mix Shader selection** when the closure list would overflow or is costly (pbrt #15) | Fewer closures per hit; the list costs up to 0.61x | Noise only; the Denoising Albedo pass differs, so keep full evaluation for passes |
| 13 | **Metal RT details**: instance masks for Cycles' ray-visibility flags, per-primitive data in the acceleration structure (Metal 3.1) for faster hit setup, hardware curves for M6 hair, motion acceleration structures for M6 motion blur | Less hit-setup work; native paths for M6 features | Low to medium each |
| 14 | **Auto-tune megakernel vs wavefront** by timing the first passes of both | Picks the faster integrator per scene, instead of the class-count rule | Low. The rule already fails on some scenes (`subsurface` before its fix) |

## Tier 3: quality Cycles on Metal does not have (priority)

These are the reasons someone would choose PARHELION over Cycles on a Mac,
and the owner made path guiding (15) and caustics (16) a priority on
10-Dec-26, next to Tier 1. All are opt-in; tests run with them off,
except path guiding, which is unbiased and must pass them with it on.

| # | Change | Why it matters | Bias |
|---|---|---|---|
| 15 | **Path guiding on the GPU.** Cycles guides only on the CPU (Open PGL), so its Metal backend has none. Options: Practical Path Guiding's SD-tree (Muller 2017), or a GPU-friendly hash grid of von Mises-Fisher mixtures (Dittebrandt 2020), MIS-combined with BSDF sampling | Large equal-time gains in interiors, indirect-lit scenes and caustics | Unbiased (noise only), so Cycles tests still pass with it on |
| 16 | **Caustics stack** (MC milestone): Cycles' MNEE first, then: | Real caustics for product, jewellery and water shots. Cycles' answer on the GPU is MNEE alone | MNEE matches Cycles; the rest are opt-in |
| | the unbiased MNEE completion and the angle-difference solver (SMS); | | |
| | hybrid back/forward light tracing (LuxCore); | | |
| | SPPM and VCM with SmallVCM's O(1) MIS; | | |
| | the PhotonGI-style caustic cache, sharing SPPM's photon grid | | |
| 17 | **Environment portals**, then the visibility cache (LuxCore ELVC) | Interiors lit through windows. Cycles has portals | Portals: none. ELVC needs a floor to stay unbiased |
| 18 | **Viewport denoising and reconstruction**: OIDN at reduced resolution while moving, then full resolution when still; MetalFX temporal denoising or upscaling with PARHELION's depth, normal and motion passes | Interactive feel in Blender's viewport, the place users compare renderers | Viewport only |
| 19 | **ReSTIR DI for the viewport** with many lights | Clean direct light in real time | Viewport only (biased variants) |
| 20 | **Spatiotemporal blue noise** for the viewport: vary the blue-noise pixel ordering of the Sobol sampler (`kernel/sample_pattern.h`, already Cycles' screen-space "Blue-Noise (Pure)") across frames, so each frame's error is blue in space and in time (spatiotemporal blue-noise masks, Wolfe et al. 2022; the screen-space idea goes back to Arnold's blue-noise dithered sampling, Georgiev and Fajardo 2016). Optionally Cycles' "Blue-Noise First" (only the first sample blue). Pair with MetalFX temporal denoising (18) | Cleaner-looking frames at 1-4 spp while navigating, and faster convergence of temporal accumulation and denoising | Viewport only; final renders keep the current pattern (blue noise moves error between frequencies, it does not lower MSE) |
| 21 | **Multi-level instancing**: keep Blender's nested collection instances (instances of instances) as nested Metal instance acceleration structures instead of flattening them into one instance per leaf mesh (`KInstance` is one level today). Needs the export to keep the hierarchy, a per-level transform stack in the kernel, and Metal's multi-level instancing (instance structures inside instance structures) | Production-scale sets (forests, crowds, cities; Disney's Moana island, as gpu-motunui renders it): instance memory and BVH build time grow with the unique archives, not with every leaf copy | Unbiased (same geometry). Flattening stays as the fallback and the CPU reference |
| 22 | **Native curves** for hair and fur (M6): Metal's curve geometry (round B-spline or Catmull-Rom curves with per-point radius, macOS 14) instead of ribbon or tube meshes, with Cycles' curve shapes (Rounded Ribbons and 3D Curves) and the Principled Hair BSDFs; the CPU fallback gets a matching curve intersector | Hair at Cycles' quality and memory cost (control points, not triangles); Cycles also renders curves natively | Must match Cycles' curve shapes for the reference tests |

## Arnold research to try (added 11-Dec-26)

From Autodesk's list of Arnold papers
(blogs.autodesk.com/media-and-entertainment/2024/01/04/autodesk-arnold-research-papers/).
Each is written fresh from the paper (or ported from Cycles where Cycles
has it, D17), measured with `tools/equal_time.py`, and kept only if it
wins; all are unbiased unless noted, so the Cycles tests keep passing.

| Paper | Plan in PARHELION | Where | Status |
|---|---|---|---|
| Kulla, Fajardo 2011/2012: equiangular sampling; importance sampling in media | Homogeneous: done (stage A, from Cycles). Heterogeneous: their tabulated-transmittance idea (march the ray once, sample distances and equiangular points from the table) next to Cycles' null-scattering form | Volumes stage B | A done 11-Dec-26 |
| Miller, Georgiev, Jarosz 2019: null-scattering path integral | MIS between equiangular and delta-tracking distance sampling in heterogeneous media, with the path pdfs it exposes (what Cycles 5.2 does) | Volumes stage B, with the majorant grid (6) | Next |
| Georgiev et al. 2019: integral formulations of transmittance | Try their lower-variance transmittance estimators for shadow rays (beyond ratio tracking), and their stratification recipe | Volumes stage B, `volume_transmittance` | To try |
| Guillen et al. 2017: spherical ellipses | Solid-angle sampling of disk and ellipse lights; Cycles samples them by area | `kernel/lights.h` (step 8 lights) | To try |
| Urena, Georgiev 2018: projected spherical caps | Cosine-weighted stratified sampling of sphere lights (Cycles samples the cone uniformly) | `kernel/lights.h` | To try |
| Urena, Fajardo, King 2013: spherical rectangles | Already in step 8 (Cycles' rectangle sampling is this paper) | `kernel/lights.h` | Done |
| King et al. 2013: BSSRDF importance sampling | Already in the Christensen-Burley disk probe (`kernel/subsurface.h`) | | Done |
| Georgiev, Fajardo 2016: blue-noise dithered sampling | Screen-space part: already in the Blue-Noise (Pure) sampler; spatiotemporal extension is item 20 | Viewport | Item 20 |
| Zeltner, Georgiev, Jakob 2020: specular manifold sampling | Part of the caustics stack (16) after MNEE | MC milestone | Planned |
| Grittmann et al. 2019: variance-aware MIS | Try on the two-strategy combinations PARHELION has (light/BSDF NEE, equiangular/distance): weights from per-strategy variance estimates | `mis_power` call sites | To try (small gain expected) |
| West et al. 2020: continuous MIS | Only if a continuous family of techniques shows up (e.g. guiding or spectral sampling) | | Later |
| Ize 2013: robust BVH traversal | Check the CPU fallback's BVH against it (Metal's hardware traversal is the GPU path) | `device/cpu` | To check |
| Kulla, Ize: motion blur corner cases | When motion blur arrives | | Later |
| Ogaki, Georgiev 2018: feature lines | Not a Cycles feature; out of scope for parity | | No |

## Suggested order

Priorities set 10-Dec-26: path guiding and caustics are the headline
work; the sampler comes first because both are judged by the equal-time
benchmark it calibrates.

1. Equal-time benchmark (step 0). Done 11-Dec-26: `tools/equal_time.py`
   (docs/benchmarks.md, "Equal-time error").
2. Sobol-Burley (1, done 11-Dec-26: `kernel/sample_pattern.h`, the
   default) and solid-angle light sampling (2), then the pixel filter
   (3). Re-run the benchmark against Cycles.
3. **Caustics (16, MC milestone):** MNEE (MC step 2) with the completion
   option and the angle-difference solver; then hybrid back/forward light
   tracing; then SPPM and VCM sharing one photon pass and hash grid, with
   the caustic cache on top.
4. **Path guiding (15, PG milestone):** prototype on the CPU device (an
   SD-tree is simplest to get right), measure with the benchmark, then move
   the best variant to Metal. Guiding also helps caustics, so measure it on
   the caustics scenes too.
5. GPU counter profile (7), then path regeneration (4) and whatever the
   profile points to (8, 9, 11).
6. Pipeline cache (5) before the Blender add-on work, because it decides
   viewport start-up.
7. Light tree (10), volumes (6) and the M6 RT features (13) as their scenes
   come up. Volume sampling, stage A (homogeneous media as Cycles does them:
   analytic segments, equiangular/distance MIS for direct light) done
   11-Dec-26: `volumes` from 0.63x to 0.85x of Cycles at equal time
   (docs/benchmarks.md). Stage B: local majorants (6) and null-scattering
   MIS for heterogeneous media, then the light-visible segment and VSPG.
