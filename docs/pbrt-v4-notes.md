# What pbrt-v4 could bring to PARHELION

Technical review, 10-Dec-2026. Sources: pbrt-v4 `master` read through
raw.githubusercontent.com / the GitHub API (not cloned, nothing saved),
PARHELION `docs/PLAN.md`, `README.md` and `kernel/`, and the Cycles 5.2 kernel
bundled with Blender (`/Applications/Blender.app/.../cycles/source/kernel`)
to check what Cycles itself does.

Licence note: pbrt-v4 is Apache-2.0 (header in every source file). Under
D11/D17 any port needs the owner's permission, as Cycles ports did. Where
Cycles has the same technique, D17 says port Cycles' version (it is also
what the references are rendered with); pbrt is then a second reference and
a test oracle. Nothing below was copied into the PARHELION repo.

"Cycles conflict" means: would the change move PARHELION's *expected* image
away from Cycles (breaking the `parhelion-diff` mean/block tests)? Changes that
alter only noise (samplers, light selection, sampling strategies, MIS) do
not conflict, because the tests compare averages.

---

## Ranked summary

| # | Technique | pbrt-v4 location | PARHELION today | Benefit | Metal cost / risk | Cycles conflict | Priority |
|---|---|---|---|---|---|---|---|
| 1 | Owen-scrambled Sobol with Morton/blue-noise pixel ordering (ZSobol, padded Sobol), fixed per-bounce dimension layout | `samplers.h` `ZSobolSampler::GetSampleIndex`, `PaddedSobolSampler`; `util/lowdiscrepancy.h` `SobolSample`, `FastOwenScrambler`; `wavefront/samples.cpp` `GenerateRaySamples` | PCG white noise (`kernel/rng.h`, "replaced by a blue-noise Sobol sampler later") | Lower error at equal spp (largest on direct light and the first bounces), blue-noise error distribution, adaptive sampling stops earlier, less path state | Low: integer ALU only, CPU/GPU stay bit-exact | None (Cycles 5.2 uses Sobol-Burley + Morton blue noise, `sample/pattern.h`) | **High** |
| 2 | Pixel filter importance sampling | `filters.h` `FilterSampler`, `Filter::Sample`; `filters.cpp` | Box filter, width 1 (`path_init`) | Needed to match any default Blender scene (Blackman-Harris 1.5 px); smoother AA | Trivial (1D table) | None if Cycles' separable table is used; pbrt's 2D weighted version differs slightly | **High** |
| 3 | Majorant grid + DDA traversal for heterogeneous media | `media.h` `MajorantGrid`, `DDAMajorantIterator`, `SampleT_maj`; `media.cpp` (16^3 grid) | One majorant per medium (`vol_majorant`, `kernel/volume.h`) | Large speed-up on sparse VDBs (smoke, clouds): far fewer null collisions; precondition for grid emission over active voxels | Medium: DDA loop in kernel, extra buffer; register pressure in volume code only (feature-gated) | None (Cycles 5.2 uses a majorant octree with hierarchical DDA, `integrator/shade_volume.h`) | **High** |
| 4 | Solid-angle (spherical triangle) sampling of emissive triangles, with bilinear cosine warp; spherical rectangle for quad lights | `shapes.h` `Triangle::Sample(ctx,u)` (`MinSphericalSampleArea`/`Max…`); `util/sampling.h` `SampleSphericalTriangle`, `SampleBilinear`, `SampleSphericalRectangle` | Uniform-area triangle sampling (`sample_light`, `kernel/integrator.h`) | Much less noise near large emitters (Cornell light, panels, windows); needed for M5 step 8 area lights | Low-medium: ~60 flops per sample | None (Cycles `light/triangle.h` switches to solid-angle sampling when longest edge^2 > distance^2) | **High** |
| 5 | Compact light-BVH nodes and single-bound importance | `lightsamplers.h` `CompactLightBounds`, `LightBVHNode` (32 B), `BVHLightSampler::Sample/PMF` (bit trail); `lightsamplers.cpp` SAH-like split | Cycles' light tree, 3.4x slower per sample, off by default (PLAN 3.6) | Could make the tree pay off at equal time | Low-medium (rebuild node format) | None (selection only changes noise) | **Medium-high** |
| 6 | Per-material work queues filled at intersection; separate escaped-ray and emissive-hit queues; stateless samples | `wavefront/workitems.h` `MultiWorkQueue`, `MaterialEvalQueue`, `EscapedRayQueue`, `HitAreaLightQueue`; `wavefront/surfscatter.cpp` `EvaluateMaterialsAndBSDFs`; `wavefront/integrator.cpp` | Histogram + prefix + scatter sort (off: costs 18-25%); env/emission handled inside shade | Material coherence without the sort passes; smaller shade kernels; less state written (the H3 lesson) | Medium: K queues x pool, atomics per class | None | **Medium** |
| 7 | Thin-lens depth of field; spherical/panoramic camera | `cameras.h` `ProjectiveCamera` (`lensRadius`, `focalDistance`), `PerspectiveCamera`, `SphericalCamera` (equirect, equal-area) | Pinhole only (`Camera` in `kernel/types.h`) | Feature parity for Blender scenes with DOF/panoramas (M6) | Trivial | None if Cycles' camera model (blades, ratio, fisheye variants) is followed | **Medium** |
| 8 | Volume path MIS with rescaled path probabilities (r_u, r_l) and ratio-tracked NEE | `cpu/integrators.cpp` `VolPathIntegrator::Li`, `::SampleLd`; `wavefront/media.cpp` | Spectral-tracking probabilities, emission at tentative collisions, ratio-tracked shadow rays | Correct MIS for lights hit through heterogeneous/chromatic media; less noise for emitters inside or behind media | Medium: 2 extra RGB values per path | None | **Medium** |
| 9 | Grid emission and temperature (blackbody), RGB grids, NanoVDB | `media.h` `GridMedium` (`LeScale`, `temperatureGrid`), `RGBGridMedium`, `NanoVDBMedium` | Dense float density grid, no grid emission | M5 step 7 needs blackbody from grids; NanoVDB cuts memory for real VDBs | Medium; NanoVDB is third-party (D11). PNanoVDB is the portable C variant | None if Cycles' Principled Volume blackbody is followed | **Medium** |
| 10 | Texture filtering from approximate ray differentials, MIP/EWA | `cameras.h` `CameraBase::Approximate_dp_dxy`, `FindMinimumDifferentials`; `interaction.cpp` `ComputeDifferentials`; `util/mipmap.h` (Point/Bilinear/Trilinear/EWA) | Bilinear, no mips (matches Cycles with texture cache off) | Less texture aliasing/shimmer, better texture cache behaviour on big scenes | Low (Metal sampler with gradients) | **Yes** for references (Cycles renders them unfiltered); bump must use Cycles' compact `sd->dP` instead | **Medium-low** |
| 11 | MIS-compensated environment sampling | `lights.cpp` `ImageInfiniteLight` constructor (`compensatedDistribution`), `allowIncompletePDF` in `PDF_Li`/`SampleLi` | Marginal/conditional CDF on the equirect (`kernel/env.h`) | Less noise for HDRIs with a large smooth part (skies) | Trivial, build-time only | None | **Medium-low** |
| 12 | Path regularization | `BxDF::Regularize`, `TrowbridgeReitzDistribution::Regularize`; `--regularize`, `anyNonSpecularBounces` in `surfscatter.cpp` | Nothing; no Filter Glossy, no clamping | Removes caustic fireflies | Trivial | **Yes** (biased); implement Cycles' Filter Glossy instead (Blender default 1.0) | Medium (as Cycles' version) |
| 13 | Robust ray origins from floating-point error bounds | `interaction.h` `OffsetRayOrigin`, `Point3fi`; `shapes.h` `Triangle::InteractionFromIntersection` (error bound) | Fixed integer-ulp offset (`offset_ray`, `kernel/geometry.h`) | Fewer self-intersection / grazing artefacts in large scenes | Low | None in principle; Cycles uses self-primitive skipping | Medium-low |
| 14 | Hair BSDF (Chiang 2016) | `bxdfs.h`/`bxdfs.cpp` `HairBxDF` (`pMax = 3`, `Ap`, `SampleTrimmedLogistic`) | None (M6) | Clean second reference for M6's Principled Hair | n/a (port from Cycles) | None if Cycles' version is ported | Medium for M6 |
| 15 | Stochastic material mixing | `materials.h` `MixMaterial::ChooseMaterial` | Mix Shader planned via closure list | Fewer closures per shading point (the list costs 11-43%) | Low | None in expectation; passes (albedo) differ | Low-medium |
| 16 | Spectral rendering (hero wavelengths, RGB uplifting) | `util/spectrum.h` `SampledWavelengths`, `RGBAlbedoSpectrum`, `RGBUnboundedSpectrum`, `RGBIlluminantSpectrum`; `util/color.h` `RGBToSpectrumTable`; `util/sampling.h` `SampleVisibleWavelengths` | RGB (non-goal) | Dispersion, accurate metals/blackbody | High: 4-wide spectra everywhere, tables | **Yes**: Cycles 5.2 is RGB, no dispersion | Low |
| 17 | Layered BSDFs (CoatedDiffuse, CoatedConductor) | `bxdfs.h` `LayeredBxDF`, `TopOrBottomBxDF`, `CoatedDiffuseBxDF`, `CoatedConductorBxDF` | Cycles' albedo-scaled layering | Physically layered coat | High: stochastic eval, noisy pdf | **Yes** | Low (CPU oracle only) |
| 18 | Conductor with complex IOR, named metal spectra | `bxdfs.h` `ConductorBxDF`; `util/scattering.h` `FrComplex`; named spectra in `util/spectrum.cpp` | F82-tint metal | Physical Conductor mode (M5 step 4) | Trivial | None if Cycles' `fresnel_conductor` is ported; pbrt's spectra give RGB presets | Low |
| 19 | Displacement by load-time tessellation | `shapes.cpp` (PLY `displacement`, `edgelength`), `util/mesh.cpp` `Displace`; `--displacement-edge-scale` | None (not in M5) | Simple true displacement | Low (CPU-side) | Partial: Cycles dices adaptively in pixels | Low |
| 20 | Curves, bilinear patches, Ptex, measured BRDFs, realistic lens, PMJ02BN, portal envmap, sensor model | see sections below | none | niche | various | mostly yes / not needed | Low |

Top eight, in order: 1 (Sobol), 2 (pixel filter), 3 (majorant grid),
4 (spherical triangle sampling), 5 (compact light tree), 6 (per-class
queues), 7 (thin lens), 8 (volume MIS).

---

## 1. Samplers

### What pbrt-v4 has
- **`ZSobolSampler`** (`samplers.h`). Ahmed and Wonka's screen-space
  blue-noise construction: the sample index is
  `(EncodeMorton2(px, py) << log2spp) | sampleIndex`, and
  `GetSampleIndex()` randomly permutes each base-4 digit of that Morton
  index (24 permutations, chosen by `MixBits(higherDigits ^ 0x55555555 *
  dimension)`). One global Owen-scrambled Sobol sequence is thereby spread
  over the image so that neighbouring pixels get complementary samples:
  error becomes blue noise at no extra cost. Each dimension pair uses only
  Sobol dimensions 0 and 1 with a fresh scramble seed (`Hash(dimension,
  seed)`), so it is "padded" across dimensions.
- **`PaddedSobolSampler`**: per-pixel Sobol, each 1D/2D dimension randomised
  independently by a hash of (pixel, dimension, seed). Randomisation choices
  (`RandomizeStrategy`): None, PermuteDigits (`BinaryPermuteScrambler`),
  FastOwen (`FastOwenScrambler`, the Laine-Karras-style hash), Owen.
- **`PMJ02BNSampler`**: progressive multi-jittered (0,2) points with blue
  noise between pixels, from large precomputed tables
  (`util/pmj02tables.cpp`, 9 MB); good only for the first 2D dimension.
- **`HaltonSampler`**, `SobolSampler` (global, non-padded), `Stratified`,
  `Independent`.
- **Fixed dimension layout.** `wavefront/samples.cpp`
  `GenerateRaySamples` starts each bounce at dimension `6 + 7 * depth`
  (plus 3 per bounce with subsurface) and draws a fixed set (light choice,
  light 2D, BSDF choice, BSDF 2D, Russian roulette). Samples are a pure
  function of (pixel, sample index, dimension); no sampler state travels
  with the path.

### What PARHELION has
`kernel/rng.h`: a PCG hash seeded by (px, py, sample, seed), then a
sequential LCG/PCG stream: independent white noise. The state is carried in
the wavefront path state (`rd_rng`). PLAN 3.6 promises "blue-noise-scrambled
Sobol"; it has not been done.

### What Cycles 5.2 does
`kernel/sample/pattern.h` and `sobol_burley.h`: Sobol-Burley (Burley 2020,
4D Owen-scrambled Sobol with hash-based shuffling and padding), with
patterns `SOBOL_BURLEY`, `TABULATED_SOBOL`, `BLUE_NOISE_PURE`,
`BLUE_NOISE_FIRST`, `BLUE_NOISE_ROUND`, `AUTOMATIC`. Blue noise comes from
`nested_uniform_scramble_base4(morton2d(x, y), seed)`, the same idea as
ZSobol (the source comment cites the psychopath.io write-up of it).

### Benefit
- Equal-spp error drops noticeably for low-dimensional integrands (pixel
  AA, direct lighting, the first BSDF bounce); deeper bounces tend towards
  white-noise behaviour. Blue-noise error looks cleaner and denoises better
  (OIDN, MetalFX).
- Adaptive sampling (Cycles' estimator, already in PARHELION) converges
  earlier with lower variance per pixel.
- The wavefront state loses the RNG word (the H3 result was that writing
  less state is the real win).

### Cost and risk on Metal
- Sobol-Burley: per dimension a bit reverse, a 32-step XOR over set bits of
  the (shuffled) index with 4x32 direction words in constant memory, and an
  Owen hash. A few dozen integer ops; negligible next to a ray.
- Determinism: integer only, so CPU and GPU stay identical.
- ZSobol needs a power-of-two spp known up front; progressive viewers and
  adaptive sampling need care. Cycles handles this with
  `blue_noise_sequence_length` and "first"/"round" variants; follow it.
- Unbounded loops (delta tracking, random-walk subsurface, rejection loops)
  should keep a hash/PCG stream seeded from one Sobol dimension, as Cycles
  does (`lcg.h`).
- Tests: the two-seed noise floors in PLAN 5.1 change (they should fall);
  thresholds may be re-derived.

### Recommendation
**High.** Port Cycles' Sobol-Burley and blue-noise indexing (D17), using
pbrt's `ZSobolSampler` and `GenerateRaySamples` as the published reference
for structure. Skip PMJ02BN (Cycles dropped PMJ; large tables).

---

## 2. Light sampling

### 2.1 Light selection
**pbrt-v4** (`lightsamplers.h/.cpp`):
- `UniformLightSampler`, `PowerLightSampler` (alias table over power),
  `ExhaustiveLightSampler`, `BVHLightSampler`.
- `BVHLightSampler`: infinite lights picked first with probability
  `nInfinite / (nInfinite + 1)`; then a binary traversal picking a child by
  `CompactLightBounds::Importance(p, n, allBounds)`; `PMF()` replays the
  path from a per-light **bit trail** (PARHELION already has `bit_trail`).
- Node layout: `LightBVHNode` is `alignas(32)`, with `CompactLightBounds`
  holding 16-bit quantised bounds relative to the scene light bounds, an
  `OctahedralVector` for the axis, 15-bit quantised `cosTheta_o` and
  `cosTheta_e`, a two-sided bit and `phi`. One importance per child (no
  upper/lower bound averaging, no splitting). Build: 12-bucket SAH-like
  cost using the orientation measure (`EvaluateCost`).
- ReSTIR is not in pbrt-v4. `util/sampling.h` has a
  `WeightedReservoirSampler`, used for BSSRDF probe hits, not for lights.

**PARHELION**: power CDF (`light_cdf`, binary search) by default; optional
light tree ported from Cycles (`kernel/light_tree.h`, triangles bounded by
spheres, min/max importance averaging). Measured 3.4x slower per sample on
`many_lights` and no equal-time gain (PLAN 3.6).

**Ideas from pbrt**
1. Shrink nodes to 32 B (quantised bounds, octahedral axis, quantised
   cones): one 32-byte load per child instead of several float4s.
2. Try pbrt's single-bound importance instead of Cycles' two-bound
   average: about half the trig per child.
3. Replace the CDF binary search with an alias table (`AliasTable`) for
   power selection: O(1) and one memory access (Cycles also uses a CDF,
   noise is unchanged in distribution).
4. Choose per scene: tree only above some light count or spatial spread.

**Cycles conflict**: none; selection pdfs only change noise.
**Priority**: medium-high (the tree exists but does not pay off; this is
the cheapest way to make it pay).

### 2.2 Sampling a point on a light
**pbrt-v4**:
- `Triangle::Sample(const ShapeSampleContext&, Point2f u)` (`shapes.h`):
  when the subtended solid angle is between `MinSphericalSampleArea = 3e-4`
  and `MaxSphericalSampleArea = 6.22` sr it uses
  `SampleSphericalTriangle` (Arvo), and first warps `u` with
  `SampleBilinear` using the cosine at the three vertices so the sample is
  roughly proportional to the receiver's cosine. Outside that range it
  falls back to area sampling.
- `BilinearPatch::Sample` uses `SampleSphericalRectangle` for rectangles.
- `DiffuseAreaLight` (`lights.h`) supports textured emission (`image`),
  `twoSided`, alpha.

**PARHELION**: emissive triangles sampled uniformly by area
(`sample_light`, `K_LS_AREA`). Fine for small, distant emitters; noisy
for large, close ones (ceiling panels, windows, the Cornell light near the
ceiling).

**Cycles**: `light/triangle.h` `triangle_light_sample` switches to
solid-angle sampling when `longest_edge_squared > distance_to_plane^2`.
Area lights use spherical-rectangle sampling.

**Recommendation**: **High.** Port Cycles' criterion and sampler (D17) so
noise also behaves like Cycles; pbrt's bilinear cosine warp is a further,
compatible improvement for the receiver cosine. Needed anyway for M5
step 8 (rectangle, disk and ellipse area lights).

### 2.3 Environment lights
**pbrt-v4** (`lights.h/.cpp`):
- `ImageInfiniteLight` stores the map in the **equal-area octahedral**
  parameterisation (`EqualAreaSquareToSphere`, Clarberg), so the sampling
  pdf has no sin(theta) factor or pole distortion.
- **MIS compensation** (Karlík et al. 2019): a second distribution
  `compensatedDistribution` built from `max(v - average, 0)`; used when
  the caller says `allowIncompletePDF = true`, i.e. when BSDF sampling
  will also be MIS-combined. Light sampling then concentrates on the bright
  parts and lets BSDF sampling cover the flat background.
- `PortalImageInfiniteLight`: Bitterli et al. 2015 rectified portal
  parameterisation, with `WindowedPiecewiseConstant2D` /
  `SummedAreaTable` to sample only the window visible through a portal.

**PARHELION**: equirect marginal/conditional CDF (`kernel/env.h`), env chosen
with `env_select_prob` before the light CDF.

**Recommendation**:
- MIS compensation: **medium-low**; build-time change, unbiased, noise only.
- Equal-area storage: low; it would resample the HDRI and change texel
  filtering against Cycles (a conflict).
- Portals: low-medium; Cycles has its own portal lights (area lights flagged
  as portals); follow Cycles if interiors lit through windows matter (the
  `production` scene would benefit).

---

## 3. Spectral rendering

**pbrt-v4**: `util/spectrum.h`: `NSpectrumSamples = 4`;
`SampledWavelengths::SampleVisible` with `SampleVisibleWavelengths`
(importance sampling the visible range); `RGBAlbedoSpectrum`,
`RGBUnboundedSpectrum`, `RGBIlluminantSpectrum` built from
`RGBToSpectrumTable` (Jakob and Hanika 2019 sigmoid-polynomial uplifting,
`util/color.h`); `BlackbodySpectrum`, densely sampled and piecewise-linear
spectra, named measured spectra (metal IORs, illuminants, camera
sensors); `TerminateSecondary()` for dispersion.

**PARHELION**: linear Rec.709 RGB (D10); spectral is a stated non-goal.

**Cycles conflict**: yes. Cycles 5.2 is RGB; it has no dispersion (only a
note in `closure/bsdf_microfacet.h`). Spectral uplifting changes the
results of coloured multiple scattering (e.g. RGB albedo products differ
from spectral ones), so images would drift from the references.

**Priority**: low. Worth keeping two spin-offs in mind:
- pbrt's named metal spectra, integrated to RGB n and k, are a ready source
  of presets for Cycles' Physical Conductor mode (section 4.3).
- The 4-wide `SampledSpectrum` pattern maps well to Metal `float4` if a
  spectral mode is ever added for dispersion.

---

## 4. BxDFs

### 4.1 Layered BSDFs
`bxdfs.h` `LayeredBxDF<Top, Bottom, twoSided>` (Guo et al. 2018 stochastic
evaluation): random walks between the interfaces with `maxDepth`,
`nSamples`, thickness, albedo and `g` of a medium between them;
`CoatedDiffuseBxDF` and `CoatedConductorBxDF` instantiate it. `f()` and
`PDF()` are stochastic estimates (the pdf is mixed with a uniform term).

PARHELION: Cycles' albedo-scaled layering of coat, sheen, specular and
diffuse.

Cycles conflict: yes. Priority: low. Use only as a CPU-build oracle to
measure how far Cycles' albedo scaling is from a true layered coat.

### 4.2 Rough dielectric
`DielectricBxDF` (Trowbridge-Reitz with VNDF sampling via
`TrowbridgeReitzDistribution::Sample_wm`, generalized half vector, eval and
sample consistent). PARHELION deliberately keeps Cycles' inconsistent glass
evaluation (PLAN M2 known differences). Priority: low, as an oracle in
unit tests only. `ThinDielectricBxDF` is analytic thin glass; Cycles 5.2
has its own `bsdf_thin_glass_setup` (M5 step 4), so port Cycles'.

### 4.3 Conductor with complex IOR
`ConductorBxDF` with per-wavelength `eta`, `k` and `FrComplex`
(`util/scattering.h`). Cycles' Metallic BSDF has "Physical Conductor"
(complex Fresnel per RGB channel) and F82 tint; PARHELION has F82 tint only.
Port from Cycles in M5 step 4; pbrt adds nothing except metal presets.
Priority: low.

### 4.4 Hair
`HairBxDF` (Chiang et al. 2016): `pMax = 3`, `Ap()` attenuation,
longitudinal `Mp`, azimuthal `Np` with `SampleTrimmedLogistic`, scale-tilt
`sin2kAlpha`/`cos2kAlpha`, `SigmaAFromConcentration` (melanin). Cycles'
Principled Hair "Chiang" model is the same paper (Cycles also has the Huang
2022 model). For M6: port Cycles (D17), use pbrt's code and its
white-furnace tests (`bsdfs_test.cpp`) as a second reference. Priority:
medium for M6.

### 4.5 Measured BxDF
`MeasuredBxDF` reads RGL-format measured BRDFs (Dupuy and Jakob 2018),
spectral. No Cycles counterpart. Priority: low.

### 4.6 Others
`DiffuseTransmissionBxDF` (Cycles Translucent is similar; port Cycles),
`NormalizedFresnelBxDF` (BSSRDF exit lobe). Nothing to take.

### 4.7 Regularisation
`BxDF::Regularize()` widens near-specular microfacet lobes
(`TrowbridgeReitzDistribution::Regularize`: alpha < 0.3 becomes
clamp(2 alpha, 0.1, 0.3)) after the first non-specular bounce
(`anyNonSpecularBounces`), behind `--regularize`. It is biased.

PARHELION has neither this nor Cycles' **Filter Glossy** nor sample
clamping (PLAN 3.6 lists clamping; `kernel/` has none). Blender's default
Filter Glossy is 1.0, so real `.blend` files (M6) will differ from PARHELION
on caustics until Cycles' version (`integrator/surface_shader.h`,
`min_ray_pdf`) is ported. Priority for the Cycles version: medium;
pbrt's version: do not use.

---

## 5. Volumes

### 5.1 Majorant grids
`media.h`: `MajorantGrid` (bounds, `res`, per-voxel max), built at 16^3 for
`GridMedium`, `RGBGridMedium` (`media.cpp`, `densityGrid.MaxValue(bounds)`);
`DDAMajorantIterator` walks the ray through it, returning segments with a
constant majorant; `SampleT_maj<Medium>(ray, tMax, u, rng, lambda,
callback)` does delta tracking segment by segment and calls back at each
tentative collision.

PARHELION: one majorant per medium (the sum over the stack,
`vol_majorant`), `K_VOL_MAX_STEPS 4096` per segment. A smoke plume that
fills a small part of its box pays for null collisions everywhere at the
global maximum density.

Cycles 5.2: majorant **octree** traversed with a hierarchical DDA
(`integrator/shade_volume.h`), so this also brings PARHELION closer to how
Cycles behaves.

Benefit: typically several times fewer collisions in sparse grids; the
same structure gives "active voxels" for emission bounds (PLAN 3.4.1 notes
PARHELION cannot emit only over active voxels).
Cost: one more buffer, a DDA loop (Amanatides-Woo) in the volume code,
which is already behind `K_FEAT_*`. Overlapping media need the per-segment
minimum of the media's next boundaries.
Cycles conflict: none (unbiased).
**Priority: high** (the `production` still and any real VDB).

### 5.2 Null-scattering path integral and spectral MIS
`cpu/integrators.cpp` `VolPathIntegrator::Li` keeps `beta` plus two
rescaled path pdfs, `r_u` (unidirectional) and `r_l` (light sampling),
following Miller, Georgiev and Jarosz 2019. Real, null and absorption
events are chosen with probabilities from the hero wavelength
(`T_maj[0]`); emission and lights reached by BSDF or phase sampling through
media are weighted by `1 / (r_u + r_l).Average()`, and `SampleLd` traces
shadow rays with ratio tracking while accumulating the same rescaled pdfs.
The wavefront version is in `wavefront/media.cpp` and the `r_u`, `r_l`
fields of every work item (`wavefront/workitems.soa`).

PARHELION: spectral tracking (Kutz et al. 2017) for colour, emission at every
tentative collision, ratio-tracked shadow rays. The open question is how
emitters hit by phase/BSDF samples *through heterogeneous media* are
MIS-weighted; pbrt's r_u/r_l bookkeeping is the general, unbiased answer.
Benefit: lower noise for lights inside or behind chromatic or
heterogeneous media; fewer fireflies from strongly coloured media.
Cost: two RGB values more per path. Priority: medium.

Not in pbrt but in Cycles 5.2, and absent from PARHELION: equiangular
sampling for point lights in media, and volume path guiding. Equiangular
sampling is the bigger noise win for spot/point lights in fog (the
`volumes` and `production` scenes).

### 5.3 Media types
- `GridMedium`: density grid with optional `temperature` grid converted
  through `BlackbodySpectrum` (with `temperatureScale`/`Offset`) or an `Le`
  spectrum scaled by an `LeScale` grid. M5 step 7 needs blackbody emission
  from grids; follow Cycles' Principled Volume (`svm/blackbody.h`).
- `RGBGridMedium`: per-voxel RGB sigma_a, sigma_s and Le.
- `CloudMedium`: procedural clouds (good synthetic test case).
- `NanoVDBMedium`: reads NanoVDB density/temperature grids directly; its
  majorant grid is built from the NanoVDB tree.

PARHELION reads dense raw float32 grids. NanoVDB is third-party (D11).
PNanoVDB (`PNanoVDB.h`, portable C with HLSL/GLSL macros) is the variant
that ports to MSL; that is how a sparse VDB could live on the GPU.
Priority: medium (memory and load time for real smoke/cloud assets).

---

## 6. Wavefront GPU design

### pbrt-v4 (`wavefront/`)
- **Typed SoA work queues** (`workqueue.h` `WorkQueue<T>`, an SoA with an
  atomic size; `Push` = atomic increment + store). SoA layouts are
  generated from `workitems.soa` by `soac`.
- **One queue per material type** (`MultiWorkQueue`, `MaterialEvalQueue`
  in `workitems.h`): the intersection kernel pushes each hit straight into
  its material's queue. `EvaluateMaterialsAndBSDFs` then launches one
  kernel per material type that has entries (`ForEachType`), each
  instantiated for `BasicTextureEvaluator` or `UniversalTextureEvaluator`
  (`haveBasicEvalMaterial`, `haveUniversalEvalMaterial`). There is no sort
  pass at all.
- **Separate queues per event**: `EscapedRayQueue`, `HitAreaLightQueue`,
  `MediumSampleQueue`, `MediumScatterQueue`, `ShadowRayQueue`,
  `GetBSSRDFAndProbeRayQueue`, `SubsurfaceScatterQueue`; stage order in
  `integrator.cpp`: generate camera rays, then per depth `GenerateRaySamples`,
  intersect, `SampleMediumInteraction`, `HandleEscapedRays`,
  `HandleEmissiveIntersection`, material evaluation, `TraceShadowRays`,
  `SampleSubsurface`; `UpdateFilm` at the end.
- **Work items carry what the next stage needs** (the hit's position,
  normals, uv, material, `r_u`/`r_l`, `prevIntrCtx`), so shading does not
  re-fetch hit data.
- **Memory bounding**: `scanlinesPerPass` so that at most 1M samples are
  in flight (PARHELION does pixel ranges of a 2M pool).
- **Stateless sampling** (section 1): `GenerateRaySamples` fills a
  `RaySamples` SoA per pixel per bounce.

### PARHELION
`kernel/wavefront.h`: queues of path indices, SoA float4 state,
histogram + prefix + scatter sort by `shade_class` (off by default: costs
18-25% and gains 0-5%), env and emission handled inside `k_wf_shade`,
subsurface rounds, `PARHELION_WF_FUSED`.

### Ideas
1. **Bucket at intersection instead of sorting**: `k_wf_intersect`
   appends the path index to `queue[class]` with one atomic per SIMD group
   (`simd_prefix_exclusive_sum` + one `atomic_fetch_add` per class per
   SIMD group keeps contention low). This removes the prefix and scatter
   dispatches; the per-class pipelines from M3 can then run without the
   sort overhead, which is what made H1 look unprofitable.
2. **Escaped-ray and emissive-hit queues**: take env lookup and emission
   MIS out of the shade kernel (fewer registers there, the main cost
   identified in M2/M3).
3. **Drop the RNG word from path state** once samples are stateless.
4. Pass the hit record to shading in the work item instead of re-reading
   instance and triangle data.

Cost: K queues of pool size (8 MB each at 2M paths), indirect dispatch per
class. Cycles conflict: none. **Priority: medium** (speed; it is also the
natural place for M5's per-graph kernels).

---

## 7. Film and filters

**pbrt-v4**:
- `filters.h`: `BoxFilter`, `GaussianFilter`, `MitchellFilter`,
  `LanczosSincFilter`, `TriangleFilter`. `FilterSampler` tabulates the
  filter at 32 entries per unit radius into a `PiecewiseConstant2D`;
  `Filter::Sample(u)` returns an offset and weight `f/pdf` (signed for
  negative lobes). Camera rays are offset by the sample and the film
  accumulates `weight * L` with `weight` summed (`filterWeight` in
  `PixelSampleState`).
- `film.h`: `RGBFilm` (with `maxComponentValue` clamp),
  `GBufferFilm` (albedo, normal, position, variance for denoisers),
  `SpectralFilm`; `PixelSensor` (camera response curves or CIE XYZ,
  `imagingRatio` from ISO/exposure time, white balance via
  `XYZFromSensorRGB`).

**PARHELION**: box filter of width 1 (jitter in `path_init`); references are
rendered with Cycles' box/1.0 on purpose (`make_reference_scenes.py`).

**Cycles**: Blackman-Harris width 1.5 by default, importance sampled
through a 1D inverted table (`camera/camera.h`, `filter_table_offset`,
`FILTER_TABLE_SIZE`), separable, every sample weight 1.

**Recommendation**: **high** for M6 parity: any default Blender scene uses
Blackman-Harris 1.5. Implement Cycles' separable table (cheap, matches
exactly). pbrt's weighted 2D sampler is the better general design
(supports negative lobes, e.g. Mitchell) but Blender does not need it.
Sensor/ISO model: low (Blender exposure is a scalar). Clamping: port
Cycles' direct/indirect sample clamp, not pbrt's per-sample
`maxComponentValue`.

---

## 8. Cameras

**pbrt-v4** (`cameras.h/.cpp`):
- `PerspectiveCamera`/`OrthographicCamera` derive from `ProjectiveCamera`
  with `lensRadius` and `focalDistance`: thin-lens DOF by sampling the lens
  with `SampleUniformDiskConcentric`.
- `SphericalCamera`: equirectangular or equal-area octahedral.
- `RealisticCamera`: traces real lens element tables, with
  `BoundExitPupil` / `SampleExitPupil` precomputed per film radius;
  aperture images for bokeh shapes.
- `CameraTransform` renders in a camera-centred world frame
  ("cameraworld") for float precision far from the origin.
- `CameraBase::Approximate_dp_dxy` and `FindMinimumDifferentials`
  (section 9).
- Shutter interval and `SampleTime` for motion blur.

**PARHELION**: pinhole only, no DOF, no panoramas, no motion blur (M6).

**Cycles**: perspective with aperture size, blades, rotation and ratio;
orthographic; panoramic (equirectangular, fisheye equidistant/equisolid,
mirror ball, fisheye polynomial, cubemap face, central cylindrical);
custom (OSL) cameras (`kernel/types.h` `PANORAMA_*`).

**Recommendation**: **medium**: thin lens with Cycles' blade polygon and
the equirect panorama are a few dozen lines and needed for real scenes;
follow Cycles' `camera.h`. Rendering relative to the camera is worth a
look (low) for large-world scenes. `RealisticCamera`: low, no Blender
counterpart.

---

## 9. Textures, differentials, bump and normal mapping

**pbrt-v4**:
- `util/mipmap.h` `MIPMap` with `FilterFunction {Point, Bilinear,
  Trilinear, EWA}` (EWA default, Gaussian weight LUT).
- On the GPU, `GPUSpectrumImageTexture`/`GPUFloatImageTexture`
  (`textures.h`) use CUDA texture objects with `tex2DGrad`, i.e. hardware
  trilinear/anisotropic filtering driven by uv derivatives.
- Differentials: `SurfaceInteraction::ComputeDifferentials`
  (`interaction.cpp`) uses true ray differentials for camera rays and
  otherwise `Camera::Approximate_dp_dxy`, which assumes the point was seen
  directly from the camera and scales by the per-spp factor; the
  wavefront integrator always uses the approximation, so no differential
  state travels with the path.
- Other textures: checkerboard with closed-form AA, dots, FBm, wrinkled,
  windy, marble, mix and direction-mix, scaled, bilerp, `PtexTexture`.
- `materials.h` `BumpMap`: finite differences of the displacement texture
  with `du = 0.5 * (|dudx| + |dudy|)` (0.0005 if zero), along shading
  `dpdu`/`dpdv`; `NormalMap`: tangent-space normal, Gram-Schmidt frame.

**PARHELION**: bilinear, no mips; matches Cycles with its texture cache off.
Bump is M5 step 6 and "needs position differentials".

**Cycles**: bump uses `sd->dP`, a single float differential
(`differential_make_compact`, `svm/bump.h`), propagated per ray. To match
Cycles' bump, port that scheme; pbrt's approach is similar in cost but not
in value.

**Recommendation**: medium-low.
- Optional mip filtering (Metal `sample(s, uv, gradient2d(...))`) for
  final-quality renders of big textured scenes, off for references
  (conflict otherwise; Blender 5.2's `.tx` cache would be the matching
  reference).
- Ptex: low (Blender does not use it).

---

## 10. Geometry

- **Instancing**: pbrt's `TransformedPrimitive`/BVH instances; PARHELION
  already has Metal instance acceleration structures. Nothing to take.
- **Curves** (`shapes.h` `Curve`, `CurveType {Flat, Cylinder, Ribbon}`,
  recursive Bézier subdivision intersection): for M6 use Metal's native
  curve geometry (macOS 14, PLAN section 8 item 1). Cycles' Metal kernel
  has curve handling in `kernel/device/metal/bvh.h` (ribbon acceptance).
  Low.
- **Bilinear patches** (`BilinearPatch`, with spherical-rectangle sampling
  when the patch is a rectangle): Metal has no native patch; an
  intersection function would be slow. Cycles triangulates quads. Low.
- **Displacement**: pbrt displaces PLY meshes at load time after uniform
  tessellation to an `edgelength` (scaled by `--displacement-edge-scale`)
  (`shapes.cpp`, `util/mesh.cpp`). Cycles dices adaptively in screen space
  with OpenSubdiv. A load-time tessellate-and-displace is a cheap first
  step if true displacement is wanted before Cycles-style dicing. Low.
- **Robust self-intersection avoidance**: pbrt carries conservative error
  bounds (`Point3fi`) from triangle intersection and offsets spawned rays by
  them (`OffsetRayOrigin`). PARHELION uses a fixed integer-ulp offset
  (`offset_ray`, `kernel/geometry.h`) and has already hit grazing-shadow
  and coplanar-face issues; Cycles skips the originating primitive instead.
  On Metal, self-skip needs an intersection function (costly); pbrt's
  error-bound offset needs only the barycentric reconstruction. Medium-low.

---

## 11. Subsurface

`bssrdf.h` `TabulatedBSSRDF` (photon beam diffusion profiles,
`BSSRDFTable`), sampled by probe segments along a chosen axis; all hits
along the probe are found and one is picked with `WeightedReservoirSampler`
(`wavefront/subsurface.cpp`). PARHELION uses Cycles' random walk, and M5 step 4
adds Christensen-Burley, where Cycles' disk sampling picks among up to 4
hits. Port Cycles. Low.

---

## 12. Other notable items

- **Stochastic mix material** (`MixMaterial::ChooseMaterial`): pick one
  of the two materials per shading point with a deterministic hash of the
  point and amount, before building any BSDF. For PARHELION's Mix Shader this
  would halve the closures evaluated, where the closure list costs 11-43%
  (PLAN M5 step 2). Unbiased, but MIS weights and Denoising Albedo differ
  from Cycles' summed closures. Low-medium; measure first.
- **Russian roulette** (pbrt: by `beta * etaScale` max component after
  depth 1). Unbiased either way; keep Cycles' for matching noise.
- **Light units**: pbrt normalises lights by `power` or illuminance
  parameters (`LightBase::LookupSpectrum`, `scale`). PARHELION follows
  Blender's units; nothing to take.
- **`GBufferFilm` and variance**: albedo, normal and variance outputs for
  denoisers; PARHELION has Cycles' passes. Nothing to take.
- **Tagged pointers instead of virtual calls** (`util/taggedptr.h`,
  `Dispatch`): pbrt's way of writing polymorphic GPU code without
  virtuals. PARHELION already uses function constants and a fixed lobe set,
  which suits MSL better.
- **Not in pbrt but worth tracking** for the Cycles match and for speed:
  equiangular volume sampling and path guiding (Cycles has both), bounded
  VNDF sampling (Eto and Tokuyoshi 2023, a drop-in reduction of GGX
  sampling rejections), ReSTIR (neither pbrt nor Cycles).

---

## 13. Suggested order

1. Sobol-Burley + blue-noise indexing (Cycles' version; pbrt ZSobol as
   reference), with stateless dimensions; re-derive test noise floors.
2. Blackman-Harris filter importance sampling (Cycles' table).
3. Spherical triangle sampling for emissive triangles (Cycles' criterion),
   then spherical rectangle for M5 step 8 area lights.
4. Majorant grid/octree with DDA for grid media; then grid emission and
   blackbody (M5 step 7).
5. Light tree: 32-byte compact nodes and single-bound importance; alias
   table for power selection.
6. Wavefront: per-class queues filled at intersection; escaped and
   emissive-hit queues.
7. Thin-lens DOF and equirect panorama (Cycles' camera).
8. Volume MIS via r_u/r_l; equiangular sampling (from Cycles).
9. Cycles parity items found on the way: Filter Glossy, sample clamping.
