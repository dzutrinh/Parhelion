# Cycles settings: what Parhelion follows

Every setting of the Cycles add-on (Blender 5.3,
`intern/cycles/blender/addon/properties.py`, 170 of them), with
Parhelion's status. Blender's own settings that Cycles reads (render
size, film transparency, motion blur, object visibility, light and
world data, colour management) are audited against Cycles' sync code in
docs/PLAN.md ("Coverage", the CA rows).

Status:

- **followed**: exported and rendered as Cycles does.
- **gap**: changes the image (or the noise, or what Blender shows) and
  is not followed yet. Changing it from Cycles' default should warn;
  see "Warnings" below.
- **n/a**: does not apply to Parhelion. Examples: Cycles' CPU-only
  features, other GPU APIs, debug options, tiles.

Built 13-Dec-26 by listing the properties and checking each against the
exporter (`blender/parhelion`, `tools/blend_to_parhelion.py`) and the
renderer.

## Render (`scene.cycles`)

| Setting | Cycles default | Status |
|---|---|---|
| `device`, `feature_set` | GPU, Supported | followed (Metal; CPU device on request) |
| `samples`, `preview_samples` | 4096, 1024 | followed |
| `sampling_pattern` | Automatic | followed: Blue-Noise first in the viewport, pure in final renders; Tabulated Sobol and the debug patterns warn and use pure |
| `use_adaptive_sampling`, `adaptive_threshold`, `adaptive_min_samples` | on, 0.01, 0 | followed |
| `use_preview_adaptive_sampling`, `preview_adaptive_threshold`, `preview_adaptive_min_samples` | **on**, 0.1, 0 | followed (13-Dec-26; before, the viewport used the final render's threshold: San Miguel 64 samples 11.0 s, now 6.6 s) |
| `time_limit` | 0 (none) | followed (final render; the render ends, denoised, at the limit) |
| `preview_pause` | off | followed (the image stays; it resumes to the sample count) |
| `use_sample_subset`, `sample_offset`, `sample_subset_length` | off | followed (final render) |
| `use_layer_samples` (view layer Samples) | Use | followed (Use, Bounded, Ignore) |
| `use_animated_seed` | off | followed (Cycles' frame hash; multi-view gives each view its own seed) |
| `seed` | 0 | followed |
| `scrambling_distance`, `auto_scrambling_distance`, `preview_scrambling_distance` | 1.0, off, off | n/a: Tabulated Sobol only, which warns |
| `use_denoising`, `denoiser` | on, OIDN | followed (OptiX: warns) |
| `denoising_prefilter`, `denoising_quality`, `denoising_input_passes` | Accurate, High, Albedo and Normal | followed |
| `use_preview_denoising`, `preview_denoiser`, `preview_denoising_prefilter`, `preview_denoising_quality`, `preview_denoising_input_passes`, `preview_denoising_start_sample` | off, Automatic, Fast, Balanced, Albedo, 1 | followed |
| `denoising_use_gpu`, `preview_denoising_use_gpu` | on | n/a: OIDN always uses the Metal GPU (the same image) |
| `preview_denoising_upscale_quality` | Balanced | n/a: DLSS only |
| `use_light_tree` | on | followed |
| `light_sampling_threshold` | 0.01 | gap (used only without the light tree) |
| `direct_light_sampling_type` | MIS | gap (Forward only / NEE only change the noise) |
| `max_bounces`, `diffuse_bounces`, `glossy_bounces`, `transmission_bounces`, `volume_bounces`, `transparent_max_bounces` | 12, 4, 4, 12, 0, 8 | followed |
| `min_light_bounces` | 0 | followed (Cycles' Russian roulette: after it, q = min(√max throughput, 1)) |
| `min_transparent_bounces` | 0 | gap (noise only: transparent steps have no Russian roulette here) |
| `caustics_reflective`, `caustics_refractive`, `blur_glossy` | on, on, 1.0 | followed |
| `sample_clamp_direct`, `sample_clamp_indirect` | 0, 10 | followed |
| `use_fast_gi`, `fast_gi_method`, `ao_bounces`, `ao_bounces_render` | off, Replace, 1, 1 | followed (15-Dec-26; tests blend_fast_gi, blend_fast_gi_add) with the world's AO Factor and Distance, as Cycles: Replace ends paths past the AO bounces with AO-distance rays seeing the world times the factor; Add adds an AO ray per shading vertex. Runs on the single render kernel (no wavefront) |
| `use_guiding` and the eleven `guiding_*` settings | off | n/a: Cycles guides paths on the CPU only; on Metal it does not either |
| `volume_step_rate`, `volume_preview_step_rate`, `volume_max_steps` | 1, 1, 1024 | n/a: Parhelion's volumes use a majorant grid, not ray marching |
| `volume_biased` | off | gap |
| `dicing_rate`, `preview_dicing_rate`, `max_subdivisions`, `dicing_camera`, `offscreen_dicing_scale` | 1, 8, 12, none, 4 | gap: no adaptive subdivision; meshes are exported as Blender evaluates them |
| `pixel_filter_type`, `filter_width` | Blackman-Harris, 1.5 | followed |
| `film_exposure` | 1.0 | followed (image and adaptive sampling's error, as Cycles) |
| `film_transparent_glass`, `film_transparent_roughness` | off, 0.1 | followed (roughness⁴ against the sampled lobe's alpha_x·alpha_y, as background.cpp) |
| Film > Transparent (Blender's `render.film_transparent`) | off | followed on Metal: alpha in the film, EXR (A), viewport; holdout shader and object/collection holdout too; Object > Visibility > Shadow Catcher (Cycles' path split, approximate composite; Metal, single-kernel integrator). CPU device: warns, no alpha, catchers as ordinary objects |
| `use_pixel_jitter` | off | gap (debug) |
| `rolling_shutter_type`, `rolling_shutter_duration` | none, 0.1 | followed |
| `use_camera_cull`, `camera_cull_margin`, `use_distance_cull`, `distance_cull_margin` | off | followed (with Simplify; the viewport culls against the scene camera) |
| `texture_limit`, `texture_limit_render` | off | followed (with Simplify; Cycles' box filter) |
| `texture_resolution`, `texture_resolution_render` | 1.0 | followed (with Simplify) |
| `shading_system` (Open Shading Language) | off | gap: OSL script nodes are not supported |
| `use_auto_tile`, `tile_size` | on, 2048 | n/a: no tiles (memory only) |
| `bake_type` | Combined | followed (16-Dec-26), see Baking below |
| `debug_*` (15 settings) | | n/a |

## Lights (`light.cycles`)

| Setting | Default | Status |
|---|---|---|
| `max_bounces` | 1024 | followed |
| `use_multiple_importance_sampling` | on | followed |
| `is_portal` | off | followed |
| `is_caustics_light` | off | followed (16-Dec-26): MNEE, kernel/mnee.h (single render kernel; see CA5 gaps in docs/PLAN.md) |

## World (`world.cycles`, `world.cycles_visibility`)

| Setting | Default | Status |
|---|---|---|
| `max_bounces`, `use_shadows` | 1024, on | followed |
| `sampling_method`, `sample_map_resolution` | Automatic, 1024 | gap (importance map size: noise only). Followed (15-Dec-26): a world that does not vary with direction is not sampled as a light, as Cycles (has_surface_spatial_varying), so its Cast Shadow, Max Bounces and Fast GI's AO distance give Cycles' image; "varying" is judged from the baked map |
| `is_caustics_light` | off | followed (16-Dec-26): MNEE from the world |
| `volume_sampling`, `volume_interpolation`, `volume_step_size` | Equiangular, Linear, 1 | gap (interpolation changes the image) |
| Ray visibility: `camera` | on | followed |
| Ray visibility: `diffuse`, `glossy`, `transmission`, `scatter` | on | followed (13-Dec-26; test blend_ray_visibility): hidden from those rays, and light samples leave out those closures |

## Materials (`material.cycles`)

| Setting | Default | Status |
|---|---|---|
| `emission_sampling` | Automatic | followed (15-Dec-26): Automatic light-samples an emitter whose estimated emission exceeds 0.5, None leaves it to BSDF hits, Front and Back sample one side (with MIS only from that side), as Cycles; test blend_emission_sampling |
| `use_bump_map_correction` | **on** | followed (15-Dec-26; test blend_material_settings): off drops the diffuse bump shadowing term and the specular normal correction, as Cycles without SD_USE_BUMP_MAP_CORRECTION |
| `use_transparent_shadow` | on | followed (15-Dec-26): off makes shadow rays stop at the surface, as Cycles without SD_HAS_TRANSPARENT_SHADOW (materials with a volume keep transparent shadows) |
| `volume_interpolation` | Linear | followed (15-Dec-26): Cubic reads grids with Cycles' tricubic B-spline, pads the volume bounds by 2 voxels and widens the majorants |
| `volume_sampling` | Multiple importance | followed (15-Dec-26): Distance, Equiangular or MIS for direct light in the medium, combined over the volume stack as volume_stack_sample_method (noise only) |
| `volume_step_rate` | 1 | n/a: only Cycles' biased ray marching uses it; Parhelion tracks with majorants as Cycles' default |
| `displacement_method` (Blender's own since 4.1) | Bump only | followed |

## Objects (`object.cycles`)

| Setting | Default | Status |
|---|---|---|
| Ray visibility (Blender's `visible_camera`, `visible_diffuse`, `visible_glossy`, `visible_transmission`, `visible_volume_scatter`, `visible_shadow`; ANDed with an instancer's; Indirect Only collections) | on | followed on objects and lights (13-Dec-26; test blend_ray_visibility, which has no volume: Volume Scatter is unchecked against Cycles) |
| `use_motion_blur` | on | followed: object motion blur on Metal (13-Dec-26; test blend_motion_object); an instancer's setting counts too. The CPU device renders moving objects at the shutter's centre, with a warning |
| `motion_steps` | 1 | followed (Cycles' `(2 << (steps-1)) + 1` keys, the instancer's too) for object transforms and deforming meshes; on the camera object too (15-Dec-26; test blend_camera_motion_steps): every step, slerped between neighbours, on the megakernel path |
| `use_deform_motion` | on | followed for meshes (13-Dec-26; test blend_motion_deform): positions and normals at each motion step, Metal motion triangles; a changing topology turns it off with a warning, as Cycles. Curves objects and particle hair too (13-Dec-26; tests blend_motion_curves, blend_motion_particle_hair): keys and radii per step, Metal motion curves. Gap: the CPU device renders the centre, with a warning |
| `use_motion_blur` on the camera | on | followed (15-Dec-26; test blend_camera_motion_off): off, the camera stands at the frame while objects still blur |
| `velocity` attribute | none | followed (15-Dec-26; test blend_velocity_blur): with Motion Blur and Deformation on, a mesh's or Curves object's point velocity gives three motion steps, ±velocity × half the shutter in seconds, as Cycles' attr_create_motion_from_velocity. Gap: mesh normals are kept at the frame's (Cycles recomputes corner normals from the moved positions) |
| `use_camera_cull`, `use_distance_cull` | off | followed |
| `shadow_terminator_geometry_offset` | 0.1 | followed (13-Dec-26; test blend_terminator). Cycles reads Blender's own `Object.shadow_terminator_geometry_offset`; this add-on copy is left over and unused |
| `shadow_terminator_offset` (shading) | 0 | followed (Cycles reads Blender's own `Object.shadow_terminator_shading_offset`) |
| `ao_distance` | 0 | followed (15-Dec-26): the object's own AO distance for Fast GI Replace (falls back to the parent's, as Cycles) |
| `is_caustics_caster`, `is_caustics_receiver` | off | followed (16-Dec-26): MNEE |

## Curves (`scene.cycles_curves`)

| Setting | Default | Status |
|---|---|---|
| `shape` | Rounded ribbons | followed |
| `subdivisions` | 2 | gap |

## View layer (`view_layer.cycles`)

| Setting | Default | Status |
|---|---|---|
| `use_denoising`, `denoising_store_passes` | on, off | followed |
| `pass_debug_sample_count` | off | followed on Metal (CA3) |
| `pass_render_time` | off | followed (16-Dec-26): zero, as Cycles on GPU devices (only its CPU device times pixels; its Metal render writes no such layer) |
| `use_pass_volume_direct`, `use_pass_volume_indirect` | off | followed on Metal (CA3; volume emission is not assigned to a light group) |
| `use_pass_volume_scatter`, `use_pass_volume_transmit`, `use_pass_volume_majorant` | off | gap (warned): debug passes (Cycles shows them only with Developer Extras and Cycles debug) of its volume scattering probability guiding and majorant grid, which Parhelion does not have |
| `use_pass_shadow_catcher` | off | followed on Metal: Combined is the matte alone (Cycles' non-approximate shadow catcher); the pass is film_calculate_shadow_catcher (16-Dec-26, test blend_passes_motion 0.008%); one without catchers. Gap: with denoising, Cycles denoises the pass |
| `denoising_store_motion_passes`, `denoising_pass_follow_reflections`, `denoising_pass_use_albedo_roughness_weighting` | off, on, on | gap |

## View layer passes (`view_layer`, CA3)

Written by the single-kernel Metal integrator (passes force it, as shadow catchers do); the
CPU device warns and writes Combined only. Final renders only (the viewport shows Combined).

| Setting | Default | Status |
|---|---|---|
| `use_pass_z`, `use_pass_normal`, `use_pass_position` | on, off, off | followed |
| `use_pass_mist` (world `mist_settings`) | off | followed |
| `use_pass_uv`, `use_pass_object_index`, `use_pass_material_index` | off | followed |
| `use_pass_diffuse_*`, `use_pass_glossy_*`, `use_pass_transmission_*` (direct, indirect, colour) | off | followed; the Huang hair model's colour-pass albedo is its closure weight (Cycles estimates it) |
| `use_pass_emit`, `use_pass_environment`, `use_pass_ambient_occlusion` | off | followed |
| `use_pass_vector` | off | followed (16-Dec-26, test blend_passes_motion: 0.0003 px mean): with motion blur off, Cycles' MOTION_PASS (objects, deformation and the camera at the frame before and after); zero with motion blur on, as Cycles. Gaps: curves and point clouds move with their object only; the viewport (Cycles' MOTION_PASS_INTERACTIVE) has none |
| `use_pass_cryptomatte_object/material/asset`, `pass_cryptomatte_depth` | off, 6 | followed, with Cycles' manifest metadata |
| `aovs` and the AOV Output node | none | followed (material and world graphs; the world's are written only where the background is shaded) |
| `lightgroups`, object/world `lightgroup` | none | followed (`Combined_<name>`) |
| `pass_alpha_threshold` | 0.5 | followed |

## Viewport display and devices (`view3d.shading.cycles`, preferences)

| Setting | Default | Status |
|---|---|---|
| `render_pass` (the viewport's Render Pass) | Combined | gap |
| `show_active_pixels` | off | gap (adaptive sampling overlay) |
| `compute_device_type`, `peer_memory`, `use_hiprt`, `use_oneapirt` | | n/a |
| `metalrt`, `kernel_optimization_level` | | n/a (Parhelion always uses Metal ray tracing and its own kernel specialisation) |

## Other Blender settings Cycles reads (15-Dec-26)

| Setting | Status |
|---|---|
| Render size with Resolution % | followed: the camera is framed for the truncated size Blender renders at, as Cycles (before, the 100% size: a sub-pixel stretch when the percentage truncated) |
| Camera type Custom (OSL script) | n/a, warned: Parhelion has no OSL (Cycles runs it on CPU and OptiX only); renders as a perspective camera |
| Image sources: UDIM tiles, image sequences, movies | followed: tiles as Cycles' kernel_image_udim_map, the sequence frame's file as image_user_file_path; a movie reads its first frame only (Python reaches no other), warned when Cycles would show another. Gap: Cycles loads only the tiles that the mesh's UV corners fall in (final renders); Parhelion loads every tile |
| Image colour spaces | followed: sRGB, Linear Rec.709 and Non-Color read directly; any other space is converted to scene linear through Blender's OCIO config at export, as Cycles converts on load (byte images kept as half floats, as Cycles); a file Blender never decoded has no colour space and reads as scene linear, as Cycles. Gap: UDIM and sequence images in other spaces (Linear ones warned, read as Rec.709) |
| Texture nodes' Texture Mapping panel | followed: translation, rotation, scale, type and axis projections, as Cycles' TextureMapping (min/max is not synced by Cycles either) |

## Baking (Render > Bake, 16-Dec-26)

| Setting | Status |
|---|---|
| Bake types: Combined, AO, Shadow, Position, Normal, UV, Roughness, Emit, Environment, Diffuse, Glossy, Transmission | followed: Cycles' bake_setup_pass and integrator init_from_bake (texel jitter, the ray from above the surface, the Position and Normal fast paths, Cycles' summed Position and zero UV), checked against Cycles' bakes by tools/bake_test.py |
| Contributions (Direct, Indirect, Color, Diffuse, Glossy, Transmission, Emit) | followed: Cycles' closure filters at the texel and the light passes with or without their colour |
| Selected to Active, Cage, Extrusion, Max Ray Distance | followed by Blender (it maps the texels before the engine bakes) |
| View From: Active Camera | followed |
| Output: Image Textures, Active Color Attribute | followed (per-vertex seeds for colour attributes) |
| Normal space and swizzle, margin, clear, Output Target | followed by Blender |
| Adaptive subdivision while baking | off for the whole scene, as Cycles |
| Device | gap: Metal only; the CPU device reports an error |
| Denoising | gap: baked images are not denoised (Cycles denoises some bake passes); warned |
| Vertex-colour bakes | gap: the per-vertex seed picks the random numbers as Parhelion's sampler does, not Cycles' tabulated Sobol table (noise pattern only) |

## Geometry attributes and smoke (15-Dec-26)

| Data | Status |
|---|---|
| Curves object attributes | followed (test blend_curve_attributes): point attributes interpolated along each segment, curve attributes constant; the first curve 2D vector is the default UV map; the render colour attribute is the default colour |
| Particle hair UV, colour, Generated | followed (test blend_particle_hair_attributes): every emitter UV map and corner byte colour (sRGB decoded) where each strand grows, as ObtainCacheParticleUV/Vcol; Generated is the first key in the emitter's texture space |
| Mesh attribute domains and types | followed (test blend_mesh_attribute_domains): edge attributes on the vertices through Blender's domain interpolation (mean, booleans true if any edge is); quaternions as (w, x, y, z); 2D integer vectors and matrices are left out, as Cycles (no converter) |
| Tangents of other UV maps | followed (test blend_tangent_uvmaps): Normal Map (tangent space) and Tangent nodes naming a UV map get its MikkTSpace tangents from Blender. Gap: adaptively subdivided meshes use the renderer's per-vertex tangents |
| Smoke domains (Mantaflow gas) | followed (test blend_smoke_domain): the domain renders as a volume of its density, flame, heat and temperature grids in the mesh's texture space (voxel centres), Clipping applied, empty outside the cache's frames. Gaps, warned: colour and velocity grids (no vector grids yet), smoke velocity motion blur, instanced domains |

## Lights and world linking (15-Dec-26)

| Setting | Status |
|---|---|
| Light linking (`light_linking.receiver_collection`) | followed (test blend_light_linking): Blender's receiver sets (depsgraph light-linking cache, ported in `light_linking.py`); light samples skip unlinked lights and other rays do not meet them. Gaps: media receive as the default set (warned per object); Cycles' per-set light trees only reduce noise |
| Shadow linking (`light_linking.blocker_collection`) | followed (test blend_shadow_linking): shadow rays ignore objects outside the emitter's blocker sets; BSDF rays reach shadow-linked emitters through Cycles' dedicated pass |
| View layer `use_sky` (Environment filter), `world_override` | followed (tests blend_environment_off, blend_world_override): no world when off; the override replaces the scene's world (Fast GI still reads its AO settings). Gap: the glTF path (`tools/blend_to_parhelion.py`) ignores the override |
| World Volume output | followed (tests blend_world_volume, blend_world_volume_graph; noise-limited, 1.2% block) |
| Shadow caustics (`is_caustics_light`, `is_caustics_caster`, `is_caustics_receiver`) | followed (16-Dec-26, test blend_mnee): Cycles' MNEE ported (kernel/mnee.h); single render kernel and the CPU device |

## Warnings

Every **gap** setting that changes the image warns when its value
differs from Cycles' default (`scene_export.warn_unfollowed`, the
`UNFOLLOWED_*` tables, since 13-Dec-26): once per scene, world, object,
light and material, in Blender's report and the console. A scene left at
Cycles' defaults gives none. Keep the tables in step with this file.
