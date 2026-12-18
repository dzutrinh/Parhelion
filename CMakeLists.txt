cmake_minimum_required(VERSION 3.24)
project(parhelion VERSION 0.1.0 LANGUAGES CXX OBJCXX)

if(NOT APPLE OR NOT CMAKE_SYSTEM_PROCESSOR STREQUAL "arm64")
  message(FATAL_ERROR "PARHELION targets Apple Silicon macOS only.")
endif()

option(PARHELION_VIEWER "Build the SDL3 viewer" ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_FLAGS "${CMAKE_OBJCXX_FLAGS} -fobjc-arc")
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

add_compile_options(-Wall -Wextra)

# ---- Kernel: flatten the shared headers into one MSL source string --------
# Xcode's offline `metal` compiler is not required: the device compiles this
# string at start-up with newLibraryWithSource.
set(KERNEL_DIR ${CMAKE_SOURCE_DIR}/kernel)
file(GLOB KERNEL_FILES CONFIGURE_DEPENDS ${KERNEL_DIR}/*.h ${KERNEL_DIR}/svm/*.h ${KERNEL_DIR}/*.metal)
set(KERNEL_INC ${CMAKE_BINARY_DIR}/generated/kernel_msl.inc)
# The same kernel for scenes with moving instances (kernel/intersect_metal.h
# K_MOTION: motion instance structures; Cycles' __METALRT_MOTION__).
set(KERNEL_MOTION_INC ${CMAKE_BINARY_DIR}/generated/kernel_msl_motion.inc)

add_custom_command(
  OUTPUT ${KERNEL_INC}
  COMMAND ${CMAKE_COMMAND}
          -DCLANG=${CMAKE_CXX_COMPILER}
          -DKERNEL_DIR=${KERNEL_DIR}
          -DOUT=${KERNEL_INC}
          -P ${CMAKE_SOURCE_DIR}/cmake/embed_kernel.cmake
  DEPENDS ${KERNEL_FILES} ${CMAKE_SOURCE_DIR}/cmake/embed_kernel.cmake
  COMMENT "Flattening kernel to MSL"
  VERBATIM)
add_custom_command(
  OUTPUT ${KERNEL_MOTION_INC}
  COMMAND ${CMAKE_COMMAND}
          -DCLANG=${CMAKE_CXX_COMPILER}
          -DKERNEL_DIR=${KERNEL_DIR}
          -DOUT=${KERNEL_MOTION_INC}
          -DDEFINES=-DK_MOTION=1
          -P ${CMAKE_SOURCE_DIR}/cmake/embed_kernel.cmake
  DEPENDS ${KERNEL_FILES} ${CMAKE_SOURCE_DIR}/cmake/embed_kernel.cmake
  COMMENT "Flattening kernel to MSL (motion blur)"
  VERBATIM)

# ---- Core library ---------------------------------------------------------
add_library(parhelion_core STATIC
  device/cpu/bvh.cpp
  device/cpu/cpu_device.cpp
  device/metal/metal_device.mm
  scene/scene.cpp
  scene/pack.cpp
  scene/light_tree.cpp
  scene/json.cpp
  scene/blend_data.cpp
  scene/gltf.cpp
  scene/graph.cpp
  scene/ies.cpp
  scene/sky.cpp
  scene/svm_compiler.cpp
  scene/svm_msl.cpp
  scene/world_bake.cpp
  subd/subd.cpp
  scene/displace.cpp
  film/image_io.cpp
  film/exr.cpp
  film/view.cpp
  film/denoise.cpp
  film/denoise_metalfx.mm
  app/cli.cpp
  app/blend.cpp
  ${KERNEL_INC}
  ${KERNEL_MOTION_INC})
target_compile_definitions(parhelion_core PRIVATE PARHELION_ADDON_DIR="${CMAKE_SOURCE_DIR}/blender/parhelion")
target_include_directories(parhelion_core
  PUBLIC  ${CMAKE_SOURCE_DIR}
  PRIVATE ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(parhelion_core PUBLIC
  z
  "-framework Metal"
  "-framework MetalFX"
  "-framework QuartzCore"
  "-framework Foundation"
  "-framework CoreFoundation"
  "-framework CoreGraphics"
  "-framework ImageIO"
  "-framework AppKit")

# CPU ray queries (owner's request, 12-Dec-26): -DPARHELION_CPU_BVH=
#   auto     Embree 4 if found (Homebrew: brew install embree), else built-in
#   embree   Embree 4, an error if it is not found
#   builtin  PARHELION's own BVH (device/cpu/bvh.cpp); Embree is not linked
# A build with Embree can still run the built-in BVH: PARHELION_CPU_BVH=builtin
# in the environment (for comparisons).
set(PARHELION_CPU_BVH "auto" CACHE STRING "CPU ray queries: auto, embree or builtin")
set_property(CACHE PARHELION_CPU_BVH PROPERTY STRINGS auto embree builtin)
if(NOT PARHELION_CPU_BVH MATCHES "^(auto|embree|builtin)$")
  message(FATAL_ERROR "PARHELION_CPU_BVH must be auto, embree or builtin (got '${PARHELION_CPU_BVH}')")
endif()
set(PARHELION_HAS_EMBREE OFF)
if(NOT PARHELION_CPU_BVH STREQUAL "builtin")
  if(PARHELION_CPU_BVH STREQUAL "embree")
    find_package(embree 4 CONFIG REQUIRED)
  else()
    find_package(embree 4 CONFIG QUIET)
  endif()
  if(embree_FOUND)
    target_sources(parhelion_core PRIVATE device/cpu/embree_bvh.cpp)
    target_link_libraries(parhelion_core PUBLIC embree)
    target_compile_definitions(parhelion_core PUBLIC PARHELION_EMBREE=1)
    set(PARHELION_HAS_EMBREE ON)
  endif()
endif()
if(PARHELION_HAS_EMBREE)
  message(STATUS "CPU ray queries: Embree ${embree_VERSION} (PARHELION_CPU_BVH=${PARHELION_CPU_BVH})")
else()
  message(STATUS "CPU ray queries: built-in BVH (PARHELION_CPU_BVH=${PARHELION_CPU_BVH})")
endif()

# Adaptive subdivision (Cycles' Catmull-Clark patches): OpenSubdiv when found
# (Homebrew: brew install opensubdiv). Without it the add-on subdivides
# adaptive objects itself at a uniform level (blender/parhelion/export.py),
# with a warning. -DPARHELION_OPENSUBDIV=OFF builds without it.
option(PARHELION_OPENSUBDIV "Adaptive subdivision with OpenSubdiv" ON)
if(PARHELION_OPENSUBDIV)
  find_package(OpenSubdiv CONFIG QUIET)
endif()
if(PARHELION_OPENSUBDIV AND OpenSubdiv_FOUND)
  target_link_libraries(parhelion_core PUBLIC OpenSubdiv::osdCPU_static)
  target_compile_definitions(parhelion_core PUBLIC PARHELION_OPENSUBDIV=1)
  message(STATUS "Adaptive subdivision: OpenSubdiv ${OpenSubdiv_VERSION}")
else()
  message(STATUS "Adaptive subdivision: no OpenSubdiv (the add-on subdivides uniformly)")
endif()

# ---- Command-line renderer ------------------------------------------------
add_executable(parhelion app/render_main.cpp app/render_output.cpp app/serve.cpp)
target_link_libraries(parhelion PRIVATE parhelion_core)

# ---- Viewer ---------------------------------------------------------------
if(PARHELION_VIEWER)
  find_package(SDL3 CONFIG QUIET)
  if(SDL3_FOUND)
    add_executable(parhelion-view app/viewer_main.cpp)
    target_link_libraries(parhelion-view PRIVATE parhelion_core SDL3::SDL3)
  else()
    message(STATUS "SDL3 not found: viewer not built (brew install sdl3)")
  endif()
endif()

add_executable(parhelion-denoise app/denoise_main.cpp)
target_link_libraries(parhelion-denoise PRIVATE parhelion_core)

# ---- Development tools and tests --------------------------------------------
# The development tools (device probe, image diff, table generator) and the test
# suite's scripts are kept outside this repository; PARHELION_TOOLS_DIR names
# their folder. Without it only the renderer, viewer, denoiser and add-on build.
set(PARHELION_TOOLS_DIR "" CACHE PATH "Folder of Parhelion's development tools (builds them and the tests)")
if(NOT PARHELION_TOOLS_DIR)
  return()
endif()
add_executable(parhelion-probe ${PARHELION_TOOLS_DIR}/probe.mm)
target_link_libraries(parhelion-probe PRIVATE
  "-framework Metal" "-framework Foundation" "-framework MetalFX")
add_executable(parhelion-diff ${PARHELION_TOOLS_DIR}/exrdiff.cpp)
target_link_libraries(parhelion-diff PRIVATE parhelion_core)
# Regenerates scene/bsdf_tables.inc (run by hand; the output is checked in).
add_executable(parhelion-tables ${PARHELION_TOOLS_DIR}/precompute_tables.cpp)
target_include_directories(parhelion-tables PRIVATE ${CMAKE_SOURCE_DIR})

enable_testing()
set(SCENES ${CMAKE_SOURCE_DIR}/tests/scenes)

add_executable(test_cpu_vs_gpu tests/cpu_vs_gpu.cpp)
target_link_libraries(test_cpu_vs_gpu PRIVATE parhelion_core)
add_test(NAME cpu_vs_gpu COMMAND test_cpu_vs_gpu ${SCENES})

# --json reports (app/json_writer.h) and the analysis tool's estimators
# (analysis.py selftest, with Blender's Python for numpy).
add_test(NAME json_reports
  COMMAND ${CMAKE_COMMAND}
    -DPARHELION=$<TARGET_FILE:parhelion> -DDIFF=$<TARGET_FILE:parhelion-diff>
    -DSCENES=${SCENES} -DSCENE=cornell
    -P ${CMAKE_SOURCE_DIR}/cmake/json_test.cmake)
file(GLOB BLENDER_PYTHON /Applications/Blender.app/Contents/Resources/*/python/bin/python3.*)
if(BLENDER_PYTHON)
  list(GET BLENDER_PYTHON 0 BLENDER_PYTHON)
  add_test(NAME analysis_selftest COMMAND ${BLENDER_PYTHON} -I ${PARHELION_TOOLS_DIR}/analysis.py selftest)
  # The render server: a glTF manifest, and a .blend
  # through the direct export (step 1).
  foreach(case "cornell|--manifest|${SCENES}/cornell.json|--spp|64|--resolution-percentage|25"
               "blend_nodes_textures|${SCENES}/blend/nodes_textures.blend|--spp|16|--resolution-percentage|25")
    string(REPLACE "|" ";" parts "${case}")
    list(POP_FRONT parts name)
    string(REPLACE ";" "|" scene_args "${parts}")
    add_test(NAME server_${name}
             COMMAND ${CMAKE_COMMAND} -DPARHELION=$<TARGET_FILE:parhelion> -DPYTHON=${BLENDER_PYTHON}
                     -DSOURCE_DIR=${CMAKE_SOURCE_DIR} -DTOOLS_DIR=${PARHELION_TOOLS_DIR} -DNAME=${name} "-DSCENE_ARGS=${scene_args}"
                     -P ${CMAKE_SOURCE_DIR}/cmake/server_test.cmake)
  endforeach()
endif()

# Cycles references (tests/scenes, built by make_reference_scenes.py).
# The tests render at half size against
# <scene>_cycles_half.exr (make_test_references.py, rerun after a
# reference changes); the full-size references stay for the benchmarks.
# `dense` is noisy per sample (caustics through glass in a closed room), so
# its block threshold follows its own noise floor.
# advanced: the block error is the noise of both 2048-spp renders (0.4% each).
# subsurface: random walks with a backlight are noisy; PARHELION at 2048 spp is
# 2.0% (block) from itself at 8192 spp, and 0.6% from Cycles at 8192.
# many_lights: 338 small lights; 2048 spp is 0.5-0.6% (block) from 8192 spp
# with either light selection, and 8192 spp is 0.3% from Cycles.
# volumes / volume_grid (4096 spp): 0.23% / 0.11% (block) from Cycles; PARHELION
# at 16384 spp is 0.12% / 0.10% from Cycles.
# nodes_closures (M5 step 4): 0.50-0.61% (block) from Cycles by seed, PARHELION
# 0.53% from itself (sun highlights in sharp lobes); every sphere's mean
# within 0.4% of Cycles.
# nodes_textures (M5 step 5): 0.18-0.22% (block) from Cycles by seed.
# nodes_context (M5 step 6): 0.40% (block; PARHELION is 0.27% from itself).
# nodes_world (M5 step 7): 0.06% (block).
# nodes_volumes (M5 step 7): dense media at 1024 spp; the block error is the
# noise (PARHELION is 3.5% from itself, as from Cycles); each medium's mean was
# checked separately.
# lights_sized (M5 step 8): lights with a size, spread, IES profile or node
# graph; each light alone is within 1.1% (block) of Cycles.
# nodes_sky (M5 sky step): Preetham and Single Scattering skies, spheres lit
# by a sky with a sun disc.
# nodes_sky_ms (step 8b): Multiple Scattering, from the sky table and sun disc
# the exporter bakes from Cycles itself: 0.03% mean, 0.09% block.
# production_nodes (step 9): a node-heavy still, every material a procedural graph.
foreach(scene cornell hdri_spheres material_grid textures lights dense advanced sheen carpaint subsurface
              many_lights volumes volume_grid nodes_inputs nodes_closures nodes_textures nodes_context
              nodes_world nodes_sky nodes_sky_ms nodes_volumes lights_sized rtiow_cover rtnw_final
              rtrol_cornell production_nodes)
  set(max_block 0.005)
  set(max_mean 0.002)
  set(full_size 0)
  if(scene STREQUAL "dense")
    set(max_block 0.025)
  elseif(scene STREQUAL "advanced" OR scene STREQUAL "nodes_closures")
    set(max_block 0.008)
  elseif(scene STREQUAL "subsurface")
    set(max_block 0.03)
    set(full_size 1) # fireflies: 0.7-3.6% block between seeds at half size
  elseif(scene STREQUAL "many_lights")
    set(max_block 0.008)
  elseif(scene STREQUAL "nodes_volumes")
    set(max_block 0.045)
    set(max_mean 0.004)
  elseif(scene STREQUAL "lights_sized")
    set(max_block 0.012)
  endif()
  add_test(NAME cycles_${scene}
    COMMAND ${CMAKE_COMMAND}
      -DPARHELION=$<TARGET_FILE:parhelion> -DDIFF=$<TARGET_FILE:parhelion-diff>
      -DSCENES=${SCENES} -DSCENE=${scene} -DMAX_BLOCK=${max_block} -DMAX_MEAN=${max_mean}
      -DFULL_SIZE=${full_size}
      -P ${CMAKE_SOURCE_DIR}/cmake/cycles_test.cmake)
endforeach()

# Third-party demo scenes (make_demo_scenes.py).
# bmw27 and classroom are converted but wait for the shader nodes of M5 steps 4-8.
# .blend input through headless Blender (app/blend.h): the exported scene must
# match the same scene's Cycles reference. nodes_sky, nodes_sky_ms, nodes_world:
# world node graphs (several Background nodes; a baked Multiple Scattering sky).
foreach(scene hdri_spheres caustics_clamp nodes_sky nodes_sky_ms nodes_world)
  add_test(NAME blend_${scene}
           COMMAND ${CMAKE_COMMAND} -DPARHELION=$<TARGET_FILE:parhelion> -DDIFF=$<TARGET_FILE:parhelion-diff>
                   -DSCENES=${SCENES} -DSCENE=${scene} -DMAX_BLOCK=0.005
                   -P ${CMAKE_SOURCE_DIR}/cmake/blend_test.cmake)
endforeach()

# One Weekend's final scene as the book has it (rtiow_cover_dof): 1200 x 675 with the
# book's defocus blur.
add_test(NAME blend_rtiow_cover_dof
         COMMAND ${CMAKE_COMMAND} -DPARHELION=$<TARGET_FILE:parhelion> -DDIFF=$<TARGET_FILE:parhelion-diff>
                 -DSCENES=${SCENES} -DSCENE=rtiow_cover_dof -DMAX_BLOCK=0.01
                 -P ${CMAKE_SOURCE_DIR}/cmake/blend_test.cmake)

# The Next Week's final scene as the book has it (make_reference_scenes.py
# rtnw_final_motion): the moving orange sphere under a 1-frame shutter and the
# global mist; slow (4096 spp of volumes).
add_test(NAME blend_rtnw_final_motion
         COMMAND ${CMAKE_COMMAND} -DPARHELION=$<TARGET_FILE:parhelion> -DDIFF=$<TARGET_FILE:parhelion-diff>
                 -DSCENES=${SCENES} -DSCENE=rtnw_final_motion -DMAX_BLOCK=0.01
                 -P ${CMAKE_SOURCE_DIR}/cmake/blend_test.cmake)

# Caustics controls: one scene, each variant with one of
# Cycles' controls set in its manifest. The base scene's block error is
# firefly noise from the caustics themselves.
foreach(scene caustics caustics_filter caustics_clamp caustics_off caustics_norefl)
  set(max_block 0.005)
  if(scene STREQUAL "caustics")
    set(max_block 0.008)
  endif()
  add_test(NAME cycles_${scene}
           COMMAND ${CMAKE_COMMAND} -DPARHELION=$<TARGET_FILE:parhelion> -DDIFF=$<TARGET_FILE:parhelion-diff>
                   -DSCENES=${SCENES} -DSCENE=${scene} -DMAX_BLOCK=${max_block}
                   -P ${CMAKE_SOURCE_DIR}/cmake/cycles_test.cmake)
endforeach()

# Depth of field: thin lens with a round aperture; with
# blades, rotation, aperture ratio and a focus object. Also through the .blend
# wrapper, which reads the lens from the camera.
foreach(scene dof dof_blades)
  add_test(NAME cycles_${scene}
           COMMAND ${CMAKE_COMMAND} -DPARHELION=$<TARGET_FILE:parhelion> -DDIFF=$<TARGET_FILE:parhelion-diff>
                   -DSCENES=${SCENES} -DSCENE=${scene} -DMAX_BLOCK=0.005
                   -P ${CMAKE_SOURCE_DIR}/cmake/cycles_test.cmake)
endforeach()
add_test(NAME blend_dof_blades
         COMMAND ${CMAKE_COMMAND} -DPARHELION=$<TARGET_FILE:parhelion> -DDIFF=$<TARGET_FILE:parhelion-diff>
                 -DSCENES=${SCENES} -DSCENE=dof_blades -DMAX_BLOCK=0.005
                 -P ${CMAKE_SOURCE_DIR}/cmake/blend_test.cmake)

# Scenes that exist only as .blend files (make_blend_tests.py): each
# panoramic projection (kernel/camera.h), a panorama's depth of field with an
# anamorphic polygon aperture, orthographic cameras (sensor fits, depth of
# field, Window coordinates), the clip planes of each kind of camera, area
# lights with Multiple Importance off, lens shift and non-square pixels, depth
# of field focused on a bone, camera motion blur (rolling shutter, shutter
# curve), the shadow terminator geometry offset, Film Exposure with a world
# hidden from the camera, Simplify (culling, texture limit), and Film >
# Transparent (Transparent Glass, Holdout shader, object holdout; alpha too),
# object motion blur (rotation, a curved path with more motion steps,
# scale, a moving emitter, a moving collection instance, an object with motion
# blur off: scene/pack.cpp, the motion instance structure in device/metal),
# and deformation motion blur (Wave, shape keys, an animated Simple Deform on a
# moving object, a deforming emitter, Deformation off: motion triangles).
foreach(scene pano_equirect pano_equidistant pano_equisolid pano_polynomial pano_mirrorball pano_cubeface
              pano_cylindrical pano_dof pano_clip ortho ortho_fit ortho_dof clip_persp light_nomis
              cam_shift cam_shift_ortho cam_pixel_aspect dof_bone motion motion_rolling
              particle_hair ca1_lights terminator film_world simplify film_alpha ray_visibility
              motion_object motion_deform motion_curves motion_particle_hair generated_orco points motion_points motion_points_deform subdivision_adaptive displacement vector_displacement hair_huang hair_huang_ribbons eevee_nodes image_sources node_inlining material_settings attribute_types
              volume_objects volume_data shadow_catcher shadow_catcher_alpha
              dispersion instancer_info texture_mapping image_tiles image_colorspaces working_space_acescg working_space_rec2020 emission_sampling world_volume world_volume_graph
              light_linking light_linking_tree shadow_linking fast_gi fast_gi_add world_override environment_off
              camera_motion_steps camera_motion_off velocity_blur curve_attributes
              particle_hair_attributes mesh_attribute_domains tangent_uvmaps smoke_domain)
  set(alpha_arg)
  set(max_block 0.005)
  set(max_mean 0.002)
  if(scene STREQUAL "film_alpha" OR scene STREQUAL "shadow_catcher_alpha")
    set(alpha_arg -DALPHA=1) # the alpha channel against Cycles' too
  endif()
  if(scene STREQUAL "shadow_catcher_alpha")
    # Its colour is shadow_catcher's (checked there at 0.5%) over a transparent (black)
    # background, which shrinks the relative metric's normaliser; the alpha is the point.
    set(max_block 0.025)
    set(max_mean 0.005)
  endif()
  if(scene STREQUAL "working_space_acescg" OR scene STREQUAL "working_space_rec2020")
    # Noise-limited: two Parhelion seeds differ by 1.2% block (18-Dec-26); 0.09% mean from Cycles.
    set(max_block 0.012)
  endif()
  if(scene STREQUAL "world_volume" OR scene STREQUAL "world_volume_graph")
    # Noise-limited: two Parhelion seeds differ by 0.56%/0.72% block (15-Dec-26); the graph
    # medium's mean is 0.2-0.3% off Cycles.
    set(max_block 0.012)
    set(max_mean 0.004)
  endif()
  add_test(NAME blend_${scene}
           COMMAND ${CMAKE_COMMAND} -DPARHELION=$<TARGET_FILE:parhelion> -DDIFF=$<TARGET_FILE:parhelion-diff>
                   -DSCENES=${SCENES} -DSCENE=${scene} -DMAX_BLOCK=${max_block} -DMAX_MEAN=${max_mean} ${alpha_arg}
                   -P ${CMAKE_SOURCE_DIR}/cmake/blend_test.cmake)
endforeach()
# Render passes (CA3, make_blend_tests.py passes): each pass against Cycles' multilayer EXR,
# "layer|max_mean|max_block" ("abs:X": mean absolute difference, for data passes and the
# noisiest light passes; Cryptomatte: the fraction of pixels whose first id differs). Measured
# 16-Dec-26 (Parhelion vs Cycles; seed-to-seed in brackets): Glossy Direct 3.0% mean [7.2%],
# Diffuse Indirect 0.38% [0.07%] and Transmission Indirect 8.2% [0.4%] follow Combined's own
# small differences (diffuse bounce light 0.5% apart by region, the glass ball 4.5% darker),
# which the passes split as Cycles does; Object/Material Index differ at edges (sample 0's
# position).
set(passes_list
    "Mist|abs:0.001|1"
    "UV|abs:0.002|1"
    "Object Index|abs:0.01|1"
    "Material Index|abs:0.03|1"
    "Diffuse Direct|0.002|0.006"
    "Diffuse Indirect|abs:0.03|1"
    "Diffuse Color|0.001|0.002"
    "Glossy Direct|abs:0.008|1"
    "Glossy Indirect|abs:0.006|1"
    "Glossy Color|0.004|0.006"
    "Transmission Indirect|abs:0.002|1"
    "Transmission Color|0.001|0.002"
    "Volume Direct|0.006|0.03"
    "Emission|0.001|0.003"
    "Environment|0.001|0.003"
    "Ambient Occlusion|0.001|0.002"
    "CryptoObject00|abs:0.002|1"
    "CryptoMaterial00|abs:0.002|1"
    "CryptoAsset00|abs:0.002|1"
    "tint|0.001|0.002"
    "height|0.001|0.002"
    "Combined_key|0.003|0.01"
    "Combined_lamps|0.003|0.006"
    "Combined_sky|0.003|0.006")
string(REPLACE ";" "," passes_arg "${passes_list}")
add_test(NAME blend_passes
         COMMAND ${CMAKE_COMMAND} -DPARHELION=$<TARGET_FILE:parhelion> -DDIFF=$<TARGET_FILE:parhelion-diff>
                 -DSCENES=${SCENES} -DSCENE=passes -DMAX_BLOCK=0.005 "-DPASSES=${passes_arg}"
                 -P ${CMAKE_SOURCE_DIR}/cmake/blend_test.cmake)
# Vector (motion blur off: Cycles' MOTION_PASS, the frame before and after; object, deformation
# and camera motion), Shadow Catcher and Render Time (zero, as Cycles on GPU). Vector is 0.0003 px
# (mean abs) from Cycles, Shadow Catcher 0.008% (16-Dec-26).
add_test(NAME blend_passes_motion
         COMMAND ${CMAKE_COMMAND} -DPARHELION=$<TARGET_FILE:parhelion> -DDIFF=$<TARGET_FILE:parhelion-diff>
                 -DSCENES=${SCENES} -DSCENE=passes_motion -DMAX_BLOCK=0.005
                 "-DPASSES=Vector|abs:0.002|1,Shadow Catcher|0.001|0.003"
                 -P ${CMAKE_SOURCE_DIR}/cmake/blend_test.cmake)
# Shadow caustics (MNEE, kernel/mnee.h; CA5): a smooth and a rough glass sphere casting onto
# a receiver floor from a caustic point and area light. Without MNEE the image is 9.7% (mean)
# and 65% (blocks) from Cycles; with it 0.63% / 2.95%, inside Cycles' own seed spread
# (0.29% / 3.7%; Parhelion's seed 7: 0.46% / 3.1%) (16-Dec-26). The MNEE tests compare
# 32 px blocks: over seeds 0-4 the three scenes reach 1.14% (mean) and 2.9% (32 px blocks;
# 5.5% in 16 px blocks), so these bounds hold for any seed (18-Dec-26).
add_test(NAME blend_mnee
         COMMAND ${CMAKE_COMMAND} -DPARHELION=$<TARGET_FILE:parhelion> -DDIFF=$<TARGET_FILE:parhelion-diff>
                 -DSCENES=${SCENES} -DSCENE=mnee -DMAX_MEAN=0.015 -DMAX_BLOCK=0.04 -DBLOCK=32
                 -P ${CMAKE_SOURCE_DIR}/cmake/blend_test.cmake)
# With a plane above the floor, under every caster, hidden from camera, shadow and
# transmission rays: the walks pass it (Cycles traces them with PATH_RAY_VISIBILITY_TRANSMIT).
# Walks that stop at it: 6.5% (mean) from Cycles (18-Dec-26).
add_test(NAME blend_mnee_hidden
         COMMAND ${CMAKE_COMMAND} -DPARHELION=$<TARGET_FILE:parhelion> -DDIFF=$<TARGET_FILE:parhelion-diff>
                 -DSCENES=${SCENES} -DSCENE=mnee_hidden -DMAX_MEAN=0.015 -DMAX_BLOCK=0.04 -DBLOCK=32
                 -P ${CMAKE_SOURCE_DIR}/cmake/blend_test.cmake)
# The same with the rough sphere's glass dispersive: the caster's IOR at the path's
# wavelength, the caustic weighted as a spectral path.
add_test(NAME blend_mnee_dispersion
         COMMAND ${CMAKE_COMMAND} -DPARHELION=$<TARGET_FILE:parhelion> -DDIFF=$<TARGET_FILE:parhelion-diff>
                 -DSCENES=${SCENES} -DSCENE=mnee_dispersion -DMAX_MEAN=0.015 -DMAX_BLOCK=0.04 -DBLOCK=32
                 -P ${CMAKE_SOURCE_DIR}/cmake/blend_test.cmake)
# Gaussian splats (kernel/gsplat.h): a cloud under the default splat shader (spherical
# harmonics) and a transformed one shading "radiance" diffusely, shadows on a floor.
add_test(NAME blend_gsplats
         COMMAND ${CMAKE_COMMAND} -DPARHELION=$<TARGET_FILE:parhelion> -DDIFF=$<TARGET_FILE:parhelion-diff>
                 -DSCENES=${SCENES} -DSCENE=gsplats -DMAX_MEAN=0.01 -DMAX_BLOCK=0.05
                 -P ${CMAKE_SOURCE_DIR}/cmake/blend_test.cmake)
# Splat demos: an 80,000-splat galaxy, and a splat bonsai in a still life (mirror floor, glass).
# The terrarium's caustics (a glass marble under a small spot) are fireflies in both
# renderers at 1024 spp: its blocks get 0.1.
foreach(scene gsplat_galaxy gsplat_still_life gsplat_terrarium gsplat_nebula)
  set(max_block 0.05)
  if(scene STREQUAL "gsplat_terrarium")
    set(max_block 0.1)
  endif()
  add_test(NAME blend_${scene}
           COMMAND ${CMAKE_COMMAND} -DPARHELION=$<TARGET_FILE:parhelion> -DDIFF=$<TARGET_FILE:parhelion-diff>
                   -DSCENES=${SCENES} -DSCENE=${scene} -DMAX_MEAN=0.01 -DMAX_BLOCK=${max_block}
                   -P ${CMAKE_SOURCE_DIR}/cmake/blend_test.cmake)
endforeach()
# Shadow rays evaluate graphs without the tracing nodes (Cycles'
# KERNEL_FEATURE_NODE_MASK_SURFACE_SHADOW, kernel/svm/types.h): spheres made
# transparent by AO and Raycast outputs cast no shadow. 0.003% (mean) and 0.03%
# (blocks) from Cycles, both integrators (17-Dec-26); tracing those nodes for
# shadow rays casts the Raycast sphere's shadow solid.
add_test(NAME blend_shadow_nodes
         COMMAND ${CMAKE_COMMAND} -DPARHELION=$<TARGET_FILE:parhelion> -DDIFF=$<TARGET_FILE:parhelion-diff>
                 -DSCENES=${SCENES} -DSCENE=shadow_nodes -DMAX_BLOCK=0.005
                 -P ${CMAKE_SOURCE_DIR}/cmake/blend_test.cmake)
# Particle hair as 3D curves: round-curve intersection differs between
# implementations. On this scene Cycles' own CPU and Metal devices differ by
# 0.54% (mean) and 0.63% (blocks); Parhelion is 0.20% / 0.50% from Cycles on
# Metal (12-Dec-26). The limits sit inside Cycles' own spread.
add_test(NAME blend_particle_hair_thick
         COMMAND ${CMAKE_COMMAND} -DPARHELION=$<TARGET_FILE:parhelion> -DDIFF=$<TARGET_FILE:parhelion-diff>
                 -DSCENES=${SCENES} -DSCENE=particle_hair_thick -DMAX_MEAN=0.004 -DMAX_BLOCK=0.006
                 -P ${CMAKE_SOURCE_DIR}/cmake/blend_test.cmake)

# Stereo 3D and multi-view scenes, one test per view (--camera-view).
foreach(test stereo_offaxis:left stereo_offaxis:right stereo_toe:left stereo_toe:right
             stereo_spherical:left stereo_spherical:right stereo_pano:left stereo_pano:right
             multiview:left multiview:right)
  string(REPLACE ":" ";" parts ${test})
  list(GET parts 0 scene)
  list(GET parts 1 view)
  add_test(NAME blend_${scene}_${view}
           COMMAND ${CMAKE_COMMAND} -DPARHELION=$<TARGET_FILE:parhelion> -DDIFF=$<TARGET_FILE:parhelion-diff>
                   -DSCENES=${SCENES} -DSCENE=${scene} -DVIEW=${view} -DMAX_BLOCK=0.005
                   -P ${CMAKE_SOURCE_DIR}/cmake/blend_test.cmake)
endforeach()
# Adaptive Subdivision without OpenSubdiv: the exporter's uniform-level approximation.
add_test(NAME blend_subdivision_adaptive_no_opensubdiv
         COMMAND ${CMAKE_COMMAND} -DPARHELION=$<TARGET_FILE:parhelion> -DDIFF=$<TARGET_FILE:parhelion-diff>
                 -DSCENES=${SCENES} -DSCENE=subdivision_adaptive -DNO_OPENSUBDIV=ON -DMAX_BLOCK=0.005
                 -P ${CMAKE_SOURCE_DIR}/cmake/blend_test.cmake)

# The Blender add-on: the blend_
# scenes rendered by `blender -b -E PARHELION` must be the CLI's images and passes;
# addon_animation: -a over two frames of a moving camera, and a cancelled render;
# addon_region: a render region, cropped and pasted, is the whole frame's pixels.
if(EXISTS /Applications/Blender.app/Contents/MacOS/Blender)
  set(BLENDER /Applications/Blender.app/Contents/MacOS/Blender)
  foreach(scene hdri_spheres caustics_clamp nodes_sky nodes_sky_ms nodes_world dof_blades passes passes_motion animation region)
    set(mode frame)
    set(file ${scene})
    if(scene STREQUAL "animation" OR scene STREQUAL "region")
      set(mode ${scene})
      set(file nodes_textures)
    endif()
    add_test(NAME addon_${scene}
             COMMAND ${CMAKE_COMMAND} -DPARHELION=$<TARGET_FILE:parhelion> -DDIFF=$<TARGET_FILE:parhelion-diff>
                     -DBLENDER=${BLENDER} -DSOURCE_DIR=${CMAKE_SOURCE_DIR} -DTOOLS_DIR=${PARHELION_TOOLS_DIR} -DSCENES=${SCENES} -DSCENE=${file}
                     -DMODE=${mode} -DMAX_BLOCK=0.005
                     -P ${CMAKE_SOURCE_DIR}/cmake/addon_test.cmake)
  endforeach()
  # The viewport's update path: camera,
  # transform, mesh and material edits and a resize, each the image a fresh server gives,
  # with unchanged meshes neither exported, read nor rebuilt again.
  add_test(NAME viewport_nodes_textures
           COMMAND ${BLENDER} -b --factory-startup ${SCENES}/blend/nodes_textures.blend --python-exit-code 1
                   --python ${PARHELION_TOOLS_DIR}/viewport_test.py --
                   --parhelion $<TARGET_FILE:parhelion> --out ${CMAKE_CURRENT_BINARY_DIR}/viewport_nodes_textures)
  set_tests_properties(viewport_nodes_textures PROPERTIES FAIL_REGULAR_EXPRESSION "@@CHECK FAIL;Traceback"
                       ENVIRONMENT PARHELION_CACHE=${CMAKE_CURRENT_BINARY_DIR}/blend_cache)
  # Baking (Render > Bake through the add-on, bake_test.py): every bake type and the
  # Contributions, a bumped normal, View From Active Camera, alpha and vertex colours, against
  # Cycles' bakes of the same scene.
  add_test(NAME addon_bake
           COMMAND ${BLENDER} -b --factory-startup --python-exit-code 1
                   --python ${PARHELION_TOOLS_DIR}/bake_test.py -- --parhelion $<TARGET_FILE:parhelion>)
  set_tests_properties(addon_bake PROPERTIES FAIL_REGULAR_EXPRESSION "@@CHECK FAIL;Traceback"
                       PASS_REGULAR_EXPRESSION "@@BAKE OK")
endif()

# spaceship: noise from caustics off its glass and polished metal.
foreach(scene spaceship coffee_maker)
  set(max_block 0.005)
  if(scene STREQUAL "spaceship")
    set(max_block 0.008)
  endif()
  add_test(NAME cycles_demo_${scene}
    COMMAND ${CMAKE_COMMAND}
      -DPARHELION=$<TARGET_FILE:parhelion> -DDIFF=$<TARGET_FILE:parhelion-diff>
      -DSCENES=${SCENES}/demo -DSCENE=${scene} -DMAX_BLOCK=${max_block}
      -P ${CMAKE_SOURCE_DIR}/cmake/cycles_test.cmake)
endforeach()

# Node-graph materials equal the glTF + manifest ones (M5 step 1).
# production: since M5 step 5 its car paint graph (Voronoi flakes) runs as
# bytecode, not as the fixed flake model; rounding differences between the
# two send a few paths elsewhere, and at 16 spp one of them can be a firefly
# of 1000 or more. Pixels above 50 are left out: then 0.02% block.
foreach(scene cornell hdri_spheres material_grid textures lights dense advanced sheen carpaint subsurface
              many_lights volumes volume_grid production)
  set(graph_tolerance "")
  if(scene STREQUAL "production")
    set(graph_tolerance -DMAX_MEAN=0.001 -DMAX_BLOCK=0.002 -DIGNORE_ABOVE=50)
  elseif(scene STREQUAL "subsurface" OR scene STREQUAL "volume_grid")
    # Random walks (subsurface, delta tracking) carry the specialised kernels' rounding
    # differences between the two modes to whole paths on Metal: 0.002% mean, 0.05% block.
    set(graph_tolerance -DMAX_MEAN=0.001 -DMAX_BLOCK=0.002)
  endif()
  add_test(NAME graph_${scene}
    COMMAND ${CMAKE_COMMAND}
      -DPARHELION=$<TARGET_FILE:parhelion> -DDIFF=$<TARGET_FILE:parhelion-diff>
      -DSCENES=${SCENES} -DSCENE=${scene} ${graph_tolerance}
      -P ${CMAKE_SOURCE_DIR}/cmake/graph_test.cmake)
endforeach()

# Materials compiled to bytecode give the fixed path's image (M5 step 3).
foreach(scene cornell hdri_spheres material_grid textures lights dense advanced sheen carpaint subsurface
              many_lights volumes volume_grid production)
  add_test(NAME svm_${scene}
    COMMAND ${CMAKE_COMMAND}
      -DPARHELION=$<TARGET_FILE:parhelion> -DDIFF=$<TARGET_FILE:parhelion-diff>
      -DSCENES=${SCENES} -DSCENE=${scene}
      -P ${CMAKE_SOURCE_DIR}/cmake/svm_test.cmake)
endforeach()

# The closure list gives the fixed lobes' image (M5 step 2).
foreach(scene cornell hdri_spheres material_grid textures lights dense advanced sheen carpaint subsurface
              many_lights volumes volume_grid production)
  add_test(NAME closure_list_${scene}
    COMMAND ${CMAKE_COMMAND}
      -DPARHELION=$<TARGET_FILE:parhelion> -DDIFF=$<TARGET_FILE:parhelion-diff>
      -DSCENES=${SCENES} -DSCENE=${scene}
      -P ${CMAKE_SOURCE_DIR}/cmake/closure_list_test.cmake)
endforeach()

# The same with the light tree (--light-tree, scene/light_tree.cpp): the
# image only changes by noise.
foreach(scene lights dense advanced many_lights)
  set(max_block 0.005)
  if(scene STREQUAL "dense")
    set(max_block 0.025)
  elseif(scene STREQUAL "advanced" OR scene STREQUAL "many_lights")
    set(max_block 0.008)
  endif()
  add_test(NAME cycles_${scene}_tree
    COMMAND ${CMAKE_COMMAND}
      -DPARHELION=$<TARGET_FILE:parhelion> -DDIFF=$<TARGET_FILE:parhelion-diff>
      -DSCENES=${SCENES} -DSCENE=${scene} -DMAX_BLOCK=${max_block} -DMAX_MEAN=0.002
      -DEXTRA=--light-tree -DTAG=_tree
      -P ${CMAKE_SOURCE_DIR}/cmake/cycles_test.cmake)
endforeach()

# Specialised k_render must equal the generic pipeline (kernel/features.h).
foreach(scene material_grid textures lights advanced sheen subsurface volumes production nodes_context nodes_world
              nodes_sky nodes_sky_ms nodes_volumes lights_sized production_nodes)
  add_test(NAME specialise_${scene}
    COMMAND ${CMAKE_COMMAND}
      -DPARHELION=$<TARGET_FILE:parhelion> -DSCENES=${SCENES} -DSCENE=${scene}
      -P ${CMAKE_SOURCE_DIR}/cmake/specialise_test.cmake)
endforeach()

# Shader programs as generated Metal code must give the interpreter's images
# (M5 step 9, scene/svm_msl.h).
foreach(scene nodes_inputs nodes_closures nodes_textures nodes_context nodes_world nodes_volumes lights_sized
              production_nodes)
  add_test(NAME svmgen_${scene}
    COMMAND ${CMAKE_COMMAND}
      -DPARHELION=$<TARGET_FILE:parhelion> -DSCENES=${SCENES} -DSCENE=${scene}
      -P ${CMAKE_SOURCE_DIR}/cmake/svmgen_test.cmake)
endforeach()
# Built in the background, and a failed build falling back to the
# interpreter.
foreach(mode async fail)
  add_test(NAME svmgen_${mode}_nodes_inputs
    COMMAND ${CMAKE_COMMAND}
      -DPARHELION=$<TARGET_FILE:parhelion> -DSCENES=${SCENES} -DSCENE=nodes_inputs -DMODE=${mode}
      -P ${CMAKE_SOURCE_DIR}/cmake/svmgen_test.cmake)
endforeach()
# Kernels saved in pipeline archives and loaded from them.
add_test(NAME pipeline_archive
  COMMAND ${CMAKE_COMMAND}
    -DPARHELION=$<TARGET_FILE:parhelion> -DSCENES=${SCENES} -DSCENE=nodes_inputs
    -P ${CMAKE_SOURCE_DIR}/cmake/archive_test.cmake)

# CPU and Metal on scenes that need their manifest (volumes; nodes_context:
# rays traced from node graphs, path context; nodes_world, nodes_volumes:
# world and volume graphs; lights_sized: lights from the manifest).
foreach(scene sheen volumes volume_grid production nodes_context nodes_world nodes_sky nodes_sky_ms nodes_volumes
              lights_sized production_nodes)
  add_test(NAME device_${scene}
    COMMAND ${CMAKE_COMMAND}
      -DPARHELION=$<TARGET_FILE:parhelion> -DDIFF=$<TARGET_FILE:parhelion-diff>
      -DSCENES=${SCENES} -DSCENE=${scene}
      -P ${CMAKE_SOURCE_DIR}/cmake/device_test.cmake)
endforeach()

# Wavefront and single-kernel integrators must agree (kernel/wavefront.h).
# Heterogeneous media (volume stage B): the two kernels round a few
# operations differently, which flips tracking decisions (majorant cell,
# real or null collision) in about 1% of pixels. Both match Cycles;
# the limits stay far below 16 spp noise.
foreach(scene cornell material_grid textures lights dense advanced sheen carpaint subsurface volumes volume_grid
              production nodes_world nodes_sky nodes_sky_ms nodes_volumes lights_sized production_nodes)
  set(wf_tolerance "")
  if(scene STREQUAL "volume_grid" OR scene STREQUAL "production" OR scene STREQUAL "nodes_volumes")
    set(wf_tolerance -DMAX_MEAN=0.0005 -DMAX_BLOCK=0.001)
  endif()
  add_test(NAME wavefront_${scene}
    COMMAND ${CMAKE_COMMAND}
      -DPARHELION=$<TARGET_FILE:parhelion> -DDIFF=$<TARGET_FILE:parhelion-diff>
      -DSCENES=${SCENES} -DSCENE=${scene} ${wf_tolerance}
      -P ${CMAKE_SOURCE_DIR}/cmake/integrator_test.cmake)
endforeach()
foreach(scene lights many_lights lights_sized)
  add_test(NAME wavefront_${scene}_tree
    COMMAND ${CMAKE_COMMAND}
      -DPARHELION=$<TARGET_FILE:parhelion> -DDIFF=$<TARGET_FILE:parhelion-diff>
      -DSCENES=${SCENES} -DSCENE=${scene} -DEXTRA=--light-tree -DTAG=_tree
      -P ${CMAKE_SOURCE_DIR}/cmake/integrator_test.cmake)
endforeach()

# Render passes against Cycles' (kernel/passes.h).
add_test(NAME passes_textures
  COMMAND ${CMAKE_COMMAND}
    -DPARHELION=$<TARGET_FILE:parhelion> -DDIFF=$<TARGET_FILE:parhelion-diff>
    -DSCENES=${SCENES} -DSCENE=textures
    -P ${CMAKE_SOURCE_DIR}/cmake/passes_test.cmake)

# Adaptive sampling (device/device.h, kernel.metal "adaptive").
add_test(NAME adaptive_material_grid
  COMMAND ${CMAKE_COMMAND}
    -DPARHELION=$<TARGET_FILE:parhelion> -DDIFF=$<TARGET_FILE:parhelion-diff>
    -DSCENES=${SCENES} -DSCENE=material_grid -DMAX_PERCENT=50
    -P ${CMAKE_SOURCE_DIR}/cmake/adaptive_test.cmake)


# Denoisers (film/denoise.h): a test plugin for the C ABI, then each
# backend on a 16-spp Cornell box, which must get closer to Cycles' image.
add_library(parhelion_denoise_box MODULE tests/denoise_box_plugin.cpp)
target_include_directories(parhelion_denoise_box PRIVATE ${CMAKE_SOURCE_DIR})
set_target_properties(parhelion_denoise_box PROPERTIES PREFIX "lib" SUFFIX ".dylib")
add_test(NAME denoise_oidn
  COMMAND ${CMAKE_COMMAND}
    -DPARHELION=$<TARGET_FILE:parhelion> -DDIFF=$<TARGET_FILE:parhelion-diff> -DSCENES=${SCENES}
    -DMODE=quality -DDENOISER=oidn -DMAX_MEAN=1
    -P ${CMAKE_SOURCE_DIR}/cmake/denoise_test.cmake)
set_tests_properties(denoise_oidn PROPERTIES SKIP_RETURN_CODE 77)
# MetalFX darkens the light (film/denoise_metalfx.mm): only that it runs.
add_test(NAME denoise_metalfx
  COMMAND ${CMAKE_COMMAND}
    -DPARHELION=$<TARGET_FILE:parhelion> -DDIFF=$<TARGET_FILE:parhelion-diff> -DSCENES=${SCENES}
    -DMODE=runs -DDENOISER=metalfx -DMAX_MEAN=5
    -P ${CMAKE_SOURCE_DIR}/cmake/denoise_test.cmake)
add_test(NAME denoise_plugin
  COMMAND ${CMAKE_COMMAND}
    -DPARHELION=$<TARGET_FILE:parhelion> -DDIFF=$<TARGET_FILE:parhelion-diff> -DSCENES=${SCENES}
    -DDENOISE_TOOL=$<TARGET_FILE:parhelion-denoise> -DPLUGIN=$<TARGET_FILE:parhelion_denoise_box>
    -DMODE=plugin
    -P ${CMAKE_SOURCE_DIR}/cmake/denoise_test.cmake)

# The M4 production still end to end (adaptive, passes, OIDN, EXR + PNG)
# against Cycles; thresholds and their noise floors in the script.
add_test(NAME production
  COMMAND ${CMAKE_COMMAND}
    -DPARHELION=$<TARGET_FILE:parhelion> -DDIFF=$<TARGET_FILE:parhelion-diff> -DSCENES=${SCENES}
    -DMAX_MEAN=0.01 -DMAX_BLOCK=0.03 -DMAX_DENOISED_BLOCK=0.06
    -P ${CMAKE_SOURCE_DIR}/cmake/production_test.cmake)
set_tests_properties(production PROPERTIES SKIP_RETURN_CODE 77)

# Tests labelled "slow" check machinery a batch seldom touches and take about 10 of
# the suite's 23 minutes: the pipeline archive's cold compile, the production still
# at 1024 spp, the add-on runs through Blender (addon_hdri_spheres stays as their
# smoke test) and the coffee maker demo. The per-batch run is `ctest -j1 -LE slow`;
# run them (`ctest -j1 -L slow`) when their area changes and at milestones.
set(PARHELION_SLOW_TESTS pipeline_archive production cycles_demo_coffee_maker blend_rtnw_final_motion blend_rtiow_cover_dof
    blend_gsplat_galaxy blend_gsplat_still_life blend_gsplat_terrarium blend_gsplat_nebula)
if(BLENDER)
  list(APPEND PARHELION_SLOW_TESTS addon_caustics_clamp addon_nodes_sky addon_nodes_sky_ms addon_nodes_world
       addon_dof_blades addon_animation addon_region)
endif()
set_tests_properties(${PARHELION_SLOW_TESTS} PROPERTIES LABELS slow)
