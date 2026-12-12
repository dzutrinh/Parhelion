cmake_minimum_required(VERSION 3.24)
project(parhelion VERSION 0.1.0 LANGUAGES CXX OBJCXX)

if(NOT APPLE OR NOT CMAKE_SYSTEM_PROCESSOR STREQUAL "arm64")
  message(FATAL_ERROR "PARHELION targets Apple Silicon macOS only (docs/PLAN.md, D3).")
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
  film/image_io.cpp
  film/exr.cpp
  film/view.cpp
  film/denoise.cpp
  film/denoise_metalfx.mm
  app/cli.cpp
  app/blend.cpp
  ${KERNEL_INC})
target_compile_definitions(parhelion_core PRIVATE PARHELION_TOOLS_DIR="${CMAKE_SOURCE_DIR}/tools")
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

# ---- Tools ----------------------------------------------------------------
add_executable(parhelion-probe tools/probe.mm)
target_link_libraries(parhelion-probe PRIVATE
  "-framework Metal" "-framework Foundation" "-framework MetalFX")

add_executable(parhelion-denoise app/denoise_main.cpp)
target_link_libraries(parhelion-denoise PRIVATE parhelion_core)
add_executable(parhelion-diff tools/exrdiff.cpp)
target_link_libraries(parhelion-diff PRIVATE parhelion_core)

# Regenerates scene/bsdf_tables.inc (run by hand; the output is checked in).
add_executable(parhelion-tables tools/precompute_tables.cpp)
target_include_directories(parhelion-tables PRIVATE ${CMAKE_SOURCE_DIR})

# ---- Tests ----------------------------------------------------------------
enable_testing()
set(SCENES ${CMAKE_SOURCE_DIR}/tests/scenes)

add_executable(test_cpu_vs_gpu tests/cpu_vs_gpu.cpp)
target_link_libraries(test_cpu_vs_gpu PRIVATE parhelion_core)
add_test(NAME cpu_vs_gpu COMMAND test_cpu_vs_gpu ${SCENES})

# --json reports (app/json_writer.h) and the analysis tool's estimators
# (tools/analysis.py selftest, with Blender's Python for numpy).
add_test(NAME json_reports
  COMMAND ${CMAKE_COMMAND}
    -DPARHELION=$<TARGET_FILE:parhelion> -DDIFF=$<TARGET_FILE:parhelion-diff>
    -DSCENES=${SCENES} -DSCENE=cornell
    -P ${CMAKE_SOURCE_DIR}/cmake/json_test.cmake)
file(GLOB BLENDER_PYTHON /Applications/Blender.app/Contents/Resources/*/python/bin/python3.*)
if(BLENDER_PYTHON)
  list(GET BLENDER_PYTHON 0 BLENDER_PYTHON)
  add_test(NAME analysis_selftest COMMAND ${BLENDER_PYTHON} -I ${CMAKE_SOURCE_DIR}/tools/analysis.py selftest)
  # The render server (docs/PLAN.md 3.14 step 2): a glTF manifest, and a .blend
  # through the direct export (step 1).
  foreach(case "cornell|--manifest|${SCENES}/cornell.json|--spp|64|--resolution-percentage|25"
               "blend_nodes_textures|${SCENES}/blend/nodes_textures.blend|--spp|16|--resolution-percentage|25")
    string(REPLACE "|" ";" parts "${case}")
    list(POP_FRONT parts name)
    string(REPLACE ";" "|" scene_args "${parts}")
    add_test(NAME server_${name}
             COMMAND ${CMAKE_COMMAND} -DPARHELION=$<TARGET_FILE:parhelion> -DPYTHON=${BLENDER_PYTHON}
                     -DSOURCE_DIR=${CMAKE_SOURCE_DIR} -DNAME=${name} "-DSCENE_ARGS=${scene_args}"
                     -P ${CMAKE_SOURCE_DIR}/cmake/server_test.cmake)
  endforeach()
endif()

# Cycles references (tests/scenes, built by tools/make_reference_scenes.py).
# Thresholds: docs/PLAN.md section 5.1. The tests render at half size against
# <scene>_cycles_half.exr (tools/make_test_references.py, rerun after a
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
# noise (PARHELION is 3.5% from itself, as from Cycles); each medium's mean is
# checked in docs/PLAN.md.
# lights_sized (M5 step 8): lights with a size, spread, IES profile or node
# graph; each light alone is within 1.1% (block) of Cycles (docs/PLAN.md).
# nodes_sky (M5 sky step): Preetham and Single Scattering skies, spheres lit
# by a sky with a sun disc (docs/PLAN.md).
# nodes_sky_ms (step 8b): Multiple Scattering, from the sky table and sun disc
# the exporter bakes from Cycles itself (docs/PLAN.md): 0.03% mean, 0.09% block.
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

# Third-party demo scenes (tools/make_demo_scenes.py, docs/scene-sources.md).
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

# Caustics controls (docs/PLAN.md 3.11): one scene, each variant with one of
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

# Depth of field (docs/PLAN.md 3.12): thin lens with a round aperture; with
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

# The Blender add-on (docs/PLAN.md 3.14 step 3, cmake/addon_test.cmake): the blend_
# scenes rendered by `blender -b -E PARHELION` must be the CLI's images and passes;
# addon_animation: -a over two frames of a moving camera, and a cancelled render.
if(EXISTS /Applications/Blender.app/Contents/MacOS/Blender)
  set(BLENDER /Applications/Blender.app/Contents/MacOS/Blender)
  foreach(scene hdri_spheres caustics_clamp nodes_sky nodes_sky_ms nodes_world dof_blades animation)
    set(mode frame)
    set(file ${scene})
    if(scene STREQUAL "animation")
      set(mode animation)
      set(file nodes_textures)
    endif()
    add_test(NAME addon_${scene}
             COMMAND ${CMAKE_COMMAND} -DPARHELION=$<TARGET_FILE:parhelion> -DDIFF=$<TARGET_FILE:parhelion-diff>
                     -DBLENDER=${BLENDER} -DSOURCE_DIR=${CMAKE_SOURCE_DIR} -DSCENES=${SCENES} -DSCENE=${file}
                     -DMODE=${mode} -DMAX_BLOCK=0.005
                     -P ${CMAKE_SOURCE_DIR}/cmake/addon_test.cmake)
  endforeach()
  # The viewport's update path (docs/PLAN.md 3.14 step 4, tools/viewport_test.py): camera,
  # transform, mesh and material edits and a resize, each the image a fresh server gives,
  # with unchanged meshes neither exported, read nor rebuilt again.
  add_test(NAME viewport_nodes_textures
           COMMAND ${BLENDER} -b --factory-startup ${SCENES}/blend/nodes_textures.blend --python-exit-code 1
                   --python ${CMAKE_SOURCE_DIR}/tools/viewport_test.py --
                   --parhelion $<TARGET_FILE:parhelion> --out ${CMAKE_CURRENT_BINARY_DIR}/viewport_nodes_textures)
  set_tests_properties(viewport_nodes_textures PROPERTIES FAIL_REGULAR_EXPRESSION "@@CHECK FAIL;Traceback"
                       ENVIRONMENT PARHELION_CACHE=${CMAKE_CURRENT_BINARY_DIR}/blend_cache)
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
# real or null collision) in about 1% of pixels. Both match Cycles
# (docs/PLAN.md 3.4.1); the limits stay far below 16 spp noise.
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
