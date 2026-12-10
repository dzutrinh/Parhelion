cmake_minimum_required(VERSION 3.24)
project(helios VERSION 0.1.0 LANGUAGES CXX OBJCXX)

if(NOT APPLE OR NOT CMAKE_SYSTEM_PROCESSOR STREQUAL "arm64")
  message(FATAL_ERROR "HELIOS targets Apple Silicon macOS only (docs/PLAN.md, D3).")
endif()

option(HELIOS_VIEWER "Build the SDL3 viewer" ON)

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
add_library(helios_core STATIC
  device/cpu/bvh.cpp
  device/cpu/cpu_device.cpp
  device/metal/metal_device.mm
  scene/scene.cpp
  scene/pack.cpp
  scene/light_tree.cpp
  scene/json.cpp
  scene/gltf.cpp
  scene/graph.cpp
  scene/svm_compiler.cpp
  film/image_io.cpp
  film/exr.cpp
  film/view.cpp
  film/denoise.cpp
  film/denoise_metalfx.mm
  app/cli.cpp
  ${KERNEL_INC})
target_include_directories(helios_core
  PUBLIC  ${CMAKE_SOURCE_DIR}
  PRIVATE ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(helios_core PUBLIC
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
add_executable(helios app/render_main.cpp)
target_link_libraries(helios PRIVATE helios_core)

# ---- Viewer ---------------------------------------------------------------
if(HELIOS_VIEWER)
  find_package(SDL3 CONFIG QUIET)
  if(SDL3_FOUND)
    add_executable(helios-view app/viewer_main.cpp)
    target_link_libraries(helios-view PRIVATE helios_core SDL3::SDL3)
  else()
    message(STATUS "SDL3 not found: viewer not built (brew install sdl3)")
  endif()
endif()

# ---- Tools ----------------------------------------------------------------
add_executable(helios-probe tools/probe.mm)
target_link_libraries(helios-probe PRIVATE
  "-framework Metal" "-framework Foundation" "-framework MetalFX")

add_executable(helios-denoise app/denoise_main.cpp)
target_link_libraries(helios-denoise PRIVATE helios_core)
add_executable(helios-diff tools/exrdiff.cpp)
target_link_libraries(helios-diff PRIVATE helios_core)

# Regenerates scene/bsdf_tables.inc (run by hand; the output is checked in).
add_executable(helios-tables tools/precompute_tables.cpp)
target_include_directories(helios-tables PRIVATE ${CMAKE_SOURCE_DIR})

# ---- Tests ----------------------------------------------------------------
enable_testing()
set(SCENES ${CMAKE_SOURCE_DIR}/tests/scenes)

add_executable(test_cpu_vs_gpu tests/cpu_vs_gpu.cpp)
target_link_libraries(test_cpu_vs_gpu PRIVATE helios_core)
add_test(NAME cpu_vs_gpu COMMAND test_cpu_vs_gpu ${SCENES})

# Cycles references (tests/scenes, built by tools/make_reference_scenes.py).
# Thresholds: docs/PLAN.md section 5.1.
# `dense` is noisy per sample (caustics through glass in a closed room), so
# its block threshold follows its own noise floor.
# advanced: the block error is the noise of both 2048-spp renders (0.4% each).
# subsurface: random walks with a backlight are noisy; HELIOS at 2048 spp is
# 2.0% (block) from itself at 8192 spp, and 0.6% from Cycles at 8192.
# many_lights: 338 small lights; 2048 spp is 0.5-0.6% (block) from 8192 spp
# with either light selection, and 8192 spp is 0.3% from Cycles.
# volumes / volume_grid (4096 spp): 0.23% / 0.11% (block) from Cycles; HELIOS
# at 16384 spp is 0.12% / 0.10% from Cycles.
foreach(scene cornell hdri_spheres material_grid textures lights dense advanced sheen carpaint subsurface
              many_lights volumes volume_grid nodes_inputs rtiow_cover rtnw_final rtrol_cornell)
  set(max_block 0.005)
  set(max_mean 0.002)
  if(scene STREQUAL "dense")
    set(max_block 0.025)
  elseif(scene STREQUAL "advanced")
    set(max_block 0.008)
  elseif(scene STREQUAL "subsurface")
    set(max_block 0.03)
  elseif(scene STREQUAL "many_lights")
    set(max_block 0.008)
  endif()
  add_test(NAME cycles_${scene}
    COMMAND ${CMAKE_COMMAND}
      -DHELIOS=$<TARGET_FILE:helios> -DDIFF=$<TARGET_FILE:helios-diff>
      -DSCENES=${SCENES} -DSCENE=${scene} -DMAX_BLOCK=${max_block} -DMAX_MEAN=${max_mean}
      -P ${CMAKE_SOURCE_DIR}/cmake/cycles_test.cmake)
endforeach()

# Third-party demo scenes (tools/make_demo_scenes.py, docs/scene-sources.md).
# bmw27 and classroom are converted but wait for the shader nodes of M5 steps 4-8.
# spaceship: noise from caustics off its glass and polished metal.
foreach(scene spaceship coffee_maker)
  set(max_block 0.005)
  if(scene STREQUAL "spaceship")
    set(max_block 0.008)
  endif()
  add_test(NAME cycles_demo_${scene}
    COMMAND ${CMAKE_COMMAND}
      -DHELIOS=$<TARGET_FILE:helios> -DDIFF=$<TARGET_FILE:helios-diff>
      -DSCENES=${SCENES}/demo -DSCENE=${scene} -DMAX_BLOCK=${max_block}
      -P ${CMAKE_SOURCE_DIR}/cmake/cycles_test.cmake)
endforeach()

# Node-graph materials equal the glTF + manifest ones (M5 step 1).
foreach(scene cornell hdri_spheres material_grid textures lights dense advanced sheen carpaint subsurface
              many_lights volumes volume_grid production)
  add_test(NAME graph_${scene}
    COMMAND ${CMAKE_COMMAND}
      -DHELIOS=$<TARGET_FILE:helios> -DDIFF=$<TARGET_FILE:helios-diff>
      -DSCENES=${SCENES} -DSCENE=${scene}
      -P ${CMAKE_SOURCE_DIR}/cmake/graph_test.cmake)
endforeach()

# Materials compiled to bytecode give the fixed path's image (M5 step 3).
foreach(scene cornell hdri_spheres material_grid textures lights dense advanced sheen carpaint subsurface
              many_lights volumes volume_grid production)
  add_test(NAME svm_${scene}
    COMMAND ${CMAKE_COMMAND}
      -DHELIOS=$<TARGET_FILE:helios> -DDIFF=$<TARGET_FILE:helios-diff>
      -DSCENES=${SCENES} -DSCENE=${scene}
      -P ${CMAKE_SOURCE_DIR}/cmake/svm_test.cmake)
endforeach()

# The closure list gives the fixed lobes' image (M5 step 2).
foreach(scene cornell hdri_spheres material_grid textures lights dense advanced sheen carpaint subsurface
              many_lights volumes volume_grid production)
  add_test(NAME closure_list_${scene}
    COMMAND ${CMAKE_COMMAND}
      -DHELIOS=$<TARGET_FILE:helios> -DDIFF=$<TARGET_FILE:helios-diff>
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
      -DHELIOS=$<TARGET_FILE:helios> -DDIFF=$<TARGET_FILE:helios-diff>
      -DSCENES=${SCENES} -DSCENE=${scene} -DMAX_BLOCK=${max_block} -DMAX_MEAN=0.002
      -DEXTRA=--light-tree -DTAG=_tree
      -P ${CMAKE_SOURCE_DIR}/cmake/cycles_test.cmake)
endforeach()

# Specialised k_render must equal the generic pipeline (kernel/features.h).
foreach(scene material_grid textures lights advanced sheen subsurface volumes production)
  add_test(NAME specialise_${scene}
    COMMAND ${CMAKE_COMMAND}
      -DHELIOS=$<TARGET_FILE:helios> -DSCENES=${SCENES} -DSCENE=${scene}
      -P ${CMAKE_SOURCE_DIR}/cmake/specialise_test.cmake)
endforeach()

# CPU and Metal on scenes that need their manifest (volumes).
foreach(scene sheen volumes volume_grid production)
  add_test(NAME device_${scene}
    COMMAND ${CMAKE_COMMAND}
      -DHELIOS=$<TARGET_FILE:helios> -DDIFF=$<TARGET_FILE:helios-diff>
      -DSCENES=${SCENES} -DSCENE=${scene}
      -P ${CMAKE_SOURCE_DIR}/cmake/device_test.cmake)
endforeach()

# Wavefront and single-kernel integrators must agree (kernel/wavefront.h).
foreach(scene cornell material_grid textures lights dense advanced sheen carpaint subsurface volumes volume_grid
              production)
  add_test(NAME wavefront_${scene}
    COMMAND ${CMAKE_COMMAND}
      -DHELIOS=$<TARGET_FILE:helios> -DDIFF=$<TARGET_FILE:helios-diff>
      -DSCENES=${SCENES} -DSCENE=${scene}
      -P ${CMAKE_SOURCE_DIR}/cmake/integrator_test.cmake)
endforeach()
foreach(scene lights many_lights)
  add_test(NAME wavefront_${scene}_tree
    COMMAND ${CMAKE_COMMAND}
      -DHELIOS=$<TARGET_FILE:helios> -DDIFF=$<TARGET_FILE:helios-diff>
      -DSCENES=${SCENES} -DSCENE=${scene} -DEXTRA=--light-tree -DTAG=_tree
      -P ${CMAKE_SOURCE_DIR}/cmake/integrator_test.cmake)
endforeach()

# Render passes against Cycles' (kernel/passes.h).
add_test(NAME passes_textures
  COMMAND ${CMAKE_COMMAND}
    -DHELIOS=$<TARGET_FILE:helios> -DDIFF=$<TARGET_FILE:helios-diff>
    -DSCENES=${SCENES} -DSCENE=textures
    -P ${CMAKE_SOURCE_DIR}/cmake/passes_test.cmake)

# Adaptive sampling (device/device.h, kernel.metal "adaptive").
add_test(NAME adaptive_material_grid
  COMMAND ${CMAKE_COMMAND}
    -DHELIOS=$<TARGET_FILE:helios> -DDIFF=$<TARGET_FILE:helios-diff>
    -DSCENES=${SCENES} -DSCENE=material_grid -DMAX_PERCENT=50
    -P ${CMAKE_SOURCE_DIR}/cmake/adaptive_test.cmake)

# Denoisers (film/denoise.h): a test plugin for the C ABI, then each
# backend on a 16-spp Cornell box, which must get closer to Cycles' image.
add_library(helios_denoise_box MODULE tests/denoise_box_plugin.cpp)
target_include_directories(helios_denoise_box PRIVATE ${CMAKE_SOURCE_DIR})
set_target_properties(helios_denoise_box PROPERTIES PREFIX "lib" SUFFIX ".dylib")
add_test(NAME denoise_oidn
  COMMAND ${CMAKE_COMMAND}
    -DHELIOS=$<TARGET_FILE:helios> -DDIFF=$<TARGET_FILE:helios-diff> -DSCENES=${SCENES}
    -DMODE=quality -DDENOISER=oidn -DMAX_MEAN=1
    -P ${CMAKE_SOURCE_DIR}/cmake/denoise_test.cmake)
set_tests_properties(denoise_oidn PROPERTIES SKIP_RETURN_CODE 77)
# MetalFX darkens the light (film/denoise_metalfx.mm): only that it runs.
add_test(NAME denoise_metalfx
  COMMAND ${CMAKE_COMMAND}
    -DHELIOS=$<TARGET_FILE:helios> -DDIFF=$<TARGET_FILE:helios-diff> -DSCENES=${SCENES}
    -DMODE=runs -DDENOISER=metalfx -DMAX_MEAN=5
    -P ${CMAKE_SOURCE_DIR}/cmake/denoise_test.cmake)
add_test(NAME denoise_plugin
  COMMAND ${CMAKE_COMMAND}
    -DHELIOS=$<TARGET_FILE:helios> -DDIFF=$<TARGET_FILE:helios-diff> -DSCENES=${SCENES}
    -DDENOISE_TOOL=$<TARGET_FILE:helios-denoise> -DPLUGIN=$<TARGET_FILE:helios_denoise_box>
    -DMODE=plugin
    -P ${CMAKE_SOURCE_DIR}/cmake/denoise_test.cmake)

# The M4 production still end to end (adaptive, passes, OIDN, EXR + PNG)
# against Cycles; thresholds and their noise floors in the script.
add_test(NAME production
  COMMAND ${CMAKE_COMMAND}
    -DHELIOS=$<TARGET_FILE:helios> -DDIFF=$<TARGET_FILE:helios-diff> -DSCENES=${SCENES}
    -DMAX_MEAN=0.01 -DMAX_BLOCK=0.03 -DMAX_DENOISED_BLOCK=0.06
    -P ${CMAKE_SOURCE_DIR}/cmake/production_test.cmake)
set_tests_properties(production PROPERTIES SKIP_RETURN_CODE 77)
