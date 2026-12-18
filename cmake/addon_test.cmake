# The Blender add-on: `blender -b scene.blend -E PARHELION -f 1`
# with the add-on registered by addon_render.py. Its image must be the CLI's
# (`parhelion scene.blend`), pixel for pixel, and so match the scene's Cycles reference; the
# passes it fills into Blender's render result must be the CLI's too. Half size, as
# cmake/blend_test.cmake.
#
# MODE "frame" (default) or "animation": frames 1 and 2 with the camera keyframed to move
# (each frame its own export), then a render cancelled after 16 samples
# (PARHELION_TEST_BREAK_AT), which must end at once and still save its image.
set(ENV{PARHELION_CACHE} ${CMAKE_CURRENT_BINARY_DIR}/blend_cache)
set(ENV{PARHELION_BINARY} ${PARHELION})
set(OUT ${CMAKE_CURRENT_BINARY_DIR}/addon_${SCENE})
file(REMOVE_RECURSE ${OUT})
file(MAKE_DIRECTORY ${OUT})
set(BLEND ${SCENES}/blend/${SCENE}.blend)
set(BLENDER_ARGS -b --factory-startup ${BLEND} --python-exit-code 1 --python ${TOOLS_DIR}/addon_render.py
                 -E PARHELION)

function(blender)
  cmake_parse_arguments(B "" "LOG" "ARGS" ${ARGN})
  execute_process(COMMAND ${BLENDER} ${BLENDER_ARGS} ${B_ARGS} OUTPUT_VARIABLE out ERROR_VARIABLE out RESULT_VARIABLE rc)
  file(WRITE ${OUT}/${B_LOG}.log "${out}")
  if(NOT rc EQUAL 0 OR out MATCHES "Parhelion: (export failed|the |Error)")
    message(FATAL_ERROR "Blender failed (${B_LOG}):\n${out}")
  endif()
  set(blender_out "${out}" PARENT_SCOPE)
endfunction()

function(same a b what)
  execute_process(COMMAND ${DIFF} ${a} ${b} --max-mean 0 --max-block 0 OUTPUT_VARIABLE d RESULT_VARIABLE rc)
  if(NOT rc EQUAL 0 OR NOT d MATCHES "pixel RMSE: 0.00000")
    message(FATAL_ERROR "${what}:\n${d}")
  endif()
endfunction()

if(NOT MODE STREQUAL "animation")
  execute_process(COMMAND ${PARHELION} ${BLEND} --reexport --resolution-percentage 50
                          --passes depth,normal,position,denoise,denoising_specular_albedo,denoising_roughness,denoising_depth
                          --exr ${OUT}/cli.exr
                  RESULT_VARIABLE rc OUTPUT_QUIET)
  if(NOT rc EQUAL 0)
    message(FATAL_ERROR "parhelion failed on ${SCENE}.blend")
  endif()
  blender(LOG frame ARGS -o "${OUT}/frame_####" -f 1 -- --percentage 50 --check-passes ${OUT}/cli.exr ${OUT}/passes.txt)
  file(READ ${OUT}/passes.txt passes)
  if(NOT passes STREQUAL "ok")
    message(FATAL_ERROR "the add-on's passes differ from the CLI's:\n${passes}")
  endif()
  same(${OUT}/frame_0001.exr ${OUT}/cli.exr "the add-on's image differs from the CLI's")
  execute_process(
    COMMAND ${DIFF} ${OUT}/frame_0001.exr ${SCENES}/${SCENE}_cycles_half.exr --max-mean 0.002 --max-block ${MAX_BLOCK}
    RESULT_VARIABLE rc)
  if(NOT rc EQUAL 0)
    message(FATAL_ERROR "${SCENE}: the add-on's image does not match Cycles")
  endif()
  return()
endif()

# Region: the whole frame, then a render region cropped and pasted; the region's pixels
# must be the whole frame's (check_region.py).
if(MODE STREQUAL "region")
  set(border 0.13 0.21 0.71 0.86)
  blender(LOG full ARGS -o "${OUT}/full_####" -f 1 -- --percentage 25 --samples 16)
  blender(LOG crop ARGS -o "${OUT}/crop_####" -f 1 -- --percentage 25 --samples 16 --border ${border} --crop)
  blender(LOG paste ARGS -o "${OUT}/paste_####" -f 1 -- --percentage 25 --samples 16 --border ${border})
  execute_process(COMMAND ${BLENDER} -b --factory-startup --python-exit-code 1
                          --python ${TOOLS_DIR}/check_region.py --
                          ${OUT}/full_0001.exr ${OUT}/crop_0001.exr ${OUT}/paste_0001.exr ${border}
                  OUTPUT_VARIABLE out ERROR_VARIABLE out RESULT_VARIABLE rc)
  if(NOT rc EQUAL 0 OR NOT out MATCHES "@@REGION ok")
    message(FATAL_ERROR "render region:\n${out}")
  endif()
  return()
endif()

# Animation: frame 1 alone, then frames 1-2 with -a.
blender(LOG still ARGS -o "${OUT}/still_####" -f 1 -- --percentage 25 --samples 16 --move-camera)
blender(LOG anim ARGS -o "${OUT}/anim_####" -s 1 -e 2 -a -- --percentage 25 --samples 16 --move-camera)
string(REGEX MATCHALL "Parhelion: 16 samples" done "${blender_out}")
list(LENGTH done n)
if(NOT n EQUAL 4) # each render's line appears twice: printed, and as Blender's stats
  message(FATAL_ERROR "expected two 16-sample renders:\n${blender_out}")
endif()
same(${OUT}/anim_0001.exr ${OUT}/still_0001.exr "frame 1 of the animation differs from the still")
execute_process(COMMAND ${DIFF} ${OUT}/anim_0001.exr ${OUT}/anim_0002.exr OUTPUT_VARIABLE d)
if(d MATCHES "pixel RMSE: 0.00000")
  message(FATAL_ERROR "frame 2 is frame 1: the camera's keyframes were not followed")
endif()

# Cancel: a million samples, broken off after 16.
set(ENV{PARHELION_TEST_BREAK_AT} 16)
string(TIMESTAMP t0 "%s")
blender(LOG cancel ARGS -o "${OUT}/cancel_####" -f 1 -- --percentage 25 --samples 1000000)
string(TIMESTAMP t1 "%s")
unset(ENV{PARHELION_TEST_BREAK_AT})
if(NOT blender_out MATCHES "Parhelion: [0-9]+ samples in [0-9.]+ s [^\n]*cancelled")
  message(FATAL_ERROR "the render was not cancelled:\n${blender_out}")
endif()
math(EXPR secs "${t1} - ${t0}")
if(secs GREATER 30 OR NOT EXISTS ${OUT}/cancel_0001.exr)
  message(FATAL_ERROR "the cancelled render took ${secs} s or saved no image")
endif()
