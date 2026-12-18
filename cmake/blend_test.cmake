# Renders ${SCENES}/blend/${SCENE}.blend through the .blend wrapper (app/blend.h,
# blend_export.py, headless Blender) and compares it with the scene's
# Cycles reference. The export cache lives in the build tree and is redone
# every run (--reexport), so the test covers the export too. Half size, as
# cmake/cycles_test.cmake.
set(ENV{PARHELION_CACHE} ${CMAKE_CURRENT_BINARY_DIR}/blend_cache)
# VIEW: one view of a stereo or multi-view scene (--camera-view), against that view's reference.
set(OUT ${CMAKE_CURRENT_BINARY_DIR}/${SCENE}_blend_parhelion.exr)
# NO_OPENSUBDIV: export as for a renderer built without OpenSubdiv (export.py
# renderer_features: uniform subdivision for Adaptive Subdivision), cached apart.
if(NO_OPENSUBDIV)
  set(ENV{PARHELION_OPENSUBDIV} 0)
  set(ENV{PARHELION_CACHE} ${CMAKE_CURRENT_BINARY_DIR}/blend_cache_no_opensubdiv)
  set(OUT ${CMAKE_CURRENT_BINARY_DIR}/${SCENE}_no_opensubdiv_blend_parhelion.exr)
endif()
set(REF ${SCENES}/${SCENE}_cycles_half.exr)
set(VIEW_ARGS)
if(DEFINED VIEW)
  set(OUT ${CMAKE_CURRENT_BINARY_DIR}/${SCENE}_${VIEW}_blend_parhelion.exr)
  set(REF ${SCENES}/${SCENE}_cycles_half_${VIEW}.exr)
  set(VIEW_ARGS --camera-view ${VIEW})
endif()
if(NOT DEFINED MAX_MEAN)
  set(MAX_MEAN 0.002)
endif()
execute_process(COMMAND ${PARHELION} ${SCENES}/blend/${SCENE}.blend --reexport --resolution-percentage 50 ${VIEW_ARGS}
                        --exr ${OUT} RESULT_VARIABLE rc)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "parhelion failed on ${SCENE}.blend")
endif()
set(BLOCK_ARGS)
if(DEFINED BLOCK)
  set(BLOCK_ARGS --block ${BLOCK})
endif()
execute_process(
  COMMAND ${DIFF} ${OUT} ${REF} --max-mean ${MAX_MEAN} --max-block ${MAX_BLOCK} ${BLOCK_ARGS}
  RESULT_VARIABLE rc)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "${SCENE}.blend: PARHELION does not match Cycles")
endif()
# PASSES: render passes against the reference's multilayer EXR (<scene>_cycles_half_passes.exr,
# make_blend_tests.py), each "layer|max_mean|max_block" (Blender's layer
# ViewLayer.<layer>; Parhelion's <layer>). A max_mean of "abs:X" compares the mean absolute
# difference instead (data passes, where the relative mean is meaningless). Entries are
# separated by commas (add_test would split semicolons).
string(REPLACE "," ";" PASSES "${PASSES}")
foreach(p IN LISTS PASSES)
  string(REPLACE "|" ";" f "${p}")
  list(GET f 0 layer)
  list(GET f 1 pmean)
  list(GET f 2 pblock)
  if(pmean MATCHES "^abs:(.*)")
    set(metric --max-abs ${CMAKE_MATCH_1})
  else()
    set(metric --max-mean ${pmean})
  endif()
  execute_process(
    COMMAND ${DIFF} ${OUT} ${SCENES}/${SCENE}_cycles_half_passes.exr --layer ${layer} --ref-layer ViewLayer.${layer}
            ${metric} --max-block ${pblock}
    RESULT_VARIABLE rc)
  if(NOT rc EQUAL 0)
    list(APPEND failed "${layer}")
  endif()
endforeach()
if(failed)
  message(FATAL_ERROR "${SCENE}.blend: passes do not match Cycles: ${failed}")
endif()
if(ALPHA)
  execute_process(
    COMMAND ${DIFF} ${OUT} ${REF} --layer A --max-block ${MAX_BLOCK} --max-abs 0.01
    RESULT_VARIABLE rc)
  if(NOT rc EQUAL 0)
    message(FATAL_ERROR "${SCENE}.blend: PARHELION's alpha does not match Cycles'")
  endif()
endif()
