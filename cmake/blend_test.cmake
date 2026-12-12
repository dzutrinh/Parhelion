# Renders ${SCENES}/blend/${SCENE}.blend through the .blend wrapper (app/blend.h,
# tools/blend_to_parhelion.py, headless Blender) and compares it with the scene's
# Cycles reference. The export cache lives in the build tree and is redone
# every run (--reexport), so the test covers the export too. Half size, as
# cmake/cycles_test.cmake.
set(ENV{PARHELION_CACHE} ${CMAKE_CURRENT_BINARY_DIR}/blend_cache)
set(OUT ${CMAKE_CURRENT_BINARY_DIR}/${SCENE}_blend_parhelion.exr)
execute_process(COMMAND ${PARHELION} ${SCENES}/blend/${SCENE}.blend --reexport --resolution-percentage 50 --exr ${OUT} RESULT_VARIABLE rc)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "parhelion failed on ${SCENE}.blend")
endif()
execute_process(
  COMMAND ${DIFF} ${OUT} ${SCENES}/${SCENE}_cycles_half.exr --max-mean 0.002 --max-block ${MAX_BLOCK}
  RESULT_VARIABLE rc)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "${SCENE}.blend: PARHELION does not match Cycles")
endif()
