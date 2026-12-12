# Renders tests/scenes/${SCENE}.json with PARHELION and compares it with the
# Cycles reference. Thresholds: docs/PLAN.md section 5.1. Both at half size
# (--resolution-percentage 50, ${SCENE}_cycles_half.exr from
# tools/make_test_references.py): the same samples per pixel, so the 16x16
# block metric has the full-size noise floor at a quarter of the cost.
# FULL_SIZE=1: full size against ${SCENE}_cycles.exr, for scenes whose block
# error is fireflies (fewer blocks make it swing more between seeds).

# Optional: EXTRA (more parhelion options, e.g. --light-tree) and TAG (a
# suffix for the output names).
separate_arguments(EXTRA_ARGS UNIX_COMMAND "${EXTRA}")
if(FULL_SIZE)
  set(SIZE_ARGS "")
  set(REF ${SCENES}/${SCENE}_cycles.exr)
else()
  set(SIZE_ARGS --resolution-percentage 50)
  set(REF ${SCENES}/${SCENE}_cycles_half.exr)
endif()
set(OUT ${CMAKE_CURRENT_BINARY_DIR}/${SCENE}${TAG}_parhelion.exr)
if(NOT DEFINED MAX_BLOCK)
  set(MAX_BLOCK 0.005)
endif()
if(NOT DEFINED MAX_MEAN)
  set(MAX_MEAN 0.002)
endif()

execute_process(
  COMMAND ${PARHELION} --manifest ${SCENES}/${SCENE}.json ${SIZE_ARGS} ${EXTRA_ARGS} --exr ${OUT}
  RESULT_VARIABLE rc)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "parhelion failed on ${SCENE}")
endif()

execute_process(
  COMMAND ${DIFF} ${OUT} ${REF}
          --max-mean ${MAX_MEAN} --max-block ${MAX_BLOCK}
          --heatmap ${CMAKE_CURRENT_BINARY_DIR}/${SCENE}${TAG}_diff.png
  RESULT_VARIABLE rc)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "${SCENE}: PARHELION does not match Cycles")
endif()
