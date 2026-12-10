# Renders tests/scenes/${SCENE}.json with HELIOS and compares it with the
# Cycles reference. Thresholds: docs/PLAN.md section 5.1.

# Optional: EXTRA (more helios options, e.g. --light-tree) and TAG (a
# suffix for the output names).
separate_arguments(EXTRA_ARGS UNIX_COMMAND "${EXTRA}")
set(OUT ${CMAKE_CURRENT_BINARY_DIR}/${SCENE}${TAG}_helios.exr)
if(NOT DEFINED MAX_BLOCK)
  set(MAX_BLOCK 0.005)
endif()
if(NOT DEFINED MAX_MEAN)
  set(MAX_MEAN 0.002)
endif()

execute_process(
  COMMAND ${HELIOS} --manifest ${SCENES}/${SCENE}.json ${EXTRA_ARGS} --exr ${OUT}
  RESULT_VARIABLE rc)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "helios failed on ${SCENE}")
endif()

execute_process(
  COMMAND ${DIFF} ${OUT} ${SCENES}/${SCENE}_cycles.exr
          --max-mean ${MAX_MEAN} --max-block ${MAX_BLOCK}
          --heatmap ${CMAKE_CURRENT_BINARY_DIR}/${SCENE}${TAG}_diff.png
  RESULT_VARIABLE rc)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "${SCENE}: HELIOS does not match Cycles")
endif()
