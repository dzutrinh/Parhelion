# Adaptive sampling (threshold 0.01) on ${SCENE}: both integrators give the
# same image, it still matches the Cycles reference (rendered without
# adaptive sampling), and it takes fewer than MAX_PERCENT of the samples.

set(W ${CMAKE_CURRENT_BINARY_DIR}/${SCENE}_adaptive_wavefront.exr)
set(M ${CMAKE_CURRENT_BINARY_DIR}/${SCENE}_adaptive_mega.exr)
foreach(pair "wavefront;${W}" "mega;${M}")
  list(GET pair 0 integrator)
  list(GET pair 1 out)
  execute_process(COMMAND ${PARHELION} --manifest ${SCENES}/${SCENE}.json --adaptive-threshold 0.01
                          --resolution-percentage 50 --integrator ${integrator} --exr ${out}
                  OUTPUT_VARIABLE log RESULT_VARIABLE rc)
  if(NOT rc EQUAL 0)
    message(FATAL_ERROR "parhelion (${integrator}) failed on ${SCENE}")
  endif()
  string(REGEX MATCH "average [0-9.]+ spp \\(([0-9]+)%" m "${log}")
  if(NOT m OR CMAKE_MATCH_1 GREATER ${MAX_PERCENT})
    message(FATAL_ERROR "${SCENE} (${integrator}): adaptive sampling took ${CMAKE_MATCH_1}% of the samples")
  endif()
endforeach()
execute_process(COMMAND ${DIFF} ${W} ${M} --max-mean 0.00001 --max-block 0.00001 RESULT_VARIABLE rc)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "${SCENE}: adaptive wavefront differs from the megakernel")
endif()
execute_process(COMMAND ${DIFF} ${W} ${SCENES}/${SCENE}_cycles_half.exr --max-mean 0.002 --max-block 0.005 RESULT_VARIABLE rc)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "${SCENE}: adaptive render does not match Cycles")
endif()
