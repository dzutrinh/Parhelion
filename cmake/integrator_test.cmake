# Renders tests/scenes/${SCENE}.json with the megakernel and with the
# wavefront integrator (also with pixel ranges smaller than the image and
# with material sorting). They share the path stages and the random number
# stream, so the images agree up to the order of floating-point sums.

# Optional: EXTRA (more helios options) and TAG (output name suffix).
separate_arguments(EXTRA_ARGS UNIX_COMMAND "${EXTRA}")
set(M ${CMAKE_CURRENT_BINARY_DIR}/${SCENE}${TAG}_mega.exr)
execute_process(COMMAND ${HELIOS} --manifest ${SCENES}/${SCENE}.json --spp 16 ${EXTRA_ARGS} --integrator mega --exr ${M}
                RESULT_VARIABLE rc)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "helios (mega) failed on ${SCENE}")
endif()
foreach(variant plain HELIOS_WF_POOL=100000 HELIOS_WF_SORT=1)
  set(W ${CMAKE_CURRENT_BINARY_DIR}/${SCENE}${TAG}_wavefront.exr)
  set(ENVV "")
  if(NOT variant STREQUAL "plain")
    set(ENVV ${variant})
  endif()
  execute_process(COMMAND ${CMAKE_COMMAND} -E env ${ENVV}
                          ${HELIOS} --manifest ${SCENES}/${SCENE}.json --spp 16 ${EXTRA_ARGS} --integrator wavefront --exr ${W}
                  RESULT_VARIABLE rc)
  if(NOT rc EQUAL 0)
    message(FATAL_ERROR "helios (wavefront, ${variant}) failed on ${SCENE}")
  endif()
  execute_process(COMMAND ${DIFF} ${W} ${M} --max-mean 0.00001 --max-block 0.00001 RESULT_VARIABLE rc)
  if(NOT rc EQUAL 0)
    message(FATAL_ERROR "${SCENE}: wavefront (${variant}) differs from the megakernel")
  endif()
endforeach()
