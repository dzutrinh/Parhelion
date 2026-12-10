# Renders tests/scenes/${SCENE}.json twice on Metal: with k_render
# specialised to the scene's features, and with the generic pipeline
# (HELIOS_GENERIC). The feature gates only remove unreachable code, so the
# two images must be byte-identical (kernel/features.h).

set(A ${CMAKE_CURRENT_BINARY_DIR}/${SCENE}_specialised.exr)
set(B ${CMAKE_CURRENT_BINARY_DIR}/${SCENE}_generic.exr)
execute_process(COMMAND ${HELIOS} --manifest ${SCENES}/${SCENE}.json --spp 16 --exr ${A} RESULT_VARIABLE rc)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "helios failed on ${SCENE}")
endif()
execute_process(COMMAND ${CMAKE_COMMAND} -E env HELIOS_GENERIC=1
                        ${HELIOS} --manifest ${SCENES}/${SCENE}.json --spp 16 --exr ${B} RESULT_VARIABLE rc)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "helios (generic) failed on ${SCENE}")
endif()
execute_process(COMMAND ${CMAKE_COMMAND} -E compare_files ${A} ${B} RESULT_VARIABLE rc)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "${SCENE}: specialised and generic pipelines differ")
endif()
