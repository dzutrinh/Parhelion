# Renders tests/scenes/${SCENE}.json on Metal with the shader programs run
# by the interpreter and as generated code (PARHELION_SVM_GEN=1,
# scene/svm_msl.h), with both integrators. Generated code calls the
# interpreter's own op code (svm_step), so the images must be byte-identical.
# The generated run must say it generated code: a library that fails to
# build falls back to the interpreter, which would pass trivially.
#
# MODE: sync (default; PARHELION_SYNC_COMPILE), async (built in the
# background, as in normal use; single kernel only) or fail (a forced
# compile error: the run must fall back to the interpreter and say so).

if(NOT MODE)
  set(MODE sync)
endif()
set(ARGS --manifest ${SCENES}/${SCENE}.json --spp 8 --width 240 --height 135)
set(GEN_ENV PARHELION_SVM_GEN=1)
set(INTEGRATORS mega wavefront)
if(MODE STREQUAL "sync")
  list(APPEND GEN_ENV PARHELION_SYNC_COMPILE=1)
else()
  set(INTEGRATORS mega)
  if(MODE STREQUAL "fail")
    list(APPEND GEN_ENV PARHELION_SVM_GEN_FAIL=1)
  endif()
endif()
foreach(integrator ${INTEGRATORS})
  set(A ${CMAKE_CURRENT_BINARY_DIR}/${SCENE}_${integrator}_interp.exr)
  set(B ${CMAKE_CURRENT_BINARY_DIR}/${SCENE}_${integrator}_svmgen_${MODE}.exr)
  execute_process(COMMAND ${CMAKE_COMMAND} -E env PARHELION_SYNC_COMPILE=1
                          ${PARHELION} ${ARGS} --integrator ${integrator} --exr ${A} RESULT_VARIABLE rc)
  if(NOT rc EQUAL 0)
    message(FATAL_ERROR "parhelion (${integrator}) failed on ${SCENE}")
  endif()
  execute_process(COMMAND ${CMAKE_COMMAND} -E env ${GEN_ENV}
                          ${PARHELION} ${ARGS} --integrator ${integrator} --exr ${B}
                  RESULT_VARIABLE rc ERROR_VARIABLE log)
  if(NOT rc EQUAL 0)
    message(FATAL_ERROR "parhelion (${integrator}, generated code) failed on ${SCENE}:\n${log}")
  endif()
  if(MODE STREQUAL "fail")
    if(NOT log MATCHES "generated shader code failed, using the interpreter")
      message(FATAL_ERROR "${SCENE}: a failed build of generated code was not reported:\n${log}")
    endif()
  elseif(NOT log MATCHES "generated shader code for ([0-9]+) of ([0-9]+) programs")
    message(FATAL_ERROR "${SCENE} (${integrator}): no generated shader code:\n${log}")
  endif()
  if(NOT MODE STREQUAL "fail" AND NOT CMAKE_MATCH_1 STREQUAL CMAKE_MATCH_2)
    message(FATAL_ERROR "${SCENE} (${integrator}): generated code covers ${CMAKE_MATCH_1} of ${CMAKE_MATCH_2} programs")
  endif()
  execute_process(COMMAND ${CMAKE_COMMAND} -E compare_files ${A} ${B} RESULT_VARIABLE rc)
  if(NOT rc EQUAL 0)
    message(FATAL_ERROR "${SCENE} (${integrator}): generated code and the interpreter differ")
  endif()
endforeach()
