# Pipeline archives (MTLBinaryArchive, device/metal/metal_device.mm): a run
# with an empty cache compiles the kernels into archives; a second run must
# load every pipeline from them and give the same image. Runs with generated
# shader code too, so both kinds of library are covered.

set(CACHE_DIR ${CMAKE_CURRENT_BINARY_DIR}/archive_cache_${SCENE})
file(REMOVE_RECURSE ${CACHE_DIR})
set(ARGS --manifest ${SCENES}/${SCENE}.json --spp 8 --width 240 --height 135)
foreach(run 1 2)
  execute_process(COMMAND ${CMAKE_COMMAND} -E env PARHELION_VERBOSE=1 PARHELION_SVM_GEN=1
                          PARHELION_PIPELINE_CACHE=${CACHE_DIR}
                          ${PARHELION} ${ARGS} --exr ${CMAKE_CURRENT_BINARY_DIR}/${SCENE}_archive${run}.exr
                  RESULT_VARIABLE rc ERROR_VARIABLE log)
  if(NOT rc EQUAL 0)
    message(FATAL_ERROR "parhelion failed on ${SCENE} (run ${run}):\n${log}")
  endif()
  string(REGEX MATCHALL "pipeline archive [^\n]*" lines "${log}")
  list(LENGTH lines n)
  if(n LESS 2)
    message(FATAL_ERROR "run ${run}: expected the base and the generated library's archives:\n${log}")
  endif()
  if(run EQUAL 2)
    foreach(line ${lines})
      if(NOT line MATCHES ": [0-9]+ from the archive, 0 compiled")
        message(FATAL_ERROR "run 2 compiled pipelines the first run saved: ${line}")
      endif()
    endforeach()
  endif()
endforeach()
execute_process(COMMAND ${CMAKE_COMMAND} -E compare_files ${CMAKE_CURRENT_BINARY_DIR}/${SCENE}_archive1.exr
                        ${CMAKE_CURRENT_BINARY_DIR}/${SCENE}_archive2.exr RESULT_VARIABLE rc)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "${SCENE}: kernels from the archive give a different image")
endif()
file(REMOVE_RECURSE ${CACHE_DIR})
