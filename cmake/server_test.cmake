# The render server (docs/PLAN.md 3.14 step 2, tools/server_test.py): its image
# must be the CLI's, byte for byte, also after a killed server was restarted.
# SCENE_ARGS: the scene options, separated by '|'.
string(REPLACE "|" ";" args "${SCENE_ARGS}")
set(ENV{PARHELION_CACHE} ${CMAKE_CURRENT_BINARY_DIR}/blend_cache)
set(OUT ${CMAKE_CURRENT_BINARY_DIR}/server_${NAME})
file(REMOVE_RECURSE ${OUT})
file(MAKE_DIRECTORY ${OUT})
execute_process(COMMAND ${PARHELION} ${args} --exr ${OUT}/cli.exr RESULT_VARIABLE rc OUTPUT_QUIET)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "the CLI render failed")
endif()
execute_process(COMMAND ${PYTHON} -I ${SOURCE_DIR}/tools/server_test.py --parhelion ${PARHELION} --out ${OUT} -- ${args}
                RESULT_VARIABLE rc)
if(NOT rc EQUAL 0)
  file(READ ${OUT}/server.log log)
  message(FATAL_ERROR "server test failed; server log:\n${log}")
endif()
foreach(img server server_restarted)
  execute_process(COMMAND ${CMAKE_COMMAND} -E compare_files ${OUT}/cli.exr ${OUT}/${img}.exr RESULT_VARIABLE rc)
  if(NOT rc EQUAL 0)
    message(FATAL_ERROR "${img}.exr differs from the CLI's image")
  endif()
endforeach()
