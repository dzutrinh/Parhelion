# M5 step 3 (docs/PLAN.md 3.10): materials compiled to SVM bytecode render the
# image of the fixed Principled path. 16 spp with --materials svm (bytecode
# first) and the default (fixed path first); max abs difference MAX_ABS.
set(PREFIX ${CMAKE_CURRENT_BINARY_DIR}/svm_${SCENE})
if(NOT DEFINED MAX_ABS)
  set(MAX_ABS 1e-5)
endif()
foreach(src svm auto)
  execute_process(
    COMMAND ${PARHELION} --manifest ${SCENES}/${SCENE}.json --materials ${src} --spp 16 --exr ${PREFIX}_${src}.exr
    RESULT_VARIABLE rc OUTPUT_QUIET ERROR_VARIABLE err)
  if(NOT rc EQUAL 0)
    message(FATAL_ERROR "parhelion --materials ${src} failed on ${SCENE}: ${err}")
  endif()
  if(src STREQUAL "svm")
    string(REGEX MATCH "materials: [^\n]*" line "${err}")
    message("${line}")
  endif()
endforeach()
execute_process(
  COMMAND ${DIFF} ${PREFIX}_svm.exr ${PREFIX}_auto.exr --max-abs ${MAX_ABS}
  RESULT_VARIABLE rc)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "${SCENE}: bytecode materials render a different image")
endif()
