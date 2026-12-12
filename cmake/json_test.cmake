# --json reports of parhelion and parhelion-diff (app/json_writer.h): a small
# CPU render reported to a file, its diff against itself reported to
# standard output, both parsed back.
set(PREFIX ${CMAKE_CURRENT_BINARY_DIR}/json_${SCENE})
execute_process(
  COMMAND ${PARHELION} --manifest ${SCENES}/${SCENE}.json --device cpu --spp 2 --width 64 --height 48
          --exr ${PREFIX}.exr --json ${PREFIX}.json
  RESULT_VARIABLE rc OUTPUT_QUIET ERROR_VARIABLE err)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "parhelion failed: ${err}")
endif()
file(READ ${PREFIX}.json rep)
string(JSON status GET "${rep}" status)
string(JSON spp GET "${rep}" spp)
string(JSON width GET "${rep}" width)
string(JSON taken GET "${rep}" samples_taken)
string(JSON exr GET "${rep}" outputs exr)
if(NOT status STREQUAL "ok" OR NOT spp EQUAL 2 OR NOT width EQUAL 64 OR NOT taken EQUAL 6144
   OR NOT exr STREQUAL "${PREFIX}.exr")
  message(FATAL_ERROR "unexpected render report: ${rep}")
endif()

# "-": the report alone on standard output, the usual text on standard error.
execute_process(
  COMMAND ${DIFF} ${PREFIX}.exr ${PREFIX}.exr --max-block 0.001 --json -
  RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err)
string(JSON pass GET "${out}" pass)
string(JSON block GET "${out}" block_rel)
if(NOT rc EQUAL 0 OR NOT pass OR NOT block EQUAL 0 OR NOT err MATCHES "block rel")
  message(FATAL_ERROR "unexpected diff report (exit ${rc}): ${out}")
endif()

# Errors before rendering still give a report.
execute_process(
  COMMAND ${PARHELION} --no-such-option --json -
  RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_QUIET)
string(JSON status GET "${out}" status)
if(NOT rc EQUAL 2 OR NOT status STREQUAL "error")
  message(FATAL_ERROR "unexpected error report (exit ${rc}): ${out}")
endif()
message("json reports: ok")
