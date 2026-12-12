# M5 step 1 (docs/PLAN.md 3.10): materials built from the manifest's node
# graphs must equal the glTF + manifest ones, and render the same image.
#   1. parhelion --materials compare: no graph material may differ.
#   2. 16 spp with --materials gltf and --materials graph-or-glTF (auto):
#      max abs difference 1e-6 (glTF rounds emission factor * strength), or
#      MAX_MEAN / MAX_BLOCK when given (graphs that run as bytecode), over
#      pixels up to IGNORE_ABOVE when that is given (fireflies).
set(PREFIX ${CMAKE_CURRENT_BINARY_DIR}/graph_${SCENE})
execute_process(
  COMMAND ${PARHELION} --manifest ${SCENES}/${SCENE}.json --materials compare --spp 1 --width 32 --height 16
          --exr ${PREFIX}_compare.exr
  RESULT_VARIABLE rc ERROR_VARIABLE err OUTPUT_QUIET)
message("${err}")
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "parhelion --materials compare failed on ${SCENE}")
endif()
if(NOT err MATCHES "compare: 0 of [0-9]+ graph materials differ")
  message(FATAL_ERROR "${SCENE}: graph materials differ from glTF")
endif()
foreach(src gltf auto)
  execute_process(
    COMMAND ${PARHELION} --manifest ${SCENES}/${SCENE}.json --materials ${src} --spp 16 --exr ${PREFIX}_${src}.exr
    RESULT_VARIABLE rc OUTPUT_QUIET)
  if(NOT rc EQUAL 0)
    message(FATAL_ERROR "parhelion --materials ${src} failed on ${SCENE}")
  endif()
endforeach()
if(DEFINED MAX_BLOCK)
  set(tolerance --max-mean ${MAX_MEAN} --max-block ${MAX_BLOCK})
  if(DEFINED IGNORE_ABOVE)
    list(APPEND tolerance --ignore-above ${IGNORE_ABOVE})
  endif()
else()
  set(tolerance --max-abs 1e-6)
endif()
execute_process(
  COMMAND ${DIFF} ${PREFIX}_auto.exr ${PREFIX}_gltf.exr ${tolerance}
  RESULT_VARIABLE rc)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "${SCENE}: graph materials render a different image")
endif()
