# M5 step 2 (docs/PLAN.md 3.10): the kernel's closure list must give the
# image the fixed Principled lobes give. Renders 16 spp with all passes,
# once as usual and once with --closure-list (every lobe moved into the
# list), and compares the image and the denoising passes: max abs 1e-4
# (only the order of float sums differs).
set(PREFIX ${CMAKE_CURRENT_BINARY_DIR}/closure_list_${SCENE})
foreach(mode fixed list)
  set(flag "")
  if(mode STREQUAL "list")
    set(flag --closure-list)
  endif()
  execute_process(
    COMMAND ${PARHELION} --manifest ${SCENES}/${SCENE}.json ${flag} --spp 16 --passes all --exr ${PREFIX}_${mode}.exr
    RESULT_VARIABLE rc OUTPUT_QUIET ERROR_QUIET)
  if(NOT rc EQUAL 0)
    message(FATAL_ERROR "parhelion (${mode}) failed on ${SCENE}")
  endif()
endforeach()
foreach(layer "-" "Denoising Albedo" "Denoising Normal" "Normal")
  execute_process(
    COMMAND ${DIFF} ${PREFIX}_list.exr ${PREFIX}_fixed.exr --layer ${layer} --ref-layer ${layer} --max-abs 1e-4
    RESULT_VARIABLE rc OUTPUT_VARIABLE out)
  if(NOT rc EQUAL 0)
    message("${out}")
    message(FATAL_ERROR "${SCENE}: closure list differs from the fixed lobes (layer ${layer})")
  endif()
endforeach()
