# Denoiser tests (film/denoise.h) on a 16-spp Cornell box.
#   MODE=quality: --denoiser ${DENOISER} must lower the pixel RMSE against
#                 Cycles' image and keep the mean within MAX_MEAN.
#   MODE=runs:    --denoiser ${DENOISER} must succeed and keep the mean
#                 within MAX_MEAN.
#   MODE=plugin:  the plugin ${PLUGIN} through `plugin:` and through `cmd:`
#                 (parhelion-denoise on EXR files) must give the same image.
# Exit code 77 (skipped) if OIDN is not installed.

set(DIR ${CMAKE_CURRENT_BINARY_DIR}/denoise_${MODE})
file(MAKE_DIRECTORY ${DIR})
set(REF ${SCENES}/cornell_cycles.exr)

function(render out)
  execute_process(COMMAND ${PARHELION} --manifest ${SCENES}/cornell.json --spp 16 ${ARGN} --exr ${out}
                  RESULT_VARIABLE rc OUTPUT_VARIABLE so ERROR_VARIABLE se)
  if(NOT rc EQUAL 0)
    if(se MATCHES "no libOpenImageDenoise")
      message("OIDN not found: skipped")
      cmake_language(EXIT 77)
    endif()
    message(FATAL_ERROR "parhelion ${ARGN} failed: ${se}")
  endif()
endfunction()

# Prints parhelion-diff's output; sets <prefix>_rmse and <prefix>_mean (%).
function(diff a b prefix)
  execute_process(COMMAND ${DIFF} ${a} ${b} OUTPUT_VARIABLE o RESULT_VARIABLE rc)
  message("${a}:\n${o}")
  string(REGEX MATCH "pixel RMSE: *([0-9.eE+-]+)" _ "${o}")
  set(${prefix}_rmse ${CMAKE_MATCH_1} PARENT_SCOPE)
  string(REGEX MATCH "mean rel: *([0-9.eE+-]+)%" _ "${o}")
  set(${prefix}_mean ${CMAKE_MATCH_1} PARENT_SCOPE)
endfunction()

if(MODE STREQUAL "plugin")
  render(${DIR}/direct.exr --denoiser plugin:${PLUGIN})
  render(${DIR}/cmd.exr
         --denoiser "cmd:${DENOISE_TOOL} --color {color} --albedo {albedo} --normal {normal} --output {output} --denoiser plugin:${PLUGIN}")
  execute_process(COMMAND ${DIFF} ${DIR}/cmd.exr ${DIR}/direct.exr --max-mean 0.000001 --max-block 0.000001
                  RESULT_VARIABLE rc)
  if(NOT rc EQUAL 0)
    message(FATAL_ERROR "plugin: and cmd: gave different images")
  endif()
  render(${DIR}/noisy.exr)
  execute_process(COMMAND ${DIFF} ${DIR}/direct.exr ${DIR}/noisy.exr --max-block 0.0001 RESULT_VARIABLE rc
                  OUTPUT_QUIET)
  if(rc EQUAL 0)
    message(FATAL_ERROR "the plugin did not change the image")
  endif()
  return()
endif()

render(${DIR}/noisy.exr)
render(${DIR}/denoised.exr --denoiser ${DENOISER})
diff(${DIR}/noisy.exr ${REF} noisy)
diff(${DIR}/denoised.exr ${REF} den)
if(MODE STREQUAL "quality" AND NOT den_rmse LESS noisy_rmse)
  message(FATAL_ERROR "${DENOISER}: RMSE ${den_rmse} is not below the noisy ${noisy_rmse}")
endif()
if(den_mean GREATER MAX_MEAN)
  message(FATAL_ERROR "${DENOISER}: mean off by ${den_mean}% (max ${MAX_MEAN}%)")
endif()
