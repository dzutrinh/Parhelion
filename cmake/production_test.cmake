# The M4 production still, end to end from the CLI: tests/scenes/production.json
# at its own settings with adaptive sampling, every pass and OIDN, written to
# EXR and PNG, then checked against Cycles (docs/PLAN.md section 10, M4).
#
# The sun's glints on the 0.03-roughness coat are a few pixels of value
# 100-1000 whose estimate varies by about 20% between runs, which swamps the
# block metric. So:
#   - "Noisy Image", whole image: mean within MAX_MEAN (catches glint energy;
#     noise 0.4%, a smooth coat gave 2.7%);
#   - "Noisy Image" without pixels above 5 (glints, emitters): mean within
#     0.2% and blocks within MAX_BLOCK (noise 2.1%);
#   - the denoised image without those pixels: lower pixel RMSE than the
#     noisy one, blocks within MAX_DENOISED_BLOCK (OIDN smooths; 3.9%).
# Exit code 77 (skipped) if OIDN is not installed.

set(DIR ${CMAKE_CURRENT_BINARY_DIR}/production)
file(MAKE_DIRECTORY ${DIR})
set(EXR ${DIR}/production.exr)
set(PNG ${DIR}/production.png)
# Full size: at half size the glints spread below the 5 cut and the mean
# outside them varies 0.27% between seeds, above its 0.2% bound.
set(REF ${SCENES}/production_cycles.exr)
file(REMOVE ${EXR} ${PNG})

execute_process(
  COMMAND ${PARHELION} --manifest ${SCENES}/production.json
          --adaptive-threshold 0.01 --denoiser oidn --passes all --exr ${EXR} --out ${PNG}
  RESULT_VARIABLE rc OUTPUT_VARIABLE so ERROR_VARIABLE se)
message("${so}${se}")
if(NOT rc EQUAL 0)
  if(se MATCHES "no libOpenImageDenoise")
    message("OIDN not found: skipped")
    cmake_language(EXIT 77)
  endif()
  message(FATAL_ERROR "parhelion failed on production")
endif()
if(NOT EXISTS ${PNG})
  message(FATAL_ERROR "no PNG written")
endif()

# Each layer must be present (parhelion-diff exits 2 on a missing layer).
foreach(layer Depth Position Normal "Denoising Albedo" "Denoising Normal" "Noisy Image")
  execute_process(COMMAND ${DIFF} ${EXR} ${EXR} --layer "${layer}" --max-abs 0
                  RESULT_VARIABLE rc OUTPUT_QUIET)
  if(NOT rc EQUAL 0)
    message(FATAL_ERROR "layer '${layer}' missing from ${EXR}")
  endif()
endforeach()

# Runs parhelion-diff, prints its output, fails with `what` on a non-zero exit;
# sets <prefix>_rmse.
function(check prefix what)
  execute_process(COMMAND ${DIFF} ${ARGN} OUTPUT_VARIABLE o RESULT_VARIABLE rc)
  message("${prefix}:\n${o}")
  if(NOT rc EQUAL 0)
    message(FATAL_ERROR "production: ${what}")
  endif()
  string(REGEX MATCH "pixel RMSE: *([0-9.eE+-]+)" _ "${o}")
  set(${prefix}_rmse ${CMAKE_MATCH_1} PARENT_SCOPE)
endfunction()

check(noisy_all "image mean differs from Cycles"
      ${EXR} ${REF} --layer "Noisy Image" --ref-layer - --max-mean ${MAX_MEAN})
check(noisy "differs from Cycles outside the glints"
      ${EXR} ${REF} --layer "Noisy Image" --ref-layer - --ignore-above 5
      --max-mean 0.002 --max-block ${MAX_BLOCK} --heatmap ${DIR}/production_diff.png)
check(denoised "denoised image differs from Cycles"
      ${EXR} ${REF} --ignore-above 5 --max-block ${MAX_DENOISED_BLOCK})
if(NOT noisy_rmse OR NOT denoised_rmse OR NOT denoised_rmse LESS noisy_rmse)
  message(FATAL_ERROR "denoising did not lower the RMSE (${noisy_rmse} -> ${denoised_rmse})")
endif()
message("RMSE vs Cycles without glints: noisy ${noisy_rmse}, denoised ${denoised_rmse}")
