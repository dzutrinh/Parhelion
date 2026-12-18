# Render passes (kernel/passes.h) against Cycles' passes for ${SCENE}
# (tests/scenes/${SCENE}_cycles_passes.exr, made by
# make_reference_scenes.py --pass-refs), and wavefront against
# megakernel passes. Thresholds are mean absolute differences; Depth and
# Position come from sample 0, so edge pixels differ with the jitter.

set(W ${CMAKE_CURRENT_BINARY_DIR}/${SCENE}_passes_wavefront.exr)
set(M ${CMAKE_CURRENT_BINARY_DIR}/${SCENE}_passes_mega.exr)
set(REF ${SCENES}/${SCENE}_cycles_passes.exr)
# The megakernel also writes the rest of Cycles' Denoising Data (extended passes).
foreach(pair "wavefront;${W};all" "mega;${M};all,denoising_specular_albedo,denoising_roughness,denoising_depth")
  list(GET pair 0 integrator)
  list(GET pair 1 out)
  list(GET pair 2 words)
  execute_process(COMMAND ${PARHELION} --manifest ${SCENES}/${SCENE}.json --spp 1024 --passes ${words}
                          --integrator ${integrator} --exr ${out}
                  RESULT_VARIABLE rc)
  if(NOT rc EQUAL 0)
    message(FATAL_ERROR "parhelion (${integrator}) failed on ${SCENE}")
  endif()
endforeach()

function(check name)
  execute_process(COMMAND ${DIFF} ${ARGN} RESULT_VARIABLE rc)
  if(NOT rc EQUAL 0)
    message(FATAL_ERROR "${SCENE}: ${name} differs")
  endif()
endfunction()

check("Normal vs Cycles" ${W} ${REF} --layer Normal --ref-layer ViewLayer.Normal --gltf-to-blender --max-abs 0.003)
check("Position vs Cycles" ${W} ${REF} --layer Position --ref-layer ViewLayer.Position --gltf-to-blender --max-abs 0.01)
check("Depth vs Cycles" ${W} ${REF} --layer Depth --ref-layer ViewLayer.Depth --ignore-above 1e9 --max-abs 0.02)
check("Denoising Normal vs Cycles" ${W} ${REF} --layer "Denoising Normal" --ref-layer "ViewLayer.Denoising Normal" --max-abs 0.002)
# Albedo: PARHELION' per-lobe albedo is an approximation of Cycles' (kernel/passes.h).
check("Denoising Albedo vs Cycles" ${W} ${REF} --layer "Denoising Albedo" --ref-layer "ViewLayer.Denoising Albedo" --max-abs 0.01)
check("Denoising Specular Albedo vs Cycles" ${M} ${REF} --layer "Denoising Specular Albedo"
      --ref-layer "ViewLayer.Denoising Specular Albedo" --max-abs 0.02)
check("Denoising Roughness vs Cycles" ${M} ${REF} --layer "Denoising Roughness"
      --ref-layer "ViewLayer.Denoising Roughness" --max-abs 0.02)
check("Denoising Depth vs Cycles" ${M} ${REF} --layer "Denoising Depth" --ref-layer "ViewLayer.Denoising Depth" --ignore-above 1e9 --max-abs 0.05)
foreach(layer Normal Position Depth "Denoising Normal" "Denoising Albedo")
  check("${layer} wavefront vs megakernel" ${W} ${M} --layer "${layer}" --max-abs 0.00001)
endforeach()
