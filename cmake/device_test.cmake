# The CPU reference device and Metal (single kernel) must agree on a scene
# loaded through its manifest (tests/cpu_vs_gpu.cpp covers plain glTF).
set(C ${CMAKE_CURRENT_BINARY_DIR}/${SCENE}_cpu.exr)
set(G ${CMAKE_CURRENT_BINARY_DIR}/${SCENE}_metal.exr)
set(ARGS --manifest ${SCENES}/${SCENE}.json --spp 8 --width 240 --height 135)
execute_process(COMMAND ${PARHELION} ${ARGS} --device cpu --exr ${C} RESULT_VARIABLE rc)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "parhelion (cpu) failed on ${SCENE}")
endif()
execute_process(COMMAND ${PARHELION} ${ARGS} --integrator mega --exr ${G} RESULT_VARIABLE rc)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "parhelion (metal) failed on ${SCENE}")
endif()
# Float differences between the CPU and GPU (fma, transcendentals) may
# change a few random walks; the images must still agree closely.
execute_process(COMMAND ${DIFF} ${C} ${G} --max-mean 0.001 --max-block 0.01 RESULT_VARIABLE rc)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "${SCENE}: CPU and Metal differ")
endif()
