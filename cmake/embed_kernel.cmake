# Flattens kernel/kernel.metal and the headers it includes into a single MSL
# source, wrapped as a C++ raw string literal for device/metal/metal_device.mm.
#
# The C preprocessor resolves #include and the K_* macros with K_MSL defined.
# <metal_stdlib> is prepended afterwards so the host preprocessor never sees it.
# DEFINES: extra -D flags (the motion blur variant: -DK_MOTION=1).

execute_process(
  COMMAND ${CLANG} -E -P -x c -std=c11 -nostdinc -undef -DK_MSL=1 ${DEFINES}
          -I ${KERNEL_DIR} ${KERNEL_DIR}/kernel.metal
  OUTPUT_VARIABLE SRC
  ERROR_VARIABLE ERR
  RESULT_VARIABLE RC)

if(NOT RC EQUAL 0)
  message(FATAL_ERROR "Kernel preprocessing failed:\n${ERR}")
endif()

file(WRITE ${OUT}
  "R\"PARHELION_MSL(\n#include <metal_stdlib>\n#include <metal_raytracing>\nusing namespace metal;\nusing namespace raytracing;\n${SRC})PARHELION_MSL\"\n")
