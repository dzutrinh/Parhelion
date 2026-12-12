#pragma once

// Shader programs as generated Metal code (M5 step 9, docs/PLAN.md 3.10).
//
// The interpreter (kernel/svm/svm.h, svm_run) reads each op and its operand
// words from the program and dispatches on the opcode. Generated code runs
// the same programs as straight-line calls of svm_step, the kernel's one
// definition of every op, with the opcode and operand words w1..w4 written
// in as literals, so Metal folds the dispatch away and stack indices become
// constants. Constants, tables and other data words stay in the program
// buffer: a literal float would let the compiler fold arithmetic the
// interpreter does at run time and change results.
//
// Programs share a function when their ops, op positions and operand words
// w1..w4 match: they may differ in constants, tables and other words the
// kernel reads at run time (a graph used by several materials with other
// colours, say). Each call passes the program's own constant base and code
// start.
//
// The code goes after the kernel source of a per-scene library, as the
// definition of svm_gen_run; function constant 3 (k_svm_gen) turns it on.

#include "scene/pack.h"

#include <cstdint>
#include <string>

namespace parhelion {

// The tail of the base library's kernel source: svm_gen_run that covers no
// program.
extern const char* const kSvmGenStub;

struct SvmGenStats {
    uint32_t programs = 0;  // programs in the scene
    uint32_t generated = 0; // programs with generated code
    uint32_t functions = 0; // generated functions (programs that share one count once)
    uint32_t ops = 0;       // ops in generated code
};

// The tail of a per-scene library's kernel source: a function per distinct
// program and svm_gen_run with a case per program of ps (by start,
// KMaterial::svm_offset or vol_svm). Programs the interpreter would cut
// short (4096 ops) are left to it.
std::string svm_generate_msl(const PackedScene& ps, SvmGenStats* stats = nullptr);

} // namespace parhelion
