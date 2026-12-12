#include "scene/svm_msl.h"
#include "kernel/svm/types.h"

#include <algorithm>
#include <cstdio>
#include <map>
#include <vector>

namespace parhelion {

// kernel/svm/svm.h's declaration of svm_gen_run after preprocessing for
// Metal (K_NOINLINE, KG_PARAMS, K_OUT). A mismatch fails every Metal library
// build, so the base library's compile at start-up checks it.
static const char* const kSignature =
    "__attribute__((noinline)) static bool svm_gen_run(KernelScene sc, instance_acceleration_structure accel, "
    "Camera cam, Surface s, float3 wi, SvmPath sp, thread SvmResult& r, thread ClosureList& L, bool build, "
    "uint caustics_off)";

static std::string stub()
{
    return std::string("\n// Generated shader code (scene/svm_msl.cpp): none in the base library.\n") + kSignature +
           "\n{\n    return false;\n}\n";
}

static const std::string kStub = stub();
const char* const kSvmGenStub = kStub.c_str();

// The interpreter's limit on ops per program (svm_run's guard).
static constexpr size_t kMaxOps = 4095;

// Ops too large to copy into every use: generated code calls them
// (svm_step_call, one compiled copy per opcode).
static bool called(uint32_t opcode)
{
    return opcode == K_SVM_PRINCIPLED || opcode == K_SVM_CLOSURE || opcode == K_SVM_VOLUME;
}

std::string svm_generate_msl(const PackedScene& ps, SvmGenStats* stats)
{
    SvmGenStats st;
    st.programs = uint32_t(ps.svm_programs.size());

    // Group the programs by what generated code writes in as literals: each
    // op's position from the code start and its words w0..w4.
    struct Group {
        const PackedScene::SvmProgram* first = nullptr; // whose words the function is written from
        uint32_t code = 0;                              // its code start
        uint32_t stack = 1;                             // most stack slots of the group's programs
        std::vector<std::pair<uint32_t, uint32_t>> uses; // (constant base, code start) per program
    };
    std::vector<Group> groups;
    std::map<std::vector<uint32_t>, size_t> by_key;
    std::vector<std::pair<uint32_t, size_t>> cases; // (program start, group)
    for (const PackedScene::SvmProgram& p : ps.svm_programs) {
        // The op list must start at the program's first op (a copy of a
        // material that drops it would leave the program unrun), and every
        // op's w1..w4 must be inside svm (programs end in K_SVM_END and four
        // zero words, svm_compiler.cpp).
        if (p.ops.empty() || p.ops.size() > kMaxOps || p.start + 1u >= ps.svm.size())
            continue;
        uint32_t code = p.start + 1u + ps.svm[p.start];
        if (p.ops[0] != code || size_t(p.ops.back()) + 4u >= ps.svm.size())
            continue;
        std::vector<uint32_t> key;
        key.reserve(p.ops.size() * 6);
        for (uint32_t pc : p.ops) {
            key.push_back(pc - code);
            key.insert(key.end(), &ps.svm[pc], &ps.svm[pc] + 5);
        }
        auto [it, added] = by_key.try_emplace(std::move(key), groups.size());
        if (added) {
            Group g;
            g.first = &p;
            g.code = code;
            groups.push_back(g);
        }
        Group& g = groups[it->second];
        g.stack = std::max(g.stack, p.stack);
        g.uses.push_back({p.start + 1u, code});
        cases.push_back({p.start, it->second});
        st.generated++;
    }

    std::string out;
    out.reserve(256 + ps.svm.size() * 24);
    out += "\n// Generated shader code (scene/svm_msl.cpp): a function per distinct program.\n";
    char line[512];
    for (size_t gi = 0; gi < groups.size(); gi++) {
        const Group& g = groups[gi];
        // Shared functions stay calls; a function with one use is inlined.
        std::snprintf(line, sizeof line,
                      "%s bool svm_gen_%zu(KernelScene sc, instance_acceleration_structure accel, Camera cam, "
                      "thread Surface& s, float3 wi, SvmPath sp, thread SvmResult& r, thread ClosureList& L, bool build, "
                      "uint caustics_off, uint cbase, uint code)\n"
                      "{\n"
                      "    SvmProg pr;\n"
                      "    pr.p = sc.svm;\n"
                      "    pr.cbase = cbase;\n"
                      "    float stack[%u];\n",
                      g.uses.size() > 1 ? "__attribute__((noinline)) static" : "static inline", gi, g.stack);
        out += line;
        for (uint32_t pc : g.first->ops) {
            const uint32_t* w = &ps.svm[pc];
            uint32_t opcode = w[0] & 0xFFu;
            std::snprintf(line, sizeof line,
                          "    if (%s<%uu>(sc, accel, cam, s, wi, sp, pr, code + %uu, 0x%08xu, 0x%08xu, 0x%08xu, 0x%08xu, "
                          "0x%08xu, stack, r, L, build, caustics_off) == 0u)\n"
                          "        return true;\n",
                          called(opcode) ? "svm_step_call" : "svm_step", opcode, pc - g.code, w[0], w[1], w[2], w[3],
                          w[4]);
            out += line;
        }
        out += "    return true;\n}\n\n";
        st.functions++;
        st.ops += uint32_t(g.first->ops.size());
    }

    out += kSignature;
    out += "\n{\n    switch (r.m.svm_offset) {\n";
    for (const auto& [start, gi] : cases) {
        std::snprintf(line, sizeof line,
                      "    case %uu:\n"
                      "        return svm_gen_%zu(sc, accel, cam, s, wi, sp, r, L, build, caustics_off, %uu, %uu);\n",
                      start, gi, start + 1u, start + 1u + ps.svm[start]);
        out += line;
    }
    out += "    default:\n        return false;\n    }\n}\n";
    if (stats)
        *stats = st;
    return out;
}

} // namespace parhelion
