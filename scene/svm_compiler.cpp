#include "scene/svm_compiler.h"

#include "kernel/svm/svm.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace helios {

namespace fs = std::filesystem;
using json::Value;

uint32_t svm_attribute_id(Scene& scene, const std::string& name)
{
    for (size_t i = 0; i < scene.attribute_names.size(); i++)
        if (scene.attribute_names[i] == name)
            return uint32_t(i + 1);
    scene.attribute_names.push_back(name);
    return uint32_t(scene.attribute_names.size());
}

namespace {

struct CompileError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Socket value kinds. Colour and vector both take three stack slots; they
// differ only in how they convert to a float.
enum class T { F, V, C };

int width(T t) { return t == T::F ? 1 : 3; }

// A value: a stack slot, or a constant known to the compiler.
struct Ref {
    T t = T::F;
    bool is_const = false;
    uint32_t slot = K_SVM_NONE;
    float v[3] = {0, 0, 0};
};

Ref constant(T t, float a, float b = 0, float c = 0)
{
    Ref r;
    r.t = t;
    r.is_const = true;
    r.v[0] = a;
    r.v[1] = t == T::F ? 0 : b;
    r.v[2] = t == T::F ? 0 : c;
    return r;
}

uint32_t fbits(float f)
{
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

uint32_t pack2(uint32_t a, uint32_t b) { return (a & 0xFFFFu) | (b << 16); }

template <typename E>
uint32_t enum_of(const std::string& s, std::initializer_list<std::pair<const char*, E>> table, const char* what)
{
    for (const auto& [name, v] : table)
        if (s == name)
            return uint32_t(v);
    throw CompileError(std::string(what) + " " + s + " is not supported");
}

class Compiler {
public:
    Compiler(const ShaderGraph& g, const SvmCompileInputs& in, Scene& scene, GraphImages& images)
        : g_(g), in_(in), scene_(scene), images_(images)
    {
        for (const ShaderLink& l : g.links)
            used_.insert({l.from, l.from_socket});
    }

    void compile(Material& m);

private:
    const ShaderGraph& g_;
    const SvmCompileInputs& in_;
    Scene& scene_;
    GraphImages& images_;
    std::vector<float> consts_;
    std::vector<uint32_t> code_;
    uint32_t next_slot_ = 0;
    std::set<std::pair<int, std::string>> used_;
    std::map<std::pair<int, std::string>, Ref> memo_;
    std::set<int> busy_;
    std::map<int, std::string> sig_;
    std::vector<std::pair<size_t, uint32_t>> op_features_; // code position, K_FEAT_SVM_*
    uint32_t extra_features_ = 0;                          // K_FEAT_SVM_IMAGE_X
    std::pair<size_t, Ref> uv_memo_{SIZE_MAX, {}}, position_memo_{SIZE_MAX, {}}; // code position, value

    // ---- Cycles node deduplication

    static void dump(const Value& v, std::string& out, bool skip_name = false)
    {
        switch (v.type()) {
        case Value::Type::Null: out += "n"; break;
        case Value::Type::Bool: out += v.boolean() ? "t" : "f"; break;
        case Value::Type::Number: {
            char buf[32];
            std::snprintf(buf, sizeof buf, "%.9g", v.num());
            out += buf;
            break;
        }
        case Value::Type::String: out += '"' + v.str() + '"'; break;
        case Value::Type::Array:
            out += '[';
            for (const Value& e : v.arr()) {
                dump(e, out);
                out += ',';
            }
            out += ']';
            break;
        case Value::Type::Object:
            out += '{';
            for (const auto& [k, e] : v.members()) {
                if (skip_name && k == "name")
                    continue; // Cycles keys file images by path, not by Blender datablock
                out += k + ':';
                dump(e, out, k == "image");
                out += ',';
            }
            out += '}';
            break;
        }
    }

    // Cycles merges nodes of equal type, properties and inputs (linked
    // inputs from merged nodes) before compiling (ShaderGraph::
    // deduplicate_nodes). Nodes with equal keys here are merged there.
    const std::string& signature(int id)
    {
        if (auto it = sig_.find(id); it != sig_.end())
            return it->second;
        sig_[id] = "#" + std::to_string(id); // placeholder: cycles end at a unique key
        const ShaderNode& n = node(id);
        std::string s = n.type + '|';
        dump(n.props, s);
        s += '|';
        std::map<std::string, std::string> ins;
        for (const auto& [k, v] : n.inputs.members()) {
            std::string d;
            dump(v, d);
            ins[k] = '=' + d;
        }
        for (const ShaderLink& l : g_.links)
            if (l.to == id)
                ins[l.to_socket] = '<' + signature(l.from) + '.' + l.from_socket;
        for (const auto& [k, v] : ins)
            s += k + v + ';';
        return sig_[id] = s;
    }

    // Whether socket of n, or of a node Cycles merges with n, is linked.
    bool used_merged(const ShaderNode& n, const char* socket)
    {
        if (used(n, socket))
            return true;
        const std::string key = signature(n.id);
        for (const ShaderNode& m : g_.nodes)
            if (m.id != n.id && m.type == n.type && used(m, socket) && signature(m.id) == key)
                return true;
        return false;
    }

    // ---- emission helpers

    // Operand reference of r (constants are added to the table here).
    uint32_t R(const Ref& r)
    {
        if (!r.is_const)
            return r.slot;
        uint32_t i = uint32_t(consts_.size());
        for (int k = 0; k < width(r.t); k++)
            consts_.push_back(r.v[k]);
        if (consts_.size() >= 0x7FFFu)
            throw CompileError("too many constants");
        return K_SVM_CONST + i;
    }

    Ref alloc(T t)
    {
        Ref r;
        r.t = t;
        r.slot = next_slot_;
        next_slot_ += uint32_t(width(t));
        if (next_slot_ > K_SVM_STACK_SIZE)
            throw CompileError("graph needs more than " + std::to_string(K_SVM_STACK_SIZE) + " stack slots");
        return r;
    }

    Ref none(T t)
    {
        Ref r;
        r.t = t;
        return r;
    }

    // Kernel feature that compiles an opcode in (kernel/features.h).
    static uint32_t op_feature(uint32_t opcode)
    {
        switch (opcode) {
        case K_SVM_TEX_COORD:
        case K_SVM_GEOMETRY:
        case K_SVM_ATTR:
        case K_SVM_VERTEX_COLOR:
        case K_SVM_OBJECT_INFO: return K_FEAT_SVM_COORD;
        case K_SVM_IMAGE:
        case K_SVM_ENVIRONMENT: return K_FEAT_SVM_IMAGE;
        case K_SVM_NORMAL_MAP:
        case K_SVM_TANGENT: return K_FEAT_SVM_NMAP;
        case K_SVM_PRINCIPLED:
        case K_SVM_EMISSION:
        case K_SVM_END: return K_FEAT_SVM;
        default: return K_FEAT_SVM_UTIL;
        }
    }

    void op(uint32_t opcode, uint32_t params = 0)
    {
        op_features_.push_back({code_.size(), op_feature(opcode)});
        code_.push_back(opcode | (params << 8));
    }
    void word(uint32_t w) { code_.push_back(w); }

    // Pure nodes whose inputs are all constants run on the host now (the
    // kernel's own code, kernel/svm/svm.h) and become constants.
    struct Mark {
        size_t code;
        uint32_t slot;
    };
    Mark mark() const { return {code_.size(), next_slot_}; }

    void fold(Mark m, std::initializer_list<Ref*> outs)
    {
        std::vector<uint32_t> prog;
        prog.push_back(uint32_t(consts_.size()));
        for (float f : consts_)
            prog.push_back(fbits(f));
        prog.insert(prog.end(), code_.begin() + long(m.code), code_.end());
        prog.insert(prog.end(), {K_SVM_END, 0u, 0u});
        kernel::KernelScene sc{};
        sc.svm = prog.data();
        kernel::SvmResult r{};
        r.m.svm_offset = 0;
        float stack[K_SVM_STACK_SIZE] = {};
        kernel::svm_run(sc, kernel::Camera{}, kernel::Surface{}, kernel::float3{0, 0, 1}, stack, r);
        for (Ref* o : outs) {
            if (o->slot == K_SVM_NONE)
                continue;
            Ref c = constant(o->t, stack[o->slot], o->t == T::F ? 0 : stack[o->slot + 1],
                             o->t == T::F ? 0 : stack[o->slot + 2]);
            *o = c;
        }
        code_.resize(m.code);
        while (!op_features_.empty() && op_features_.back().first >= m.code)
            op_features_.pop_back();
        for (auto* memo : {&uv_memo_, &position_memo_})
            if (memo->first != SIZE_MAX && memo->first >= m.code)
                memo->first = SIZE_MAX;
        next_slot_ = m.slot;
    }

    static bool all_const(std::initializer_list<const Ref*> rs)
    {
        for (const Ref* r : rs)
            if (!r->is_const)
                return false;
        return true;
    }

    // ---- conversions (Cycles' ConvertNode)

    Ref convert(Ref r, T want)
    {
        if (r.t == want)
            return r;
        if (r.t != T::F && want != T::F) {
            r.t = want;
            return r;
        }
        if (r.is_const) {
            if (r.t == T::F)
                return constant(want, r.v[0], r.v[0], r.v[0]);
            kernel::float3 c{r.v[0], r.v[1], r.v[2]};
            return constant(T::F, r.t == T::C ? kernel::svm_gray(c) : kernel::svm_avg(c));
        }
        Ref o = alloc(want);
        uint32_t kind = r.t == T::F ? K_CONVERT_FLOAT_TO_VECTOR
                        : r.t == T::C ? K_CONVERT_COLOR_TO_FLOAT
                                      : K_CONVERT_VECTOR_TO_FLOAT;
        op(K_SVM_CONVERT, kind);
        word(pack2(R(r), o.slot));
        return o;
    }

    // ---- graph access

    const ShaderNode& node(int id) const
    {
        const ShaderNode* n = g_.node(id);
        if (!n)
            throw CompileError("missing node");
        return *n;
    }

    bool used(const ShaderNode& n, const char* socket) const { return used_.count({n.id, socket}) != 0; }

    static Ref from_json(const Value& v, T want, Ref fallback)
    {
        if (v.type() == Value::Type::Number)
            return constant(T::F, float(v.num()));
        if (v.type() == Value::Type::Bool)
            return constant(T::F, v.boolean() ? 1.0f : 0.0f);
        if (v.is_array() && v.size() >= 3)
            return constant(v.size() == 4 ? T::C : T::V, float(v[0].num()), float(v[1].num()), float(v[2].num()));
        (void)want;
        return fallback;
    }

    // The value of an input socket as `want`.
    Ref input(const ShaderNode& n, const char* socket, T want, Ref fallback)
    {
        if (const ShaderLink* l = g_.link_to(n.id, socket))
            return convert(output(l->from, l->from_socket), want);
        return convert(from_json(n.inputs[socket], want, fallback), want);
    }

    Ref input_f(const ShaderNode& n, const char* s, float d) { return input(n, s, T::F, constant(T::F, d)); }
    Ref input_v(const ShaderNode& n, const char* s, float a, float b, float c)
    {
        return input(n, s, T::V, constant(T::V, a, b, c));
    }
    Ref input_c(const ShaderNode& n, const char* s, float a, float b, float c)
    {
        return input(n, s, T::C, constant(T::C, a, b, c));
    }

    bool linked(const ShaderNode& n, const char* socket) const { return g_.link_to(n.id, socket) != nullptr; }

    Ref output(int id, const std::string& socket)
    {
        auto key = std::make_pair(id, socket);
        if (auto it = memo_.find(key); it != memo_.end())
            return it->second;
        if (busy_.count(id))
            throw CompileError("graph has a cycle");
        busy_.insert(id);
        compile_node(node(id));
        busy_.erase(id);
        auto it = memo_.find(key);
        if (it == memo_.end())
            throw CompileError("node '" + node(id).name + "' output " + socket + " is not supported");
        return it->second;
    }

    void set(const ShaderNode& n, const char* socket, Ref r) { memo_[{n.id, socket}] = r; }

    // Output slot when the socket is linked, else none.
    Ref out_if(const ShaderNode& n, const char* socket, T t) { return used(n, socket) ? alloc(t) : none(t); }

    // ---- attributes

    uint32_t attr_id(const std::string& name) { return svm_attribute_id(scene_, name); }

    uint32_t uv_attr(const std::string& uv_map) { return uv_map.empty() ? K_ATTR_UV : attr_id(uv_map); }

    uint32_t tangent_attr(const std::string& uv_map)
    {
        return uv_map.empty() ? K_ATTR_UV : attr_id(std::string(kSvmTangentPrefix) + uv_map);
    }

    // Default vectors of image and environment nodes, computed once.
    Ref default_uv()
    {
        if (uv_memo_.first != SIZE_MAX)
            return uv_memo_.second;
        size_t at = code_.size();
        Ref o = alloc(T::V);
        op(K_SVM_ATTR, K_ATTR_OUT_FLOAT3);
        word(K_ATTR_UV);
        word(pack2(o.slot, 0));
        uv_memo_ = {at, o};
        return o;
    }

    Ref position()
    {
        if (position_memo_.first != SIZE_MAX)
            return position_memo_.second;
        size_t at = code_.size();
        Ref o = alloc(T::V);
        op(K_SVM_GEOMETRY, K_GEOM_POSITION);
        word(pack2(o.slot, 0));
        position_memo_ = {at, o};
        return o;
    }

    // ---- nodes

    void compile_node(const ShaderNode& n);
    void node_math(const ShaderNode& n);
    void node_vector_math(const ShaderNode& n);
    void node_mix(const ShaderNode& n);
    void node_mix_rgb(const ShaderNode& n);
    void node_map_range(const ShaderNode& n);
    void node_tex_coord(const ShaderNode& n);
    void node_geometry(const ShaderNode& n);
    void node_attribute(const ShaderNode& n);
    void node_object_info(const ShaderNode& n);
    void node_image(const ShaderNode& n, bool environment);
    void node_principled(const ShaderNode& n, Material& m);
    void node_emission(Ref color, Ref strength, Material& m);
    uint32_t image_texture(const ShaderNode& n, uint32_t& flags, bool& is_float, const Value*& im);
};

void Compiler::node_math(const ShaderNode& n)
{
    uint32_t type = enum_of<uint32_t>(
        n.props["operation"].str(),
        {{"ADD", K_MATH_ADD}, {"SUBTRACT", K_MATH_SUBTRACT}, {"MULTIPLY", K_MATH_MULTIPLY},
         {"DIVIDE", K_MATH_DIVIDE}, {"MULTIPLY_ADD", K_MATH_MULTIPLY_ADD}, {"POWER", K_MATH_POWER},
         {"LOGARITHM", K_MATH_LOGARITHM}, {"SQRT", K_MATH_SQRT}, {"INVERSE_SQRT", K_MATH_INV_SQRT},
         {"ABSOLUTE", K_MATH_ABSOLUTE}, {"EXPONENT", K_MATH_EXPONENT}, {"MINIMUM", K_MATH_MINIMUM},
         {"MAXIMUM", K_MATH_MAXIMUM}, {"LESS_THAN", K_MATH_LESS_THAN}, {"GREATER_THAN", K_MATH_GREATER_THAN},
         {"SIGN", K_MATH_SIGN}, {"COMPARE", K_MATH_COMPARE}, {"SMOOTH_MIN", K_MATH_SMOOTH_MIN},
         {"SMOOTH_MAX", K_MATH_SMOOTH_MAX}, {"ROUND", K_MATH_ROUND}, {"FLOOR", K_MATH_FLOOR},
         {"CEIL", K_MATH_CEIL}, {"TRUNC", K_MATH_TRUNC}, {"FRACT", K_MATH_FRACTION}, {"MODULO", K_MATH_MODULO},
         {"FLOORED_MODULO", K_MATH_FLOORED_MODULO}, {"WRAP", K_MATH_WRAP}, {"SNAP", K_MATH_SNAP},
         {"PINGPONG", K_MATH_PINGPONG}, {"SINE", K_MATH_SINE}, {"COSINE", K_MATH_COSINE},
         {"TANGENT", K_MATH_TANGENT}, {"ARCSINE", K_MATH_ARCSINE}, {"ARCCOSINE", K_MATH_ARCCOSINE},
         {"ARCTANGENT", K_MATH_ARCTANGENT}, {"ARCTAN2", K_MATH_ARCTAN2}, {"SINH", K_MATH_SINH},
         {"COSH", K_MATH_COSH}, {"TANH", K_MATH_TANH}, {"RADIANS", K_MATH_RADIANS}, {"DEGREES", K_MATH_DEGREES}},
        "math operation");
    Ref a = input_f(n, "Value", 0.5f), b = input_f(n, "Value_001", 0.5f), c = input_f(n, "Value_002", 0.5f);
    Mark mk = mark();
    Ref o = alloc(T::F);
    op(K_SVM_MATH, type | (n.props["use_clamp"].boolean() ? 1u << 8 : 0u));
    word(pack2(R(a), R(b)));
    word(pack2(R(c), o.slot));
    if (all_const({&a, &b, &c}))
        fold(mk, {&o});
    set(n, "Value", o);
}

void Compiler::node_vector_math(const ShaderNode& n)
{
    uint32_t type = enum_of<uint32_t>(
        n.props["operation"].str(),
        {{"ADD", K_VMATH_ADD}, {"SUBTRACT", K_VMATH_SUBTRACT}, {"MULTIPLY", K_VMATH_MULTIPLY},
         {"DIVIDE", K_VMATH_DIVIDE}, {"MULTIPLY_ADD", K_VMATH_MULTIPLY_ADD},
         {"CROSS_PRODUCT", K_VMATH_CROSS_PRODUCT}, {"PROJECT", K_VMATH_PROJECT}, {"REFLECT", K_VMATH_REFLECT},
         {"REFRACT", K_VMATH_REFRACT}, {"FACEFORWARD", K_VMATH_FACEFORWARD},
         {"DOT_PRODUCT", K_VMATH_DOT_PRODUCT}, {"DISTANCE", K_VMATH_DISTANCE}, {"LENGTH", K_VMATH_LENGTH},
         {"SCALE", K_VMATH_SCALE}, {"NORMALIZE", K_VMATH_NORMALIZE}, {"ABSOLUTE", K_VMATH_ABSOLUTE},
         {"POWER", K_VMATH_POWER}, {"SIGN", K_VMATH_SIGN}, {"MINIMUM", K_VMATH_MINIMUM},
         {"MAXIMUM", K_VMATH_MAXIMUM}, {"ROUND", K_VMATH_ROUND}, {"FLOOR", K_VMATH_FLOOR},
         {"CEIL", K_VMATH_CEIL}, {"FRACTION", K_VMATH_FRACTION}, {"MODULO", K_VMATH_MODULO},
         {"WRAP", K_VMATH_WRAP}, {"SNAP", K_VMATH_SNAP}, {"SINE", K_VMATH_SINE}, {"COSINE", K_VMATH_COSINE},
         {"TANGENT", K_VMATH_TANGENT}},
        "vector math operation");
    Ref a = input_v(n, "Vector", 0, 0, 0), b = input_v(n, "Vector_001", 0, 0, 0);
    Ref c = input_v(n, "Vector_002", 0, 0, 0), s = input_f(n, "Scale", 1.0f);
    Mark mk = mark();
    Ref value = out_if(n, "Value", T::F), vec = out_if(n, "Vector", T::V);
    op(K_SVM_VECTOR_MATH, type);
    word(pack2(R(a), R(b)));
    word(pack2(R(c), R(s)));
    word(pack2(value.slot, vec.slot));
    if (all_const({&a, &b, &c, &s}))
        fold(mk, {&value, &vec});
    set(n, "Value", value);
    set(n, "Vector", vec);
}

static uint32_t blend_type(const std::string& s)
{
    return enum_of<uint32_t>(s,
                             {{"MIX", K_MIX_BLEND}, {"DARKEN", K_MIX_DARK}, {"MULTIPLY", K_MIX_MUL},
                              {"BURN", K_MIX_BURN}, {"LIGHTEN", K_MIX_LIGHT}, {"SCREEN", K_MIX_SCREEN},
                              {"DODGE", K_MIX_DODGE}, {"ADD", K_MIX_ADD}, {"OVERLAY", K_MIX_OVERLAY},
                              {"SOFT_LIGHT", K_MIX_SOFT}, {"LINEAR_LIGHT", K_MIX_LINEAR},
                              {"DIFFERENCE", K_MIX_DIFF}, {"EXCLUSION", K_MIX_EXCLUSION},
                              {"SUBTRACT", K_MIX_SUB}, {"DIVIDE", K_MIX_DIV}, {"HUE", K_MIX_HUE},
                              {"SATURATION", K_MIX_SAT}, {"COLOR", K_MIX_COL}, {"VALUE", K_MIX_VAL}},
                             "blend type");
}

void Compiler::node_mix(const ShaderNode& n)
{
    const std::string& dt = n.props["data_type"].str();
    bool clamp_fac = n.props["clamp_factor"].boolean();
    if (dt == "FLOAT") {
        Ref t = input_f(n, "Factor_Float", 0.5f), a = input_f(n, "A_Float", 0), b = input_f(n, "B_Float", 0);
        Mark mk = mark();
        Ref o = alloc(T::F);
        op(K_SVM_MIX_FLOAT, clamp_fac ? 1u : 0u);
        word(pack2(R(t), R(a)));
        word(pack2(R(b), o.slot));
        if (all_const({&t, &a, &b}))
            fold(mk, {&o});
        set(n, "Result_Float", o);
    } else if (dt == "VECTOR") {
        bool non_uniform = n.props["factor_mode"].str() == "NON_UNIFORM";
        Ref t = non_uniform ? input_v(n, "Factor_Vector", 0.5f, 0.5f, 0.5f) : input_f(n, "Factor_Float", 0.5f);
        Ref a = input_v(n, "A_Vector", 0, 0, 0), b = input_v(n, "B_Vector", 0, 0, 0);
        Mark mk = mark();
        Ref o = alloc(T::V);
        op(K_SVM_MIX_VECTOR, (clamp_fac ? 1u : 0u) | (non_uniform ? 2u : 0u));
        word(pack2(R(t), R(a)));
        word(pack2(R(b), o.slot));
        if (all_const({&t, &a, &b}))
            fold(mk, {&o});
        set(n, "Result_Vector", o);
    } else if (dt == "RGBA") {
        Ref t = input_f(n, "Factor_Float", 0.5f);
        Ref a = input_c(n, "A_Color", 0.5f, 0.5f, 0.5f), b = input_c(n, "B_Color", 0.5f, 0.5f, 0.5f);
        Mark mk = mark();
        Ref o = alloc(T::C);
        op(K_SVM_MIX_COLOR, blend_type(n.props["blend_type"].str()) | (clamp_fac ? 1u << 8 : 0u) |
                                (n.props["clamp_result"].boolean() ? 1u << 9 : 0u));
        word(pack2(R(t), R(a)));
        word(pack2(R(b), o.slot));
        if (all_const({&t, &a, &b}))
            fold(mk, {&o});
        set(n, "Result_Color", o);
    } else {
        throw CompileError("Mix data type " + dt + " is not supported");
    }
}

void Compiler::node_mix_rgb(const ShaderNode& n)
{
    // Legacy MixRGB: factor always clamped; use_clamp clamps the result.
    Ref t = input_f(n, "Fac", 0.5f);
    Ref a = input_c(n, "Color1", 0.5f, 0.5f, 0.5f), b = input_c(n, "Color2", 0.5f, 0.5f, 0.5f);
    Mark mk = mark();
    Ref o = alloc(T::C);
    op(K_SVM_MIX_COLOR, blend_type(n.props["blend_type"].str()) | (1u << 8) |
                            (n.props["use_clamp"].boolean() ? 1u << 9 : 0u));
    word(pack2(R(t), R(a)));
    word(pack2(R(b), o.slot));
    if (all_const({&t, &a, &b}))
        fold(mk, {&o});
    set(n, "Color", o);
}

void Compiler::node_map_range(const ShaderNode& n)
{
    uint32_t type = enum_of<uint32_t>(n.props["interpolation_type"].str(),
                                      {{"LINEAR", K_MAP_RANGE_LINEAR}, {"STEPPED", K_MAP_RANGE_STEPPED},
                                       {"SMOOTHSTEP", K_MAP_RANGE_SMOOTHSTEP},
                                       {"SMOOTHERSTEP", K_MAP_RANGE_SMOOTHERSTEP}},
                                      "map range interpolation");
    bool clamp = n.props["clamp"].boolean();
    bool vec = n.props["data_type"].str() == "FLOAT_VECTOR";
    Ref v, fmin, fmax, tmin, tmax, steps;
    if (vec) {
        v = input_v(n, "Vector", 0, 0, 0);
        fmin = input_v(n, "From_Min_FLOAT3", 0, 0, 0);
        fmax = input_v(n, "From_Max_FLOAT3", 1, 1, 1);
        tmin = input_v(n, "To_Min_FLOAT3", 0, 0, 0);
        tmax = input_v(n, "To_Max_FLOAT3", 1, 1, 1);
        steps = input_v(n, "Steps_FLOAT3", 4, 4, 4);
    } else {
        v = input_f(n, "Value", 1);
        fmin = input_f(n, "From Min", 0);
        fmax = input_f(n, "From Max", 1);
        tmin = input_f(n, "To Min", 0);
        tmax = input_f(n, "To Max", 1);
        steps = input_f(n, "Steps", 4);
    }
    Mark mk = mark();
    Ref o = alloc(vec ? T::V : T::F);
    op(vec ? K_SVM_MAP_RANGE_V : K_SVM_MAP_RANGE, type | (clamp ? 1u << 8 : 0u));
    word(pack2(R(v), R(fmin)));
    word(pack2(R(fmax), R(tmin)));
    word(pack2(R(tmax), R(steps)));
    word(pack2(o.slot, 0));
    if (all_const({&v, &fmin, &fmax, &tmin, &tmax, &steps}))
        fold(mk, {&o});
    set(n, vec ? "Vector" : "Result", o);
}

void Compiler::node_tex_coord(const ShaderNode& n)
{
    static const std::pair<const char*, uint32_t> outs[] = {
        {"Generated", K_TEXCO_GENERATED}, {"Normal", K_TEXCO_NORMAL},   {"Object", K_TEXCO_OBJECT},
        {"Camera", K_TEXCO_CAMERA},       {"Window", K_TEXCO_WINDOW},   {"Reflection", K_TEXCO_REFLECTION}};
    if (used(n, "UV"))
        set(n, "UV", default_uv());
    for (const auto& [socket, kind] : outs) {
        if (!used(n, socket))
            continue;
        Ref o = alloc(T::V);
        const Value& ob = n.props["object"];
        if (kind == K_TEXCO_OBJECT && ob.is_object()) {
            const std::string& name = ob["id"].str();
            const Value* objs = in_.objects;
            const Value& mw = objs ? (*objs)[name]["matrix_world"] : Value::null();
            if (!mw.is_array() || mw.size() != 16)
                throw CompileError("Texture Coordinate object '" + name + "' has no exported transform");
            simd_float4x4 m;
            for (int r = 0; r < 4; r++)
                for (int c = 0; c < 4; c++)
                    m.columns[c][r] = float(mw[size_t(r * 4 + c)].num());
            simd_float4x4 inv = simd_inverse(m);
            op(K_SVM_TEX_COORD, K_TEXCO_OBJECT_WITH_TRANSFORM);
            word(pack2(o.slot, 0));
            for (int r = 0; r < 3; r++)
                for (int c = 0; c < 4; c++)
                    word(fbits(inv.columns[c][r]));
        } else {
            op(K_SVM_TEX_COORD, kind);
            word(pack2(o.slot, 0));
        }
        set(n, socket, o);
    }
}

void Compiler::node_geometry(const ShaderNode& n)
{
    static const std::pair<const char*, uint32_t> outs[] = {
        {"Position", K_GEOM_POSITION},   {"Normal", K_GEOM_NORMAL},     {"Tangent", K_GEOM_TANGENT},
        {"True Normal", K_GEOM_TRUE_NORMAL}, {"Incoming", K_GEOM_INCOMING}, {"Parametric", K_GEOM_PARAMETRIC},
        {"Backfacing", K_GEOM_BACKFACING}};
    for (const char* s : {"Pointiness", "Random Per Island"})
        if (used(n, s))
            throw CompileError(std::string("Geometry ") + s + " is not supported yet");
    for (const auto& [socket, kind] : outs) {
        if (!used(n, socket))
            continue;
        Ref o = alloc(kind == K_GEOM_BACKFACING ? T::F : T::V);
        op(K_SVM_GEOMETRY, kind);
        word(pack2(o.slot, 0));
        set(n, socket, o);
    }
}

void Compiler::node_attribute(const ShaderNode& n)
{
    if (n.props["attribute_type"].str() != "GEOMETRY")
        throw CompileError("Attribute type " + n.props["attribute_type"].str() + " is not supported");
    const std::string& name = n.props["attribute_name"].str();
    static const std::pair<const char*, uint32_t> outs[] = {
        {"Color", K_ATTR_OUT_FLOAT3}, {"Vector", K_ATTR_OUT_FLOAT3}, {"Fac", K_ATTR_OUT_FLOAT}, {"Alpha", K_ATTR_OUT_ALPHA}};
    for (const auto& [socket, kind] : outs) {
        if (!used(n, socket))
            continue;
        T t = kind == K_ATTR_OUT_FLOAT3 ? (std::strcmp(socket, "Color") == 0 ? T::C : T::V) : T::F;
        if (name.empty()) {
            set(n, socket, constant(t, 0, 0, 0));
            continue;
        }
        Ref o = alloc(t);
        op(K_SVM_ATTR, kind);
        word(attr_id(name));
        word(pack2(o.slot, 0));
        set(n, socket, o);
    }
}

void Compiler::node_object_info(const ShaderNode& n)
{
    static const std::pair<const char*, uint32_t> outs[] = {
        {"Location", K_INFO_LOCATION}, {"Color", K_INFO_COLOR},         {"Alpha", K_INFO_ALPHA},
        {"Object Index", K_INFO_OBJECT_INDEX}, {"Material Index", K_INFO_MATERIAL_INDEX}, {"Random", K_INFO_RANDOM}};
    for (const auto& [socket, kind] : outs) {
        if (!used(n, socket))
            continue;
        if (kind == K_INFO_MATERIAL_INDEX) {
            set(n, socket, constant(T::F, in_.pass_index));
            continue;
        }
        Ref o = alloc(kind == K_INFO_LOCATION ? T::V : kind == K_INFO_COLOR ? T::C : T::F);
        op(K_SVM_OBJECT_INFO, kind);
        word(pack2(o.slot, 0));
        word(fbits(in_.pass_index));
        set(n, socket, o);
    }
}

// Identity texture mapping (the node's own Mapping panel).
static bool identity_mapping(const ShaderNode& n)
{
    const Value& m = n.props["texture_mapping"];
    if (!m.is_object())
        return true;
    auto all = [&](const char* k, double v) {
        for (const Value& x : m[k].arr())
            if (x.num() != v)
                return false;
        return true;
    };
    return all("translation", 0.0) && all("rotation", 0.0) && all("scale", 1.0) && !m["use_min"].boolean() &&
           !m["use_max"].boolean() && m["mapping_x"].str() == "X" && m["mapping_y"].str() == "Y" &&
           m["mapping_z"].str() == "Z";
}

uint32_t Compiler::image_texture(const ShaderNode& n, uint32_t& flags, bool& is_float, const Value*& im_out)
{
    const Value& im = n.props["image"];
    im_out = &im;
    if (!im.is_object() || !im.has("file"))
        throw CompileError("'" + n.name + "' has no image file");
    if (im["source"].str() != "FILE")
        throw CompileError("image '" + im["name"].str() + "' is a " + im["source"].str() + " image");
    if (!identity_mapping(n))
        throw CompileError("'" + n.name + "' uses texture mapping");
    std::string why;
    uint32_t tex = images_.texture(scene_, in_.base_dir / im["file"].str(), Wrap::repeat, why, true);
    if (tex == kNoTexture)
        throw CompileError(why);
    is_float = scene_.images[scene_.textures[tex].image].is_float();
    const std::string& cs = im["colorspace"].str();
    const std::string& interp = n.props["interpolation"].str();
    uint32_t in = interp == "Closest" ? K_INTERP_CLOSEST
                  : (interp == "Cubic" || interp == "Smart") ? K_INTERP_CUBIC
                                                              : K_INTERP_LINEAR;
    if (in != K_INTERP_LINEAR)
        extra_features_ |= K_FEAT_SVM_IMAGE_X;
    const std::string& ext = n.props["extension"].str();
    uint32_t ex = ext == "EXTEND" ? K_EXT_EXTEND : ext == "CLIP" ? K_EXT_CLIP : ext == "MIRROR" ? K_EXT_MIRROR : K_EXT_REPEAT;
    flags = (in << K_IMGF_INTERP_SHIFT) | (ex << K_IMGF_EXT_SHIFT);
    bool data = cs == "Non-Color";
    if (cs == "sRGB") {
        if (is_float)
            throw CompileError("float image '" + im["name"].str() + "' in sRGB is not supported");
        flags |= K_IMGF_SRGB;
    } else if (!data && cs.rfind("Linear", 0) != 0) {
        throw CompileError("image '" + im["name"].str() + "' is in colour space " + cs);
    }
    const std::string& am = im["alpha_mode"].str();
    // Cycles stores straight-alpha byte images associated, and data images
    // keep their alpha as a channel.
    bool channel_alpha = data || am == "CHANNEL_PACKED" || am == "NONE";
    if (!is_float && !channel_alpha && am == "STRAIGHT")
        flags |= K_IMGF_ASSOCIATE;
    if (!channel_alpha && used_merged(n, "Alpha"))
        flags |= K_IMGF_UNASSOCIATE;
    return tex;
}

void Compiler::node_image(const ShaderNode& n, bool environment)
{
    uint32_t flags = 0;
    bool is_float = false;
    const Value* im = nullptr;
    uint32_t tex = image_texture(n, flags, is_float, im);
    const std::string& proj = n.props["projection"].str();
    Ref co;
    if (linked(n, "Vector"))
        co = input_v(n, "Vector", 0, 0, 0);
    else
        co = environment ? position() : default_uv();
    Ref color = out_if(n, "Color", T::C);
    bool alpha_ignored = (*im)["alpha_mode"].str() == "NONE";
    Ref alpha = !environment && used(n, "Alpha") && !alpha_ignored ? alloc(T::F) : none(T::F);
    if (environment) {
        uint32_t p = enum_of<uint32_t>(proj, {{"EQUIRECTANGULAR", K_ENV_EQUIRECT}, {"MIRROR_BALL", K_ENV_MIRROR_BALL}},
                                       "environment projection");
        op(K_SVM_ENVIRONMENT, p | (flags << 8));
        word(tex);
        word(pack2(R(co), color.slot));
        word(pack2(alpha.slot, 0));
    } else {
        uint32_t p = enum_of<uint32_t>(proj,
                                       {{"FLAT", K_IMG_PROJ_FLAT}, {"BOX", K_IMG_PROJ_BOX}, {"SPHERE", K_IMG_PROJ_SPHERE},
                                        {"TUBE", K_IMG_PROJ_TUBE}},
                                       "image projection");
        if (p != K_IMG_PROJ_FLAT)
            extra_features_ |= K_FEAT_SVM_IMAGE_X;
        op(K_SVM_IMAGE, p | (flags << 8));
        word(tex);
        word(pack2(R(co), color.slot));
        word(pack2(alpha.slot, 0));
        word(fbits(float(n.props["projection_blend"].num(0.0))));
    }
    set(n, "Color", color);
    if (!environment)
        set(n, "Alpha", alpha_ignored ? constant(T::F, 1.0f) : alpha);
}

void Compiler::compile_node(const ShaderNode& n)
{
    const std::string& t = n.type;
    if (t == "ShaderNodeValue") {
        set(n, "Value", constant(T::F, float(n.outputs["Value"].num())));
    } else if (t == "ShaderNodeRGB") {
        const Value& c = n.outputs["Color"];
        set(n, "Color", constant(T::C, float(c[0].num()), float(c[1].num()), float(c[2].num())));
    } else if (t == "ShaderNodeMath") {
        node_math(n);
    } else if (t == "ShaderNodeVectorMath") {
        node_vector_math(n);
    } else if (t == "ShaderNodeMix") {
        node_mix(n);
    } else if (t == "ShaderNodeMixRGB") {
        node_mix_rgb(n);
    } else if (t == "ShaderNodeClamp") {
        Ref v = input_f(n, "Value", 1), lo = input_f(n, "Min", 0), hi = input_f(n, "Max", 1);
        Mark mk = mark();
        Ref o = alloc(T::F);
        op(K_SVM_CLAMP, n.props["clamp_type"].str() == "RANGE" ? 1u : 0u);
        word(pack2(R(v), R(lo)));
        word(pack2(R(hi), o.slot));
        if (all_const({&v, &lo, &hi}))
            fold(mk, {&o});
        set(n, "Result", o);
    } else if (t == "ShaderNodeMapRange") {
        node_map_range(n);
    } else if (t == "ShaderNodeSeparateXYZ" || t == "ShaderNodeSeparateColor") {
        bool xyz = t == "ShaderNodeSeparateXYZ";
        uint32_t mode = xyz ? K_COLOR_RGB
                            : enum_of<uint32_t>(n.props["mode"].str(),
                                                {{"RGB", K_COLOR_RGB}, {"HSV", K_COLOR_HSV}, {"HSL", K_COLOR_HSL}},
                                                "colour mode");
        Ref in = xyz ? input_v(n, "Vector", 0, 0, 0) : input_c(n, "Color", 0.8f, 0.8f, 0.8f);
        const char* names[3] = {xyz ? "X" : "Red", xyz ? "Y" : "Green", xyz ? "Z" : "Blue"};
        Mark mk = mark();
        Ref o[3] = {out_if(n, names[0], T::F), out_if(n, names[1], T::F), out_if(n, names[2], T::F)};
        op(K_SVM_SEPARATE, mode);
        word(pack2(R(in), o[0].slot));
        word(pack2(o[1].slot, o[2].slot));
        if (in.is_const)
            fold(mk, {&o[0], &o[1], &o[2]});
        for (int k = 0; k < 3; k++)
            set(n, names[k], o[k]);
    } else if (t == "ShaderNodeCombineXYZ" || t == "ShaderNodeCombineColor") {
        bool xyz = t == "ShaderNodeCombineXYZ";
        uint32_t mode = xyz ? K_COLOR_RGB
                            : enum_of<uint32_t>(n.props["mode"].str(),
                                                {{"RGB", K_COLOR_RGB}, {"HSV", K_COLOR_HSV}, {"HSL", K_COLOR_HSL}},
                                                "colour mode");
        Ref x = input_f(n, xyz ? "X" : "Red", 0), y = input_f(n, xyz ? "Y" : "Green", 0);
        Ref z = input_f(n, xyz ? "Z" : "Blue", 0);
        Mark mk = mark();
        Ref o = alloc(xyz ? T::V : T::C);
        op(K_SVM_COMBINE, mode);
        word(pack2(R(x), R(y)));
        word(pack2(R(z), o.slot));
        if (all_const({&x, &y, &z}))
            fold(mk, {&o});
        set(n, xyz ? "Vector" : "Color", o);
    } else if (t == "ShaderNodeRGBToBW") {
        set(n, "Val", convert(input_c(n, "Color", 0.5f, 0.5f, 0.5f), T::F));
    } else if (t == "ShaderNodeTexCoord") {
        node_tex_coord(n);
    } else if (t == "ShaderNodeNewGeometry") {
        node_geometry(n);
    } else if (t == "ShaderNodeAttribute") {
        node_attribute(n);
    } else if (t == "ShaderNodeUVMap") {
        Ref o = alloc(T::V);
        op(K_SVM_ATTR, K_ATTR_OUT_FLOAT3 | (1u << 8));
        word(uv_attr(n.props["uv_map"].str()));
        word(pack2(o.slot, 0));
        set(n, "UV", o);
    } else if (t == "ShaderNodeVertexColor") {
        const std::string& layer = n.props["layer_name"].str();
        Ref c = out_if(n, "Color", T::C), a = out_if(n, "Alpha", T::F);
        op(K_SVM_VERTEX_COLOR);
        word(attr_id(layer.empty() ? std::string(kSvmRenderColor) : layer));
        word(pack2(c.slot, a.slot));
        set(n, "Color", c);
        set(n, "Alpha", a);
    } else if (t == "ShaderNodeObjectInfo") {
        node_object_info(n);
    } else if (t == "ShaderNodeTangent") {
        Ref o = alloc(T::V);
        bool radial = n.props["direction_type"].str() == "RADIAL";
        uint32_t axis = enum_of<uint32_t>(n.props["axis"].str(), {{"X", 0u}, {"Y", 1u}, {"Z", 2u}}, "tangent axis");
        op(K_SVM_TANGENT, radial ? (1u | (axis << 8)) : 0u);
        word(radial ? 0u : tangent_attr(n.props["uv_map"].str()));
        word(pack2(o.slot, 0));
        set(n, "Tangent", o);
    } else if (t == "ShaderNodeNormalMap") {
        uint32_t space = enum_of<uint32_t>(n.props["space"].str(),
                                           {{"TANGENT", K_NMAP_TANGENT}, {"OBJECT", K_NMAP_OBJECT},
                                            {"WORLD", K_NMAP_WORLD}, {"BLENDER_OBJECT", K_NMAP_BLENDER_OBJECT},
                                            {"BLENDER_WORLD", K_NMAP_BLENDER_WORLD}},
                                           "normal map space");
        bool directx = n.props["convention"].str() == "DIRECTX";
        Ref color = input_c(n, "Color", 0.5f, 0.5f, 1.0f), strength = input_f(n, "Strength", 1.0f);
        Ref o = alloc(T::V);
        op(K_SVM_NORMAL_MAP, space | (directx ? 1u << 8 : 0u));
        word(pack2(R(color), R(strength)));
        word(pack2(o.slot, 0));
        word(space == K_NMAP_TANGENT ? tangent_attr(n.props["uv_map"].str()) : K_ATTR_UV);
        set(n, "Normal", o);
    } else if (t == "ShaderNodeNormal") {
        const Value& d = n.outputs["Normal"];
        Ref in = input_v(n, "Normal", 0, 0, 1);
        Mark mk = mark();
        Ref nout = out_if(n, "Normal", T::V), dot = out_if(n, "Dot", T::F);
        op(K_SVM_NORMAL);
        word(pack2(R(in), nout.slot));
        word(pack2(dot.slot, 0));
        for (int k = 0; k < 3; k++)
            word(fbits(float(d[size_t(k)].num(k == 2 ? 1.0 : 0.0))));
        if (in.is_const)
            fold(mk, {&nout, &dot});
        set(n, "Normal", nout);
        set(n, "Dot", dot);
    } else if (t == "ShaderNodeMapping") {
        uint32_t type = enum_of<uint32_t>(n.props["vector_type"].str(),
                                          {{"POINT", K_MAPPING_POINT}, {"TEXTURE", K_MAPPING_TEXTURE},
                                           {"VECTOR", K_MAPPING_VECTOR}, {"NORMAL", K_MAPPING_NORMAL}},
                                          "mapping type");
        Ref v = input_v(n, "Vector", 0, 0, 0), loc = input_v(n, "Location", 0, 0, 0);
        Ref rot = input_v(n, "Rotation", 0, 0, 0), scale = input_v(n, "Scale", 1, 1, 1);
        Mark mk = mark();
        Ref o = alloc(T::V);
        op(K_SVM_MAPPING, type);
        word(pack2(R(v), R(loc)));
        word(pack2(R(rot), R(scale)));
        word(pack2(o.slot, 0));
        if (all_const({&v, &loc, &rot, &scale}))
            fold(mk, {&o});
        set(n, "Vector", o);
    } else if (t == "ShaderNodeTexImage") {
        node_image(n, false);
    } else if (t == "ShaderNodeTexEnvironment") {
        node_image(n, true);
    } else {
        throw CompileError("node " + t + " ('" + n.name + "') is not supported yet");
    }
}

// Principled inputs: socket, kind, default (Blender's).
struct PrinIn {
    uint32_t index;
    const char* socket;
    T t;
    float d[3];
};

const PrinIn kPrincipledInputs[] = {
    {K_PRIN_BASE_COLOR, "Base Color", T::C, {0.8f, 0.8f, 0.8f}},
    {K_PRIN_METALLIC, "Metallic", T::F, {0}},
    {K_PRIN_ROUGHNESS, "Roughness", T::F, {0.5f}},
    {K_PRIN_IOR, "IOR", T::F, {1.5f}},
    {K_PRIN_ALPHA, "Alpha", T::F, {1}},
    {K_PRIN_SSS_WEIGHT, "Subsurface Weight", T::F, {0}},
    {K_PRIN_SSS_RADIUS, "Subsurface Radius", T::V, {1.0f, 0.2f, 0.1f}},
    {K_PRIN_SSS_SCALE, "Subsurface Scale", T::F, {0.05f}},
    {K_PRIN_SSS_IOR, "Subsurface IOR", T::F, {1.4f}},
    {K_PRIN_SSS_ANISO, "Subsurface Anisotropy", T::F, {0}},
    {K_PRIN_SPEC_LEVEL, "Specular IOR Level", T::F, {0.5f}},
    {K_PRIN_SPEC_TINT, "Specular Tint", T::C, {1, 1, 1}},
    {K_PRIN_ANISO, "Anisotropic", T::F, {0}},
    {K_PRIN_ANISO_ROT, "Anisotropic Rotation", T::F, {0}},
    {K_PRIN_TRANSMISSION, "Transmission Weight", T::F, {0}},
    {K_PRIN_COAT_WEIGHT, "Coat Weight", T::F, {0}},
    {K_PRIN_COAT_ROUGHNESS, "Coat Roughness", T::F, {0.03f}},
    {K_PRIN_COAT_IOR, "Coat IOR", T::F, {1.5f}},
    {K_PRIN_COAT_TINT, "Coat Tint", T::C, {1, 1, 1}},
    {K_PRIN_SHEEN_WEIGHT, "Sheen Weight", T::F, {0}},
    {K_PRIN_SHEEN_ROUGHNESS, "Sheen Roughness", T::F, {0.5f}},
    {K_PRIN_SHEEN_TINT, "Sheen Tint", T::C, {1, 1, 1}},
    {K_PRIN_EMISSION_COLOR, "Emission Color", T::C, {1, 1, 1}},
    {K_PRIN_EMISSION_STRENGTH, "Emission Strength", T::F, {0}},
    {K_PRIN_FILM_THICKNESS, "Thin Film Thickness", T::F, {0}},
    {K_PRIN_FILM_IOR, "Thin Film IOR", T::F, {1.33f}},
};

void Compiler::node_principled(const ShaderNode& n, Material& m)
{
    const std::string& dist = n.props["distribution"].str();
    if (dist != "MULTI_GGX" && dist != "GGX")
        throw CompileError("distribution " + dist + " is not supported");
    const std::string& ssm = n.props["subsurface_method"].str();
    if (ssm != "RANDOM_WALK" && ssm != "RANDOM_WALK_SKIN")
        throw CompileError("subsurface method " + ssm + " is not supported");
    for (const char* s : {"Diffuse Roughness"})
        if (linked(n, s) || n.inputs[s].num(0.0) != 0.0)
            throw CompileError(std::string(s) + " is not supported");

    uint32_t refs[K_PRIN_COUNT];
    for (uint32_t& r : refs)
        r = K_SVM_NONE;
    std::map<uint32_t, Ref> vals;
    for (const PrinIn& p : kPrincipledInputs) {
        Ref r = input(n, p.socket, p.t, constant(p.t, p.d[0], p.d[1], p.d[2]));
        vals[p.index] = r;
        if (!r.is_const) // constants go into the packed material
            refs[p.index] = R(r);
    }
    if (linked(n, "Normal"))
        refs[K_PRIN_NORMAL] = R(input_v(n, "Normal", 0, 0, 0));
    if (linked(n, "Coat Normal"))
        refs[K_PRIN_COAT_NORMAL] = R(input_v(n, "Coat Normal", 0, 0, 0));
    const Ref& aniso = vals[K_PRIN_ANISO];
    if (linked(n, "Tangent")) {
        refs[K_PRIN_TANGENT] = R(input_v(n, "Tangent", 0, 0, 0));
    } else if (!aniso.is_const || aniso.v[0] > 0.0f) {
        // Cycles links a radial Z tangent of the generated coordinates.
        Ref o = alloc(T::V);
        op(K_SVM_TANGENT, 1u | (2u << 8));
        word(0);
        word(pack2(o.slot, 0));
        refs[K_PRIN_TANGENT] = o.slot;
    }
    bool multi = dist == "MULTI_GGX", skin = ssm == "RANDOM_WALK_SKIN";
    // Only inputs that vary go into the op; constants are packed into the
    // material (fields below), which the kernel starts from.
    uint32_t mask = 0;
    for (const PrinIn& p : kPrincipledInputs)
        if (!vals[p.index].is_const)
            mask |= 1u << p.index;
    for (uint32_t k : {K_PRIN_NORMAL, K_PRIN_COAT_NORMAL, K_PRIN_TANGENT})
        if (refs[k] != K_SVM_NONE)
            mask |= 1u << k;
    for (auto [a, b] : {std::pair{K_PRIN_SSS_RADIUS, K_PRIN_SSS_SCALE},
                        std::pair{K_PRIN_EMISSION_COLOR, K_PRIN_EMISSION_STRENGTH}})
        if ((mask & ((1u << a) | (1u << b))) != 0u) {
            mask |= (1u << a) | (1u << b);
            refs[a] = R(vals[a]);
            refs[b] = R(vals[b]);
        }
    std::vector<uint32_t> set;
    for (uint32_t k = 0; k < K_PRIN_COUNT; k++)
        if ((mask & (1u << k)) != 0u)
            set.push_back(refs[k]);
    if (mask != 0u) { // else the packed material is the whole result
        op(K_SVM_PRINCIPLED);
        word(mask);
        for (size_t i = 0; i < set.size(); i += 2)
            word(pack2(set[i], i + 1 < set.size() ? set[i + 1] : K_SVM_NONE));
    }

    // Bounds for kernel features and light sampling: constants as they
    // are, linked inputs at a value that enables their code path.
    auto f = [&](uint32_t k, float on) { return vals[k].is_const ? vals[k].v[0] : on; };
    auto c3 = [&](uint32_t k, float3 on) {
        const Ref& r = vals[k];
        return r.is_const ? float3{r.v[0], r.v[1], r.v[2]} : on;
    };
    m.base_color = c3(K_PRIN_BASE_COLOR, float3{0.8f, 0.8f, 0.8f});
    // Inputs that only scale or shape a lobe: constants as they are.
    m.coat_roughness = f(K_PRIN_COAT_ROUGHNESS, 0.03f);
    m.coat_ior = f(K_PRIN_COAT_IOR, 1.5f);
    m.coat_tint = c3(K_PRIN_COAT_TINT, float3{1, 1, 1});
    m.sheen_roughness = f(K_PRIN_SHEEN_ROUGHNESS, 0.5f);
    m.sheen_tint = c3(K_PRIN_SHEEN_TINT, float3{1, 1, 1});
    m.subsurface_radius = c3(K_PRIN_SSS_RADIUS, float3{1, 1, 1});
    m.subsurface_scale = f(K_PRIN_SSS_SCALE, 1.0f);
    m.subsurface_ior = f(K_PRIN_SSS_IOR, 1.4f);
    m.subsurface_anisotropy = f(K_PRIN_SSS_ANISO, 0.0f);
    m.anisotropic_rotation = f(K_PRIN_ANISO_ROT, 0.0f);
    m.thin_film_ior = f(K_PRIN_FILM_IOR, 1.33f);
    m.metallic = f(K_PRIN_METALLIC, 1.0f);
    m.roughness = f(K_PRIN_ROUGHNESS, 0.5f);
    m.ior = f(K_PRIN_IOR, 1.5f);
    if (!vals[K_PRIN_IOR].is_const && f(K_PRIN_SPEC_LEVEL, 0.5f) == 0.0f)
        m.ior = 1.5f;
    m.specular_ior_level = f(K_PRIN_SPEC_LEVEL, 0.5f);
    m.specular_tint = c3(K_PRIN_SPEC_TINT, float3{1, 1, 1});
    m.transmission = f(K_PRIN_TRANSMISSION, 1.0f);
    m.coat_weight = f(K_PRIN_COAT_WEIGHT, 1.0f);
    m.sheen_weight = f(K_PRIN_SHEEN_WEIGHT, 1.0f);
    m.subsurface_weight = f(K_PRIN_SSS_WEIGHT, 1.0f);
    m.thin_film_thickness = f(K_PRIN_FILM_THICKNESS, 500.0f);
    m.anisotropic = f(K_PRIN_ANISO, 1.0f);
    m.multiscatter = multi;
    m.subsurface_skin = skin;
    float a = f(K_PRIN_ALPHA, 0.5f);
    m.alpha = vals[K_PRIN_ALPHA].is_const ? a : 1.0f;
    m.alpha_mode = a < 1.0f ? AlphaMode::blend : AlphaMode::opaque;
    float3 ec = c3(K_PRIN_EMISSION_COLOR, float3{1, 1, 1});
    float es = f(K_PRIN_EMISSION_STRENGTH, 1.0f);
    m.emission = ec * es;
    m.svm_alpha = !vals[K_PRIN_ALPHA].is_const;
    m.svm_light = m.svm_alpha || (mask & (1u << K_PRIN_EMISSION_COLOR)) != 0u;
}

void Compiler::node_emission(Ref color, Ref strength, Material& m)
{
    op(K_SVM_EMISSION);
    word(pack2(R(color), R(strength)));
    float3 c = color.is_const ? float3{color.v[0], color.v[1], color.v[2]} : float3{1, 1, 1};
    float s = strength.is_const ? strength.v[0] : 1.0f;
    // No BSDF: the Principled fields stay zero.
    m.base_color = float3{0, 0, 0};
    m.metallic = 0;
    m.transmission = 0;
    m.specular_ior_level = 0;
    m.coat_weight = 0;
    m.sheen_weight = 0;
    m.subsurface_weight = 0;
    m.thin_film_thickness = 0;
    m.anisotropic = 0;
    m.alpha = 1;
    m.alpha_mode = AlphaMode::opaque;
    m.emission = c * s;
    m.svm_alpha = false;
    // Light samples use the packed emission when it is constant and not
    // negative (the light's power must be).
    m.svm_light = !color.is_const || !strength.is_const || std::min({m.emission.x, m.emission.y, m.emission.z}) < 0.0f;
    if (m.svm_light)
        m.emission = float3{std::max(c.x, 0.0f), std::max(c.y, 0.0f), std::max(c.z, 0.0f)} * std::max(s, 0.0f);
}

void Compiler::compile(Material& m)
{
    const ShaderNode& out = node(g_.output);
    if (out.type != "ShaderNodeOutputMaterial")
        throw CompileError("output node is " + out.type);
    if (g_.link_to(out.id, "Volume"))
        throw CompileError("volume shaders are not supported in node graphs yet");
    if (g_.link_to(out.id, "Displacement"))
        throw CompileError("displacement is not supported");
    const ShaderLink* sl = g_.link_to(out.id, "Surface");
    if (!sl)
        throw CompileError("no surface shader");
    const ShaderNode& s = node(sl->from);
    if (s.type == "ShaderNodeBsdfPrincipled") {
        node_principled(s, m);
    } else if (s.type == "ShaderNodeEmission") {
        node_emission(input_c(s, "Color", 1, 1, 1), input_f(s, "Strength", 1), m);
    } else {
        // A colour or value into Surface: Cycles converts it to emission.
        // Other shader nodes fail in compile_node.
        node_emission(convert(output(s.id, sl->from_socket), T::C), constant(T::F, 1.0f), m);
    }
    word(K_SVM_END);
    word(0);
    word(0);
    std::vector<uint32_t> prog;
    prog.reserve(1 + consts_.size() + code_.size());
    prog.push_back(uint32_t(consts_.size()));
    for (float f : consts_)
        prog.push_back(fbits(f));
    prog.insert(prog.end(), code_.begin(), code_.end());
    m.svm = std::move(prog);
    m.svm_features = 0;
    for (const auto& [pos, f] : op_features_)
        m.svm_features |= f;
    m.svm_features |= extra_features_;
    if (code_.size() == 3) // END only: the packed material is the whole shader
        m.svm.clear();
    m.tex_base_color = m.tex_metal_rough = m.tex_normal = m.tex_emission = kNoTexture;
    m.flake_scale = 0.0f;
    m.closure_list = false;
}

} // namespace

void add_svm_tangents(Scene& scene)
{
    const std::string prefix = kSvmTangentPrefix;
    for (const std::string& name : scene.attribute_names) {
        if (name.rfind(prefix, 0) != 0)
            continue;
        std::string uv_name = name.substr(prefix.size());
        for (Mesh& m : scene.meshes) {
            auto has = [&](const std::string& n) {
                return std::find_if(m.attributes.begin(), m.attributes.end(),
                                    [&](const MeshAttribute& a) { return a.name == n; });
            };
            auto uv = has(uv_name);
            // The default UV map keeps the glTF (MikkTSpace) tangents.
            if (uv == m.attributes.end() || uv_name == m.render_uv || has(name) != m.attributes.end())
                continue;
            // Lengyel's per-vertex tangents from the UV gradients, as the
            // glTF loader makes them (not MikkTSpace). UVs are Blender's
            // (v up), so +bitangent follows +v as in Cycles.
            size_t nv = m.positions.size();
            std::vector<float3> sdir(nv, float3{0, 0, 0}), tdir(nv, float3{0, 0, 0});
            for (size_t i = 0; i + 2 < m.indices.size(); i += 3) {
                uint32_t i0 = m.indices[i], i1 = m.indices[i + 1], i2 = m.indices[i + 2];
                float3 e1 = m.positions[i1] - m.positions[i0], e2 = m.positions[i2] - m.positions[i0];
                float4 w0 = uv->data[i0], w1 = uv->data[i1], w2 = uv->data[i2];
                float du1 = w1.x - w0.x, dv1 = w1.y - w0.y, du2 = w2.x - w0.x, dv2 = w2.y - w0.y;
                float det = du1 * dv2 - du2 * dv1;
                if (std::fabs(det) < 1e-20f)
                    continue;
                float r = 1.0f / det;
                float3 sd = (e1 * dv2 - e2 * dv1) * r, td = (e2 * du1 - e1 * du2) * r;
                for (uint32_t v : {i0, i1, i2}) {
                    sdir[v] += sd;
                    tdir[v] += td;
                }
            }
            MeshAttribute t;
            t.name = name;
            t.type = K_ATTR_FLOAT4;
            t.data.resize(nv, float4{0, 0, 0, 1});
            for (size_t v = 0; v < nv; v++) {
                float3 n = m.normals.empty() ? float3{0, 0, 0} : m.normals[v];
                float3 tt = sdir[v] - n * simd::dot(n, sdir[v]);
                float l = simd::length(tt);
                if (!(l > 0.0f))
                    continue;
                tt /= l;
                float w = simd::dot(simd::cross(n, tt), tdir[v]) < 0.0f ? -1.0f : 1.0f;
                t.data[v] = float4{tt.x, tt.y, tt.z, w};
            }
            m.attributes.push_back(std::move(t));
        }
    }
}

bool compile_svm_material(const ShaderGraph& g, const SvmCompileInputs& in, Scene& scene, GraphImages& images,
                          Material& out, std::string& why)
{
    Material m = out;
    try {
        Compiler c(g, in, scene, images);
        c.compile(m);
    } catch (const CompileError& e) {
        why = e.what();
        return false;
    }
    out = std::move(m);
    return true;
}

} // namespace helios
