#include "scene/svm_compiler.h"

#include "scene/cie_table.h"
#include "scene/ies.h"
#include "scene/pack.h"
#include "scene/sky.h"
#include "film/exr.h"

#include "kernel/svm/svm.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <map>
#include <tuple>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace parhelion {

namespace fs = std::filesystem;
using json::Value;

uint32_t svm_object_attribute_column(Scene& scene, const std::string& key)
{
    for (size_t i = 0; i < scene.object_attribute_names.size(); i++)
        if (scene.object_attribute_names[i] == key)
            return uint32_t(i);
    scene.object_attribute_names.push_back(key);
    return uint32_t(scene.object_attribute_names.size() - 1);
}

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
// differ only in how they convert to a float. I is Cycles' int socket
// (Blender's Integer and Boolean): an int stored as its bits in one slot.
enum class T { F, V, C, I };

int width(T t) { return t == T::F || t == T::I ? 1 : 3; }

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
    r.v[1] = width(t) == 1 ? 0 : b;
    r.v[2] = width(t) == 1 ? 0 : c;
    return r;
}

float ibits(int i)
{
    float f;
    std::memcpy(&f, &i, 4);
    return f;
}

int as_int(float f)
{
    int i;
    std::memcpy(&i, &f, 4);
    return i;
}

Ref constant_i(int i) { return constant(T::I, ibits(i)); }

// Cycles' float_to_int, kept defined outside the int range.
int float_to_int(float f)
{
    if (!(f > -2147483648.0f))
        return f != f ? 0 : INT32_MIN;
    if (f >= 2147483648.0f)
        return INT32_MAX;
    return int(f);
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
        for (const std::string& note : g.notes)
            add_note(in.notes, note);
    }

    void compile(Material& m);
    void set_background(bool b) { background_ = b; }
    void set_volume(bool b) { volume_ = b; }
    void compile_volume(Material& m);
    void compile_displacement(Material& m);

private:
    const ShaderGraph& g_;
    const SvmCompileInputs& in_;
    Scene& scene_;
    std::vector<float> fold_lut_; // kernel tables for fold()
    GraphImages& images_;
    std::vector<float> consts_;
    std::vector<uint32_t> code_;
    uint32_t next_slot_ = 0;
    uint32_t slot_high_ = 0; // most stack slots ever allocated
    std::set<std::pair<int, std::string>> used_;
    std::map<std::pair<int, std::string>, Ref> memo_;
    std::set<int> busy_;
    std::map<int, std::string> sig_;
    std::vector<std::pair<size_t, uint32_t>> op_features_; // code position, K_FEAT_SVM_*
    uint32_t extra_features_ = 0;                          // K_FEAT_SVM_IMAGE_X, closure features
    uint32_t features2_ = 0;                               // K_FEAT2_* (Light Path, differentials, tracing)
    bool vol_varying_ = false;                             // a volume closure input is not constant
    // The world's graph (M5 step 7): no object, the shading point is the
    // ray direction, as Cycles' shader_setup_from_background and its
    // compiler's `background` cases (Generated and Object are the
    // direction, UV is zero).
    bool background_ = false;
    // A material's Volume output (M5 step 7): Cycles' shader_setup_from_volume,
    // the point inside the object's medium, no surface (UV is zero).
    bool volume_ = false;
    // Closure trees (M5 step 4).
    bool closure_mode_ = false;
    int principled_id_ = -1, sss_id_ = -1;
    float3 emission_estimate_{0, 0, 0};
    bool transparent_ = false;
    bool holdout_ = false; // a Holdout closure (the film then needs its alpha)
    std::pair<size_t, Ref> tangent_memo_{SIZE_MAX, {}};
    std::pair<size_t, Ref> uv_memo_{SIZE_MAX, {}}, position_memo_{SIZE_MAX, {}}; // code position, value
    std::pair<size_t, Ref> generated_memo_{SIZE_MAX, {}};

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
                if (skip_name && (k == "name" || k == "size" || k == "file_format"))
                    continue; // Cycles keys file images by path, not by Blender datablock (or what the file says)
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
        slot_high_ = std::max(slot_high_, next_slot_);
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
        case K_SVM_OBJECT_ATTR: return K_FEAT_SVM_COORD;
        case K_SVM_IMAGE:
        case K_SVM_ENVIRONMENT: return K_FEAT_SVM_IMAGE;
        case K_SVM_NORMAL_MAP:
        case K_SVM_TANGENT: return K_FEAT_SVM_NMAP;
        case K_SVM_PRINCIPLED:
        case K_SVM_EMISSION:
        case K_SVM_END: return K_FEAT_SVM;
        case K_SVM_CLOSURE: return K_FEAT_SVM_CLOSURE | K_FEAT_CLOSURE_LIST;
        case K_SVM_VOLUME: return K_FEAT_SVM;
        case K_SVM_TEX_NOISE:
        case K_SVM_TEX_WHITE_NOISE:
        case K_SVM_TEX_VORONOI:
        case K_SVM_TEX_GABOR:
        case K_SVM_TEX_WAVE:
        case K_SVM_TEX_MAGIC:
        case K_SVM_TEX_BRICK:
        case K_SVM_TEX_CHECKER:
        case K_SVM_TEX_GRADIENT:
        case K_SVM_RADIAL_TILING:
        case K_SVM_SKY: return K_FEAT_SVM_TEX;
        case K_SVM_VECTOR_TRANSFORM:
        case K_SVM_FRESNEL:
        case K_SVM_LAYER_WEIGHT:
        case K_SVM_CAMERA_DATA:
        case K_SVM_LIGHT_PATH:
        case K_SVM_LIGHT_FALLOFF:
        case K_SVM_WIREFRAME:
        case K_SVM_BUMP_OFFSET:
        case K_SVM_BUMP:
        case K_SVM_DISPLACEMENT:
        case K_SVM_SET_NORMAL:
        case K_SVM_ENTER_BUMP_EVAL:
        case K_SVM_LEAVE_BUMP_EVAL:
        case K_SVM_VECTOR_DISPLACEMENT:
        case K_SVM_AO:
        case K_SVM_BEVEL:
        case K_SVM_RAYCAST: return K_FEAT_SVM_COORD;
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
        prog.insert(prog.end(), {K_SVM_END, 0u, 0u, 0u, 0u}); // kernel/svm/svm.h svm_run
        kernel::KernelScene sc{};
        sc.svm = prog.data();
        // Nodes read the working space's colour tables (kernel/lut.h).
        if (fold_lut_.empty())
            fold_lut_ = host_lut(scene_.working_space);
        sc.lut = fold_lut_.data();
        kernel::SvmResult r{};
        r.m.svm_offset = 0;
        float stack[K_SVM_STACK_SIZE] = {};
        kernel::ClosureList L{};
        kernel::svm_run(sc, kernel::Camera{}, kernel::Surface{}, kernel::float3{0, 0, 1}, kernel::svm_path_none(), stack,
                        r, L, false, 0u);
        for (Ref* o : outs) {
            if (o->slot == K_SVM_NONE)
                continue;
            Ref c = constant(o->t, stack[o->slot], width(o->t) == 1 ? 0 : stack[o->slot + 1],
                             width(o->t) == 1 ? 0 : stack[o->slot + 2]);
            *o = c;
        }
        code_.resize(m.code);
        while (!op_features_.empty() && op_features_.back().first >= m.code)
            op_features_.pop_back();
        for (auto* memo : {&uv_memo_, &position_memo_, &tangent_memo_, &generated_memo_})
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
        if (r.t == T::I || want == T::I)
            return convert_int(r, want);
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

    // Conversions to and from ints (Cycles' ConvertNode: NODE_CONVERT_FI,
    // IF, IV, CI, VI; constants fold as its constant_fold does).
    Ref convert_int(Ref r, T want)
    {
        if (r.is_const) {
            if (r.t == T::I) {
                float f = float(as_int(r.v[0]));
                return constant(want, f, f, f);
            }
            float f = r.t == T::F ? r.v[0]
                      : r.t == T::C ? kernel::svm_gray(kernel::float3{r.v[0], r.v[1], r.v[2]})
                                    : kernel::svm_avg(kernel::float3{r.v[0], r.v[1], r.v[2]});
            return constant_i(float_to_int(f));
        }
        Ref o = alloc(want);
        uint32_t kind = r.t == T::F   ? K_CONVERT_FLOAT_TO_INT
                        : r.t == T::C ? K_CONVERT_COLOR_TO_INT
                        : r.t == T::V ? K_CONVERT_VECTOR_TO_INT
                        : want == T::F ? K_CONVERT_INT_TO_FLOAT
                                       : K_CONVERT_INT_TO_VECTOR;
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
    Ref input_i(const ShaderNode& n, const char* s, int d) { return input(n, s, T::I, constant_i(d)); }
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
        if (background_ || volume_)
            return constant(T::V, 0, 0, 0);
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

    // Generated coordinates, the default vector of procedural textures.
    Ref generated()
    {
        if (background_)
            return position();
        if (generated_memo_.first != SIZE_MAX)
            return generated_memo_.second;
        size_t at = code_.size();
        Ref o = alloc(T::V);
        op(K_SVM_TEX_COORD, K_TEXCO_GENERATED);
        word(pack2(o.slot, 0));
        generated_memo_ = {at, o};
        return o;
    }

    // Cycles' bump: the height at the shading point and at one filter
    // width along each dP axis. The height's subgraph is compiled three
    // times, the copies with the point moved (K_SVM_BUMP_OFFSET), as Cycles
    // copies it with NODE_BUMP_OFFSET_DX/DY. Returns the bumped normal.
    Ref bump(const std::function<Ref()>& height, bool has_height, Ref strength, Ref dist, bool invert, uint32_t nref,
             float fw)
    {
        Ref fwc = constant(T::F, fw);
        Ref hc = constant(T::F, 0), hx = hc, hy = hc;
        if (has_height) {
            features2_ |= K_FEAT2_DIFF;
            hc = height();
            Ref state = alloc(T::V); // p, then uv + barycentrics (7 floats)
            alloc(T::V);
            alloc(T::F);
            // A copy's values die with it (its memos are dropped), so its
            // stack slots are given back once the height is moved below
            // them: large height graphs fit in the stack as in Cycles,
            // which frees slots after their last use.
            auto copy = [&](uint32_t which) {
                Ref keep = alloc(T::F);
                uint32_t base = next_slot_;
                op(K_SVM_BUMP_OFFSET, which);
                word(pack2(R(fwc), state.slot));
                auto memo = memo_;
                auto memos = std::make_tuple(uv_memo_, position_memo_, tangent_memo_, generated_memo_);
                memo_.clear();
                uv_memo_ = position_memo_ = tangent_memo_ = generated_memo_ = {SIZE_MAX, {}};
                Ref h = height();
                memo_ = std::move(memo);
                std::tie(uv_memo_, position_memo_, tangent_memo_, generated_memo_) = memos;
                if (!h.is_const && h.slot >= base) {
                    op(K_SVM_MATH, K_MATH_ADD);
                    word(pack2(h.slot, R(constant(T::F, 0.0f))));
                    word(pack2(R(constant(T::F, 0.0f)), keep.slot));
                    h = keep;
                }
                next_slot_ = base;
                return h;
            };
            hx = copy(1u);
            hy = copy(2u);
            op(K_SVM_BUMP_OFFSET, 0u);
            word(pack2(R(fwc), state.slot));
        }
        Ref o = alloc(T::V);
        op(K_SVM_BUMP, invert ? 1u : 0u);
        word(pack2(R(strength), R(dist)));
        word(pack2(R(hc), R(hx)));
        word(pack2(R(hy), nref));
        word(pack2(o.slot, R(fwc)));
        return o;
    }

    // ---- nodes

    void compile_node(const ShaderNode& n);
    bool node_texture(const ShaderNode& n);
    bool node_color(const ShaderNode& n);
    bool node_light(const ShaderNode& n);
    bool node_context(const ShaderNode& n);
    Ref tex_vector(const ShaderNode& n);
    Ref tex_mapping(const ShaderNode& n, Ref v);
    std::vector<std::pair<uint32_t, uint32_t>> udim_tiles_; // image_texture's tiles: (UDIM number, texture)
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
    void node_sky(const ShaderNode& n);
    // extra: a Principled after the first in a closure tree (its inputs all
    // inline in a K_CLN_PRINCIPLED op of weight wref; m gets only bounds).
    void node_principled(const ShaderNode& n, Material& m, bool extra = false, uint32_t wref = K_SVM_NONE);
    void node_emission(Ref color, Ref strength, Material& m);
    void closure_tree(int id, Ref w, Material& m);
    void volume_tree(int id, Ref w);
    void volume_node(const ShaderNode& n, Ref w);
    uint32_t volume_grid(const std::string& name) const
    {
        if (name.empty() || !in_.grids)
            return K_SVM_NONE;
        auto it = in_.grids->find(name);
        return it == in_.grids->end() || it->second < 0 ? K_SVM_NONE : uint32_t(it->second);
    }
    // A grid by name as channels: a scalar grid (g[1], g[2] K_SVM_NONE), or a vector or colour
    // grid, exported per channel as "name\x1f0", "name\x1f1", ... ; all K_SVM_NONE: none.
    void volume_grid3(const std::string& name, uint32_t g[3]) const
    {
        g[0] = volume_grid(name);
        g[1] = g[2] = K_SVM_NONE;
        if (g[0] != K_SVM_NONE || name.empty())
            return;
        for (int c = 0; c < 3; c++)
            g[c] = volume_grid(name + '\x1f' + char('0' + c));
        if (g[0] == K_SVM_NONE || g[1] == K_SVM_NONE || g[2] == K_SVM_NONE)
            g[0] = g[1] = g[2] = K_SVM_NONE;
    }
    void closure_node(const ShaderNode& n, Ref w, Material& m);
    Ref fmath(uint32_t type, Ref a, Ref b, bool clamp);
    // An instance's dupli coordinate ("generated" or "uv"): a column of the instances' rows.
    Ref dupli_coord(const char* which)
    {
        Ref o = alloc(T::V);
        op(K_SVM_OBJECT_ATTR, K_ATTR_OUT_FLOAT3);
        word(svm_object_attribute_column(scene_, std::string("dupli:") + which));
        word(pack2(o.slot, 0));
        return o;
    }
    Ref default_tangent();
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
    // From Instancer (Cycles' from_dupli): Generated and UV are the instance's dupli
    // coordinates, one per instance (the add-on's "dupli:" object attribute columns).
    const bool dupli = n.props["from_instancer"].boolean(false) && !background_;
    if (used(n, "UV"))
        set(n, "UV", dupli ? dupli_coord("uv") : default_uv());
    for (const auto& [socket, kind] : outs) {
        if (!used(n, socket))
            continue;
        if (dupli && kind == K_TEXCO_GENERATED) {
            set(n, socket, dupli_coord("generated"));
            continue;
        }
        const Value& ob = n.props["object"];
        if (background_ && (kind == K_TEXCO_GENERATED || (kind == K_TEXCO_OBJECT && !ob.is_object()))) {
            set(n, socket, position()); // the direction
            continue;
        }
        if (background_ && kind == K_TEXCO_NORMAL) {
            Ref o = alloc(T::V); // -direction, no object transform
            op(K_SVM_GEOMETRY, K_GEOM_NORMAL);
            word(pack2(o.slot, 0));
            set(n, socket, o);
            continue;
        }
        Ref o = alloc(T::V);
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
            // Camera and Window of the world: the point camera + direction.
            bool bg = background_ && (kind == K_TEXCO_CAMERA || kind == K_TEXCO_WINDOW);
            op(K_SVM_TEX_COORD, kind | (bg ? K_TEXCO_BACKGROUND : 0u));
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
    // Computed by the exporter as Cycles does on the host, stored as hidden
    // attributes (blender/parhelion/graphs.py GEOMETRY_EXTRAS); 0 where absent.
    for (auto [s, attr] : {std::pair{"Pointiness", ".parhelion_pointiness"},
                           std::pair{"Random Per Island", ".parhelion_random_per_island"}}) {
        if (!used(n, s))
            continue;
        if (background_ || volume_) {
            set(n, s, constant(T::F, 0, 0, 0));
            continue;
        }
        Ref o = alloc(T::F);
        op(K_SVM_ATTR, K_ATTR_OUT_FLOAT);
        word(attr_id(attr));
        word(pack2(o.slot, 0));
        set(n, s, o);
    }
    if ((background_ || volume_) && used(n, "Tangent"))
        throw CompileError("Geometry Tangent is not supported in the world or a volume");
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
    const std::string& type = n.props["attribute_type"].str();
    const std::string& name = n.props["attribute_name"].str();
    if (type == "VIEW_LAYER") {
        // Cycles' resolve_view_layer_attributes: constants from the view layer, the
        // scene or the world (manifest "view_layer_attributes"; none found: 0).
        float4 v{0.0f, 0.0f, 0.0f, 0.0f};
        if (in_.view_layer_attributes) {
            const Value& a = (*in_.view_layer_attributes)[name];
            if (a.is_array() && a.size() == 4)
                v = float4{float(a[0].num()), float(a[1].num()), float(a[2].num()), float(a[3].num())};
        }
        float avg = (v.x + v.y + v.z) / 3.0f;
        if (used(n, "Color"))
            set(n, "Color", constant(T::C, v.x, v.y, v.z));
        if (used(n, "Vector"))
            set(n, "Vector", constant(T::V, v.x, v.y, v.z));
        if (used(n, "Fac"))
            set(n, "Fac", constant(T::F, avg));
        if (used(n, "Alpha"))
            set(n, "Alpha", constant(T::F, v.w));
        return;
    }
    if (type == "OBJECT" || type == "INSTANCER") {
        // Cycles' object attributes: one float4 per instance (blender/object.cpp
        // sync_object_attributes), a column of the instances' rows (scene/pack.cpp).
        if (background_) { // the world has no object: Cycles finds none
            for (const char* socket : {"Color", "Vector", "Fac", "Alpha"})
                if (used(n, socket))
                    set(n, socket, constant(std::strcmp(socket, "Color") == 0 ? T::C
                                            : std::strcmp(socket, "Vector") == 0 ? T::V : T::F, 0, 0, 0));
            return;
        }
        uint32_t col = svm_object_attribute_column(scene_, (type == "OBJECT" ? "object:" : "instancer:") + name);
        static const std::pair<const char*, uint32_t> oouts[] = {
            {"Color", K_ATTR_OUT_FLOAT3}, {"Vector", K_ATTR_OUT_FLOAT3}, {"Fac", K_ATTR_OUT_FLOAT}, {"Alpha", K_ATTR_OUT_ALPHA}};
        for (const auto& [socket, kind] : oouts) {
            if (!used(n, socket))
                continue;
            Ref o = alloc(kind == K_ATTR_OUT_FLOAT3 ? (std::strcmp(socket, "Color") == 0 ? T::C : T::V) : T::F);
            op(K_SVM_OBJECT_ATTR, kind);
            word(col);
            word(pack2(o.slot, 0));
            set(n, socket, o);
        }
        return;
    }
    // GEOMETRY, and LIGHT, which Cycles reads as a geometry attribute.

    if (volume_) {
        // A grid of the medium by name; Cycles gives 0 when there is none. A vector or colour
        // grid comes by channel; a colour grid's alpha is its fourth.
        uint32_t g3[3];
        volume_grid3(name, g3);
        const bool vec = g3[1] != K_SVM_NONE;
        const uint32_t galpha = vec ? volume_grid(name + std::string("\x1f") + "3") : K_SVM_NONE;
        static const std::pair<const char*, uint32_t> vouts[] = {{"Color", 0u}, {"Vector", 1u}, {"Fac", 2u}, {"Alpha", 3u}};
        for (const auto& [socket, kind] : vouts) {
            if (!used(n, socket))
                continue;
            T t = kind == 0u ? T::C : kind == 1u ? T::V : T::F;
            if (g3[0] == K_SVM_NONE) {
                set(n, socket, constant(t, 0, 0, 0));
                continue;
            }
            if (vec && kind == 3u && galpha == K_SVM_NONE) {
                set(n, socket, constant(t, 1, 1, 1));   // a vector grid: found
                continue;
            }
            Ref o = alloc(t);
            if (vec && kind == 3u) {   // the colour grid's alpha channel
                op(K_SVM_VOLUME, K_VCL_ATTR | (2u << 8));
                word(pack2(galpha, o.slot));
            } else if (vec) {
                op(K_SVM_VOLUME, K_VCL_ATTR3 | (kind << 8));
                word(pack2(g3[0], o.slot));
                word(pack2(g3[1], g3[2]));
            } else {
                op(K_SVM_VOLUME, K_VCL_ATTR | (kind << 8));
                word(pack2(g3[0], o.slot));
            }
            set(n, socket, o);
        }
        return;
    }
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
        // "radiance" falls back to a splat's own colour (Cycles' ATTR_STD_GSPLAT_RADIANCE).
        op(K_SVM_ATTR, kind | (name == "radiance" ? 2u << 8 : 0u));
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


uint32_t Compiler::image_texture(const ShaderNode& n, uint32_t& flags, bool& is_float, const Value*& im_out)
{
    const Value& im = n.props["image"];
    im_out = &im;
    if (!im.is_object() || !im.has("file"))
        throw CompileError("'" + n.name + "' has no image file");
    // Generated images: the export writes their pixels (Cycles reads them from
    // Blender, as a builtin image).
    // Sequences: the export resolved the frame's file (Cycles' image_user_file_path).
    const std::string& src = im["source"].str();
    if (src != "FILE" && src != "GENERATED" && src != "SEQUENCE" && src != "TILED" && src != "MOVIE")
        throw CompileError("image '" + im["name"].str() + "' is a " + src + " image");
    std::string why;
    uint32_t tex = images_.texture(scene_, in_.base_dir / im["file"].str(), Wrap::repeat, why, true);
    if (tex == kNoTexture)
        throw CompileError(why);
    if (src == "MOVIE" && im["movie_frame"].num(1) != 1)
        add_note(in_.notes, "movie '" + im["name"].str() + "': Cycles shows its frame " +
                                std::to_string(int(im["movie_frame"].num(1))) + "; read as frame 1");
    // UDIM tiles (Cycles' ImageManager tiles): one texture per tile file.
    udim_tiles_.clear();
    for (const Value& t : im["tiles"].arr()) {
        uint32_t tt = images_.texture(scene_, in_.base_dir / t["file"].str(), Wrap::repeat, why, true);
        if (tt == kNoTexture)
            throw CompileError(why);
        udim_tiles_.push_back({uint32_t(t["tile"].num(1001)), tt});
        if (uint32_t(t["tile"].num(1001)) == 1001u)
            tex = tt; // box projection and environments read tile 1001
    }
    is_float = scene_.images[scene_.textures[tex].image].is_float();
    // No colour space (Blender's is unset until the image is loaded): Cycles'
    // u_colorspace_auto, sRGB for byte images and linear for float ones
    // (ImageMetaData::detect_colorspace).
    const std::string& cs0 = im["colorspace"].str();
    std::string cs = !cs0.empty() ? cs0 : is_float ? "Linear Rec.709" : "sRGB";
    if (im["colorspace_unset"].boolean()) {
        // A file Blender never decoded: Cycles reads it with the empty colour-space name,
        // which it does not know, as scene linear (detect_known_colorspace warns too).
        cs = "Linear Rec.709";
        add_note(in_.notes, "image '" + im["name"].str() + "' has no colour space; read as scene linear, as Cycles");
    }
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
    // "Scene Linear": pixels the export converted to the working space already.
    WorkingSpace img_ws = WorkingSpace::Rec709;
    const bool known_linear = working_space_from_name(cs, img_ws) || cs == "Linear" || cs == "Scene Linear";
    if (cs == "Scene Linear")
        img_ws = scene_.working_space;
    if (cs == "sRGB") {
        if (is_float)
            throw CompileError("float image '" + im["name"].str() + "' in sRGB is not supported");
        flags |= K_IMGF_SRGB;
    } else if (!data && cs.rfind("Linear", 0) != 0 && !known_linear) {
        throw CompileError("image '" + im["name"].str() + "' is in colour space " + cs);
    } else if (!data && !known_linear) {
        // Cycles converts to scene linear through OCIO; the export converts these.
        add_note(in_.notes, "image '" + im["name"].str() + "' is in " + cs +
                                "; read as Linear Rec.709 (no gamut conversion yet)");
    }
    // Rec.709 colour (sRGB and Linear Rec.709 files) into another working space, as Cycles'
    // OCIO processor converts it on load.
    if (!data && scene_.working_space != WorkingSpace::Rec709 && img_ws == WorkingSpace::Rec709) {
        flags |= K_IMGF_TO_WS;
    } else if (!data && img_ws != scene_.working_space) {
        add_note(in_.notes, "image '" + im["name"].str() + "' is in " + cs + "; read as the working space");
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
    // No image, or its file is missing (the export's "missing"): Cycles'
    // kernel_image_interp returns the node's Missing colour, IMAGE_MISSING_RGBA
    // (magenta, alpha 1), for an image it could not load.
    const Value& img = n.props["image"];
    if (!img.is_object() || img["missing"].boolean()) {
        add_note(in_.notes, img.is_object() ? "image '" + img["name"].str() + "' is missing; renders magenta, as Cycles"
                                            : "'" + n.name + "' has no image; renders magenta, as Cycles");
        set(n, "Color", constant(T::C, 1.0f, 0.0f, 1.0f));
        if (!environment)
            set(n, "Alpha", constant(T::F, 1.0f));
        return;
    }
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
    co = tex_mapping(n, co); // Cycles' tex_mapping.compile_begin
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
        bool udim = !udim_tiles_.empty() && p != K_IMG_PROJ_BOX;
        op(K_SVM_IMAGE, p | ((flags | (udim ? K_IMGF_UDIM : 0u)) << 8));
        word(tex);
        word(pack2(R(co), color.slot));
        word(pack2(alpha.slot, 0));
        word(fbits(float(n.props["projection_blend"].num(0.0))));
        if (udim) {
            word(uint32_t(udim_tiles_.size()));
            for (const auto& [tile, t] : udim_tiles_) {
                word(tile);
                word(t);
            }
        }
    }
    set(n, "Color", color);
    if (!environment)
        set(n, "Alpha", alpha_ignored ? constant(T::F, 1.0f) : alpha);
}

void Compiler::compile_node(const ShaderNode& n)
{
    const std::string& t = n.type;
    if (background_) {
        // Nodes that need an object or nearby geometry.
        static const char* const kNoWorld[] = {
            "ShaderNodeAttribute", "ShaderNodeUVMap", "ShaderNodeVertexColor", "ShaderNodeObjectInfo",
            "ShaderNodeTangent", "ShaderNodeNormalMap", "ShaderNodeBump", "ShaderNodeAmbientOcclusion",
            "ShaderNodeBevel", "ShaderNodeWireframe", "ShaderNodeRaycast", "ShaderNodeTexIES",
            "ShaderNodeTexPointDensity", "ShaderNodeVectorDisplacement"};
        for (const char* k : kNoWorld)
            if (t == k)
                throw CompileError("node " + t + " is not supported in the world");
    }
    if (volume_) {
        // Nodes that need a surface (Light Path, Camera Data, Fresnel and Layer Weight run as in
        // Cycles' volumes: the path and camera are there, the normal faces back along the ray).
        static const char* const kNoVolume[] = {
            "ShaderNodeUVMap", "ShaderNodeVertexColor", "ShaderNodeTangent", "ShaderNodeNormalMap",
            "ShaderNodeBump", "ShaderNodeAmbientOcclusion", "ShaderNodeBevel", "ShaderNodeWireframe",
            "ShaderNodeRaycast", "ShaderNodeTexIES", "ShaderNodeTexPointDensity", "ShaderNodeVectorDisplacement"};
        for (const char* k : kNoVolume)
            if (t == k)
                throw CompileError("node " + t + " is not supported in a volume yet");
    }
    if (t == "ShaderNodeValue") {
        set(n, "Value", constant(T::F, float(n.outputs["Value"].num())));
    } else if (t == "FunctionNodeInputInt" || t == "FunctionNodeInputBool") {
        // Cycles syncs both as a Value node (blender/shader.cpp).
        bool is_int = t == "FunctionNodeInputInt";
        const Value& v = n.props[is_int ? "integer" : "boolean"];
        float f = v.type() == Value::Type::Bool ? (v.boolean() ? 1.0f : 0.0f) : float(int(v.num()));
        set(n, is_int ? "Integer" : "Boolean", constant(T::F, f));
    } else if (t == "FunctionNodeInputVector") {
        // A Color node in Cycles (its output is renamed Vector).
        const Value& v = n.props["vector"];
        set(n, "Vector", constant(T::V, float(v[0].num()), float(v[1].num()), float(v[2].num())));
    } else if (t == "FunctionNodeIntegerMath") {
        uint32_t type = enum_of<uint32_t>(
            n.props["operation"].str(),
            {{"ADD", K_IMATH_ADD}, {"SUBTRACT", K_IMATH_SUBTRACT}, {"MULTIPLY", K_IMATH_MULTIPLY},
             {"DIVIDE", K_IMATH_DIVIDE}, {"MULTIPLY_ADD", K_IMATH_MULTIPLY_ADD}, {"POWER", K_IMATH_POWER},
             {"FLOORED_MODULO", K_IMATH_FLOORED_MODULO}, {"ABSOLUTE", K_IMATH_ABSOLUTE},
             {"MINIMUM", K_IMATH_MINIMUM}, {"MAXIMUM", K_IMATH_MAXIMUM}, {"GCD", K_IMATH_GCD}, {"LCM", K_IMATH_LCM},
             {"NEGATE", K_IMATH_NEGATE}, {"SIGN", K_IMATH_SIGN}, {"DIVIDE_FLOOR", K_IMATH_DIVIDE_FLOOR},
             {"DIVIDE_CEIL", K_IMATH_DIVIDE_CEIL}, {"DIVIDE_ROUND", K_IMATH_DIVIDE_ROUND},
             {"MODULO", K_IMATH_MODULO}},
            "Integer Math operation");
        Ref a = input_i(n, "Value", 0), b = input_i(n, "Value_001", 0), c = input_i(n, "Value_002", 0);
        Mark mk = mark();
        Ref o = alloc(T::I);
        op(K_SVM_INTEGER_MATH, type);
        word(pack2(R(a), R(b)));
        word(pack2(R(c), o.slot));
        if (all_const({&a, &b, &c}))
            fold(mk, {&o});
        set(n, "Value", o);
    } else if (t == "FunctionNodeBooleanMath") {
        uint32_t type = enum_of<uint32_t>(
            n.props["operation"].str(),
            {{"AND", K_BMATH_AND}, {"OR", K_BMATH_OR}, {"NOT", K_BMATH_NOT}, {"NAND", K_BMATH_NAND},
             {"NOR", K_BMATH_NOR}, {"XNOR", K_BMATH_XNOR}, {"XOR", K_BMATH_XOR}, {"IMPLY", K_BMATH_IMPLY},
             {"NIMPLY", K_BMATH_NIMPLY}},
            "Boolean Math operation");
        Ref a = input_i(n, "Boolean", 0), b = input_i(n, "Boolean_001", 0);
        Mark mk = mark();
        Ref o = alloc(T::I);
        op(K_SVM_BOOLEAN_MATH, type);
        word(pack2(R(a), R(b)));
        word(pack2(o.slot, K_SVM_NONE));
        if (all_const({&a, &b}))
            fold(mk, {&o});
        set(n, "Boolean", o);
    } else if (t == "FunctionNodeGetVectorComponent") {
        Ref v = input_v(n, "Vector", 0, 0, 0);
        Ref i = input_i(n, "Index", 0);
        Mark mk = mark();
        Ref o = alloc(T::F);
        op(K_SVM_GET_VECTOR_COMPONENT);
        word(pack2(R(v), R(i)));
        word(pack2(o.slot, K_SVM_NONE));
        if (all_const({&v, &i}))
            fold(mk, {&o});
        set(n, "Value", o);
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
    } else if (t == "ShaderNodeHairInfo") {
        // Curves Info: 0 in the world and in volumes, as on surfaces that
        // are not curves.
        static const std::pair<const char*, uint32_t> outs[] = {
            {"Is Strand", K_GEOM_CURVE_IS_STRAND}, {"Intercept", K_GEOM_CURVE_INTERCEPT},
            {"Length", K_GEOM_CURVE_LENGTH},       {"Thickness", K_GEOM_CURVE_THICKNESS},
            {"Tangent Normal", K_GEOM_CURVE_TANGENT_NORMAL}, {"Random", K_GEOM_CURVE_RANDOM}};
        for (const auto& [socket, kind] : outs) {
            if (!used(n, socket))
                continue;
            T ty = kind == K_GEOM_CURVE_TANGENT_NORMAL ? T::V : T::F;
            if (background_ || volume_) {
                set(n, socket, constant(ty, 0, 0, 0));
                continue;
            }
            Ref o = alloc(ty);
            op(K_SVM_GEOMETRY, kind);
            word(pack2(o.slot, 0));
            set(n, socket, o);
        }
    } else if (t == "ShaderNodeParticleInfo") {
        // Particle Info (Cycles' svm_node_particle_info): the instance's particle, per instance in
        // the add-on's "particle:" object attribute columns (scalars in RGB, read as their
        // average). Rotation is 0: Cycles' SVM has no float4 on its stack.
        static const std::tuple<const char*, const char*, uint32_t> outs[] = {
            {"Index", "index", K_ATTR_OUT_FLOAT},       {"Random", "random", K_ATTR_OUT_FLOAT},
            {"Age", "age", K_ATTR_OUT_FLOAT},           {"Lifetime", "lifetime", K_ATTR_OUT_FLOAT},
            {"Location", "location", K_ATTR_OUT_FLOAT3}, {"Size", "size", K_ATTR_OUT_FLOAT},
            {"Velocity", "velocity", K_ATTR_OUT_FLOAT3}, {"Angular Velocity", "angular_velocity", K_ATTR_OUT_FLOAT3}};
        for (const auto& [socket, col, kind] : outs) {
            if (!used(n, socket))
                continue;
            T ty = kind == K_ATTR_OUT_FLOAT3 ? T::V : T::F;
            if (background_) {
                set(n, socket, constant(ty, 0, 0, 0));
                continue;
            }
            Ref o = alloc(ty);
            op(K_SVM_OBJECT_ATTR, kind);
            word(svm_object_attribute_column(scene_, std::string("particle:") + col));
            word(pack2(o.slot, 0));
            set(n, socket, o);
        }
        if (used(n, "Rotation"))
            set(n, "Rotation", constant(T::V, 0, 0, 0));
    } else if (t == "ShaderNodePointInfo") {
        // Point Info: 0 in the world, in volumes and off point clouds.
        static const std::pair<const char*, uint32_t> outs[] = {
            {"Position", K_GEOM_POINT_POSITION}, {"Radius", K_GEOM_POINT_RADIUS}, {"Random", K_GEOM_POINT_RANDOM}};
        for (const auto& [socket, kind] : outs) {
            if (!used(n, socket))
                continue;
            T ty = kind == K_GEOM_POINT_POSITION ? T::V : T::F;
            if (background_ || volume_) {
                set(n, socket, constant(ty, 0, 0, 0));
                continue;
            }
            Ref o = alloc(ty);
            op(K_SVM_GEOMETRY, kind);
            word(pack2(o.slot, 0));
            set(n, socket, o);
        }
    } else if (t == "ShaderNodeAttribute") {
        node_attribute(n);
    } else if (t == "ShaderNodeUVMap" && n.props["from_instancer"].boolean(false) && !background_) {
        set(n, "UV", dupli_coord("uv")); // Cycles' from_dupli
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
    } else if (t == "ShaderNodeTexSky") {
        node_sky(n);
    } else if (node_texture(n) || node_color(n) || node_context(n) || node_light(n)) {
    } else {
        throw CompileError("node " + t + " ('" + n.name + "') is not supported yet");
    }
}

// ---- procedural textures (M5 step 5)

static bool prop_bool(const Value& v) { return v.type() == Value::Type::Bool && v.boolean(); }

static bool is_str(const Value& v) { return v.type() == Value::Type::String; }

// The Vector input of a texture node: linked, else generated coordinates
// (Cycles' LINK_TEXTURE_GENERATED). Texture mapping must be the identity.
Ref Compiler::tex_vector(const ShaderNode& n)
{
    Ref v = linked(n, "Vector") ? input(n, "Vector", T::V, constant(T::V, 0, 0, 0)) : generated();
    return tex_mapping(n, v);
}

// The node's Texture Mapping panel (Cycles' TextureMapping, as blender/shader.cpp
// get_tex_mapping syncs it: translation, rotation, scale, type and the axis projections; not
// the min/max clamp, which Cycles' sync leaves off). The axes are remapped first (Cycles'
// projection matrix mmat), then the Mapping node's transform of the same type, which is
// Cycles' compute_transform for each type (TEXTURE and NORMAL clamp the scale away from 0).
Ref Compiler::tex_mapping(const ShaderNode& n, Ref v)
{
    const Value& tm = n.props["texture_mapping"];
    if (!tm.is_object())
        return v;
    auto vec = [&](const char* k, float d) {
        float3 r{d, d, d};
        const Value& a = tm[k];
        if (a.is_array() && a.size() == 3)
            r = float3{float(a[0].num(d)), float(a[1].num(d)), float(a[2].num(d))};
        return r;
    };
    float3 loc = vec("translation", 0.0f), rot = vec("rotation", 0.0f), scale = vec("scale", 1.0f);
    auto axis = [&](const char* k, const char* d) { return is_str(tm[k]) ? tm[k].str() : std::string(d); };
    std::string ax[3] = {axis("mapping_x", "X"), axis("mapping_y", "Y"), axis("mapping_z", "Z")};
    std::string type = is_str(tm["vector_type"]) ? tm["vector_type"].str() : std::string("POINT");
    bool axes = ax[0] == "X" && ax[1] == "Y" && ax[2] == "Z";
    auto eq = [](float3 a, float3 b) { return a.x == b.x && a.y == b.y && a.z == b.z; };
    if (axes && eq(loc, float3{0, 0, 0}) && eq(rot, float3{0, 0, 0}) && eq(scale, float3{1, 1, 1}))
        return v; // Cycles' TextureMapping::skip
    if (!axes) {
        Mark mk = mark();
        Ref c[3] = {alloc(T::F), alloc(T::F), alloc(T::F)};
        op(K_SVM_SEPARATE, K_COLOR_RGB);
        word(pack2(R(v), c[0].slot));
        word(pack2(c[1].slot, c[2].slot));
        if (v.is_const)
            fold(mk, {&c[0], &c[1], &c[2]});
        Ref pick[3];
        for (int i = 0; i < 3; i++)
            pick[i] = ax[i] == "X" ? c[0] : ax[i] == "Y" ? c[1] : ax[i] == "Z" ? c[2] : constant(T::F, 0.0f);
        Mark mk2 = mark();
        Ref o = alloc(T::V);
        op(K_SVM_COMBINE, K_COLOR_RGB);
        word(pack2(R(pick[0]), R(pick[1])));
        word(pack2(R(pick[2]), o.slot));
        if (all_const({&pick[0], &pick[1], &pick[2]}))
            fold(mk2, {&o});
        v = o;
    }
    uint32_t kind = enum_of<uint32_t>(type, {{"POINT", K_MAPPING_POINT}, {"TEXTURE", K_MAPPING_TEXTURE},
                                             {"VECTOR", K_MAPPING_VECTOR}, {"NORMAL", K_MAPPING_NORMAL}},
                                      "texture mapping type");
    if (kind == K_MAPPING_TEXTURE || kind == K_MAPPING_NORMAL) // keep the matrix invertible
    {
        auto clamp5 = [](float c) { return std::fabs(c) < 1e-5f ? (c < 0.0f ? -1e-5f : 1e-5f) : c; };
        scale = float3{clamp5(scale.x), clamp5(scale.y), clamp5(scale.z)};
    }
    Ref l = constant(T::V, loc.x, loc.y, loc.z), r = constant(T::V, rot.x, rot.y, rot.z);
    Ref sc = constant(T::V, scale.x, scale.y, scale.z);
    Mark mk = mark();
    Ref o = alloc(T::V);
    op(K_SVM_MAPPING, kind);
    word(pack2(R(v), R(l)));
    word(pack2(R(r), R(sc)));
    word(pack2(o.slot, 0));
    if (v.is_const)
        fold(mk, {&o});
    return o;
}

// Working-space RGB to CIE XYZ: the inverse of the kernel's ws_xyz_to_rgb, so the kernel
// gives back the RGB it was handed.
static float3 rgb_to_xyz(WorkingSpace ws, const float* rgb)
{
    float inv[3][3], o[3];
    mat3_inverse(working_space_matrices(ws).xyz_to_rgb, inv);
    mat3_mul(inv, rgb, o);
    return float3{o[0], o[1], o[2]};
}

// Sky Texture (the M5 sky step): Preetham, Hosek-Wilkie and Single Scattering; the
// precompute is scene/sky.cpp, the kernel kernel/svm/sky.h. Multiple
// Scattering uses the table the exporter baked from Cycles itself
// (props "cycles_bake", blender/parhelion/graphs.py bake_sky), or without one the
// fitted approximation.
void Compiler::node_sky(const ShaderNode& n)
{
    auto num = [&](const char* k, float d) {
        const Value& v = n.props[k];
        return v.type() == Value::Type::Number ? float(v.num()) : d;
    };
    const std::string type = is_str(n.props["sky_type"]) ? n.props["sky_type"].str() : "MULTIPLE_SCATTERING";
    if (type != "PREETHAM" && type != "HOSEK_WILKIE" && type != "SINGLE_SCATTERING" &&
        type != "MULTIPLE_SCATTERING")
        throw CompileError("Sky Texture '" + n.name + "': sky type " + type + " is not supported yet");
    bool disc = n.props["sun_disc"].type() == Value::Type::Bool ? n.props["sun_disc"].boolean() : true;
    // With the sun disc on, Cycles 5.2 ignores a linked Vector on the
    // scattering types and uses the default (measured: a constant or
    // Window-driven vector renders as the plain sky).
    Ref dir = tex_vector(n);
    if (type != "PREETHAM" && type != "HOSEK_WILKIE" && disc)
        dir = generated();
    Ref color = out_if(n, "Color", T::C);
    if (color.slot == K_SVM_NONE)
        return;
    if (type == "PREETHAM" || type == "HOSEK_WILKIE") {
        float3 sd = float3{0.0f, 0.0f, 1.0f};
        const Value& v = n.props["sun_direction"];
        if (v.is_array() && v.size() == 3)
            sd = float3{float(v[0].num()), float(v[1].num()), float(v[2].num())};
        if (type == "HOSEK_WILKIE") {
            float w[K_SKY_HOSEK_WORDS];
            sky_hosek(sd, num("turbidity", 2.2f), num("ground_albedo", 0.3f), w);
            op(K_SVM_SKY, K_SKY_HOSEK);
            word(pack2(R(dir), color.slot));
            for (float f : w)
                word(fbits(f));
        } else {
            float w[K_SKY_PREETHAM_WORDS];
            sky_preetham(sd, num("turbidity", 2.2f), w);
            op(K_SVM_SKY, K_SKY_PREETHAM);
            word(pack2(R(dir), color.slot));
            for (float f : w)
                word(fbits(f));
        }
    } else {
        SkySingleScattering p;
        p.sun_elevation = num("sun_elevation", p.sun_elevation);
        p.sun_size = num("sun_size", p.sun_size);
        p.altitude = num("altitude", p.altitude);
        p.air_density = num("air_density", p.air_density);
        p.aerosol_density = num("aerosol_density", p.aerosol_density);
        p.ozone_density = num("ozone_density", p.ozone_density);
        Image im;
        im.name = "sky:" + n.name;
        im.width = kSkyLutWidth;
        im.height = kSkyLutHeight;
        const bool ms = type == "MULTIPLE_SCATTERING";
        const Value& bake = n.props["cycles_bake"];
        bool baked_sun = false;
        float bottom[3], top[3];
        if (ms && bake.is_object() && is_str(bake["file"])) {
            // Cycles' own table (working-space RGB, row 0 at the top) back to the XYZ the kernel reads.
            ImageRGB rgb;
            std::string err;
            fs::path file = in_.base_dir / bake["file"].str();
            // The table is in the working space of the file that baked it (a headless bake's:
            // Linear Rec.709), not necessarily this scene's.
            WorkingSpace bws = WorkingSpace::Rec709;
            if (is_str(bake["working_space"]) && !working_space_from_name(bake["working_space"].str(), bws))
                throw CompileError("Sky Texture '" + n.name + "': baked sky in unknown working space " +
                                   bake["working_space"].str());
            if (!read_exr(file.string(), rgb, &err))
                throw CompileError("Sky Texture '" + n.name + "': baked sky " + file.string() + ": " + err);
            im.width = rgb.width;
            im.height = rgb.height;
            im.rgba_f.resize(rgb.pixels.size());
            for (size_t i = 0; i < rgb.pixels.size(); i++) {
                const float c[3] = {rgb.pixels[i].x, rgb.pixels[i].y, rgb.pixels[i].z};
                float3 xyz = rgb_to_xyz(bws, c);
                im.rgba_f[i] = float4{xyz.x, xyz.y, xyz.z, 1.0f};
            }
            const Value& b = bake["sun_bottom"];
            const Value& t = bake["sun_top"];
            if (b.is_array() && b.size() == 3 && t.is_array() && t.size() == 3) {
                const float cb[3] = {float(b[0].num()), float(b[1].num()), float(b[2].num())};
                const float ct[3] = {float(t[0].num()), float(t[1].num()), float(t[2].num())};
                float3 xb = rgb_to_xyz(bws, cb), xt = rgb_to_xyz(bws, ct);
                bottom[0] = xb.x, bottom[1] = xb.y, bottom[2] = xb.z;
                top[0] = xt.x, top[1] = xt.y, top[2] = xt.z;
                baked_sun = true;
            }
        } else if (ms) {
            sky_multiple_scattering_lut(p, im.rgba_f); // approximate (PLAN, step 8b)
        } else {
            sky_single_scattering_lut(p, im.rgba_f);
        }
        uint32_t tex = uint32_t(scene_.textures.size());
        scene_.textures.push_back(Texture{uint32_t(scene_.images.size()), Wrap::repeat, Wrap::clamp});
        scene_.images.push_back(std::move(im));
        if (ms && !baked_sun)
            sky_multiple_scattering_sun(p, bottom, top);
        else if (!ms)
            sky_single_scattering_sun(p, bottom, top);
        float w[K_SKY_NISHITA_WORDS] = {p.sun_elevation,
                                        -num("sun_rotation", 0.0f), // measured: Cycles turns the other way
                                        disc ? p.sun_size : -1.0f,
                                        num("sun_intensity", 1.0f),
                                        sky_earth_intersection_angle(p.altitude, ms),
                                        bottom[0], bottom[1], bottom[2], top[0], top[1], top[2]};
        op(K_SVM_SKY, K_SKY_NISHITA);
        word(pack2(R(dir), color.slot));
        word(tex);
        for (float f : w)
            word(fbits(f));
        extra_features_ |= K_FEAT_SVM_IMAGE;
    }
    set(n, "Color", color);
}

// IES Texture and Light Falloff (M5 step 8).
bool Compiler::node_light(const ShaderNode& n)
{
    const std::string& t = n.type;
    if (t == "ShaderNodeTexIES") {
        // The profile: Internal (a text block the exporter wrote out) or
        // External (a file path). No readable file: Cycles outputs 100.
        std::string file;
        if (is_str(n.props["mode"]) && n.props["mode"].str() == "EXTERNAL") {
            file = is_str(n.props["filepath"]) ? n.props["filepath"].str() : "";
            if (file.rfind("//", 0) == 0)
                file = file.substr(2);
        } else if (n.props["ies"].is_object() && is_str(n.props["ies"]["file"])) {
            file = n.props["ies"]["file"].str();
        }
        IesTable tb;
        bool have = false, valid = false;
        if (!file.empty()) {
            std::filesystem::path fp(file);
            if (fp.is_relative())
                fp = in_.base_dir / fp;
            std::ifstream f(fp, std::ios::binary);
            if (f) {
                have = true;
                std::stringstream ss;
                ss << f.rdbuf();
                std::string why;
                valid = parse_ies(ss.str(), tb, why);
                if (!valid) {
                    std::fprintf(stderr, "IES Texture '%s': %s; outputs 0\n", n.name.c_str(), why.c_str());
                    add_note(in_.notes, "IES Texture '" + n.name + "': " + why + "; outputs 0");
                }
            }
        }
        if (!have)
            std::fprintf(stderr, "IES Texture '%s': no profile; outputs 100 as in Cycles\n", n.name.c_str());
        Ref vec;
        if (linked(n, "Vector")) {
            vec = input(n, "Vector", T::V, constant(T::V, 0, 0, 0));
        } else {
            // Unlinked: the incoming direction in object space (measured
            // in Cycles 5.2 on a light: Geometry Incoming through Vector
            // Transform World -> Object matches, Normal does not).
            Ref inc = alloc(T::V);
            op(K_SVM_GEOMETRY, K_GEOM_INCOMING);
            word(pack2(inc.slot, 0));
            vec = alloc(T::V);
            op(K_SVM_VECTOR_TRANSFORM, K_VXF_VECTOR | K_VXF_WORLD << 4 | K_VXF_OBJECT << 8);
            word(pack2(inc.slot, vec.slot));
        }
        Ref strength = input_f(n, "Strength", 1.0f);
        Ref fac = out_if(n, "Fac", T::F);
        uint32_t hn = have ? (valid ? uint32_t(tb.h.size()) : 0u) : K_IES_MISSING;
        uint32_t vn = valid ? uint32_t(tb.v.size()) : 0u;
        op(K_SVM_IES);
        word(pack2(R(vec), R(strength)));
        word(pack2(fac.slot, K_SVM_NONE));
        word(hn | vn << 16);
        if (valid) {
            for (float a : tb.h)
                word(fbits(a));
            for (float a : tb.v)
                word(fbits(a));
            for (float c : tb.values)
                word(fbits(c));
        }
        set(n, "Fac", fac);
        return true;
    }
    if (t == "ShaderNodeLightFalloff") {
        static const char* outs[] = {"Quadratic", "Linear", "Constant"};
        Ref strength = input_f(n, "Strength", 100.0f), smooth = input_f(n, "Smooth", 0.0f);
        for (uint32_t i = 0; i < 3; i++) {
            Ref o = out_if(n, outs[i], T::F);
            if (o.slot != K_SVM_NONE) {
                op(K_SVM_LIGHT_FALLOFF, i);
                word(pack2(R(strength), R(smooth)));
                word(pack2(o.slot, K_SVM_NONE));
            }
            set(n, outs[i], o);
        }
        return true;
    }
    return false;
}

static uint32_t dims_of(const Value& v)
{
    return enum_of<uint32_t>(v.str(), {{"1D", 1u}, {"2D", 2u}, {"3D", 3u}, {"4D", 4u}}, "dimensions");
}

bool Compiler::node_texture(const ShaderNode& n)
{
    const std::string& t = n.type;
    if (t == "ShaderNodeTexNoise") {
        uint32_t dims = dims_of(n.props["noise_dimensions"]);
        uint32_t type = enum_of<uint32_t>(n.props["noise_type"].str(),
                                          {{"MULTIFRACTAL", K_NOISE_MULTIFRACTAL},
                                           {"FBM", K_NOISE_FBM},
                                           {"HYBRID_MULTIFRACTAL", K_NOISE_HYBRID_MULTIFRACTAL},
                                           {"RIDGED_MULTIFRACTAL", K_NOISE_RIDGED_MULTIFRACTAL},
                                           {"HETERO_TERRAIN", K_NOISE_HETERO_TERRAIN}},
                                          "noise type");
        bool want_color = used_merged(n, "Color");
        Ref co = dims == 1 ? constant(T::V, 0, 0, 0) : tex_vector(n);
        Ref w = dims == 1 || dims == 4 ? input_f(n, "W", 0) : constant(T::F, 0);
        Ref scale = input_f(n, "Scale", 5), detail = input_f(n, "Detail", 2), rough = input_f(n, "Roughness", 0.5f);
        Ref lac = input_f(n, "Lacunarity", 2), offset = input_f(n, "Offset", 0), gain = input_f(n, "Gain", 1);
        Ref dist = input_f(n, "Distortion", 0);
        Mark mk = mark();
        Ref fac = out_if(n, "Fac", T::F), color = out_if(n, "Color", T::C);
        op(K_SVM_TEX_NOISE, dims | type << 4 | uint32_t(prop_bool(n.props["normalize"])) << 8 |
                                uint32_t(want_color) << 9);
        word(pack2(R(co), R(w)));
        word(pack2(R(scale), R(detail)));
        word(pack2(R(rough), R(lac)));
        word(pack2(R(offset), R(gain)));
        word(pack2(R(dist), fac.slot));
        word(pack2(color.slot, K_SVM_NONE));
        if (all_const({&co, &w, &scale, &detail, &rough, &lac, &offset, &gain, &dist}))
            fold(mk, {&fac, &color});
        set(n, "Fac", fac);
        set(n, "Color", color);
        return true;
    }
    if (t == "ShaderNodeTexWhiteNoise") {
        uint32_t dims = dims_of(n.props["noise_dimensions"]);
        // Unlinked, Cycles' White Noise reads the socket value (no implicit coordinates).
        Ref co = dims == 1 ? constant(T::V, 0, 0, 0) : input_v(n, "Vector", 0, 0, 0);
        Ref w = dims == 1 || dims == 4 ? input_f(n, "W", 0) : constant(T::F, 0);
        Mark mk = mark();
        Ref value = out_if(n, "Value", T::F), color = out_if(n, "Color", T::C);
        op(K_SVM_TEX_WHITE_NOISE, dims);
        word(pack2(R(co), R(w)));
        word(pack2(value.slot, color.slot));
        if (all_const({&co, &w}))
            fold(mk, {&value, &color});
        set(n, "Value", value);
        set(n, "Color", color);
        return true;
    }
    if (t == "ShaderNodeTexVoronoi") {
        uint32_t dims = dims_of(n.props["voronoi_dimensions"]);
        uint32_t feature = enum_of<uint32_t>(n.props["feature"].str(),
                                             {{"F1", K_VORONOI_F1},
                                              {"F2", K_VORONOI_F2},
                                              {"SMOOTH_F1", K_VORONOI_SMOOTH_F1},
                                              {"DISTANCE_TO_EDGE", K_VORONOI_DISTANCE_TO_EDGE},
                                              {"N_SPHERE_RADIUS", K_VORONOI_N_SPHERE_RADIUS}},
                                             "voronoi feature");
        uint32_t metric = enum_of<uint32_t>(n.props["distance"].str(),
                                            {{"EUCLIDEAN", K_VORONOI_EUCLIDEAN},
                                             {"MANHATTAN", K_VORONOI_MANHATTAN},
                                             {"CHEBYCHEV", K_VORONOI_CHEBYCHEV},
                                             {"MINKOWSKI", K_VORONOI_MINKOWSKI}},
                                            "voronoi distance");
        Ref co = dims == 1 ? constant(T::V, 0, 0, 0) : tex_vector(n);
        Ref w = dims == 1 || dims == 4 ? input_f(n, "W", 0) : constant(T::F, 0);
        Ref scale = input_f(n, "Scale", 5), detail = input_f(n, "Detail", 0), rough = input_f(n, "Roughness", 0.5f);
        Ref lac = input_f(n, "Lacunarity", 2), smooth = input_f(n, "Smoothness", 1);
        Ref expo = input_f(n, "Exponent", 0.5f), rnd = input_f(n, "Randomness", 1);
        Mark mk = mark();
        Ref dist = out_if(n, "Distance", T::F), color = out_if(n, "Color", T::C);
        Ref pos = out_if(n, "Position", T::V), wo = out_if(n, "W", T::F), rad = out_if(n, "Radius", T::F);
        op(K_SVM_TEX_VORONOI,
           dims | feature << 4 | metric << 8 | uint32_t(prop_bool(n.props["normalize"])) << 12);
        word(pack2(R(co), R(w)));
        word(pack2(R(scale), R(detail)));
        word(pack2(R(rough), R(lac)));
        word(pack2(R(smooth), R(expo)));
        word(pack2(R(rnd), dist.slot));
        word(pack2(color.slot, pos.slot));
        word(pack2(wo.slot, rad.slot));
        if (all_const({&co, &w, &scale, &detail, &rough, &lac, &smooth, &expo, &rnd}))
            fold(mk, {&dist, &color, &pos, &wo, &rad});
        set(n, "Distance", dist);
        set(n, "Color", color);
        set(n, "Position", pos);
        set(n, "W", wo);
        set(n, "Radius", rad);
        return true;
    }
    if (t == "ShaderNodeTexGabor") {
        uint32_t type = enum_of<uint32_t>(n.props["gabor_type"].str(), {{"2D", K_GABOR_2D}, {"3D", K_GABOR_3D}},
                                          "gabor type");
        Ref co = tex_vector(n);
        Ref scale = input_f(n, "Scale", 5), freq = input_f(n, "Frequency", 2), aniso = input_f(n, "Anisotropy", 1);
        Ref o2 = input_f(n, "Orientation 2D", 0.7853981852531433f);
        Ref o3 = input_v(n, "Orientation 3D", 1.4142135381698608f, 1.4142135381698608f, 0);
        Mark mk = mark();
        Ref value = out_if(n, "Value", T::F), phase = out_if(n, "Phase", T::F), inten = out_if(n, "Intensity", T::F);
        op(K_SVM_TEX_GABOR, type);
        word(pack2(R(co), R(scale)));
        word(pack2(R(freq), R(aniso)));
        word(pack2(R(o2), R(o3)));
        word(pack2(value.slot, phase.slot));
        word(pack2(inten.slot, K_SVM_NONE));
        if (all_const({&co, &scale, &freq, &aniso, &o2, &o3}))
            fold(mk, {&value, &phase, &inten});
        set(n, "Value", value);
        set(n, "Phase", phase);
        set(n, "Intensity", inten);
        return true;
    }
    if (t == "ShaderNodeTexWave") {
        uint32_t type = enum_of<uint32_t>(n.props["wave_type"].str(), {{"BANDS", K_WAVE_BANDS}, {"RINGS", K_WAVE_RINGS}},
                                          "wave type");
        uint32_t bands = enum_of<uint32_t>(n.props["bands_direction"].str(),
                                           {{"X", K_WAVE_DIR_X}, {"Y", K_WAVE_DIR_Y}, {"Z", K_WAVE_DIR_Z},
                                            {"DIAGONAL", K_WAVE_DIR_DIAGONAL}},
                                           "wave bands direction");
        uint32_t rings = enum_of<uint32_t>(n.props["rings_direction"].str(),
                                           {{"X", K_WAVE_DIR_X}, {"Y", K_WAVE_DIR_Y}, {"Z", K_WAVE_DIR_Z},
                                            {"SPHERICAL", K_WAVE_DIR_SPHERICAL}},
                                           "wave rings direction");
        uint32_t profile = enum_of<uint32_t>(n.props["wave_profile"].str(),
                                             {{"SIN", K_WAVE_PROFILE_SIN}, {"SAW", K_WAVE_PROFILE_SAW},
                                              {"TRI", K_WAVE_PROFILE_TRI}},
                                             "wave profile");
        Ref co = tex_vector(n);
        Ref scale = input_f(n, "Scale", 5), distortion = input_f(n, "Distortion", 0), detail = input_f(n, "Detail", 2);
        Ref dscale = input_f(n, "Detail Scale", 1), drough = input_f(n, "Detail Roughness", 0.5f);
        Ref phase = input_f(n, "Phase Offset", 0);
        Mark mk = mark();
        Ref fac = out_if(n, "Fac", T::F), color = out_if(n, "Color", T::C);
        op(K_SVM_TEX_WAVE, type | bands << 4 | rings << 8 | profile << 12);
        word(pack2(R(co), R(scale)));
        word(pack2(R(distortion), R(detail)));
        word(pack2(R(dscale), R(drough)));
        word(pack2(R(phase), fac.slot));
        word(pack2(color.slot, K_SVM_NONE));
        if (all_const({&co, &scale, &distortion, &detail, &dscale, &drough, &phase}))
            fold(mk, {&fac, &color});
        set(n, "Fac", fac);
        set(n, "Color", color);
        return true;
    }
    if (t == "ShaderNodeTexMagic") {
        Ref co = tex_vector(n);
        Ref scale = input_f(n, "Scale", 5), distortion = input_f(n, "Distortion", 1);
        Mark mk = mark();
        Ref fac = out_if(n, "Fac", T::F), color = out_if(n, "Color", T::C);
        op(K_SVM_TEX_MAGIC, uint32_t(std::clamp(int(n.props["turbulence_depth"].num()), 0, 255)));
        word(pack2(R(co), R(scale)));
        word(pack2(R(distortion), fac.slot));
        word(pack2(color.slot, K_SVM_NONE));
        if (all_const({&co, &scale, &distortion}))
            fold(mk, {&fac, &color});
        set(n, "Fac", fac);
        set(n, "Color", color);
        return true;
    }
    if (t == "ShaderNodeTexBrick") {
        Ref co = tex_vector(n);
        Ref c1 = input_c(n, "Color1", 0.8f, 0.8f, 0.8f), c2 = input_c(n, "Color2", 0.2f, 0.2f, 0.2f);
        Ref mortar = input_c(n, "Mortar", 0, 0, 0), scale = input_f(n, "Scale", 5);
        Ref msize = input_f(n, "Mortar Size", 0.02f), msmooth = input_f(n, "Mortar Smooth", 0.1f);
        Ref bias = input_f(n, "Bias", 0), bw = input_f(n, "Brick Width", 0.5f), rh = input_f(n, "Row Height", 0.25f);
        Mark mk = mark();
        Ref fac = out_if(n, "Fac", T::F), color = out_if(n, "Color", T::C);
        op(K_SVM_TEX_BRICK, uint32_t(std::clamp(int(n.props["offset_frequency"].num()), 0, 255)) |
                                uint32_t(std::clamp(int(n.props["squash_frequency"].num()), 0, 255)) << 8);
        word(pack2(R(co), R(c1)));
        word(pack2(R(c2), R(mortar)));
        word(pack2(R(scale), R(msize)));
        word(pack2(R(msmooth), R(bias)));
        word(pack2(R(bw), R(rh)));
        word(pack2(fac.slot, color.slot));
        word(fbits(float(n.props["offset"].num())));
        word(fbits(float(n.props["squash"].num())));
        if (all_const({&co, &c1, &c2, &mortar, &scale, &msize, &msmooth, &bias, &bw, &rh}))
            fold(mk, {&fac, &color});
        set(n, "Fac", fac);
        set(n, "Color", color);
        return true;
    }
    if (t == "ShaderNodeTexChecker") {
        Ref co = tex_vector(n);
        Ref c1 = input_c(n, "Color1", 0.8f, 0.8f, 0.8f), c2 = input_c(n, "Color2", 0.2f, 0.2f, 0.2f);
        Ref scale = input_f(n, "Scale", 5);
        Mark mk = mark();
        Ref fac = out_if(n, "Fac", T::F), color = out_if(n, "Color", T::C);
        op(K_SVM_TEX_CHECKER);
        word(pack2(R(co), R(c1)));
        word(pack2(R(c2), R(scale)));
        word(pack2(fac.slot, color.slot));
        if (all_const({&co, &c1, &c2, &scale}))
            fold(mk, {&fac, &color});
        set(n, "Fac", fac);
        set(n, "Color", color);
        return true;
    }
    if (t == "ShaderNodeTexGradient") {
        uint32_t type = enum_of<uint32_t>(n.props["gradient_type"].str(),
                                          {{"LINEAR", K_GRADIENT_LINEAR},
                                           {"QUADRATIC", K_GRADIENT_QUADRATIC},
                                           {"EASING", K_GRADIENT_EASING},
                                           {"DIAGONAL", K_GRADIENT_DIAGONAL},
                                           {"RADIAL", K_GRADIENT_RADIAL},
                                           {"QUADRATIC_SPHERE", K_GRADIENT_QUADRATIC_SPHERE},
                                           {"SPHERICAL", K_GRADIENT_SPHERICAL}},
                                          "gradient type");
        Ref co = tex_vector(n);
        Mark mk = mark();
        Ref fac = out_if(n, "Fac", T::F), color = out_if(n, "Color", T::C);
        op(K_SVM_TEX_GRADIENT, type);
        word(pack2(R(co), fac.slot));
        word(pack2(color.slot, K_SVM_NONE));
        if (all_const({&co}))
            fold(mk, {&fac, &color});
        set(n, "Fac", fac);
        set(n, "Color", color);
        return true;
    }
    if (t == "ShaderNodeRadialTiling") {
        Ref v = input_v(n, "Vector", 0, 0, 0); // unlinked: the socket value, as Cycles
        Ref sides = input_f(n, "Sides", 5), round = input_f(n, "Roundness", 0);
        Mark mk = mark();
        Ref coords = out_if(n, "Segment Coordinates", T::V), id = out_if(n, "Segment ID", T::F);
        Ref width = out_if(n, "Segment Width", T::F), rot = out_if(n, "Segment Rotation", T::F);
        op(K_SVM_RADIAL_TILING, uint32_t(prop_bool(n.props["normalize"])));
        word(pack2(R(v), R(sides)));
        word(pack2(R(round), coords.slot));
        word(pack2(id.slot, width.slot));
        word(pack2(rot.slot, K_SVM_NONE));
        if (all_const({&v, &sides, &round}))
            fold(mk, {&coords, &id, &width, &rot});
        set(n, "Segment Coordinates", coords);
        set(n, "Segment ID", id);
        set(n, "Segment Width", width);
        set(n, "Segment Rotation", rot);
        return true;
    }
    return false;
}

// ---- colour and vector nodes (M5 step 5)

// The baked table of a Color Ramp or curve mapping (blender/parhelion/graphs.py).
static const Value& node_table(const ShaderNode& n, const char* prop, size_t& count)
{
    const Value& tb = n.props[prop]["table"];
    if (!tb.is_array() || tb.size() < 2 || tb.size() > 0xFFFFu)
        throw CompileError("node '" + n.name + "' has no exported table");
    count = tb.size();
    return tb;
}

bool Compiler::node_color(const ShaderNode& n)
{
    const std::string& t = n.type;
    if (t == "ShaderNodeValToRGB") {
        size_t cnt;
        const Value& tb = node_table(n, "color_ramp", cnt);
        bool interp = n.props["color_ramp"]["interpolation"].str() != "CONSTANT";
        Ref fac = input_f(n, "Fac", 0.5f);
        Mark mk = mark();
        Ref color = out_if(n, "Color", T::C), alpha = out_if(n, "Alpha", T::F);
        op(K_SVM_RAMP, uint32_t(interp) | uint32_t(cnt) << 8);
        word(pack2(R(fac), color.slot));
        word(pack2(alpha.slot, K_SVM_NONE));
        for (size_t i = 0; i < cnt; i++)
            for (size_t c = 0; c < 4; c++)
                word(fbits(float(tb[i][c].num())));
        if (all_const({&fac}))
            fold(mk, {&color, &alpha});
        set(n, "Color", color);
        set(n, "Alpha", alpha);
        return true;
    }
    if (t == "ShaderNodeRGBCurve" || t == "ShaderNodeVectorCurve" || t == "ShaderNodeFloatCurve") {
        bool is_float = t == "ShaderNodeFloatCurve";
        const char* in_s = t == "ShaderNodeRGBCurve" ? "Color" : is_float ? "Value" : "Vector";
        T kind = t == "ShaderNodeRGBCurve" ? T::C : is_float ? T::F : T::V;
        size_t cnt;
        const Value& tb = node_table(n, "mapping", cnt);
        const Value& range = n.props["mapping"]["table_range"];
        bool extrap = is_str(n.props["mapping"]["extend"]) && n.props["mapping"]["extend"].str() == "EXTRAPOLATED";
        Ref fac = input_f(n, is_float ? "Factor" : "Fac", 1);
        Ref in = kind == T::F   ? input_f(n, in_s, 1)
                 : kind == T::C ? input_c(n, in_s, 1, 1, 1)
                                : input_v(n, in_s, 0, 0, 0);
        Mark mk = mark();
        Ref out = alloc(kind);
        op(is_float ? K_SVM_FLOAT_CURVE : K_SVM_CURVES, uint32_t(extrap) | uint32_t(cnt) << 8);
        word(pack2(R(fac), R(in)));
        word(pack2(out.slot, K_SVM_NONE));
        word(fbits(float(range[0].num())));
        word(fbits(float(range[1].num())));
        for (size_t i = 0; i < cnt; i++) {
            if (is_float)
                word(fbits(float(tb[i].num())));
            else
                for (size_t c = 0; c < 3; c++)
                    word(fbits(float(tb[i][c].num())));
        }
        if (all_const({&fac, &in}))
            fold(mk, {&out});
        set(n, in_s, out);
        return true;
    }
    if (t == "ShaderNodeHueSaturation") {
        Ref hue = input_f(n, "Hue", 0.5f), sat = input_f(n, "Saturation", 1), val = input_f(n, "Value", 1);
        Ref fac = input_f(n, "Fac", 1), c = input_c(n, "Color", 0.8f, 0.8f, 0.8f);
        Mark mk = mark();
        Ref o = alloc(T::C);
        op(K_SVM_HSV);
        word(pack2(R(hue), R(sat)));
        word(pack2(R(val), R(fac)));
        word(pack2(R(c), o.slot));
        if (all_const({&hue, &sat, &val, &fac, &c}))
            fold(mk, {&o});
        set(n, "Color", o);
        return true;
    }
    if (t == "ShaderNodeGamma") {
        Ref c = input_c(n, "Color", 1, 1, 1), g = input_f(n, "Gamma", 1);
        Mark mk = mark();
        Ref o = alloc(T::C);
        op(K_SVM_GAMMA);
        word(pack2(R(c), R(g)));
        word(pack2(o.slot, K_SVM_NONE));
        if (all_const({&c, &g}))
            fold(mk, {&o});
        set(n, "Color", o);
        return true;
    }
    if (t == "ShaderNodeBrightContrast") {
        Ref c = input_c(n, "Color", 1, 1, 1), b = input_f(n, "Bright", 0), k = input_f(n, "Contrast", 0);
        Mark mk = mark();
        Ref o = alloc(T::C);
        op(K_SVM_BRIGHT_CONTRAST);
        word(pack2(R(c), R(b)));
        word(pack2(R(k), o.slot));
        if (all_const({&c, &b, &k}))
            fold(mk, {&o});
        set(n, "Color", o);
        return true;
    }
    if (t == "ShaderNodeInvert") {
        Ref fac = input_f(n, "Fac", 1), c = input_c(n, "Color", 0, 0, 0);
        Mark mk = mark();
        Ref o = alloc(T::C);
        op(K_SVM_INVERT);
        word(pack2(R(fac), R(c)));
        word(pack2(o.slot, K_SVM_NONE));
        if (all_const({&fac, &c}))
            fold(mk, {&o});
        set(n, "Color", o);
        return true;
    }
    if (t == "ShaderNodeBlackbody") {
        Ref temp = input_f(n, "Temperature", 6500);
        Mark mk = mark();
        Ref o = alloc(T::C);
        op(K_SVM_BLACKBODY);
        word(pack2(R(temp), o.slot));
        if (all_const({&temp}))
            fold(mk, {&o});
        set(n, "Color", o);
        return true;
    }
    if (t == "ShaderNodeWavelength") {
        Ref wl = input_f(n, "Wavelength", 500);
        Mark mk = mark();
        Ref o = alloc(T::C);
        op(K_SVM_WAVELENGTH);
        word(pack2(R(wl), o.slot));
        for (const auto& row : kCieColorMatch)
            for (float f : row)
                word(fbits(f));
        if (all_const({&wl}))
            fold(mk, {&o});
        set(n, "Color", o);
        return true;
    }
    if (t == "ShaderNodeVectorRotate") {
        uint32_t type = enum_of<uint32_t>(n.props["rotation_type"].str(),
                                          {{"AXIS_ANGLE", K_VROT_AXIS},
                                           {"X_AXIS", K_VROT_X},
                                           {"Y_AXIS", K_VROT_Y},
                                           {"Z_AXIS", K_VROT_Z},
                                           {"EULER_XYZ", K_VROT_EULER_XYZ}},
                                          "vector rotate type");
        Ref v = input_v(n, "Vector", 0, 0, 0), c = input_v(n, "Center", 0, 0, 0);
        Ref axis = input_v(n, "Axis", 0, 0, 1), angle = input_f(n, "Angle", 0);
        Ref rot = input_v(n, "Rotation", 0, 0, 0);
        Mark mk = mark();
        Ref o = alloc(T::V);
        op(K_SVM_VECTOR_ROTATE, type | uint32_t(prop_bool(n.props["invert"])) << 4);
        word(pack2(R(v), R(c)));
        word(pack2(R(axis), R(angle)));
        word(pack2(R(rot), o.slot));
        if (all_const({&v, &c, &axis, &angle, &rot}))
            fold(mk, {&o});
        set(n, "Vector", o);
        return true;
    }
    if (t == "ShaderNodeVectorTransform") {
        auto space = [&](const char* k) {
            return enum_of<uint32_t>(n.props[k].str(),
                                     {{"WORLD", K_VXF_WORLD}, {"OBJECT", K_VXF_OBJECT}, {"CAMERA", K_VXF_CAMERA}},
                                     "vector transform space");
        };
        uint32_t type = enum_of<uint32_t>(n.props["vector_type"].str(),
                                          {{"VECTOR", K_VXF_VECTOR}, {"POINT", K_VXF_POINT}, {"NORMAL", K_VXF_NORMAL}},
                                          "vector transform type");
        Ref v = input_v(n, "Vector", 0.5f, 0.5f, 0.5f);
        Ref o = alloc(T::V);
        op(K_SVM_VECTOR_TRANSFORM, type | space("convert_from") << 4 | space("convert_to") << 8);
        word(pack2(R(v), o.slot));
        set(n, "Vector", o);
        return true;
    }
    return false;
}

// ---- shading-context nodes (M5 step 6)

bool Compiler::node_context(const ShaderNode& n)
{
    const std::string& t = n.type;
    // A linked Normal input, else K_SVM_NONE (the shading normal).
    auto normal_ref = [&]() {
        return linked(n, "Normal") ? R(input(n, "Normal", T::V, constant(T::V, 0, 0, 0))) : uint32_t(K_SVM_NONE);
    };
    if (t == "ShaderNodeFresnel") {
        Ref ior = input_f(n, "IOR", 1.5f);
        uint32_t nr = normal_ref();
        Ref o = alloc(T::F);
        op(K_SVM_FRESNEL);
        word(pack2(R(ior), nr));
        word(pack2(o.slot, K_SVM_NONE));
        set(n, "Fac", o);
        return true;
    }
    if (t == "ShaderNodeLayerWeight") {
        Ref blend = input_f(n, "Blend", 0.5f);
        uint32_t nr = normal_ref();
        for (uint32_t facing = 0; facing < 2; facing++) {
            const char* sock = facing ? "Facing" : "Fresnel";
            Ref o = out_if(n, sock, T::F);
            if (o.slot != K_SVM_NONE) {
                op(K_SVM_LAYER_WEIGHT, facing);
                word(pack2(R(blend), nr));
                word(pack2(o.slot, K_SVM_NONE));
            }
            set(n, sock, o);
        }
        return true;
    }
    if (t == "ShaderNodeLightPath") {
        static const char* outs[] = {"Is Camera Ray", "Is Shadow Ray", "Is Diffuse Ray", "Is Glossy Ray",
                                     "Is Singular Ray", "Is Reflection Ray", "Is Transmission Ray",
                                     "Is Volume Scatter Ray", "Ray Length", "Ray Depth", "Diffuse Depth",
                                     "Glossy Depth", "Transparent Depth", "Transmission Depth", "Portal Depth"};
        for (uint32_t i = 0; i < 15; i++) {
            Ref o = out_if(n, outs[i], T::F);
            if (o.slot != K_SVM_NONE) {
                // Shadow rays and ray lengths need no path state.
                if (i != K_LPO_SHADOW && i != K_LPO_RAY_LENGTH)
                    features2_ |= K_FEAT2_LIGHT_PATH;
                op(K_SVM_LIGHT_PATH, i);
                word(pack2(o.slot, K_SVM_NONE));
            }
            set(n, outs[i], o);
        }
        return true;
    }
    if (t == "ShaderNodeWireframe") {
        bool pixel = prop_bool(n.props["use_pixel_size"]);
        Ref size = input_f(n, "Size", 0.01f);
        Ref o = alloc(T::F);
        if (pixel)
            features2_ |= K_FEAT2_DIFF;
        op(K_SVM_WIREFRAME, pixel ? 1u : 0u);
        word(pack2(R(size), o.slot));
        set(n, "Fac", o);
        return true;
    }
    if (t == "ShaderNodeDisplacement") {
        // Cycles' Displacement node (its offset vector; the material's
        // Displacement output becomes a bump, Compiler::compile).
        Ref height = input_f(n, "Height", 0.0f), mid = input_f(n, "Midlevel", 0.5f), scale = input_f(n, "Scale", 1.0f);
        uint32_t nref = linked(n, "Normal") ? R(input(n, "Normal", T::V, constant(T::V, 0, 0, 0))) : uint32_t(K_SVM_NONE);
        Ref o = alloc(T::V);
        const bool object = !is_str(n.props["space"]) || n.props["space"].str() != "WORLD";
        op(K_SVM_DISPLACEMENT, object ? 1u : 0u);
        word(pack2(R(height), R(mid)));
        word(pack2(R(scale), nref));
        word(pack2(o.slot, K_SVM_NONE));
        set(n, "Displacement", o);
        return true;
    }
    if (t == "ShaderNodeVectorDisplacement") {
        // Cycles' VectorDisplacementNode: tangent space with the UV map's
        // tangents (the default map's when none is named).
        uint32_t space = enum_of<uint32_t>(is_str(n.props["space"]) ? n.props["space"].str() : "TANGENT",
                                           {{"TANGENT", K_NMAP_TANGENT}, {"OBJECT", K_NMAP_OBJECT},
                                            {"WORLD", K_NMAP_WORLD}},
                                           "vector displacement space");
        Ref v = input_v(n, "Vector", 0, 0, 0), mid = input_f(n, "Midlevel", 0.0f), scale = input_f(n, "Scale", 1.0f);
        Ref o = alloc(T::V);
        op(K_SVM_VECTOR_DISPLACEMENT, space);
        word(pack2(R(v), R(mid)));
        word(pack2(R(scale), o.slot));
        word(space == K_NMAP_TANGENT ? tangent_attr(is_str(n.props["uv_map"]) ? n.props["uv_map"].str() : "")
                                     : uint32_t(K_ATTR_UV));
        set(n, "Displacement", o);
        return true;
    }
    if (t == "ShaderNodeBump") {
        if (linked(n, "Filter Width"))
            throw CompileError("Bump: linked Filter Width is not supported");
        float fw = float(n.inputs["Filter Width"].num(0.1));
        Ref strength = input_f(n, "Strength", 1.0f), dist = input_f(n, "Distance", 0.001f);
        uint32_t nref = linked(n, "Normal") ? R(input(n, "Normal", T::V, constant(T::V, 0, 0, 0))) : uint32_t(K_SVM_NONE);
        Ref o = bump([&] { return input_f(n, "Height", 1.0f); }, linked(n, "Height"), strength, dist,
                     prop_bool(n.props["invert"]), nref, fw);
        set(n, "Normal", o);
        return true;
    }
    if (t == "ShaderNodeAmbientOcclusion") {
        uint32_t samples = uint32_t(std::clamp(n.props["samples"].num(16), 1.0, 128.0));
        Ref color = input_c(n, "Color", 1, 1, 1), dist = input_f(n, "Distance", 1.0f);
        uint32_t nref = linked(n, "Normal") ? R(input(n, "Normal", T::V, constant(T::V, 0, 0, 0))) : uint32_t(K_SVM_NONE);
        Ref ao = out_if(n, "AO", T::F), col = out_if(n, "Color", T::C);
        features2_ |= K_FEAT2_TRACE;
        op(K_SVM_AO, samples | (prop_bool(n.props["inside"]) ? 256u : 0u) | (prop_bool(n.props["only_local"]) ? 512u : 0u));
        word(pack2(R(color), R(dist)));
        word(pack2(nref, ao.slot));
        word(pack2(col.slot, K_SVM_NONE));
        set(n, "AO", ao);
        set(n, "Color", col);
        return true;
    }
    if (t == "ShaderNodeBevel") {
        uint32_t samples = uint32_t(std::clamp(n.props["samples"].num(4), 1.0, 128.0));
        Ref radius = input_f(n, "Radius", 0.05f);
        uint32_t nref = linked(n, "Normal") ? R(input(n, "Normal", T::V, constant(T::V, 0, 0, 0))) : uint32_t(K_SVM_NONE);
        Ref o = alloc(T::V);
        features2_ |= K_FEAT2_TRACE;
        op(K_SVM_BEVEL, samples);
        word(pack2(R(radius), nref));
        word(pack2(o.slot, K_SVM_NONE));
        set(n, "Normal", o);
        return true;
    }
    if (t == "ShaderNodeRaycast") {
        const Value& items = n.props["sample_attribute_items"];
        if (items.is_array() && items.size() > 0)
            throw CompileError("Raycast: sampled attributes are not supported");
        // Unlinked: the shading point and the shading normal.
        Ref pos = linked(n, "Position") ? input(n, "Position", T::V, constant(T::V, 0, 0, 0)) : position();
        Ref dir;
        if (linked(n, "Direction"))
            dir = input(n, "Direction", T::V, constant(T::V, 0, 0, 0));
        else {
            dir = alloc(T::V);
            op(K_SVM_GEOMETRY, K_GEOM_NORMAL);
            word(pack2(dir.slot, 0));
        }
        Ref len = input_f(n, "Length", 1.0f);
        Ref hit = out_if(n, "Is Hit", T::F), self = out_if(n, "Self Hit", T::F);
        Ref d = out_if(n, "Hit Distance", T::F), hp = out_if(n, "Hit Position", T::V), hn = out_if(n, "Hit Normal", T::V);
        features2_ |= K_FEAT2_TRACE;
        op(K_SVM_RAYCAST, prop_bool(n.props["only_local"]) ? 1u : 0u);
        word(pack2(R(pos), R(dir)));
        word(pack2(R(len), hit.slot));
        word(pack2(self.slot, d.slot));
        word(pack2(hp.slot, hn.slot));
        set(n, "Is Hit", hit);
        set(n, "Self Hit", self);
        set(n, "Hit Distance", d);
        set(n, "Hit Position", hp);
        set(n, "Hit Normal", hn);
        return true;
    }
    if (t == "GeometryNodeInputSceneTime") {
        set(n, "Seconds", constant(T::F, in_.scene_seconds));
        set(n, "Frame", constant(T::F, in_.scene_frame));
        return true;
    }
    if (t == "ShaderNodeCameraData") {
        Ref v = out_if(n, "View Vector", T::V), z = out_if(n, "View Z Depth", T::F);
        Ref d = out_if(n, "View Distance", T::F);
        op(K_SVM_CAMERA_DATA);
        word(pack2(v.slot, z.slot));
        word(pack2(d.slot, K_SVM_NONE));
        set(n, "View Vector", v);
        set(n, "View Z Depth", z);
        set(n, "View Distance", d);
        return true;
    }
    return false;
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
    {K_PRIN_DIFFUSE_ROUGHNESS, "Diffuse Roughness", T::F, {0}},
    {K_PRIN_THIN_WALL, "Thin Wall", T::F, {0}},
};

void Compiler::node_principled(const ShaderNode& n, Material& m, bool extra, uint32_t wref)
{
    const std::string& dist = n.props["distribution"].str();
    if (dist != "MULTI_GGX" && dist != "GGX")
        throw CompileError("distribution " + dist + " is not supported");
    const std::string& ssm = n.props["subsurface_method"].str();
    if (ssm != "RANDOM_WALK" && ssm != "RANDOM_WALK_SKIN" && ssm != "RANDOM_WALK_LEGACY" && ssm != "BURLEY")
        throw CompileError("subsurface method " + ssm + " is not supported");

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
    // Dispersion (Cycles' closure.h): saturate(scale) / max(Abbe number, 0), safe division.
    Ref disp_scale = input_f(n, "Transmission Dispersion Scale", 0.0f);
    Ref inv_abbe = fmath(K_MATH_DIVIDE, fmath(K_MATH_ADD, disp_scale, constant(T::F, 0.0f), true),
                         fmath(K_MATH_MAXIMUM, input_f(n, "Transmission Dispersion Abbe Number", 20.0f),
                               constant(T::F, 0.0f), false),
                         false);
    vals[K_PRIN_DISPERSION] = inv_abbe;
    if (!inv_abbe.is_const)
        refs[K_PRIN_DISPERSION] = R(inv_abbe);
    // Cycles' PrincipledBsdfNode::has_dispersion: both weights linked or non-zero.
    auto nonzero = [&](const Ref& r) { return !r.is_const || r.v[0] != 0.0f; };
    if (nonzero(disp_scale) && nonzero(vals[K_PRIN_TRANSMISSION]))
        m.dispersion = true;
    if (linked(n, "Normal"))
        refs[K_PRIN_NORMAL] = R(input_v(n, "Normal", 0, 0, 0));
    if (linked(n, "Coat Normal"))
        refs[K_PRIN_COAT_NORMAL] = R(input_v(n, "Coat Normal", 0, 0, 0));
    const Ref& aniso = vals[K_PRIN_ANISO];
    if (linked(n, "Tangent")) {
        refs[K_PRIN_TANGENT] = R(input_v(n, "Tangent", 0, 0, 0));
    } else if (!aniso.is_const || aniso.v[0] > 0.0f) {
        refs[K_PRIN_TANGENT] = default_tangent().slot;
    }
    bool multi = dist == "MULTI_GGX", skin = ssm == "RANDOM_WALK_SKIN";
    // Only inputs that vary go into the op; constants are packed into the
    // material (fields below), which the kernel starts from. A further
    // Principled has no packed material: all its inputs go into its op.
    uint32_t mask = 0;
    for (const PrinIn& p : kPrincipledInputs)
        if (extra || !vals[p.index].is_const) {
            mask |= 1u << p.index;
            refs[p.index] = R(vals[p.index]);
        }
    if (extra || !inv_abbe.is_const) {
        mask |= 1u << K_PRIN_DISPERSION;
        refs[K_PRIN_DISPERSION] = R(inv_abbe);
    }
    if (extra) {
        const Ref& sw = vals[K_PRIN_SSS_WEIGHT];
        if (!sw.is_const || sw.v[0] > 0.0f)
            throw CompileError("subsurface in a second Principled BSDF is not supported");
    }
    for (uint32_t k : {K_PRIN_NORMAL, K_PRIN_COAT_NORMAL, K_PRIN_TANGENT})
        if (refs[k] != K_SVM_NONE)
            mask |= 1u << k;
    // In a closure tree the packed emission is the light-power estimate of
    // the whole tree: the Principled emission always comes from the op.
    if (closure_mode_ && !extra)
        mask |= 1u << K_PRIN_EMISSION_COLOR;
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
    if (extra) {
        op(K_SVM_CLOSURE, K_CLN_PRINCIPLED | ((K_CLN_PRIN_EXTRA | (multi ? K_CLN_PRIN_MULTI : 0u)) << 8));
        word(pack2(wref, K_SVM_NONE));
        word(mask);
        for (size_t i = 0; i < set.size(); i += 2)
            word(pack2(set[i], i + 1 < set.size() ? set[i + 1] : K_SVM_NONE));
    } else if (mask != 0u) { // else the packed material is the whole result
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
    m.diffuse_roughness = f(K_PRIN_DIFFUSE_ROUGHNESS, 0.5f);
    m.thin_wall = f(K_PRIN_THIN_WALL, 1.0f) != 0.0f;
    if (!extra)
        m.inv_abbe = inv_abbe.is_const ? inv_abbe.v[0] : 0.0f;
    m.multiscatter = multi;
    m.subsurface_skin = skin;
    m.subsurface_burley = ssm == "BURLEY";
    m.subsurface_legacy = ssm == "RANDOM_WALK_LEGACY";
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
    if (out.type != (background_ ? "ShaderNodeOutputWorld" : "ShaderNodeOutputMaterial") &&
        !(!background_ && out.type == "ShaderNodeOutputLight")) // a light's graph (M5 step 8)
        throw CompileError("output node is " + out.type);
    m.displacement = Material::Displacement::bump;
    if (g_.link_to(out.id, "Displacement") && !background_ && out.type == "ShaderNodeOutputMaterial")
        m.displacement = g_.displacement_method == "DISPLACEMENT" ? Material::Displacement::displace
                         : g_.displacement_method == "BOTH"       ? Material::Displacement::both
                                                                  : Material::Displacement::bump;
    // Cycles' has_bump_from_displacement: Surface and Displacement linked, not Displacement Only.
    if (!background_ && out.type == "ShaderNodeOutputMaterial" && g_.link_to(out.id, "Surface") &&
        g_.link_to(out.id, "Displacement") && m.displacement != Material::Displacement::displace)
        m.has_bump = true;
    if (g_.link_to(out.id, "Displacement") && m.displacement != Material::Displacement::displace) {
        if (background_ || out.type != "ShaderNodeOutputMaterial")
            throw CompileError("displacement is only supported on material outputs");
        // Cycles' ShaderGraph::bump_from_displacement: the displacement
        // vector's height along the normal, dot(d, N), into a bump of
        // distance 1, which sets the shading normal before anything else
        // runs. The surface graph is compiled afresh after it (Cycles'
        // three copies are apart from the graph), so its nodes see the
        // new normal. Displacement and Bump: on the undisplaced surface
        // (Cycles' NODE_ENTER_BUMP_EVAL / NODE_LEAVE_BUMP_EVAL).
        const bool both = m.displacement == Material::Displacement::both;
        Ref bump_state;
        if (both) {
            bump_state = alloc(T::V);
            op(K_SVM_ENTER_BUMP_EVAL);
            word(pack2(bump_state.slot, svm_attribute_id(scene_, kUndisplacedPosition)));
            word(pack2(svm_attribute_id(scene_, kUndisplacedNormal), 0));
        }
        Ref N0 = alloc(T::V);
        op(K_SVM_GEOMETRY, K_GEOM_NORMAL);
        word(pack2(N0.slot, 0));
        auto height = [&] {
            Ref d = input(out, "Displacement", T::V, constant(T::V, 0, 0, 0));
            Ref h = alloc(T::F);
            op(K_SVM_VECTOR_MATH, K_VMATH_DOT_PRODUCT);
            word(pack2(R(d), R(N0)));
            word(pack2(R(constant(T::V, 0, 0, 0)), R(constant(T::F, 1.0f))));
            word(pack2(h.slot, K_SVM_NONE));
            return h;
        };
        Ref nb = bump(height, true, constant(T::F, 1.0f), constant(T::F, 1.0f), false, K_SVM_NONE, 0.1f);
        op(K_SVM_SET_NORMAL);
        word(pack2(nb.slot, 0));
        if (both) {
            op(K_SVM_LEAVE_BUMP_EVAL);
            word(pack2(bump_state.slot, 0));
        }
        memo_.clear();
        uv_memo_ = position_memo_ = tangent_memo_ = generated_memo_ = {SIZE_MAX, {}};
    }
    // Nothing linked to Surface: Cycles' shader has no surface closures and
    // renders black (an empty closure tree here), e.g. once an EEVEE-only
    // node that fed it is dropped (parse_graph).
    const ShaderLink* sl = g_.link_to(out.id, "Surface");
    const ShaderNode& s = node(sl ? sl->from : out.id);
    static const char* const kClosureNodes[] = {
        "ShaderNodeMixShader", "ShaderNodeAddShader", "ShaderNodeBsdfDiffuse", "ShaderNodeBsdfTranslucent",
        "ShaderNodeBsdfTransparent", "ShaderNodeBsdfAnisotropic", "ShaderNodeBsdfRefraction", "ShaderNodeBsdfGlass",
        "ShaderNodeBsdfMetallic", "ShaderNodeBsdfToon", "ShaderNodeBsdfSheen", "ShaderNodeSubsurfaceScattering",
        "ShaderNodeBackground", "ShaderNodeHoldout", "ShaderNodeBsdfRayPortal", "ShaderNodeBsdfHairPrincipled",
        "ShaderNodeBsdfHair"};
    bool tree = !sl || std::find_if(std::begin(kClosureNodes), std::end(kClosureNodes),
                                    [&](const char* t) { return s.type == t; }) != std::end(kClosureNodes);
    if (tree) {
        // A closure tree (kernel/svm/closure.h): one weighted op per closure
        // node; the packed material holds bounds for features and lights.
        closure_mode_ = true;
        if (sl)
            closure_tree(s.id, constant(T::F, 1.0f), m);
        if (principled_id_ < 0) {
            m.base_color = float3{0, 0, 0};
            m.metallic = 0;
            m.transmission = 0;
            m.specular_ior_level = 0;
            m.coat_weight = 0;
            m.sheen_weight = 0;
            m.subsurface_weight = 0;
            m.thin_film_thickness = 0;
            m.anisotropic = 0;
            m.diffuse_roughness = 0;
            m.thin_wall = false;
            m.alpha = 1;
            m.alpha_mode = AlphaMode::opaque;
            m.emission = float3{0, 0, 0};
        }
        bool transparent = transparent_ || m.alpha_mode == AlphaMode::blend;
        m.emission = emission_estimate_;
        m.svm_light = emission_estimate_.x > 0.0f || emission_estimate_.y > 0.0f || emission_estimate_.z > 0.0f;
        m.alpha_mode = transparent ? AlphaMode::blend : AlphaMode::opaque;
        m.svm_alpha = transparent;
        m.svm_holdout = holdout_;
        m.svm_closure = true;
    } else if (s.type == "ShaderNodeBsdfPrincipled") {
        node_principled(s, m);
    } else if (s.type == "ShaderNodeEmission") {
        node_emission(input_c(s, "Color", 1, 1, 1), input_f(s, "Strength", 1), m);
    } else {
        // A colour or value into Surface: Cycles converts it to emission.
        // Other shader nodes fail in compile_node.
        node_emission(convert(output(s.id, sl->from_socket), T::C), constant(T::F, 1.0f), m);
    }
    // AOV Output nodes after the shader (Cycles' NODE_AOV_START and the AOV-only nodes).
    if (in_.aovs != nullptr)
        for (int id : g_.aov_outputs) {
            const ShaderNode& a = node(id);
            const std::string name = a.props["aov_name"].str();
            auto it = std::find_if(in_.aovs->begin(), in_.aovs->end(), [&](const auto& v) { return v.first == name; });
            if (it == in_.aovs->end())
                continue;
            const uint32_t index = uint32_t(it - in_.aovs->begin());
            Ref v = it->second ? input_c(a, "Color", 0, 0, 0) : input_f(a, "Value", 0);
            op(K_SVM_AOV, index | (it->second ? K_SVM_AOV_COLOR : 0u));
            word(pack2(R(v), 0));
        }
    for (uint32_t w : {uint32_t(K_SVM_END), 0u, 0u, 0u, 0u}) // svm_run reads w1..w4 of every op
        word(w);
    std::vector<uint32_t> prog;
    prog.reserve(1 + consts_.size() + code_.size());
    prog.push_back(uint32_t(consts_.size()));
    for (float f : consts_)
        prog.push_back(fbits(f));
    prog.insert(prog.end(), code_.begin(), code_.end());
    m.svm = std::move(prog);
    m.svm_ops.clear();
    for (const auto& [pos, f] : op_features_)
        m.svm_ops.push_back(uint32_t(pos));
    m.svm_stack = slot_high_;
    m.svm_features = 0;
    for (const auto& [pos, f] : op_features_)
        m.svm_features |= f;
    m.svm_features |= extra_features_;
    m.svm_features2 = features2_;
    if (code_.size() == 5) { // END only: the packed material is the whole shader
        m.svm.clear();
        m.svm_ops.clear();
    }
    m.tex_base_color = m.tex_metal_rough = m.tex_normal = m.tex_emission = kNoTexture;
    m.flake_scale = 0.0f;
    m.closure_list = false;
}

Ref Compiler::fmath(uint32_t type, Ref a, Ref b, bool clamp)
{
    Mark mk = mark();
    Ref o = alloc(T::F);
    op(K_SVM_MATH, type | (clamp ? 1u << 8 : 0u));
    word(pack2(R(a), R(b)));
    word(pack2(R(constant(T::F, 0.0f)), o.slot));
    if (all_const({&a, &b}))
        fold(mk, {&o});
    return o;
}

// Cycles links a radial Z tangent of the generated coordinates to tangent
// inputs left open (ShaderGraph::default_inputs).
Ref Compiler::default_tangent()
{
    if (tangent_memo_.first != SIZE_MAX)
        return tangent_memo_.second;
    size_t at = code_.size();
    Ref o = alloc(T::V);
    op(K_SVM_TANGENT, 1u | (2u << 8));
    word(0);
    word(pack2(o.slot, 0));
    tangent_memo_ = {at, o};
    return o;
}

// Walks Mix and Add Shader nodes down to the closures with their weights
// (Cycles' svm_node_mix_closure: w * (1 - fac), w * fac).
// ---- Volume output (M5 step 7, kernel/svm/volume.h)

void Compiler::compile_volume(Material& m)
{
    const ShaderNode& out = node(g_.output);
    const ShaderLink* vl = g_.link_to(out.id, "Volume");
    if (!vl)
        throw CompileError("no volume shader");
    volume_tree(vl->from, constant(T::F, 1.0f));
    for (uint32_t w : {uint32_t(K_SVM_END), 0u, 0u, 0u, 0u}) // svm_run reads w1..w4 of every op
        word(w);
    std::vector<uint32_t> prog;
    prog.reserve(1 + consts_.size() + code_.size());
    prog.push_back(uint32_t(consts_.size()));
    for (float f : consts_)
        prog.push_back(fbits(f));
    prog.insert(prog.end(), code_.begin(), code_.end());
    m.svm_volume = std::move(prog);
    m.svm_volume_ops.clear();
    for (const auto& [pos, f] : op_features_)
        m.svm_volume_ops.push_back(uint32_t(pos));
    m.svm_volume_stack = slot_high_;
    m.svm_volume_features = extra_features_;
    for (const auto& [pos, f] : op_features_)
        m.svm_volume_features |= f;
    m.svm_volume_varying = vol_varying_;
    if (features2_ != 0u)
        throw CompileError("a volume graph needs path state (Light Path, differentials or tracing)");
}

// ---- Displacement output (Cycles' SHADER_TYPE_DISPLACEMENT, scene/displace.cpp)

void Compiler::compile_displacement(Material& m)
{
    const ShaderNode& out = node(g_.output);
    Ref d = input(out, "Displacement", T::V, constant(T::V, 0, 0, 0));
    m.svm_disp.clear();
    m.disp_value = float3{0, 0, 0};
    if (d.is_const) {
        m.disp_value = float3{d.v[0], d.v[1], d.v[2]};
        return;
    }
    if ((features2_ & K_FEAT2_TRACE) != 0u)
        throw CompileError("the displacement reads Ambient Occlusion, Bevel or Raycast, which trace rays");
    for (uint32_t w : {uint32_t(K_SVM_END), 0u, 0u, 0u, 0u}) // svm_run reads w1..w4 of every op
        word(w);
    std::vector<uint32_t> prog;
    prog.reserve(1 + consts_.size() + code_.size());
    prog.push_back(uint32_t(consts_.size()));
    for (float f : consts_)
        prog.push_back(fbits(f));
    prog.insert(prog.end(), code_.begin(), code_.end());
    m.svm_disp = std::move(prog);
    m.svm_disp_slot = d.slot;
}

void Compiler::volume_tree(int id, Ref w)
{
    if (w.is_const && w.v[0] == 0.0f)
        return;
    const ShaderNode& n = node(id);
    if (n.type == "ShaderNodeMixShader") {
        Ref fac = fmath(K_MATH_ADD, input_f(n, "Fac", 0.5f), constant(T::F, 0.0f), true);
        Ref w2 = fmath(K_MATH_MULTIPLY, w, fac, false);
        Ref w1 = fmath(K_MATH_MULTIPLY, w, fmath(K_MATH_SUBTRACT, constant(T::F, 1.0f), fac, false), false);
        if (const ShaderLink* l = g_.link_to(n.id, "Shader"))
            volume_tree(l->from, w1);
        if (const ShaderLink* l = g_.link_to(n.id, "Shader_001"))
            volume_tree(l->from, w2);
        return;
    }
    if (n.type == "ShaderNodeAddShader") {
        for (const char* sock : {"Shader", "Shader_001"})
            if (const ShaderLink* l = g_.link_to(n.id, sock))
                volume_tree(l->from, w);
        return;
    }
    volume_node(n, w);
}

void Compiler::volume_node(const ShaderNode& n, Ref w)
{
    const std::string& t = n.type;
    uint32_t wref = w.is_const && w.v[0] == 1.0f ? K_SVM_NONE : R(w);
    // A closure whose weight and inputs all fold to constants is the same
    // everywhere (Cycles marks the others SD_HETEROGENEOUS_VOLUME).
    auto vary = [&](const Ref& r) {
        if (!r.is_const)
            vol_varying_ = true;
    };
    vary(w);
    // Cycles' svm_alloc_closure_volume_scatter parameters per phase.
    auto phase_args = [&](uint32_t& phase, Ref& p1, Ref& pe) {
        phase = enum_of<uint32_t>(n.props["phase"].str(),
                                  {{"HENYEY_GREENSTEIN", K_PHASE_HG}, {"FOURNIER_FORAND", K_PHASE_FF},
                                   {"DRAINE", K_PHASE_DRAINE}, {"RAYLEIGH", K_PHASE_RAYLEIGH}, {"MIE", K_PHASE_MIE}},
                                  "phase");
        p1 = constant(T::F, 0.0f);
        pe = constant(T::F, 0.0f);
        if (phase == K_PHASE_HG || phase == K_PHASE_DRAINE)
            p1 = input_f(n, "Anisotropy", 0.0f);
        if (phase == K_PHASE_DRAINE)
            pe = input_f(n, "Alpha", 0.5f);
        if (phase == K_PHASE_FF) {
            p1 = input_f(n, "IOR", 1.33f);
            pe = input_f(n, "Backscatter", 0.1f);
        }
        if (phase == K_PHASE_MIE)
            p1 = input_f(n, "Diameter", 20.0f);
    };
    if (t == "ShaderNodeVolumePrincipled") {
        const std::string& cattr = n.inputs["Color Attribute"].str();
        uint32_t gc[3];
        volume_grid3(cattr, gc);
        Ref color = input_c(n, "Color", 0.5f, 0.5f, 0.5f);
        Ref dens = input_f(n, "Density", 1.0f);
        Ref aniso = input_f(n, "Anisotropy", 0.0f);
        Ref absorb = input_c(n, "Absorption Color", 0.0f, 0.0f, 0.0f);
        Ref es = input_f(n, "Emission Strength", 0.0f);
        Ref ec = input_c(n, "Emission Color", 1.0f, 1.0f, 1.0f);
        Ref bb = input_f(n, "Blackbody Intensity", 0.0f);
        Ref tint = input_c(n, "Blackbody Tint", 1.0f, 1.0f, 1.0f);
        Ref temp = input_f(n, "Temperature", 1000.0f);
        uint32_t gd = volume_grid(n.inputs["Density Attribute"].str());
        uint32_t gt = volume_grid(n.inputs["Temperature Attribute"].str());
        for (const Ref* r : {&color, &dens, &aniso, &absorb, &es, &ec, &bb, &tint, &temp})
            vary(*r);
        if (gd != K_SVM_NONE || gt != K_SVM_NONE || gc[0] != K_SVM_NONE)
            vol_varying_ = true;
        op(K_SVM_VOLUME, K_VCL_PRINCIPLED);
        word(pack2(wref, R(color)));
        word(pack2(R(dens), R(aniso)));
        word(pack2(R(absorb), R(es)));
        word(pack2(R(ec), R(bb)));
        word(pack2(R(tint), R(temp)));
        word(pack2(gd, gt));
        word(pack2(gc[0], gc[1]));
        word(pack2(gc[2], K_SVM_NONE));
        return;
    }
    if (t == "ShaderNodeVolumeAbsorption") {
        Ref color = input_c(n, "Color", 0.8f, 0.8f, 0.8f);
        Ref dens = input_f(n, "Density", 1.0f);
        vary(color);
        vary(dens);
        op(K_SVM_VOLUME, K_VCL_ABSORPTION);
        word(pack2(wref, R(color)));
        word(pack2(R(dens), K_SVM_NONE));
        return;
    }
    if (t == "ShaderNodeVolumeScatter") {
        uint32_t phase;
        Ref p1, pe;
        phase_args(phase, p1, pe);
        Ref color = input_c(n, "Color", 0.8f, 0.8f, 0.8f);
        Ref dens = input_f(n, "Density", 1.0f);
        for (const Ref* r : {&color, &dens, &p1, &pe})
            vary(*r);
        op(K_SVM_VOLUME, K_VCL_SCATTER | (phase << 8));
        word(pack2(wref, R(color)));
        word(pack2(R(dens), R(p1)));
        word(pack2(R(pe), K_SVM_NONE));
        return;
    }
    if (t == "ShaderNodeVolumeCoefficients") {
        uint32_t phase;
        Ref p1, pe;
        phase_args(phase, p1, pe);
        Ref sc = input_v(n, "Scatter Coefficients", 1.0f, 1.0f, 1.0f);
        Ref ab = input_v(n, "Absorption Coefficients", 1.0f, 1.0f, 1.0f);
        Ref em = input_v(n, "Emission Coefficients", 0.0f, 0.0f, 0.0f);
        for (const Ref* r : {&sc, &ab, &em, &p1, &pe})
            vary(*r);
        op(K_SVM_VOLUME, K_VCL_COEFFICIENTS | (phase << 8));
        word(pack2(wref, R(sc)));
        word(pack2(R(ab), R(em)));
        word(pack2(R(p1), R(pe)));
        return;
    }
    if (t == "ShaderNodeEmission") {
        Ref c = input_c(n, "Color", 1.0f, 1.0f, 1.0f);
        Ref st = input_f(n, "Strength", 1.0f);
        vary(c);
        vary(st);
        op(K_SVM_VOLUME, K_VCL_EMISSION);
        word(pack2(wref, R(c)));
        word(pack2(R(st), K_SVM_NONE));
        return;
    }
    throw CompileError("volume shader " + t + " is not supported");
}

void Compiler::closure_tree(int id, Ref w, Material& m)
{
    if (w.is_const && w.v[0] == 0.0f)
        return;
    const ShaderNode& n = node(id);
    if (n.type == "ShaderNodeMixShader") {
        Ref fac = fmath(K_MATH_ADD, input_f(n, "Fac", 0.5f), constant(T::F, 0.0f), true);
        Ref w2 = fmath(K_MATH_MULTIPLY, w, fac, false);
        Ref w1 = fmath(K_MATH_MULTIPLY, w, fmath(K_MATH_SUBTRACT, constant(T::F, 1.0f), fac, false), false);
        if (const ShaderLink* l = g_.link_to(n.id, "Shader"))
            closure_tree(l->from, w1, m);
        if (const ShaderLink* l = g_.link_to(n.id, "Shader_001"))
            closure_tree(l->from, w2, m);
        return;
    }
    if (n.type == "ShaderNodeAddShader") {
        for (const char* sock : {"Shader", "Shader_001"})
            if (const ShaderLink* l = g_.link_to(n.id, sock))
                closure_tree(l->from, w, m);
        return;
    }
    closure_node(n, w, m);
}

// The kernel features a Principled BSDF's lobes need, from its bounds (the
// tests of material_features, scene/pack.cpp, on scene fields).
static uint32_t principled_lobe_features(const Material& m)
{
    uint32_t f = 0;
    if (m.coat_weight > 1e-5f)
        f |= K_FEAT_COAT;
    if (std::clamp(m.metallic, 0.0f, 1.0f) > 1e-5f)
        f |= K_FEAT_METAL;
    if (std::clamp(m.transmission, 0.0f, 1.0f) > 1e-5f)
        f |= K_FEAT_GLASS;
    bool film = m.thin_film_thickness > 0.1f;
    if ((m.specular_ior_level > 0.0f && std::max(m.ior, 1e-5f) != 1.0f) || film)
        f |= K_FEAT_SPECULAR;
    if (film && (f & (K_FEAT_METAL | K_FEAT_GLASS | K_FEAT_SPECULAR)))
        f |= K_FEAT_THIN_FILM;
    if (m.anisotropic > 0.0f && (f & (K_FEAT_METAL | K_FEAT_SPECULAR)))
        f |= K_FEAT_ANISO;
    if (m.sheen_weight > 1e-5f)
        f |= K_FEAT_SHEEN;
    if (m.multiscatter)
        f |= K_FEAT_MULTISCATTER;
    if (m.diffuse_roughness > 0.0f || m.thin_wall)
        f |= K_FEAT_CL_EXTRA;
    if (m.alpha < 1.0f || m.svm_alpha)
        f |= K_FEAT_ALPHA;
    return f;
}

void Compiler::closure_node(const ShaderNode& n, Ref w, Material& m)
{
    const std::string& t = n.type;
    // Cycles' BsdfBaseNode::has_bump: the Normal input linked from anything but Geometry.
    if (const ShaderLink* l = g_.link_to(n.id, "Normal"); l && (t.rfind("ShaderNodeBsdf", 0) == 0 || t == "ShaderNodeSubsurfaceScattering") &&
                                                          node(l->from).type != "ShaderNodeNewGeometry")
        m.has_bump = true;
    uint32_t wref = w.is_const && w.v[0] == 1.0f ? K_SVM_NONE : R(w);
    float wc = w.is_const ? std::max(w.v[0], 0.0f) : 1.0f; // weight bound for light estimates
    auto nref = [&]() { return linked(n, "Normal") ? R(input_v(n, "Normal", 0, 0, 0)) : K_SVM_NONE; };
    auto dist = [&]() {
        return enum_of<uint32_t>(n.props["distribution"].str(),
                                 {{"GGX", K_CLD_GGX}, {"BECKMANN", K_CLD_BECKMANN},
                                  {"ASHIKHMIN_SHIRLEY", K_CLD_ASHIKHMIN_SHIRLEY}, {"MULTI_GGX", K_CLD_MULTI_GGX}},
                                 "distribution");
    };
    auto c3 = [](const Ref& r, float on) {
        return r.is_const ? float3{r.v[0], r.v[1], r.v[2]} : float3{on, on, on};
    };
    auto big = [](const Ref& r, float limit) { return !r.is_const || std::fabs(r.v[0]) > limit; };
    auto emit = [&](uint32_t kind, uint32_t opt, uint32_t normal, std::initializer_list<uint32_t> refs) {
        op(K_SVM_CLOSURE, kind | (opt << 8));
        word(pack2(wref, normal));
        std::vector<uint32_t> v(refs);
        for (size_t i = 0; i < v.size(); i += 2)
            word(pack2(v[i], i + 1 < v.size() ? v[i + 1] : K_SVM_NONE));
    };
    if (t == "ShaderNodeBsdfPrincipled") {
        if (principled_id_ >= 0 && principled_id_ != n.id) {
            // A further Principled: its lobes go into the closure list at
            // its op. Its bounds give the kernel features it needs.
            Material b;
            node_principled(n, b, true, wref);
            extra_features_ |= principled_lobe_features(b) | K_FEAT_CLOSURE_LIST | K_FEAT_SVM_CLOSURE;
            features2_ |= K_FEAT2_PRINCIPLED_N;
            float3 e = b.emission * wc;
            emission_estimate_ += float3{std::max(e.x, 0.0f), std::max(e.y, 0.0f), std::max(e.z, 0.0f)};
            return;
        }
        if (principled_id_ < 0) {
            principled_id_ = n.id;
            node_principled(n, m);
            emission_estimate_ += m.emission * wc;
        }
        emit(K_CLN_PRINCIPLED, 0, K_SVM_NONE, {});
        return;
    }
    if (t == "ShaderNodeEmission" || t == "ShaderNodeBackground") {
        Ref c = input_c(n, "Color", t == "ShaderNodeEmission" ? 1.0f : 0.8f, t == "ShaderNodeEmission" ? 1.0f : 0.8f,
                        t == "ShaderNodeEmission" ? 1.0f : 0.8f);
        Ref st = input_f(n, "Strength", 1.0f);
        float3 e = c3(c, 1.0f) * (st.is_const ? st.v[0] : 1.0f) * wc;
        emission_estimate_ += float3{std::max(e.x, 0.0f), std::max(e.y, 0.0f), std::max(e.z, 0.0f)};
        emit(K_CLN_EMISSION, 0, K_SVM_NONE, {R(c), R(st)});
        return;
    }
    if (t == "ShaderNodeHoldout") {
        holdout_ = true;
        emit(K_CLN_HOLDOUT, 0, K_SVM_NONE, {});
        return;
    }
    if (t == "ShaderNodeBsdfTransparent") {
        transparent_ = true;
        emit(K_CLN_TRANSPARENT, 0, K_SVM_NONE, {R(input_c(n, "Color", 1, 1, 1)), K_SVM_NONE});
        return;
    }
    if (t == "ShaderNodeBsdfRayPortal") {
        transparent_ = true;
        Ref c = input_c(n, "Color", 1, 1, 1);
        uint32_t pos = linked(n, "Position") ? R(input_v(n, "Position", 0, 0, 0)) : K_SVM_NONE;
        emit(K_CLN_PORTAL, 0, K_SVM_NONE, {R(c), pos, R(input_v(n, "Direction", 0, 0, 0)), K_SVM_NONE});
        return;
    }
    if (t == "ShaderNodeBsdfDiffuse") {
        Ref c = input_c(n, "Color", 0.8f, 0.8f, 0.8f), r = input_f(n, "Roughness", 0.0f);
        if (big(r, 0.0f))
            extra_features_ |= K_FEAT_CL_EXTRA;
        emit(K_CLN_DIFFUSE, 0, nref(), {R(c), R(r)});
        return;
    }
    if (t == "ShaderNodeBsdfTranslucent") {
        extra_features_ |= K_FEAT_CL_EXTRA;
        emit(K_CLN_TRANSLUCENT, 0, nref(), {R(input_c(n, "Color", 0.8f, 0.8f, 0.8f)), K_SVM_NONE});
        return;
    }
    if (t == "ShaderNodeBsdfAnisotropic") {
        extra_features_ |= K_FEAT_CL_EXTRA;
        Ref c = input_c(n, "Color", 0.8f, 0.8f, 0.8f), r = input_f(n, "Roughness", 0.5f);
        Ref an = input_f(n, "Anisotropy", 0.0f), rot = input_f(n, "Rotation", 0.0f);
        uint32_t tan = K_SVM_NONE;
        if (big(an, 1e-4f)) {
            extra_features_ |= K_FEAT_ANISO;
            tan = linked(n, "Tangent") ? R(input_v(n, "Tangent", 0, 0, 0)) : default_tangent().slot;
        }
        uint32_t nr = nref();
        emit(K_CLN_GLOSSY, dist(), nr, {R(c), R(r), R(an), R(rot), tan, K_SVM_NONE});
        return;
    }
    if (t == "ShaderNodeBsdfRefraction") {
        extra_features_ |= K_FEAT_CL_EXTRA;
        Ref c = input_c(n, "Color", 1, 1, 1), r = input_f(n, "Roughness", 0.0f), ior = input_f(n, "IOR", 1.45f);
        uint32_t d = dist();
        if (d != K_CLD_GGX && d != K_CLD_BECKMANN)
            throw CompileError("refraction distribution is not supported");
        emit(K_CLN_REFRACTION, d, nref(), {R(c), R(r), R(ior), K_SVM_NONE});
        return;
    }
    if (t == "ShaderNodeBsdfGlass") {
        extra_features_ |= K_FEAT_GLASS;
        Ref c = input_c(n, "Color", 1, 1, 1), r = input_f(n, "Roughness", 0.0f), ior = input_f(n, "IOR", 1.5f);
        Ref ft = input_f(n, "Thin Film Thickness", 0.0f), fi = input_f(n, "Thin Film IOR", 1.33f);
        uint32_t d = dist();
        if (d == K_CLD_BECKMANN)
            extra_features_ |= K_FEAT_CL_EXTRA;
        if (d == K_CLD_ASHIKHMIN_SHIRLEY)
            throw CompileError("glass distribution is not supported");
        if (big(ft, 0.1f))
            extra_features_ |= K_FEAT_THIN_FILM;
        emit(K_CLN_GLASS, d, nref(), {R(c), R(r), R(ior), R(ft), R(fi), K_SVM_NONE});
        return;
    }
    if (t == "ShaderNodeBsdfMetallic") {
        bool physical = n.props["fresnel_type"].str() == "PHYSICAL_CONDUCTOR";
        extra_features_ |= physical ? K_FEAT_CL_EXTRA : K_FEAT_METAL;
        uint32_t d = dist();
        if (d == K_CLD_BECKMANN)
            extra_features_ |= K_FEAT_CL_EXTRA;
        if (d == K_CLD_ASHIKHMIN_SHIRLEY)
            throw CompileError("metallic distribution is not supported");
        Ref base = physical ? input_v(n, "IOR", 2.757f, 2.513f, 2.231f) : input_c(n, "Base Color", 0.617f, 0.577f, 0.54f);
        Ref edge = physical ? input_v(n, "Extinction", 3.867f, 3.404f, 3.009f)
                            : input_c(n, "Edge Tint", 0.695f, 0.726f, 0.77f);
        Ref r = input_f(n, "Roughness", 0.5f), an = input_f(n, "Anisotropy", 0.0f), rot = input_f(n, "Rotation", 0.0f);
        Ref ft = input_f(n, "Thin Film Thickness", 0.0f), fi = input_f(n, "Thin Film IOR", 1.33f);
        uint32_t tan = K_SVM_NONE;
        if (big(an, 0.0f)) {
            extra_features_ |= K_FEAT_ANISO;
            tan = linked(n, "Tangent") ? R(input_v(n, "Tangent", 0, 0, 0)) : default_tangent().slot;
        }
        if (big(ft, 0.1f))
            extra_features_ |= K_FEAT_THIN_FILM;
        uint32_t nr = nref();
        emit(K_CLN_METALLIC, d | (physical ? 4u : 0u), nr, {R(base), R(edge), R(r), R(an), R(rot), tan, R(ft), R(fi)});
        return;
    }
    if (t == "ShaderNodeBsdfToon") {
        extra_features_ |= K_FEAT_CL_EXTRA;
        bool glossy = n.props["component"].str() == "GLOSSY";
        Ref c = input_c(n, "Color", 0.8f, 0.8f, 0.8f), sz = input_f(n, "Size", 0.5f), sm = input_f(n, "Smooth", 0.0f);
        emit(K_CLN_TOON, glossy ? 1u : 0u, nref(), {R(c), R(sz), R(sm), K_SVM_NONE});
        return;
    }
    if (t == "ShaderNodeBsdfSheen") {
        bool velvet = n.props["distribution"].str() == "ASHIKHMIN";
        extra_features_ |= velvet ? K_FEAT_CL_EXTRA : K_FEAT_SHEEN;
        Ref c = input_c(n, "Color", 0.8f, 0.8f, 0.8f), r = input_f(n, "Roughness", 0.5f);
        emit(K_CLN_SHEEN, velvet ? 1u : 0u, nref(), {R(c), R(r)});
        return;
    }
    if (t == "ShaderNodeBsdfHairPrincipled") {
        bool huang = n.props["model"].str() == "HUANG";
        extra_features_ |= K_FEAT_CL_EXTRA;
        features2_ |= K_FEAT2_HAIR;
        uint32_t param = enum_of<uint32_t>(n.props["parametrization"].str(),
                                           {{"ABSORPTION", K_HAIR_PARAM_ABSORPTION},
                                            {"MELANIN", K_HAIR_PARAM_MELANIN},
                                            {"COLOR", K_HAIR_PARAM_COLOR}},
                                           "hair parametrization");
        Ref col = param == K_HAIR_PARAM_ABSORPTION
                      ? input_v(n, "Absorption Coefficient", 0.245531f, 0.52f, 1.365f)
                      : input_c(n, "Color", 0.017513f, 0.005763f, 0.002059f);
        uint32_t opt = param | (linked(n, "Random") ? K_HAIR_RANDOM_LINKED : 0u) | (huang ? K_HAIR_HUANG : 0u);
        std::vector<uint32_t> refs{R(col), R(input_f(n, "Roughness", 0.3f)), R(input_f(n, "Radial Roughness", 0.3f)),
                                   R(input_f(n, "Coat", 0.0f)), R(input_f(n, "IOR", 1.55f)),
                                   R(input_f(n, "Offset", 0.034906585f)), R(input_f(n, "Random Roughness", 0.0f)),
                                   R(input_f(n, "Random", 0.0f)), R(input_f(n, "Melanin", 0.8f)),
                                   R(input_f(n, "Melanin Redness", 1.0f)), R(input_c(n, "Tint", 1.0f, 1.0f, 1.0f)),
                                   R(input_f(n, "Random Color", 0.0f))};
        if (huang) {
            // Cycles' Huang model: the pixel's footprint picks the near or
            // far field (sd->dP), and an elliptical cross-section can miss
            // the hit (has_surface_transparent, Aspect Ratio not 1 or linked).
            features2_ |= K_FEAT2_DIFF;
            Ref ar = input_f(n, "Aspect Ratio", 0.85f);
            if (linked(n, "Aspect Ratio") || !(ar.is_const && ar.v[0] == 1.0f))
                transparent_ = true;
            for (uint32_t x : {R(ar), R(input_f(n, "R lobe", 1.0f)), R(input_f(n, "TT lobe", 1.0f)),
                               R(input_f(n, "TRT lobe", 1.0f))})
                refs.push_back(x);
        }
        op(K_SVM_CLOSURE, K_CLN_HAIR | (opt << 8));
        word(pack2(wref, K_SVM_NONE));
        for (size_t i = 0; i < refs.size(); i += 2)
            word(pack2(refs[i], refs[i + 1]));
        return;
    }
    if (t == "ShaderNodeBsdfHair") {
        extra_features_ |= K_FEAT_CL_EXTRA;
        features2_ |= K_FEAT2_HAIR;
        bool trans = n.props["component"].str() == "Transmission";
        bool tan = linked(n, "Tangent");
        emit(K_CLN_HAIR_OLD, (trans ? 1u : 0u) | (tan ? 2u : 0u), K_SVM_NONE,
             {R(input_c(n, "Color", 0.8f, 0.8f, 0.8f)), R(input_f(n, "Offset", 0.0f)),
              R(input_f(n, "RoughnessU", 0.1f)), R(input_f(n, "RoughnessV", 1.0f)),
              tan ? R(input_v(n, "Tangent", 0, 0, 0)) : uint32_t(K_SVM_NONE), K_SVM_NONE});
        return;
    }
    if (t == "ShaderNodeSubsurfaceScattering") {
        if (sss_id_ >= 0 && sss_id_ != n.id)
            throw CompileError("more than one Subsurface Scattering node is not supported");
        sss_id_ = n.id;
        uint32_t method = enum_of<uint32_t>(n.props["falloff"].str(),
                                            {{"RANDOM_WALK", K_SSS_METHOD_RANDOM_WALK},
                                             {"RANDOM_WALK_SKIN", K_SSS_METHOD_SKIN},
                                             {"RANDOM_WALK_LEGACY", K_SSS_METHOD_LEGACY},
                                             {"BURLEY", K_SSS_METHOD_BURLEY}},
                                            "subsurface falloff");
        extra_features_ |= K_FEAT_SSS | (method == K_SSS_METHOD_BURLEY ? K_FEAT_BURLEY : 0u);
        Ref c = input_c(n, "Color", 0.8f, 0.8f, 0.8f), sc = input_f(n, "Scale", 0.005f);
        Ref rad = input_v(n, "Radius", 1.0f, 0.2f, 0.1f), ior = input_f(n, "IOR", 1.4f);
        Ref r = input_f(n, "Roughness", 1.0f), an = input_f(n, "Anisotropy", 0.0f);
        emit(K_CLN_SSS, method, nref(), {R(c), R(sc), R(rad), R(ior), R(r), R(an)});
        return;
    }
    throw CompileError("node " + t + " ('" + n.name + "') is not supported in a closure tree");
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

// A Principled Volume with constant inputs, no blackbody or colour attribute
// and its density read (if at all) from the grid named "density": the fixed
// medium (Material::volume_*) gives the same coefficients without running a
// program at each tracking point, and keeps its exact tracking.
static bool constant_principled_volume(const ShaderGraph& g, const ShaderNode& v, const SvmCompileInputs& in,
                                       Material& m)
{
    if (v.type != "ShaderNodeVolumePrincipled")
        return false;
    for (const ShaderLink& l : g.links)
        if (l.to == v.id)
            return false;
    auto num = [&](const char* k, float d) {
        const Value& x = v.inputs[k];
        return x.type() == Value::Type::Number ? float(x.num()) : d;
    };
    auto rgb = [&](const char* k, float3 d) {
        const Value& x = v.inputs[k];
        return x.is_array() ? float3{float(x[0].num()), float(x[1].num()), float(x[2].num())} : d;
    };
    if (num("Blackbody Intensity", 0.0f) != 0.0f || !v.inputs["Color Attribute"].str().empty())
        return false;
    int32_t density_grid = -1;
    if (in.grids)
        for (const auto& [name, gi] : *in.grids) {
            if (name != "density")
                return false; // other named grids: leave them to the program
            density_grid = gi;
        }
    if (density_grid >= 0 && v.inputs["Density Attribute"].str() != "density")
        return false;
    m.has_volume = true;
    m.volume_color = rgb("Color", m.volume_color);
    m.volume_density = num("Density", m.volume_density);
    m.volume_anisotropy = num("Anisotropy", m.volume_anisotropy);
    m.volume_absorption_color = rgb("Absorption Color", m.volume_absorption_color);
    m.volume_emission = rgb("Emission Color", float3{1, 1, 1}) * num("Emission Strength", 0.0f);
    if (density_grid >= 0)
        m.volume_grid = density_grid;
    return true;
}

bool compile_svm_material(const ShaderGraph& g, const SvmCompileInputs& in, Scene& scene, GraphImages& images,
                          Material& out, std::string& why, bool world)
{
    Material m = out;
    // Cycles' material settings (blender/shader.cpp), surface and volume alike.
    m.transparent_shadow = g.transparent_shadow;
    m.bump_map_correction = g.bump_map_correction;
    m.volume_cubic = g.volume_interpolation == "CUBIC";
    m.volume_sampling = g.volume_sampling == "DISTANCE" ? 1 : g.volume_sampling == "EQUIANGULAR" ? 2 : 0;
    try {
        const ShaderNode* o = g.node(g.output);
        bool surface = o && g.link_to(o->id, "Surface");
        bool volume = !world && o && o->type == "ShaderNodeOutputMaterial" && g.link_to(o->id, "Volume");
        if (surface || !volume) {
            Compiler c(g, in, scene, images);
            c.set_background(world);
            c.compile(m);
        }
        if (m.displacement != Material::Displacement::bump) {
            // True displacement: the Displacement output on its own, run on
            // each vertex at load (scene/displace.cpp).
            Compiler d(g, in, scene, images);
            d.compile_displacement(m);
        }
        if (volume) {
            const ShaderNode* vn = g.node(g.link_to(o->id, "Volume")->from);
            if (!vn || !constant_principled_volume(g, *vn, in, m)) {
                // The medium: its own program (KMaterial::vol_svm).
                Compiler v(g, in, scene, images);
                v.set_volume(true);
                v.compile_volume(m);
            }
            m.has_volume = true;
            m.volume_only = !surface;
        }
    } catch (const CompileError& e) {
        why = e.what();
        return false;
    }
    out = std::move(m);
    return true;
}

bool compile_svm_world_volume(const ShaderGraph& g, const SvmCompileInputs& in, Scene& scene, GraphImages& images,
                              Material& out, std::string& why)
{
    Material m = out;
    m.volume_cubic = g.volume_interpolation == "CUBIC";
    m.volume_sampling = g.volume_sampling == "DISTANCE" ? 1 : g.volume_sampling == "EQUIANGULAR" ? 2 : 0;
    try {
        const ShaderNode* o = g.node(g.output);
        const ShaderLink* l = o ? g.link_to(o->id, "Volume") : nullptr;
        if (!l)
            return false;
        const ShaderNode* vn = g.node(l->from);
        if (!vn || !constant_principled_volume(g, *vn, in, m)) {
            Compiler v(g, in, scene, images);
            v.set_volume(true);
            v.compile_volume(m);
        }
        m.has_volume = true;
        m.volume_only = true;
    } catch (const CompileError& e) {
        why = e.what();
        return false;
    }
    out = std::move(m);
    return true;
}

} // namespace parhelion
