#include "scene/graph.h"

#include "film/exr.h"
#include "kernel/svm/types.h"
#include "film/image_io.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <thread>
#include <cstdio>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>

namespace parhelion {

namespace fs = std::filesystem;
using json::Value;

const ShaderNode* ShaderGraph::node(int id) const
{
    for (const ShaderNode& n : nodes)
        if (n.id == id)
            return &n;
    return nullptr;
}

const ShaderLink* ShaderGraph::link_to(int node, std::string_view socket) const
{
    for (const ShaderLink& l : links)
        if (l.to == node && l.to_socket == socket)
            return &l;
    return nullptr;
}

// Blender shader nodes Cycles' sync never creates (blender/shader.cpp
// add_node has no case for them): EEVEE-only nodes, line-style nodes and the
// legacy Squeeze. Cycles drops them and every link to or from them, so the
// sockets they fed keep their own values; so does this.
static bool cycles_ignores_node(std::string_view t)
{
    static const char* const kIgnored[] = {
        "ShaderNodeShaderToRGB", "ShaderNodeEeveeSpecular", "ShaderNodeLightAccumulation",
        "ShaderNodeLightEvaluation", "ShaderNodeLightInfo", "ShaderNodeLightIterInternalInput",
        "ShaderNodeLightIterInternalOutput", "ShaderNodeShadowRaycast", "ShaderNodeSqueeze",
        "ShaderNodeUVAlongStroke", "ShaderNodeOutputLineStyle"};
    for (const char* k : kIgnored)
        if (t == k)
            return true;
    return false;
}

ShaderGraph parse_graph(const Value& g)
{
    if (!g.is_object())
        throw std::runtime_error("graph is not an object");
    ShaderGraph out;
    std::set<int> ids, ignored;
    for (const Value& n : g["nodes"].arr()) {
        ShaderNode sn;
        sn.id = int(n["id"].num(-1));
        sn.type = n["type"].str();
        sn.name = n["name"].str();
        sn.props = n["props"];
        sn.inputs = n["inputs"];
        sn.outputs = n["outputs"];
        if (sn.id < 0 || sn.type.empty() || !ids.insert(sn.id).second)
            throw std::runtime_error("graph node '" + sn.name + "': bad or repeated id, or no type");
        if (cycles_ignores_node(sn.type)) {
            ignored.insert(sn.id);
            continue;
        }
        out.nodes.push_back(std::move(sn));
    }
    for (const Value& note : g["notes"].arr())
        out.notes.push_back(note.str());
    for (const Value& l : g["links"].arr()) {
        if (!l.is_array() || l.size() != 4)
            throw std::runtime_error("graph link is not [from, socket, to, socket]");
        ShaderLink sl{int(l[0].num(-1)), l[1].str(), int(l[2].num(-1)), l[3].str()};
        if (!ids.count(sl.from) || !ids.count(sl.to))
            throw std::runtime_error("graph link refers to a missing node");
        if (ignored.count(sl.from) || ignored.count(sl.to))
            continue;
        if (out.link_to(sl.to, sl.to_socket))
            throw std::runtime_error("graph socket '" + sl.to_socket + "' has two links");
        out.links.push_back(std::move(sl));
    }
    out.output = int(g["output"].num(-1));
    if (!ids.count(out.output))
        throw std::runtime_error("graph has no output node");
    for (const Value& a : g["aovs"].arr())
        if (int id = int(a.num(-1)); ids.count(id) && !ignored.count(id))
            out.aov_outputs.push_back(id);
    // Volume Info (Cycles' VolumeInfoNode::expand): each used output becomes a geometry
    // Attribute node of the grid's name, Color from its Color, the others from its Fac.
    int next_id = ids.empty() ? 0 : *ids.rbegin() + 1;
    for (size_t i = 0; i < out.nodes.size(); i++) {
        if (out.nodes[i].type != "ShaderNodeVolumeInfo")
            continue;
        const int vid = out.nodes[i].id;
        static const std::pair<const char*, const char*> kOuts[] = {
            {"Color", "color"}, {"Density", "density"}, {"Flame", "flame"}, {"Temperature", "temperature"}};
        for (const auto& [socket, grid] : kOuts) {
            int aid = -1;
            for (ShaderLink& l : out.links) {
                if (l.from != vid || l.from_socket != socket)
                    continue;
                if (aid < 0) {
                    ShaderNode a;
                    a.id = aid = next_id++;
                    a.type = "ShaderNodeAttribute";
                    a.name = out.nodes[i].name + " " + socket;
                    a.props = Value::parse(std::string("{\"attribute_name\": \"") + grid +
                                           "\", \"attribute_type\": \"GEOMETRY\"}");
                    a.inputs = Value::parse("{}");
                    a.outputs = Value::parse("{}");
                    out.nodes.push_back(std::move(a));
                }
                l.from = aid;
                l.from_socket = std::string(socket) == "Color" ? "Color" : "Fac";
            }
        }
    }
    return out;
}

bool parse_scene_graphs(const Value& graphs, const fs::path& base_dir, SceneGraphs& out, std::string* err)
{
    out.base_dir = base_dir;
    if (!graphs.is_object())
        return true;
    if (int(graphs["format"].num(0)) != 1) {
        if (err)
            *err = "graphs: unknown format " + std::to_string(int(graphs["format"].num(0)));
        return false;
    }
    out.meshes = graphs["meshes"];
    out.objects = graphs["objects"];
    out.scene_time = graphs["scene_time"];
    out.view_layer_attributes = graphs["view_layer_attributes"];
    out.light_objects = graphs["light_objects"];
    for (const auto& [name, g] : graphs["lights"].members()) {
        try {
            out.lights[name] = parse_graph(g);
        } catch (const std::exception& e) {
            if (err)
                *err = "light '" + name + "': " + e.what();
            return false;
        }
    }
    if (const Value& w = graphs["world"]; w.is_object()) {
        out.world_cycles = w["cycles"];
        out.world_visibility = w["cycles_visibility"];
    }
    if (const Value& w = graphs["world"]; w.is_object() && w["use_nodes"].boolean(false) && w["graph"].is_object()) {
        try {
            out.world.push_back(parse_graph(w["graph"]));
        } catch (const std::exception& e) {
            if (err)
                *err = std::string("world: ") + e.what();
            return false;
        }
    }
    for (const auto& [name, rec] : graphs["materials"].members()) {
        out.pass_index[name] = float(rec["pass_index"].num(0.0));
        if (!rec["graph"].is_object())
            continue;
        try {
            out.materials[name] = parse_graph(rec["graph"]);
            if (rec["displacement_method"].type() == json::Value::Type::String)
                out.materials[name].displacement_method = rec["displacement_method"].str();
            ShaderGraph& g = out.materials[name];
            if (rec["use_transparent_shadow"].type() == json::Value::Type::Bool)
                g.transparent_shadow = rec["use_transparent_shadow"].boolean(true);
            if (const Value& cy = rec["cycles"]; cy.is_object()) {
                if (cy["use_bump_map_correction"].type() == json::Value::Type::Bool)
                    g.bump_map_correction = cy["use_bump_map_correction"].boolean(true);
                if (cy["emission_sampling"].type() == json::Value::Type::String)
                    g.emission_sampling = cy["emission_sampling"].str();
                if (cy["volume_interpolation"].type() == json::Value::Type::String)
                    g.volume_interpolation = cy["volume_interpolation"].str();
                if (cy["volume_sampling"].type() == json::Value::Type::String)
                    g.volume_sampling = cy["volume_sampling"].str();
            }
        } catch (const std::exception& e) {
            if (err)
                *err = "material '" + name + "': " + e.what();
            return false;
        }
    }
    return true;
}

void apply_graph_geometry(const SceneGraphs& graphs, Scene& scene)
{
    auto vec3 = [](const Value& v, float3 d) {
        return v.is_array() && v.size() >= 3 ? float3{float(v[0].num()), float(v[1].num()), float(v[2].num())} : d;
    };
    if (graphs.meshes.is_object())
        for (Mesh& m : scene.meshes) {
            const Value& rec = graphs.meshes[m.name];
            if (!rec.is_object())
                continue;
            for (MeshAttribute& a : m.attributes) {
                const Value& ar = rec["attributes"][a.name];
                if (!ar.is_object())
                    continue;
                const std::string& t = ar["type"].str();
                a.name = ar["name"].str();
                if (t == "FLOAT2")
                    a.type = K_ATTR_FLOAT2;
                else if (t == "FLOAT_VECTOR")
                    a.type = K_ATTR_FLOAT3;
                else if (t == "FLOAT_COLOR" || t == "BYTE_COLOR")
                    a.type = K_ATTR_RGBA;
                else if (t == "FLOAT")
                    a.type = K_ATTR_FLOAT;
            }
            m.render_uv = rec["uv_render"].str();
            m.render_color = rec["color_render"].str();
            if (rec["texspace_size"].is_array()) {
                m.has_texspace = true;
                m.texspace_location = vec3(rec["texspace_location"], float3{0, 0, 0});
                m.texspace_size = vec3(rec["texspace_size"], float3{1, 1, 1});
            }
        }
    if (graphs.objects.is_object())
        for (Instance& in : scene.instances) {
            const Value& rec = graphs.objects[in.name];
            if (!rec.is_object())
                continue;
            const Value& c = rec["color"];
            if (c.is_array() && c.size() == 4)
                in.color = float4{float(c[0].num()), float(c[1].num()), float(c[2].num()), float(c[3].num())};
            in.pass_index = float(rec["pass_index"].num(0.0));
            in.random = float(rec["random"].num(0.0));
        }
}

int apply_texture_limit(Scene& scene, uint32_t limit, float resolution)
{
    int scaled = 0;
    for (Image& im : scene.images) {
        const uint32_t max_dim = std::max(im.width, im.height);
        float res = std::min(resolution, 1.0f);
        if (limit > 0 && max_dim > limit)
            res = std::min(res, float(limit) / float(max_dim));
        if (!(res < 1.0f) || max_dim == 0)
            continue;
        const float scale = std::pow(2.0f, std::floor(std::log2(res)));
        if (!(scale > 0.0f && scale < 1.0f))
            continue;
        // util_image_resize_pixels / util_image_downscale_pixels.
        const int64_t w = im.width, h = im.height;
        const int64_t ow = std::max<int64_t>(int64_t(float(w) * scale), 1);
        const int64_t oh = std::max<int64_t>(int64_t(float(h) * scale), 1);
        const float inv = 1.0f / scale;
        const int64_t k = int64_t(inv + 0.5f);
        auto box = [&](int64_t x, int64_t y, auto&& read, auto&& write) {
            const int64_t ix = int64_t(float(x) * inv), iy = int64_t(float(y) * inv);
            float acc[4] = {0, 0, 0, 0};
            int64_t count = 0;
            for (int64_t dy = 0; dy < k; dy++)
                for (int64_t dx = 0; dx < k; dx++) {
                    const int64_t nx = ix + dx, ny = iy + dy;
                    if (nx >= w || ny >= h)
                        continue;
                    read(ny * w + nx, acc);
                    count++;
                }
            if (count)
                for (float& a : acc)
                    a /= float(count);
            write(y * ow + x, acc);
        };
        if (im.is_float()) {
            std::vector<float4> out(size_t(ow * oh));
            for (int64_t y = 0; y < oh; y++)
                for (int64_t x = 0; x < ow; x++)
                    box(x, y,
                        [&](int64_t i, float* a) {
                            const float4 p = im.rgba_f[size_t(i)];
                            a[0] += p.x; a[1] += p.y; a[2] += p.z; a[3] += p.w;
                        },
                        [&](int64_t i, const float* a) { out[size_t(i)] = float4{a[0], a[1], a[2], a[3]}; });
            im.rgba_f = std::move(out);
        } else {
            std::vector<uint32_t> out(size_t(ow * oh));
            for (int64_t y = 0; y < oh; y++)
                for (int64_t x = 0; x < ow; x++)
                    box(x, y,
                        [&](int64_t i, float* a) {
                            const uint32_t p = im.rgba[size_t(i)];
                            for (int c = 0; c < 4; c++)
                                a[c] += float((p >> (8 * c)) & 0xFFu) * (1.0f / 255.0f);
                        },
                        [&](int64_t i, const float* a) {
                            uint32_t v = 0;
                            for (int c = 0; c < 4; c++) // util_image_cast_from_float<uchar>
                                v |= uint32_t(std::clamp(a[c] * 255.0f + 0.5f, 0.0f, 255.0f)) << (8 * c);
                            out[size_t(i)] = v;
                        });
            im.rgba = std::move(out);
        }
        im.width = uint32_t(ow);
        im.height = uint32_t(oh);
        scaled++;
    }
    return scaled;
}

void apply_object_settings(const SceneGraphs& graphs, Scene& scene)
{
    if (!graphs.objects.is_object())
        return;
    for (Instance& in : scene.instances) { // unnamed instances: Blender's default
        const json::Value& rec = graphs.objects[in.name];
        in.terminator_geometry = rec.is_object() ? float(std::max(0.0, rec["shadow_terminator_geometry_offset"].num(0.1)))
                                                 : 0.1f;
        in.terminator_shading = rec.is_object() ? float(rec["shadow_terminator_shading_offset"].num(0.0)) : 0.0f;
        // Light and shadow linking (blender/parhelion/light_linking.py): [receiver set, blocker set,
        // light membership lo, hi, shadow membership lo, hi]. An instance (its instancer named, or
        // "instancer/.../object" without a record of its own) takes the object's memberships and
        // the instancer's sets when they are not 0 (Cycles' blender/light_linking.cpp), and AO
        // Distances likewise.
        const json::Value* own = &rec;
        const json::Value* parent = nullptr;
        if (!in.instancer.empty()) {
            parent = &graphs.objects[in.instancer];
        } else if (!rec.is_object()) {
            const size_t a = in.name.find('/'), b = in.name.rfind('/');
            if (a != std::string::npos) {
                own = &graphs.objects[in.name.substr(b + 1)];
                parent = &graphs.objects[in.name.substr(0, a)];
            }
        }
        auto sets = [](const json::Value* r, size_t i) -> uint8_t {
            if (!r || !r->is_object() || !(*r)["light_linking"].is_array())
                return 0;
            return uint8_t(std::clamp((*r)["light_linking"][i].num(0.0), 0.0, 63.0));
        };
        auto mask = [](const json::Value* r, size_t i) -> uint64_t {
            if (!r || !r->is_object() || !(*r)["light_linking"].is_array())
                return ~0ull;
            const json::Value& ll = (*r)["light_linking"];
            return uint64_t(ll[i].num(4294967295.0)) | (uint64_t(ll[i + 1].num(4294967295.0)) << 32);
        };
        in.receiver_set = sets(parent, 0) ? sets(parent, 0) : sets(own, 0);
        in.blocker_set = sets(parent, 1) ? sets(parent, 1) : sets(own, 1);
        in.light_membership = mask(own, 2);
        in.shadow_membership = mask(own, 4);
        // Holdout (Cycles' blender/object.cpp): the object's own, or its base's collection
        // Holdout, an instance's base being its instancer.
        const json::Value* base = parent && parent->is_object() ? parent : own;
        in.holdout = (own->is_object() && (*own)["holdout"].boolean(false)) ||
                     (base->is_object() && (*base)["base_holdout"].boolean(false));
        in.ao_distance = own->is_object() ? float((*own)["ao_distance"].num(0.0)) : 0.0f;
        if (in.ao_distance == 0.0f && parent && parent->is_object())
            in.ao_distance = float((*parent)["ao_distance"].num(0.0));
    }
}

namespace {

// texture()'s cache key and whether the file loads as float.
std::string image_key(const fs::path& file, bool allow_float, bool& as_float)
{
    std::error_code ec;
    fs::path canon = fs::weakly_canonical(file, ec);
    std::string ext = file.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    as_float = allow_float && ext == ".exr";
    return (ec ? file : canon).string() + (as_float ? "#float" : "");
}

bool load_image_file(const fs::path& file, bool as_float, Image& img, std::string& why)
{
    img.name = file.filename().string();
    std::string err;
    if (as_float) {
        ExrImage exr;
        if (!read_exr_channels(file.string(), exr, &err)) {
            why = "image " + file.string() + ": " + err;
            return false;
        }
        img.width = exr.width;
        img.height = exr.height;
        const ExrChannel* ch[4] = {exr.find("R"), exr.find("G"), exr.find("B"), exr.find("A")};
        if (!ch[0] && exr.find("Y"))
            ch[0] = ch[1] = ch[2] = exr.find("Y");
        if (!ch[0] || !ch[1] || !ch[2]) {
            why = "image " + file.string() + ": no R, G, B channels";
            return false;
        }
        img.rgba_f.resize(size_t(exr.width) * exr.height);
        for (size_t i = 0; i < img.rgba_f.size(); i++)
            img.rgba_f[i] = float4{ch[0]->data[i], ch[1]->data[i], ch[2]->data[i], ch[3] ? ch[3]->data[i] : 1.0f};
        return true;
    }
    std::ifstream f(file, std::ios::binary | std::ios::ate);
    if (!f) {
        why = "cannot open image " + file.string();
        return false;
    }
    std::vector<uint8_t> bytes(size_t(f.tellg()));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(bytes.data()), std::streamsize(bytes.size()));
    if (!decode_image_rgba8(bytes.data(), bytes.size(), img.width, img.height, img.rgba, &err)) {
        why = "image " + file.string() + ": " + err;
        return false;
    }
    return true;
}

void collect_image_files(const Value& v, std::vector<std::string>& out)
{
    if (v.is_object()) {
        if (v["file"].type() == Value::Type::String && v["source"].type() == Value::Type::String)
            out.push_back(v["file"].str());
        for (const auto& [k, m] : v.members())
            collect_image_files(m, out);
    } else if (v.is_array()) {
        for (const Value& m : v.arr())
            collect_image_files(m, out);
    }
}

} // namespace

void GraphImages::preload(const SceneGraphs& graphs)
{
    std::vector<std::string> rel;
    auto scan = [&](const ShaderGraph& g) {
        for (const ShaderNode& n : g.nodes)
            collect_image_files(n.props, rel);
    };
    for (const auto& [name, g] : graphs.materials)
        scan(g);
    for (const ShaderGraph& g : graphs.world)
        scan(g);
    for (const auto& [name, g] : graphs.lights)
        scan(g);
    struct Job {
        std::string key;
        fs::path file;
        bool as_float;
        Image img;
        bool ok = false;
    };
    std::vector<Job> jobs;
    std::set<std::string> seen;
    for (const std::string& r : rel) {
        fs::path file = graphs.base_dir / r;
        bool as_float;
        std::string key = image_key(file, true, as_float);
        if (images_.count(key) || ready_.count(key) || !seen.insert(key).second)
            continue;
        jobs.push_back({key, file, as_float, {}, false});
    }
    std::atomic<size_t> next{0};
    unsigned nt = std::min<unsigned>(std::max(1u, std::thread::hardware_concurrency()), unsigned(jobs.size()));
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < nt; t++)
        pool.emplace_back([&] {
            for (size_t i; (i = next++) < jobs.size();) {
                std::string why;
                jobs[i].ok = load_image_file(jobs[i].file, jobs[i].as_float, jobs[i].img, why);
            }
        });
    for (std::thread& t : pool)
        t.join();
    for (Job& j : jobs)
        if (j.ok)
            ready_.emplace(j.key, std::move(j.img));
}

uint32_t GraphImages::texture(Scene& scene, const fs::path& file, Wrap wrap, std::string& why, bool allow_float)
{
    bool as_float;
    std::string key = image_key(file, allow_float, as_float);
    uint32_t image;
    if (auto it = images_.find(key); it != images_.end()) {
        image = it->second;
    } else {
        Image img;
        if (auto r = ready_.find(key); r != ready_.end()) {
            img = std::move(r->second);
            ready_.erase(r);
        } else if (!load_image_file(file, as_float, img, why)) {
            return kNoTexture;
        }
        scene.images.push_back(std::move(img));
        image = uint32_t(scene.images.size() - 1);
        images_[key] = image;
    }
    if (auto it = textures_.find({image, wrap}); it != textures_.end())
        return it->second;
    Texture t;
    t.image = image;
    t.wrap_s = t.wrap_t = wrap;
    scene.textures.push_back(t);
    uint32_t ti = uint32_t(scene.textures.size() - 1);
    textures_[{image, wrap}] = ti;
    return ti;
}

namespace {

bool is_num(const Value& v) { return v.type() == Value::Type::Number; }

float in_num(const ShaderNode& n, const char* k, float fallback)
{
    const Value& v = n.inputs[k];
    return is_num(v) ? float(v.num()) : fallback;
}

float3 in_rgb(const ShaderNode& n, const char* k, float3 fallback)
{
    const Value& v = n.inputs[k];
    if (!v.is_array() || v.size() < 3)
        return fallback;
    return float3{float(v[0].num()), float(v[1].num()), float(v[2].num())};
}

// The checks share one failure path: each returns false after setting why.
struct Mapper {
    const ShaderGraph& g;
    const fs::path& base_dir;
    Scene& scene;
    GraphImages& images;
    std::string& why;

    bool fail(const std::string& s)
    {
        why = s;
        return false;
    }

    // Identity texture mapping (the node's Mapping panel, not a Mapping node).
    bool identity_mapping(const ShaderNode& n)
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
        if (!all("translation", 0.0) || !all("rotation", 0.0) || !all("scale", 1.0) || m["use_min"].boolean() ||
            m["use_max"].boolean() || m["mapping_x"].str() != "X" || m["mapping_y"].str() != "Y" ||
            m["mapping_z"].str() != "Z")
            return false;
        return true;
    }

    // An Image Texture output the fixed path can sample: flat, linear,
    // untransformed, on the first UV map, in the expected colour space.
    bool image_source(const ShaderLink& l, const char* want_socket, bool srgb, uint32_t& tex, int& node_id)
    {
        const ShaderNode* n = g.node(l.from);
        if (!n || n->type != "ShaderNodeTexImage")
            return fail("'" + std::string(want_socket) + "' comes from " + (n ? n->type : "?") +
                        ", not an Image Texture");
        if (l.from_socket != want_socket)
            return fail("uses the Image Texture's " + l.from_socket + " output");
        const Value& im = n->props["image"];
        if (!im.is_object() || !im.has("file"))
            return fail("Image Texture '" + n->name + "' has no image file");
        if (im["source"].str() != "FILE" && im["source"].str() != "GENERATED")
            return fail("image '" + im["name"].str() + "' is a " + im["source"].str() + " image");
        const std::string& cs = im["colorspace"].str();
        if (srgb ? cs != "sRGB" : cs != "Non-Color")
            return fail("image '" + im["name"].str() + "' is in colour space " + cs);
        if (n->props["interpolation"].str() != "Linear")
            return fail("Image Texture '" + n->name + "' uses " + n->props["interpolation"].str() + " interpolation");
        if (n->props["projection"].str() != "FLAT")
            return fail("Image Texture '" + n->name + "' uses " + n->props["projection"].str() + " projection");
        if (!identity_mapping(*n))
            return fail("Image Texture '" + n->name + "' has a texture mapping");
        if (const ShaderLink* v = g.link_to(n->id, "Vector")) {
            const ShaderNode* src = g.node(v->from);
            bool uv = (src->type == "ShaderNodeTexCoord" && v->from_socket == "UV" &&
                       !src->props["from_instancer"].boolean()) ||
                      (src->type == "ShaderNodeUVMap" && src->props["uv_map"].str().empty() &&
                       !src->props["from_instancer"].boolean());
            if (!uv)
                return fail("Image Texture '" + n->name + "' vector comes from " + src->type);
        }
        const std::string& ext = n->props["extension"].str();
        Wrap wrap;
        if (ext == "REPEAT")
            wrap = Wrap::repeat;
        else if (ext == "EXTEND")
            wrap = Wrap::clamp;
        else if (ext == "MIRROR")
            wrap = Wrap::mirror;
        else
            return fail("Image Texture '" + n->name + "' uses " + ext + " extension");
        std::string err;
        tex = images.texture(scene, base_dir / im["file"].str(), wrap, err);
        if (tex == kNoTexture)
            return fail(err);
        node_id = n->id;
        return true;
    }
};

const char* const kPrincipledLinkable[] = {"Base Color", "Alpha",  "Emission Color", "Roughness",
                                           "Metallic",   "Normal", "Tangent"};

} // namespace

bool principled_from_graph(const ShaderGraph& g, const fs::path& base_dir, Scene& scene, GraphImages& images,
                           Material& out, std::string& why)
{
    Mapper mp{g, base_dir, scene, images, why};
    const ShaderNode* o = g.node(g.output);
    if (o->type != "ShaderNodeOutputMaterial")
        return mp.fail("output is " + o->type);
    if (g.link_to(o->id, "Displacement"))
        return mp.fail("has displacement");
    if (g.link_to(o->id, "Thickness") || in_num(*o, "Thickness", 0.0f) != 0.0f)
        return mp.fail("has a Thickness");
    Material m;

    // Volume: a Principled Volume with constant inputs.
    if (const ShaderLink* vl = g.link_to(o->id, "Volume")) {
        const ShaderNode* v = g.node(vl->from);
        if (v->type != "ShaderNodeVolumePrincipled")
            return mp.fail("volume comes from " + v->type);
        for (const ShaderLink& l : g.links)
            if (l.to == v->id)
                return mp.fail("Principled Volume input '" + l.to_socket + "' is linked");
        if (in_num(*v, "Blackbody Intensity", 0.0f) != 0.0f)
            return mp.fail("Principled Volume uses blackbody emission");
        if (!v->inputs["Color Attribute"].str().empty())
            return mp.fail("Principled Volume uses a colour attribute");
        m.has_volume = true;
        m.volume_color = in_rgb(*v, "Color", m.volume_color);
        m.volume_density = in_num(*v, "Density", m.volume_density);
        m.volume_anisotropy = in_num(*v, "Anisotropy", m.volume_anisotropy);
        m.volume_absorption_color = in_rgb(*v, "Absorption Color", m.volume_absorption_color);
        m.volume_emission = in_rgb(*v, "Emission Color", float3{1, 1, 1}) * in_num(*v, "Emission Strength", 0.0f);
    }

    const ShaderLink* sl = g.link_to(o->id, "Surface");
    if (!sl) {
        if (!m.has_volume)
            return mp.fail("has no surface or volume shader");
        m.volume_only = true;
        out = m;
        return true;
    }
    const ShaderNode* p = g.node(sl->from);
    if (p->type != "ShaderNodeBsdfPrincipled" || sl->from_socket != "BSDF")
        return mp.fail("surface comes from " + p->type);

    // Every linked input must be one the fixed path supports.
    for (const ShaderLink& l : g.links) {
        if (l.to != p->id)
            continue;
        bool ok = false;
        for (const char* k : kPrincipledLinkable)
            ok |= l.to_socket == k;
        if (!ok)
            return mp.fail("Principled input '" + l.to_socket + "' is linked");
    }
    const std::string& dist = p->props["distribution"].str();
    if (dist != "MULTI_GGX" && dist != "GGX")
        return mp.fail("distribution " + dist);
    m.multiscatter = dist == "MULTI_GGX";
    const std::string& ssm = p->props["subsurface_method"].str();
    if (ssm != "RANDOM_WALK" && ssm != "RANDOM_WALK_SKIN")
        return mp.fail("subsurface method " + ssm);
    m.subsurface_skin = ssm == "RANDOM_WALK_SKIN";
    if (p->inputs["Thin Wall"].boolean())
        return mp.fail("Thin Wall is on");
    if (in_num(*p, "Diffuse Roughness", 0.0f) != 0.0f)
        return mp.fail("Diffuse Roughness is not 0");
    if ((g.link_to(p->id, "Transmission Dispersion Scale") ||
         in_num(*p, "Transmission Dispersion Scale", 0.0f) != 0.0f) &&
        (g.link_to(p->id, "Transmission Weight") || in_num(*p, "Transmission Weight", 0.0f) != 0.0f))
        return mp.fail("dispersion"); // the SVM path (Material::dispersion)

    m.base_color = in_rgb(*p, "Base Color", m.base_color);
    m.metallic = in_num(*p, "Metallic", m.metallic);
    m.roughness = in_num(*p, "Roughness", m.roughness);
    m.ior = in_num(*p, "IOR", m.ior);
    m.alpha = in_num(*p, "Alpha", m.alpha);
    m.subsurface_weight = in_num(*p, "Subsurface Weight", m.subsurface_weight);
    m.subsurface_radius = in_rgb(*p, "Subsurface Radius", m.subsurface_radius);
    m.subsurface_scale = in_num(*p, "Subsurface Scale", m.subsurface_scale);
    m.subsurface_anisotropy = in_num(*p, "Subsurface Anisotropy", m.subsurface_anisotropy);
    m.subsurface_ior = in_num(*p, "Subsurface IOR", m.subsurface_ior);
    m.specular_ior_level = in_num(*p, "Specular IOR Level", m.specular_ior_level);
    m.specular_tint = in_rgb(*p, "Specular Tint", m.specular_tint);
    m.anisotropic = in_num(*p, "Anisotropic", m.anisotropic);
    m.anisotropic_rotation = in_num(*p, "Anisotropic Rotation", m.anisotropic_rotation);
    m.transmission = in_num(*p, "Transmission Weight", m.transmission);
    m.coat_weight = in_num(*p, "Coat Weight", m.coat_weight);
    m.coat_roughness = in_num(*p, "Coat Roughness", m.coat_roughness);
    m.coat_ior = in_num(*p, "Coat IOR", m.coat_ior);
    m.coat_tint = in_rgb(*p, "Coat Tint", m.coat_tint);
    m.sheen_weight = in_num(*p, "Sheen Weight", m.sheen_weight);
    m.sheen_roughness = in_num(*p, "Sheen Roughness", m.sheen_roughness);
    m.sheen_tint = in_rgb(*p, "Sheen Tint", m.sheen_tint);
    float strength = in_num(*p, "Emission Strength", 0.0f);
    m.emission = in_rgb(*p, "Emission Color", float3{1, 1, 1}) * strength;
    m.thin_film_thickness = in_num(*p, "Thin Film Thickness", m.thin_film_thickness);
    m.thin_film_ior = in_num(*p, "Thin Film IOR", m.thin_film_ior);
    if (g.link_to(p->id, "Coat Normal"))
        return mp.fail("Coat Normal is linked");

    int node = -1;
    if (const ShaderLink* l = g.link_to(p->id, "Base Color")) {
        if (!mp.image_source(*l, "Color", true, m.tex_base_color, node))
            return false;
        m.base_color = float3{1, 1, 1};
    }
    m.alpha_mode = m.alpha < 1.0f ? AlphaMode::blend : AlphaMode::opaque;
    if (const ShaderLink* l = g.link_to(p->id, "Alpha")) {
        int an = -1;
        uint32_t at = kNoTexture;
        if (!mp.image_source(*l, "Alpha", true, at, an))
            return false;
        if (an != node)
            return mp.fail("Alpha comes from a different image than Base Color");
        m.alpha = 1.0f;
        m.alpha_mode = AlphaMode::blend;
    }
    if (const ShaderLink* l = g.link_to(p->id, "Emission Color")) {
        if (!mp.image_source(*l, "Color", true, m.tex_emission, node))
            return false;
        m.emission = float3{strength, strength, strength};
    }
    const ShaderLink* rl = g.link_to(p->id, "Roughness");
    const ShaderLink* ml = g.link_to(p->id, "Metallic");
    if (rl || ml) {
        // glTF's packing: one image, roughness in green, metallic in blue.
        if (!rl || !ml || rl->from != ml->from || rl->from_socket != "Green" || ml->from_socket != "Blue")
            return mp.fail("Roughness and Metallic are not Green and Blue of one Separate Color");
        const ShaderNode* sep = g.node(rl->from);
        if (sep->type != "ShaderNodeSeparateColor" || sep->props["mode"].str() != "RGB")
            return mp.fail("Roughness comes from " + sep->type);
        const ShaderLink* cl = g.link_to(sep->id, "Color");
        if (!cl)
            return mp.fail("Separate Color has no image");
        if (!mp.image_source(*cl, "Color", false, m.tex_metal_rough, node))
            return false;
        m.roughness = 1.0f;
        m.metallic = 1.0f;
    }
    if (const ShaderLink* l = g.link_to(p->id, "Normal")) {
        const ShaderNode* nm = g.node(l->from);
        if (nm->type != "ShaderNodeNormalMap")
            return mp.fail("Normal comes from " + nm->type);
        const std::string& uv = nm->props["uv_map"].str();
        if (nm->props["space"].str() != "TANGENT" || nm->props["convention"].str() != "OPENGL" ||
            (!uv.empty() && uv != "UVMap"))
            return mp.fail("Normal Map is not an OpenGL tangent-space map on the first UV map");
        if (g.link_to(nm->id, "Strength"))
            return mp.fail("Normal Map strength is linked");
        const ShaderLink* cl = g.link_to(nm->id, "Color");
        if (!cl)
            return mp.fail("Normal Map has no image");
        if (!mp.image_source(*cl, "Color", false, m.tex_normal, node))
            return false;
        m.normal_scale = in_num(*nm, "Strength", 1.0f);
    }
    if (const ShaderLink* l = g.link_to(p->id, "Tangent")) {
        // The kernel's anisotropy tangent is the mesh (glTF) UV tangent.
        const ShaderNode* t = g.node(l->from);
        const std::string& uv = t->props["uv_map"].str();
        if (t->type != "ShaderNodeTangent" || t->props["direction_type"].str() != "UV_MAP" ||
            (!uv.empty() && uv != "UVMap"))
            return mp.fail("Tangent is not the UV tangent of the first UV map");
    }
    out = m;
    return true;
}

namespace {

// Equal within float rounding (glTF stores emission as factor * strength).
bool close(float a, float b) { return std::fabs(a - b) <= 1e-6f * std::max(1.0f, std::max(std::fabs(a), std::fabs(b))); }

void diff_num(std::ostringstream& s, const char* k, float a, float b)
{
    if (!close(a, b))
        s << " " << k << " " << a << " vs " << b << ";";
}

void diff_rgb(std::ostringstream& s, const char* k, float3 a, float3 b)
{
    if (!close(a.x, b.x) || !close(a.y, b.y) || !close(a.z, b.z))
        s << " " << k << " (" << a.x << "," << a.y << "," << a.z << ") vs (" << b.x << "," << b.y << "," << b.z
          << ");";
}

bool same_texture(const Scene& sc, uint32_t a, uint32_t b)
{
    if (a == kNoTexture || b == kNoTexture)
        return a == b;
    const Texture& ta = sc.textures[a];
    const Texture& tb = sc.textures[b];
    if (ta.wrap_s != tb.wrap_s || ta.wrap_t != tb.wrap_t)
        return false;
    const Image& ia = sc.images[ta.image];
    const Image& ib = sc.images[tb.image];
    return ia.width == ib.width && ia.height == ib.height && ia.rgba == ib.rgba;
}

// Inputs that have no effect (a lobe's settings while its weight is 0) are
// reset to defaults, so only differences that can change the image remain.
Material effective(const Material& m)
{
    Material r = m, d;
    if (r.subsurface_weight == 0.0f) {
        r.subsurface_radius = d.subsurface_radius;
        r.subsurface_scale = d.subsurface_scale;
        r.subsurface_anisotropy = d.subsurface_anisotropy;
        r.subsurface_ior = d.subsurface_ior;
        r.subsurface_skin = d.subsurface_skin;
    }
    if (r.coat_weight == 0.0f) {
        r.coat_roughness = d.coat_roughness;
        r.coat_ior = d.coat_ior;
        r.coat_tint = d.coat_tint;
    }
    if (r.sheen_weight == 0.0f) {
        r.sheen_roughness = d.sheen_roughness;
        r.sheen_tint = d.sheen_tint;
    }
    if (r.thin_film_thickness == 0.0f)
        r.thin_film_ior = d.thin_film_ior;
    if (r.anisotropic == 0.0f)
        r.anisotropic_rotation = d.anisotropic_rotation;
    return r;
}

} // namespace

std::string material_differences(const Scene& sc, const Material& a_in, const Material& b_in)
{
    const Material a = effective(a_in), b = effective(b_in);
    std::ostringstream s;
    s.precision(9);
    diff_rgb(s, "base_color", a.base_color, b.base_color);
    diff_num(s, "alpha", a.alpha, b.alpha);
    diff_num(s, "metallic", a.metallic, b.metallic);
    diff_num(s, "roughness", a.roughness, b.roughness);
    diff_num(s, "ior", a.ior, b.ior);
    diff_num(s, "specular_ior_level", a.specular_ior_level, b.specular_ior_level);
    diff_rgb(s, "specular_tint", a.specular_tint, b.specular_tint);
    diff_num(s, "transmission", a.transmission, b.transmission);
    diff_num(s, "coat_weight", a.coat_weight, b.coat_weight);
    diff_num(s, "coat_roughness", a.coat_roughness, b.coat_roughness);
    diff_num(s, "coat_ior", a.coat_ior, b.coat_ior);
    diff_rgb(s, "coat_tint", a.coat_tint, b.coat_tint);
    diff_num(s, "sheen_weight", a.sheen_weight, b.sheen_weight);
    diff_num(s, "sheen_roughness", a.sheen_roughness, b.sheen_roughness);
    diff_rgb(s, "sheen_tint", a.sheen_tint, b.sheen_tint);
    diff_num(s, "thin_film_thickness", a.thin_film_thickness, b.thin_film_thickness);
    diff_num(s, "thin_film_ior", a.thin_film_ior, b.thin_film_ior);
    diff_num(s, "anisotropic", a.anisotropic, b.anisotropic);
    diff_num(s, "anisotropic_rotation", a.anisotropic_rotation, b.anisotropic_rotation);
    diff_num(s, "subsurface_weight", a.subsurface_weight, b.subsurface_weight);
    diff_rgb(s, "subsurface_radius", a.subsurface_radius, b.subsurface_radius);
    diff_num(s, "subsurface_scale", a.subsurface_scale, b.subsurface_scale);
    diff_num(s, "subsurface_anisotropy", a.subsurface_anisotropy, b.subsurface_anisotropy);
    diff_num(s, "subsurface_ior", a.subsurface_ior, b.subsurface_ior);
    if (a.subsurface_skin != b.subsurface_skin)
        s << " subsurface_skin;";
    if (a.has_volume != b.has_volume || a.volume_only != b.volume_only)
        s << " has_volume/volume_only " << a.has_volume << a.volume_only << " vs " << b.has_volume << b.volume_only
          << ";";
    if (a.has_volume && b.has_volume) {
        diff_rgb(s, "volume_color", a.volume_color, b.volume_color);
        diff_num(s, "volume_density", a.volume_density, b.volume_density);
        diff_rgb(s, "volume_absorption_color", a.volume_absorption_color, b.volume_absorption_color);
        diff_num(s, "volume_anisotropy", a.volume_anisotropy, b.volume_anisotropy);
        diff_rgb(s, "volume_emission", a.volume_emission, b.volume_emission);
        if (a.volume_grid != b.volume_grid)
            s << " volume_grid " << a.volume_grid << " vs " << b.volume_grid << ";";
    }
    diff_rgb(s, "emission", a.emission, b.emission);
    if (a.alpha_mode != b.alpha_mode)
        s << " alpha_mode " << int(a.alpha_mode) << " vs " << int(b.alpha_mode) << ";";
    if (a.alpha_mode == AlphaMode::mask && b.alpha_mode == AlphaMode::mask)
        diff_num(s, "alpha_cutoff", a.alpha_cutoff, b.alpha_cutoff);
    if (a.tex_normal != kNoTexture || b.tex_normal != kNoTexture)
        diff_num(s, "normal_scale", a.normal_scale, b.normal_scale);
    if (a.multiscatter != b.multiscatter)
        s << " multiscatter " << a.multiscatter << " vs " << b.multiscatter << ";";
    if (!same_texture(sc, a.tex_base_color, b.tex_base_color))
        s << " tex_base_color;";
    if (!same_texture(sc, a.tex_metal_rough, b.tex_metal_rough))
        s << " tex_metal_rough;";
    if (!same_texture(sc, a.tex_normal, b.tex_normal))
        s << " tex_normal;";
    if (!same_texture(sc, a.tex_emission, b.tex_emission))
        s << " tex_emission;";
    return s.str();
}

} // namespace parhelion
