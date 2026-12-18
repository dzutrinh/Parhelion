#include "scene/gltf.h"
#include "kernel/svm/types.h"

#include "film/exr.h"
#include "film/image_io.h"
#include "scene/json.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <stdexcept>

namespace parhelion {

namespace {

using json::Value;

// glTF light intensity -> kernel units (KLight). Placeholders until the
// Blender exporter's conversion is pinned down (M2).
// Blender's glTF exporter writes P / (4 pi) * 683 cd for point and spot
// lights and S * 683 lux for suns (PBR_WATTS_TO_LUMENS; see
// tests/scenes/lights.json, light_unit_conversion). Cycles' point intensity
// is P / (4 pi) W/sr and sun irradiance is S W/m^2, so both divide by 683.
constexpr float kPointScale = 1.0f / 683.0f; // candela -> W/sr
constexpr float kSunScale = 1.0f / 683.0f;   // lux -> W/m^2

std::vector<uint8_t> read_file(const std::filesystem::path& p)
{
    std::ifstream f(p, std::ios::binary);
    if (!f)
        throw std::runtime_error("cannot open " + p.string());
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

std::vector<uint8_t> base64_decode(std::string_view s)
{
    auto val = [](char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    std::vector<uint8_t> out;
    uint32_t acc = 0;
    int bits = 0;
    for (char c : s) {
        int v = val(c);
        if (v < 0)
            continue; // padding and whitespace
        acc = (acc << 6) | uint32_t(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(uint8_t((acc >> bits) & 0xFF));
        }
    }
    return out;
}

std::string uri_decode(const std::string& s)
{
    std::string out;
    for (size_t i = 0; i < s.size(); i++) {
        if (s[i] == '%' && i + 2 < s.size()) {
            out.push_back(char(std::stoi(s.substr(i + 1, 2), nullptr, 16)));
            i += 2;
        } else {
            out.push_back(s[i]);
        }
    }
    return out;
}

simd_float4x4 node_local_matrix(const Value& node)
{
    if (node.has("matrix")) {
        const Value& m = node["matrix"];
        simd_float4x4 r;
        for (int c = 0; c < 4; c++)
            for (int k = 0; k < 4; k++)
                r.columns[c][k] = float(m[size_t(c * 4 + k)].num(c == k ? 1.0 : 0.0));
        return r;
    }
    const Value& t = node["translation"];
    const Value& q = node["rotation"];
    const Value& s = node["scale"];
    simd_float4x4 T = translation(v3(float(t[0].num()), float(t[1].num()), float(t[2].num())));
    simd_quatf quat = simd_quaternion(float(q[0].num(0)), float(q[1].num(0)), float(q[2].num(0)), float(q[3].num(1)));
    simd_float4x4 R = simd_matrix4x4(quat);
    simd_float4x4 S = scaling(v3(float(s[0].num(1)), float(s[1].num(1)), float(s[2].num(1))));
    return simd_mul(T, simd_mul(R, S));
}

class Loader {
public:
    Loader(const std::string& path, Scene& scene, std::vector<std::string>* warnings)
        : path_(path), scene_(scene), warnings_(warnings)
    {
    }

    void load()
    {
        std::vector<uint8_t> file = read_file(path_);
        std::string_view text;
        std::vector<uint8_t> glb_bin;
        if (file.size() >= 12 && std::memcmp(file.data(), "glTF", 4) == 0) {
            uint32_t version, length;
            std::memcpy(&version, &file[4], 4);
            std::memcpy(&length, &file[8], 4);
            if (version != 2)
                throw std::runtime_error("only glTF 2.0 is supported");
            size_t p = 12;
            while (p + 8 <= file.size() && p < length) {
                uint32_t clen, ctype;
                std::memcpy(&clen, &file[p], 4);
                std::memcpy(&ctype, &file[p + 4], 4);
                if (p + 8 + clen > file.size())
                    throw std::runtime_error("truncated GLB chunk");
                if (ctype == 0x4E4F534A) // JSON
                    text = std::string_view(reinterpret_cast<const char*>(&file[p + 8]), clen);
                else if (ctype == 0x004E4942) // BIN
                    glb_bin.assign(file.begin() + long(p + 8), file.begin() + long(p + 8 + clen));
                p += 8 + ((clen + 3) & ~3u);
            }
            if (text.empty())
                throw std::runtime_error("GLB has no JSON chunk");
        } else {
            text = std::string_view(reinterpret_cast<const char*>(file.data()), file.size());
        }
        doc_ = Value::parse(text);

        if (doc_["asset"]["version"].str().rfind("2.", 0) != 0)
            throw std::runtime_error("only glTF 2.0 is supported");
        static const std::set<std::string> blocking = {"KHR_draco_mesh_compression", "KHR_mesh_quantization",
                                                       "EXT_meshopt_compression", "EXT_mesh_gpu_instancing"};
        for (const Value& e : doc_["extensionsRequired"].arr()) {
            if (blocking.count(e.str()))
                throw std::runtime_error("required extension " + e.str() + " is not supported");
            if (e.str() != "KHR_lights_punctual" && e.str() != "KHR_materials_emissive_strength")
                warn("required extension " + e.str() + " is ignored");
        }

        // Buffers.
        for (const Value& b : doc_["buffers"].arr()) {
            if (!b.has("uri")) {
                buffers_.push_back(glb_bin);
                continue;
            }
            const std::string& uri = b["uri"].str();
            if (uri.rfind("data:", 0) == 0) {
                size_t comma = uri.find(',');
                if (comma == std::string::npos || uri.find(";base64") > comma)
                    throw std::runtime_error("unsupported data URI");
                buffers_.push_back(base64_decode(std::string_view(uri).substr(comma + 1)));
            } else {
                buffers_.push_back(read_file(std::filesystem::path(path_).parent_path() / uri_decode(uri)));
            }
        }

        load_materials();

        scene_.meshes.clear();
        scene_.instances.clear();
        scene_.camera.reset();
        mesh_map_.assign(doc_["meshes"].size(), UINT32_MAX);

        size_t scene_index = size_t(doc_["scene"].num(0));
        const Value& sc = doc_["scenes"][scene_index];
        if (sc.is_null() && doc_["scenes"].size() > 0)
            throw std::runtime_error("bad default scene index");
        for (const Value& root : sc["nodes"].arr())
            visit(size_t(root.num()), matrix_identity_float4x4, 0);
    }

private:
    void warn(const std::string& w)
    {
        if (warnings_ && !warned_.count(w)) {
            warnings_->push_back(w);
            warned_.insert(w);
        }
    }

    static float3 vec3_or(const Value& v, float3 d)
    {
        if (!v.is_array())
            return d;
        return float3{float(v[0].num(d.x)), float(v[1].num(d.y)), float(v[2].num(d.z))};
    }

    // glTF texture index -> Scene texture index (one per glTF texture).
    uint32_t texture_ref(const Value& info, const std::string& mat, const char* slot)
    {
        if (!info.is_object())
            return kNoTexture;
        if (int(info["texCoord"].num(0)) != 0)
            warn("material '" + mat + "': " + slot + " uses a second UV set; TEXCOORD_0 is used instead");
        if (info["extensions"].has("KHR_texture_transform"))
            warn("material '" + mat + "': KHR_texture_transform is ignored");
        size_t ti = size_t(info["index"].num());
        const Value& t = doc_["textures"][ti];
        if (t.is_null())
            throw std::runtime_error("material refers to a missing texture");
        if (texture_map_[ti] != UINT32_MAX)
            return texture_map_[ti];
        if (!t.has("source")) {
            warn("texture " + std::to_string(ti) + " has no image (extension-only sources are not supported)");
            return kNoTexture;
        }
        uint32_t image = load_image(size_t(t["source"].num()));
        if (image == UINT32_MAX)
            return kNoTexture;
        Texture tex;
        tex.image = image;
        if (t.has("sampler")) {
            const Value& smp = doc_["samplers"][size_t(t["sampler"].num())];
            auto wrap = [](int w) { return w == 33071 ? Wrap::clamp : w == 33648 ? Wrap::mirror : Wrap::repeat; };
            tex.wrap_s = wrap(int(smp["wrapS"].num(10497)));
            tex.wrap_t = wrap(int(smp["wrapT"].num(10497)));
            if (int(smp["magFilter"].num(9729)) == 9728)
                warn("nearest-neighbour texture filtering is not supported; using linear");
        }
        scene_.textures.push_back(tex);
        texture_map_[ti] = uint32_t(scene_.textures.size() - 1);
        return texture_map_[ti];
    }

    uint32_t load_image(size_t ii)
    {
        if (image_map_[ii] != UINT32_MAX)
            return image_map_[ii];
        const Value& im = doc_["images"][ii];
        if (im.is_null())
            throw std::runtime_error("texture refers to a missing image");
        std::vector<uint8_t> bytes;
        std::string name = im["name"].str();
        if (im.has("bufferView")) {
            const Value& bv = doc_["bufferViews"][size_t(im["bufferView"].num())];
            size_t bi = size_t(bv["buffer"].num());
            size_t off = size_t(bv["byteOffset"].num()), len = size_t(bv["byteLength"].num());
            if (bi >= buffers_.size() || off + len > buffers_[bi].size())
                throw std::runtime_error("image bufferView out of range");
            bytes.assign(buffers_[bi].begin() + long(off), buffers_[bi].begin() + long(off + len));
        } else {
            const std::string& uri = im["uri"].str();
            if (name.empty())
                name = uri.rfind("data:", 0) == 0 ? "embedded" : uri;
            if (uri.rfind("data:", 0) == 0) {
                size_t comma = uri.find(',');
                if (comma == std::string::npos)
                    throw std::runtime_error("bad image data URI");
                bytes = base64_decode(std::string_view(uri).substr(comma + 1));
            } else {
                bytes = read_file(std::filesystem::path(path_).parent_path() / uri_decode(uri));
            }
        }
        Image img;
        img.name = name;
        std::string err;
        if (!decode_image_rgba8(bytes.data(), bytes.size(), img.width, img.height, img.rgba, &err)) {
            warn("image '" + name + "': " + err + "; ignored");
            image_map_[ii] = UINT32_MAX - 1;
            return UINT32_MAX;
        }
        scene_.images.push_back(std::move(img));
        image_map_[ii] = uint32_t(scene_.images.size() - 1);
        return image_map_[ii];
    }

    // glTF metallic-roughness plus KHR material extensions -> Principled
    // BSDF inputs, following Blender's glTF importer.
    void load_materials()
    {
        scene_.materials.clear();
        scene_.images.clear();
        scene_.textures.clear();
        texture_map_.assign(doc_["textures"].size(), UINT32_MAX);
        image_map_.assign(doc_["images"].size(), UINT32_MAX);
        static const std::set<std::string> handled = {
            "KHR_materials_emissive_strength", "KHR_materials_ior", "KHR_materials_transmission",
            "KHR_materials_specular", "KHR_materials_clearcoat", "KHR_materials_sheen",
            "KHR_materials_iridescence", "KHR_materials_anisotropy"};
        for (const Value& m : doc_["materials"].arr()) {
            Material mat;
            mat.name = m["name"].str();
            const Value& pbr = m["pbrMetallicRoughness"];
            const Value& bc = pbr["baseColorFactor"];
            mat.base_color = vec3_or(bc, float3{1, 1, 1});
            mat.alpha = bc.is_array() ? float(bc[3].num(1.0)) : 1.0f;
            mat.metallic = float(pbr["metallicFactor"].num(1.0));
            mat.roughness = float(pbr["roughnessFactor"].num(1.0));
            mat.tex_base_color = texture_ref(pbr["baseColorTexture"], mat.name, "baseColorTexture");
            mat.tex_metal_rough = texture_ref(pbr["metallicRoughnessTexture"], mat.name, "metallicRoughnessTexture");
            mat.tex_normal = texture_ref(m["normalTexture"], mat.name, "normalTexture");
            mat.normal_scale = float(m["normalTexture"]["scale"].num(1.0));
            mat.tex_emission = texture_ref(m["emissiveTexture"], mat.name, "emissiveTexture");

            const Value& ext = m["extensions"];
            float strength = float(ext["KHR_materials_emissive_strength"]["emissiveStrength"].num(1.0));
            mat.emission = vec3_or(m["emissiveFactor"], float3{0, 0, 0}) * strength;

            const std::string& am = m["alphaMode"].str();
            mat.alpha_mode = am == "BLEND" ? AlphaMode::blend : am == "MASK" ? AlphaMode::mask : AlphaMode::opaque;
            mat.alpha_cutoff = float(m["alphaCutoff"].num(0.5));

            mat.ior = float(ext["KHR_materials_ior"]["ior"].num(1.5));
            const Value& tr = ext["KHR_materials_transmission"];
            mat.transmission = float(tr["transmissionFactor"].num(0.0));
            if (tr.has("transmissionTexture"))
                warn("material '" + mat.name + "': transmissionTexture is ignored");
            // KHR_materials_specular: Blender writes specularFactor =
            // 2 * Specular IOR Level and specularColorFactor = Specular Tint.
            const Value& sp = ext["KHR_materials_specular"];
            if (sp.is_object()) {
                mat.specular_ior_level = 0.5f * float(sp["specularFactor"].num(1.0));
                mat.specular_tint = vec3_or(sp["specularColorFactor"], float3{1, 1, 1});
                if (sp.has("specularTexture") || sp.has("specularColorTexture"))
                    warn("material '" + mat.name + "': specular textures are ignored");
            }
            const Value& cc = ext["KHR_materials_clearcoat"];
            if (cc.is_object()) {
                mat.coat_weight = float(cc["clearcoatFactor"].num(0.0));
                mat.coat_roughness = float(cc["clearcoatRoughnessFactor"].num(0.0));
                if (cc.has("clearcoatTexture") || cc.has("clearcoatRoughnessTexture") || cc.has("clearcoatNormalTexture"))
                    warn("material '" + mat.name + "': clearcoat textures are ignored");
            }
            const Value& sh = ext["KHR_materials_sheen"];
            if (sh.is_object()) {
                mat.sheen_tint = vec3_or(sh["sheenColorFactor"], float3{0, 0, 0});
                mat.sheen_weight = kernel::max3(mat.sheen_tint) > 0.0f ? 1.0f : 0.0f;
                mat.sheen_roughness = float(sh["sheenRoughnessFactor"].num(0.0));
                if (sh.has("sheenColorTexture") || sh.has("sheenRoughnessTexture"))
                    warn("material '" + mat.name + "': sheen textures are ignored");
            }
            // KHR_materials_iridescence -> Principled thin film, as Blender's
            // importer maps it: thickness = factor * thicknessMaximum.
            const Value& ir = ext["KHR_materials_iridescence"];
            if (ir.is_object()) {
                float factor = float(ir["iridescenceFactor"].num(0.0));
                mat.thin_film_thickness = factor * float(ir["iridescenceThicknessMaximum"].num(400.0));
                mat.thin_film_ior = float(ir["iridescenceIor"].num(1.3));
                if (ir.has("iridescenceTexture") || ir.has("iridescenceThicknessTexture"))
                    warn("material '" + mat.name + "': iridescence textures are ignored");
            }
            // KHR_materials_anisotropy: strength = Anisotropic, rotation in
            // radians (Blender: turns). The direction is the mesh tangent.
            const Value& an = ext["KHR_materials_anisotropy"];
            if (an.is_object()) {
                mat.anisotropic = float(an["anisotropyStrength"].num(0.0));
                mat.anisotropic_rotation = float(an["anisotropyRotation"].num(0.0)) / (2.0f * 3.14159265358979f);
                if (an.has("anisotropyTexture"))
                    warn("material '" + mat.name + "': anisotropyTexture is ignored");
            }
            for (const auto& [name, v] : ext.members())
                if (!handled.count(name))
                    warn("material '" + mat.name + "': " + name + " is ignored");
            scene_.materials.push_back(mat);
        }
    }

    uint32_t default_material()
    {
        if (default_material_ == UINT32_MAX) {
            Material m;
            m.name = "glTF default";
            scene_.materials.push_back(m);
            default_material_ = uint32_t(scene_.materials.size() - 1);
        }
        return default_material_;
    }

    // Reads accessor `index` as `comps` floats per element.
    std::vector<float> read_floats(size_t index, int comps)
    {
        const Value& a = doc_["accessors"][index];
        if (a.has("sparse"))
            throw std::runtime_error("sparse accessors are not supported");
        int ct = int(a["componentType"].num());
        bool normalized = a["normalized"].boolean(false);
        size_t csize = ct == 5126 ? 4 : (normalized && (ct == 5121 || ct == 5123)) ? size_t(ct == 5121 ? 1 : 2) : 0;
        if (csize == 0)
            throw std::runtime_error("vertex attributes must be FLOAT or normalised unsigned bytes/shorts");
        size_t count = size_t(a["count"].num());
        std::vector<float> out(count * comps, 0.0f);
        if (!a.has("bufferView"))
            return out;
        const uint8_t* base;
        size_t stride;
        view(a, size_t(comps) * csize, count, base, stride);
        for (size_t i = 0; i < count; i++) {
            const uint8_t* p = base + i * stride;
            if (csize == 4) {
                std::memcpy(&out[i * comps], p, size_t(comps) * 4);
            } else {
                for (int k = 0; k < comps; k++) {
                    uint16_t v = 0;
                    if (csize == 1)
                        v = p[k];
                    else
                        std::memcpy(&v, p + k * 2, 2);
                    out[i * comps + k] = float(v) / (csize == 1 ? 255.0f : 65535.0f);
                }
            }
        }
        return out;
    }

    std::vector<uint32_t> read_indices(size_t index)
    {
        const Value& a = doc_["accessors"][index];
        if (a.has("sparse"))
            throw std::runtime_error("sparse accessors are not supported");
        int ct = int(a["componentType"].num());
        size_t size = ct == 5121 ? 1 : ct == 5123 ? 2 : ct == 5125 ? 4 : 0;
        if (size == 0)
            throw std::runtime_error("bad index component type");
        size_t count = size_t(a["count"].num());
        const uint8_t* base;
        size_t stride;
        view(a, size, count, base, stride);
        std::vector<uint32_t> out(count);
        for (size_t i = 0; i < count; i++) {
            const uint8_t* p = base + i * stride;
            if (size == 1) out[i] = p[0];
            else if (size == 2) { uint16_t v; std::memcpy(&v, p, 2); out[i] = v; }
            else std::memcpy(&out[i], p, 4);
        }
        return out;
    }

    void view(const Value& a, size_t elem, size_t count, const uint8_t*& base, size_t& stride)
    {
        const Value& bv = doc_["bufferViews"][size_t(a["bufferView"].num())];
        size_t bi = size_t(bv["buffer"].num());
        if (bi >= buffers_.size())
            throw std::runtime_error("bufferView refers to a missing buffer");
        const std::vector<uint8_t>& buf = buffers_[bi];
        size_t offset = size_t(bv["byteOffset"].num()) + size_t(a["byteOffset"].num());
        stride = bv.has("byteStride") ? size_t(bv["byteStride"].num()) : elem;
        if (count > 0 && offset + (count - 1) * stride + elem > buf.size())
            throw std::runtime_error("accessor reads past the end of its buffer");
        base = buf.data() + offset;
    }

    uint32_t mesh(size_t gi)
    {
        if (mesh_map_[gi] != UINT32_MAX)
            return mesh_map_[gi];
        const Value& gm = doc_["meshes"][gi];
        Mesh m;
        m.name = gm["name"].str();
        bool any_normals = false, any_uvs = false, any_tangents = false;
        for (const Value& prim : gm["primitives"].arr()) {
            int mode = int(prim["mode"].num(4));
            if (mode != 4) {
                warn("mesh '" + m.name + "': only triangle primitives are supported");
                continue;
            }
            const Value& attr = prim["attributes"];
            if (!attr.has("POSITION"))
                continue;
            std::vector<float> pos = read_floats(size_t(attr["POSITION"].num()), 3);
            std::vector<float> nrm;
            if (attr.has("NORMAL")) {
                nrm = read_floats(size_t(attr["NORMAL"].num()), 3);
                any_normals = true;
            }
            std::vector<float> uv, tan;
            if (attr.has("TEXCOORD_0")) {
                uv = read_floats(size_t(attr["TEXCOORD_0"].num()), 2);
                any_uvs = true;
            }
            if (attr.has("TANGENT")) {
                tan = read_floats(size_t(attr["TANGENT"].num()), 4);
                any_tangents = true;
            }
            uint32_t base = uint32_t(m.positions.size());
            size_t nv = pos.size() / 3;
            // Node-graph attributes (blender/parhelion/graphs.py writes them as
            // "_HX_<n>"; the manifest names them). Raw Blender values.
            for (const auto& [key, acc] : attr.members()) {
                if (key.rfind("_HX_", 0) != 0)
                    continue;
                const std::string& type = doc_["accessors"][size_t(acc.num())]["type"].str();
                int comps = type == "SCALAR" ? 1 : type == "VEC2" ? 2 : type == "VEC3" ? 3 : type == "VEC4" ? 4 : 0;
                if (comps == 0)
                    throw std::runtime_error("mesh '" + m.name + "': attribute " + key + " has type " + type);
                std::vector<float> v = read_floats(size_t(acc.num()), comps);
                if (v.size() != nv * size_t(comps))
                    throw std::runtime_error("mesh '" + m.name + "': attribute counts differ");
                auto it = std::find_if(m.attributes.begin(), m.attributes.end(),
                                       [&](const MeshAttribute& a) { return a.name == key; });
                if (it == m.attributes.end()) {
                    MeshAttribute a;
                    a.name = key;
                    a.type = comps == 1 ? K_ATTR_FLOAT : comps == 2 ? K_ATTR_FLOAT2 : comps == 3 ? K_ATTR_FLOAT3 : K_ATTR_FLOAT4;
                    m.attributes.push_back(std::move(a));
                    it = m.attributes.end() - 1;
                }
                it->data.resize(base, float4{0, 0, 0, 0});
                for (size_t i = 0; i < nv; i++) {
                    float4 f{0, 0, 0, comps == 4 ? 0.0f : 1.0f};
                    for (int k = 0; k < comps; k++)
                        f[k] = v[i * comps + k];
                    it->data.push_back(f);
                }
            }
            if ((!nrm.empty() && nrm.size() != nv * 3) || (!uv.empty() && uv.size() != nv * 2) ||
                (!tan.empty() && tan.size() != nv * 4))
                throw std::runtime_error("mesh '" + m.name + "': attribute counts differ");
            for (size_t i = 0; i < nv; i++) {
                m.positions.push_back(float3{pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]});
                // A zero normal makes the kernel fall back to the face normal.
                m.normals.push_back(nrm.empty() ? float3{0, 0, 0} : float3{nrm[i * 3], nrm[i * 3 + 1], nrm[i * 3 + 2]});
                m.uvs.push_back(uv.empty() ? float2{0, 0} : float2{uv[i * 2], uv[i * 2 + 1]});
                m.tangents.push_back(tan.empty() ? float4{0, 0, 0, 1}
                                                 : float4{tan[i * 4], tan[i * 4 + 1], tan[i * 4 + 2], tan[i * 4 + 3]});
            }
            std::vector<uint32_t> idx;
            if (prim.has("indices")) {
                idx = read_indices(size_t(prim["indices"].num()));
            } else {
                idx.resize(nv);
                for (size_t i = 0; i < nv; i++)
                    idx[i] = uint32_t(i);
            }
            uint32_t mat = prim.has("material") ? uint32_t(prim["material"].num()) : default_material();
            if (mat >= scene_.materials.size())
                throw std::runtime_error("primitive refers to a missing material");
            for (size_t i = 0; i + 2 < idx.size(); i += 3) {
                if (idx[i] >= nv || idx[i + 1] >= nv || idx[i + 2] >= nv)
                    throw std::runtime_error("index out of range in mesh '" + m.name + "'");
                m.indices.insert(m.indices.end(), {base + idx[i], base + idx[i + 1], base + idx[i + 2]});
                m.tri_material.push_back(mat);
            }
        }
        for (MeshAttribute& a : m.attributes)
            a.data.resize(m.positions.size(), float4{0, 0, 0, 0});
        if (!any_normals)
            m.normals.clear();
        if (!any_uvs)
            m.uvs.clear();
        if (!any_tangents)
            m.tangents.clear();
        if (any_uvs && !any_tangents)
            for (uint32_t mat : m.tri_material)
                if (scene_.materials[mat].tex_normal != kNoTexture) {
                    generate_tangents(m);
                    warn("mesh '" + m.name + "': no tangents; generated per-vertex tangents (not MikkTSpace)");
                    break;
                }
        scene_.meshes.push_back(std::move(m));
        mesh_map_[gi] = uint32_t(scene_.meshes.size() - 1);
        return mesh_map_[gi];
    }

    // Per-vertex tangents from UV gradients (Lengyel), for meshes with a
    // normal map but no TANGENT attribute.
    static void generate_tangents(Mesh& m)
    {
        std::vector<float3> t(m.positions.size(), float3{0, 0, 0}), b(m.positions.size(), float3{0, 0, 0});
        for (size_t i = 0; i + 2 < m.indices.size(); i += 3) {
            uint32_t a = m.indices[i], c1 = m.indices[i + 1], c2 = m.indices[i + 2];
            float3 e1 = m.positions[c1] - m.positions[a], e2 = m.positions[c2] - m.positions[a];
            float2 d1 = m.uvs[c1] - m.uvs[a], d2 = m.uvs[c2] - m.uvs[a];
            float det = d1.x * d2.y - d2.x * d1.y;
            if (std::fabs(det) < 1e-20f)
                continue;
            float r = 1.0f / det;
            // glTF v points down the image; flip so the bitangent follows +v up.
            float3 tt = (e1 * d2.y - e2 * d1.y) * r;
            float3 bb = (e2 * d1.x - e1 * d2.x) * r * -1.0f;
            for (uint32_t k : {a, c1, c2}) {
                t[k] += tt;
                b[k] += bb;
            }
        }
        for (size_t i = 0; i < m.positions.size(); i++) {
            float3 n = m.normals.empty() ? float3{0, 0, 1} : m.normals[i];
            float3 tt = t[i] - n * simd::dot(n, t[i]);
            float len = simd::length(tt);
            tt = len > 0.0f ? tt / len : float3{0, 0, 0};
            float sign = simd::dot(simd::cross(n, tt), b[i]) < 0.0f ? -1.0f : 1.0f;
            m.tangents[i] = float4{tt.x, tt.y, tt.z, sign};
        }
    }

    // KHR_lights_punctual -> kernel units (see kPointScale, kSunScale).
    void add_light(const Value& l, const simd_float4x4& world)
    {
        if (!l.is_object())
            throw std::runtime_error("node refers to a missing light");
        Light lt;
        const std::string& type = l["type"].str();
        float3 color = vec3_or(l["color"], float3{1, 1, 1});
        float intensity = float(l["intensity"].num(1.0));
        if (l.has("range"))
            warn("light range is ignored (lights follow the inverse-square law)");
        lt.position = float3{world.columns[3].x, world.columns[3].y, world.columns[3].z};
        simd_float4 d = simd_mul(world, simd_make_float4(0, 0, -1, 0));
        lt.direction = simd::normalize(float3{d.x, d.y, d.z});
        if (type == "directional") {
            lt.type = Light::Type::sun;
            lt.intensity = color * (intensity * kSunScale);
        } else {
            lt.type = type == "spot" ? Light::Type::spot : Light::Type::point;
            lt.intensity = color * (intensity * kPointScale);
            if (lt.type == Light::Type::spot) {
                float outer = float(l["spot"]["outerConeAngle"].num(M_PI / 4.0));
                float inner = float(l["spot"]["innerConeAngle"].num(0.0));
                lt.spot_cos_outer = std::cos(outer);
                // Blender: spot_size = 2 outer, spot_blend = 1 - inner / outer;
                // Cycles blends over (1 - cos(spot_size / 2)) * spot_blend.
                float blend = outer > 0.0f ? 1.0f - inner / outer : 0.0f;
                lt.spot_smooth = (1.0f - lt.spot_cos_outer) * blend;
            }
        }
        scene_.lights.push_back(lt);
    }

    void visit(size_t ni, const simd_float4x4& parent, int depth)
    {
        if (depth > 128)
            throw std::runtime_error("node hierarchy too deep (cycle?)");
        const Value& node = doc_["nodes"][ni];
        if (node.is_null())
            throw std::runtime_error("bad node index");
        simd_float4x4 world = simd_mul(parent, node_local_matrix(node));
        if (node.has("mesh")) {
            Instance in{world, mesh(size_t(node["mesh"].num())), {}};
            in.name = node["name"].str();
            scene_.instances.push_back(std::move(in));
        }
        const Value& lp = node["extensions"]["KHR_lights_punctual"];
        if (lp.is_object())
            add_light(doc_["extensions"]["KHR_lights_punctual"]["lights"][size_t(lp["light"].num())], world);
        if (node.has("camera") && !scene_.camera) {
            const Value& cam = doc_["cameras"][size_t(node["camera"].num())];
            if (cam["type"].str() == "perspective") {
                SceneCamera sc;
                sc.xform = world;
                sc.yfov = float(cam["perspective"]["yfov"].num(0.7));
                scene_.camera = sc;
            } else {
                warn("orthographic cameras are not supported");
            }
        }
        for (const Value& c : node["children"].arr())
            visit(size_t(c.num()), world, depth + 1);
    }

    std::string path_;
    Scene& scene_;
    std::vector<std::string>* warnings_;
    std::set<std::string> warned_;
    Value doc_;
    std::vector<std::vector<uint8_t>> buffers_;
    std::vector<uint32_t> mesh_map_;
    std::vector<uint32_t> texture_map_;
    std::vector<uint32_t> image_map_;
    uint32_t default_material_ = UINT32_MAX;
};

} // namespace

bool load_gltf(const std::string& path, Scene& scene, std::string* error, std::vector<std::string>* warnings)
{
    try {
        Loader(path, scene, warnings).load();
        return true;
    } catch (const std::exception& e) {
        if (error)
            *error = path + ": " + e.what();
        return false;
    }
}

bool load_environment(const std::string& path, float strength, Environment& env, std::string* error)
{
    ImageRGB img;
    if (!read_exr(path, img, error))
        return false;
    env.width = img.width;
    env.height = img.height;
    env.pixels = std::move(img.pixels);
    // A pixel with a non-finite channel (a half-float EXR's sun above 65504
    // reads as infinity) is black, as Cycles' image loading makes it;
    // otherwise it would turn the importance map, and every pixel lit by
    // it, into NaN.
    for (float3& p : env.pixels)
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
            p = float3{0.0f, 0.0f, 0.0f};
    if (strength != 1.0f)
        for (float3& p : env.pixels)
            p *= strength;
    return true;
}

} // namespace parhelion
