#include "app/cli.h"
#include "kernel/passes.h"

#include "scene/gltf.h"
#include "scene/json.h"
#include "scene/svm_compiler.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>

namespace helios {

namespace fs = std::filesystem;

static bool parse_rgb(const char* s, float3& out)
{
    float r, g, b;
    if (std::sscanf(s, "%f,%f,%f", &r, &g, &b) != 3)
        return false;
    out = float3{r, g, b};
    return true;
}

static bool apply_manifest(const std::string& path, CliOptions& o)
{
    std::ifstream f(path);
    if (!f) {
        std::fprintf(stderr, "cannot open %s\n", path.c_str());
        return false;
    }
    std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    json::Value m;
    try {
        m = json::Value::parse(text);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s: %s\n", path.c_str(), e.what());
        return false;
    }
    fs::path dir = fs::path(path).parent_path();
    if (m.has("gltf"))
        o.scene_path = (dir / m["gltf"].str()).string();
    if (m["resolution"].is_array()) {
        o.render.width = uint32_t(m["resolution"][0].num(o.render.width));
        o.render.height = uint32_t(m["resolution"][1].num(o.render.height));
    }
    o.spp = uint32_t(m["samples"].num(o.spp));
    o.render.max_bounces = uint32_t(m["max_bounces"].num(o.render.max_bounces));
    o.render.max_volume_bounces = uint32_t(m["volume_bounces"].num(o.render.max_volume_bounces));
    o.render.seed = uint32_t(m["seed"].num(o.render.seed));
    if (!m["hdri"].is_null()) {
        o.hdri_path = (dir / m["hdri"].str()).string();
        o.hdri_strength = float(m["hdri_strength"].num(1.0));
    } else if (m["world_color"].is_array()) {
        float s = float(m["world_strength"].num(1.0));
        const json::Value& c = m["world_color"];
        o.world_color = float3{float(c[0].num()), float(c[1].num()), float(c[2].num())} * s;
    }
    if (std::string err; !parse_scene_graphs(m["graphs"], dir, o.graphs, &err)) {
        std::fprintf(stderr, "%s: %s\n", path.c_str(), err.c_str());
        return false;
    }
    if (m["material_records"].is_object())
        for (const auto& [name, rec] : m["material_records"].members()) {
            const json::Value& mat = rec["gltf_material"];
            std::string key = mat.has("name") ? mat["name"].str() : name;
            if (rec.has("distribution"))
                o.material_multiscatter[key] = rec["distribution"].str() == "MULTI_GGX";
            // Unlinked inputs only: a linked input comes from a texture.
            const json::Value& in = rec["inputs_set"];
            auto linked = [&](const std::string& input) {
                for (const json::Value& l : rec["links"].arr())
                    if (l.str().ends_with("-> " + input))
                        return true;
                return false;
            };
            auto num = [&](const char* k, std::optional<float>& out) {
                if (in[k].type() == json::Value::Type::Number && !linked(k))
                    out = float(in[k].num());
            };
            auto rgb = [&](const char* k, std::optional<float3>& out) {
                if (in[k].is_array() && !linked(k))
                    out = float3{float(in[k][0].num()), float(in[k][1].num()), float(in[k][2].num())};
            };
            CliOptions::MaterialInputs mi;
            num("IOR", mi.ior);
            num("Specular IOR Level", mi.specular_ior_level);
            num("Coat IOR", mi.coat_ior);
            num("Coat Roughness", mi.coat_roughness);
            rgb("Specular Tint", mi.specular_tint);
            rgb("Coat Tint", mi.coat_tint);
            num("Thin Film Thickness", mi.thin_film_thickness);
            num("Thin Film IOR", mi.thin_film_ior);
            num("Anisotropic", mi.anisotropic);
            num("Anisotropic Rotation", mi.anisotropic_rotation);
            num("Sheen Weight", mi.sheen_weight);
            num("Sheen Roughness", mi.sheen_roughness);
            rgb("Sheen Tint", mi.sheen_tint);
            num("Subsurface Weight", mi.subsurface_weight);
            rgb("Subsurface Radius", mi.subsurface_radius);
            num("Subsurface Scale", mi.subsurface_scale);
            num("Subsurface Anisotropy", mi.subsurface_anisotropy);
            num("Subsurface IOR", mi.subsurface_ior);
            if (rec["subsurface_method"].type() == json::Value::Type::String)
                mi.subsurface_skin = rec["subsurface_method"].str() == "RANDOM_WALK_SKIN";
            if (const json::Value& vo = rec["helios_volume"]; vo.is_object()) {
                CliOptions::MaterialInputs::Volume v;
                auto vrgb = [&](const char* k, float3& out) {
                    if (vo[k].is_array())
                        out = float3{float(vo[k][0].num()), float(vo[k][1].num()), float(vo[k][2].num())};
                };
                v.only = vo["no_surface"].type() == json::Value::Type::Bool && vo["no_surface"].boolean();
                vrgb("color", v.color);
                vrgb("absorption_color", v.absorption_color);
                v.density = float(vo["density"].num(v.density));
                v.anisotropy = float(vo["anisotropy"].num(v.anisotropy));
                float3 ec{1.0f, 1.0f, 1.0f};
                vrgb("emission_color", ec);
                v.emission = ec * float(vo["emission_strength"].num(0.0));
                if (const json::Value& g = vo["grid"]; g.is_object()) {
                    v.grid_path = (dir / g["file"].str()).string();
                    for (int k = 0; k < 3; k++)
                        v.grid_dims[k] = uint32_t(g["dims"][k].num());
                    for (int k = 0; k < 16; k++)
                        v.world_to_index[k] = float(g["world_to_index"][k / 4][k % 4].num());
                }
                mi.volume = v;
            }
            if (const json::Value& fl = rec["helios_flakes"]; fl.is_object()) {
                auto fnum = [&](const char* k, std::optional<float>& out) {
                    if (fl[k].type() == json::Value::Type::Number)
                        out = float(fl[k].num());
                };
                fnum("scale", mi.flake_scale);
                fnum("density", mi.flake_density);
                fnum("spread", mi.flake_spread);
                fnum("roughness", mi.flake_roughness);
                if (fl["color"].is_array())
                    mi.flake_color = float3{float(fl["color"][0].num()), float(fl["color"][1].num()),
                                            float(fl["color"][2].num())};
                if (in["Base Color"].is_array())
                    mi.base_color = float3{float(in["Base Color"][0].num()), float(in["Base Color"][1].num()),
                                           float(in["Base Color"][2].num())};
                if (in["Metallic"].type() == json::Value::Type::Number)
                    mi.metallic = float(in["Metallic"].num());
                if (in["Roughness"].type() == json::Value::Type::Number)
                    mi.roughness = float(in["Roughness"].num());
            }
            o.material_inputs[key] = mi;
        }
    return true;
}

bool parse_cli(int argc, char** argv, CliOptions& o)
{
    // Pass 1: the manifest, so explicit options can override it.
    for (int i = 1; i + 1 < argc; i++)
        if (std::string(argv[i]) == "--manifest") {
            o.manifest_path = argv[i + 1];
            if (!apply_manifest(o.manifest_path, o))
                return false;
        }

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", a.c_str());
                return nullptr;
            }
            return argv[++i];
        };
        auto next_u = [&](uint32_t& v) {
            const char* s = next();
            if (!s)
                return false;
            v = uint32_t(std::strtoul(s, nullptr, 10));
            return true;
        };
        if (a == "--manifest") {
            i++;
        } else if (a == "--hdri") {
            const char* s = next();
            if (!s) return false;
            o.hdri_path = s;
            o.world_color.reset();
        } else if (a == "--hdri-strength") {
            const char* s = next();
            if (!s) return false;
            o.hdri_strength = std::strtof(s, nullptr);
        } else if (a == "--world") {
            const char* s = next();
            float3 c;
            if (!s || !parse_rgb(s, c)) {
                std::fprintf(stderr, "--world needs r,g,b\n");
                return false;
            }
            o.world_color = c;
            o.hdri_path.clear();
        } else if (a == "--width") {
            if (!next_u(o.render.width)) return false;
        } else if (a == "--height") {
            if (!next_u(o.render.height)) return false;
        } else if (a == "--spp") {
            if (!next_u(o.spp)) return false;
        } else if (a == "--bounces") {
            if (!next_u(o.render.max_bounces)) return false;
        } else if (a == "--volume-bounces") {
            if (!next_u(o.render.max_volume_bounces)) return false;
        } else if (a == "--denoiser") {
            const char* s = next();
            if (!s) return false;
            o.denoiser = s;
            if (o.denoiser == "none")
                o.denoiser.clear();
        } else if (a == "--materials") {
            const char* s = next();
            std::string v = s ? s : "";
            using MS = CliOptions::MaterialSource;
            if (v == "auto") o.material_source = MS::automatic;
            else if (v == "graph") o.material_source = MS::graph;
            else if (v == "svm") o.material_source = MS::svm;
            else if (v == "gltf") o.material_source = MS::gltf;
            else if (v == "compare") o.material_source = MS::compare;
            else {
                std::fprintf(stderr, "--materials needs auto, graph, svm, gltf or compare\n");
                return false;
            }
        } else if (a == "--closure-list") {
            o.closure_list = true;
        } else if (a == "--light-tree") {
            o.light_tree = true;
        } else if (a == "--seed") {
            if (!next_u(o.render.seed)) return false;
        } else if (a == "--adaptive-threshold") {
            const char* s = next();
            if (!s) return false;
            o.render.adaptive_threshold = std::strtof(s, nullptr);
        } else if (a == "--adaptive-min-samples") {
            if (!next_u(o.render.adaptive_min_samples)) return false;
        } else if (a == "--passes") {
            // Comma-separated: depth, position, normal, denoise, or all.
            const char* s = next();
            if (!s) return false;
            uint32_t mask = 0;
            std::string list = s;
            for (size_t b = 0; b <= list.size();) {
                size_t e = list.find(',', b);
                if (e == std::string::npos) e = list.size();
                std::string w = list.substr(b, e - b);
                if (w == "depth") mask |= K_PASS_DEPTH;
                else if (w == "position") mask |= K_PASS_POSITION;
                else if (w == "normal") mask |= K_PASS_NORMAL;
                else if (w == "denoise") mask |= K_PASS_DENOISE;
                else if (w == "all") mask |= K_PASS_DEPTH | K_PASS_POSITION | K_PASS_NORMAL | K_PASS_DENOISE;
                else {
                    std::fprintf(stderr, "--passes: unknown pass '%s' (depth, position, normal, denoise, all)\n",
                                 w.c_str());
                    return false;
                }
                b = e + 1;
            }
            o.render.passes = mask;
        } else if (a == "--integrator") {
            const char* s = next();
            if (s && std::string(s) == "wavefront")
                o.render.integrator = RenderSettings::Integrator::Wavefront;
            else if (s && std::string(s) == "mega")
                o.render.integrator = RenderSettings::Integrator::Megakernel;
            else if (s && std::string(s) == "auto")
                o.render.integrator = RenderSettings::Integrator::Auto;
            else {
                std::fprintf(stderr, "--integrator needs auto, wavefront or mega\n");
                return false;
            }
        } else if (a == "--view") {
            const char* s = next();
            if (!s || !parse_view(s, o.view)) {
                std::fprintf(stderr, "--view needs agx or standard\n");
                return false;
            }
        } else if (a == "--exposure") {
            const char* s = next();
            if (!s) return false;
            o.exposure = std::strtof(s, nullptr);
        } else if (a == "--distribution") {
            const char* s = next();
            if (!s) return false;
            std::string d = s;
            if (d != "ggx" && d != "multiggx") {
                std::fprintf(stderr, "--distribution: expected ggx or multiggx\n");
                return false;
            }
            o.multiscatter = d == "multiggx";
        } else if (a == "--agx-lut") {
            const char* s = next();
            if (!s) return false;
            o.agx_lut = s;
        } else if (a.size() > 1 && a[0] != '-' && o.scene_path.empty() &&
                   (a.ends_with(".glb") || a.ends_with(".gltf"))) {
            o.scene_path = a;
        } else {
            o.rest.push_back(a);
        }
    }
    if (o.render.width == 0 || o.render.height == 0 || o.spp == 0) {
        std::fprintf(stderr, "width, height and spp must be positive\n");
        return false;
    }
    return true;
}

ViewTransform make_view(const CliOptions& o)
{
    ViewTransform v;
    v.exposure = o.exposure;
    v.view = o.view;
    if (o.view == View::agx) {
        std::string err;
        if (!v.load_agx(o.agx_lut, &err)) {
            std::fprintf(stderr, "warning: %s; using the Standard view\n", err.c_str());
            v.view = View::standard;
        }
    }
    return v;
}

// Replaces glTF materials with the ones their node graphs describe
// (--materials): through the fixed Principled path when it can render the
// graph, else as shader bytecode (scene/svm_compiler.h), else glTF.
static bool apply_graph_materials(const CliOptions& o, Scene& scene)
{
    using MS = CliOptions::MaterialSource;
    if (o.material_source == MS::gltf || o.graphs.materials.empty())
        return true;
    apply_graph_geometry(o.graphs, scene);
    GraphImages images;
    size_t total = 0, used = 0, used_svm = 0, differing = 0;
    std::vector<std::string> fallbacks;
    for (Material& m : scene.materials) {
        auto it = o.graphs.materials.find(m.name);
        if (it == o.graphs.materials.end())
            continue;
        total++;
        Material gm;
        std::string why, why_svm;
        bool fixed = false, svm = false;
        if (o.material_source != MS::svm)
            fixed = principled_from_graph(it->second, o.graphs.base_dir, scene, images, gm, why);
        if (!fixed && o.material_source != MS::compare) {
            SvmCompileInputs in;
            in.base_dir = o.graphs.base_dir;
            in.objects = &o.graphs.objects;
            auto pi = o.graphs.pass_index.find(m.name);
            in.pass_index = pi != o.graphs.pass_index.end() ? pi->second : 0.0f;
            gm = m;
            svm = compile_svm_material(it->second, in, scene, images, gm, why_svm);
            if (!svm && o.material_source == MS::svm)
                fixed = principled_from_graph(it->second, o.graphs.base_dir, scene, images, gm, why);
            if (!svm)
                why = why.empty() ? why_svm : why + "; " + why_svm;
        }
        if (!fixed && !svm) {
            if (o.material_source == MS::graph) {
                std::fprintf(stderr, "material '%s': %s\n", m.name.c_str(), why.c_str());
                return false;
            }
            fallbacks.push_back(m.name + ": " + why);
            continue;
        }
        used_svm += svm && !gm.svm.empty() ? 1 : 0;
        if (svm && std::getenv("HELIOS_DUMP_SVM")) {
            std::fprintf(stderr, "svm '%s':", m.name.c_str());
            for (uint32_t w : gm.svm)
                std::fprintf(stderr, " %08x", w);
            std::fprintf(stderr, "\n");
        }
        if (gm.volume_only) { // no surface: keep the glTF boundary, take the medium
            Material t = m;
            t.has_volume = true;
            t.volume_only = true;
            t.volume_color = gm.volume_color;
            t.volume_density = gm.volume_density;
            t.volume_absorption_color = gm.volume_absorption_color;
            t.volume_anisotropy = gm.volume_anisotropy;
            t.volume_emission = gm.volume_emission;
            gm = t;
        }
        gm.name = m.name;
        if (gm.has_volume)
            gm.volume_grid = m.volume_grid; // grids come from the manifest's helios_volume
        if (o.multiscatter)
            gm.multiscatter = *o.multiscatter;
        if (o.material_source == MS::compare) {
            std::string d = material_differences(scene, m, gm);
            if (!d.empty()) {
                differing++;
                std::fprintf(stderr, "compare '%s' (glTF vs graph):%s\n", m.name.c_str(), d.c_str());
            }
            continue;
        }
        m = gm;
        used++;
    }
    if (o.material_source == MS::compare)
        std::fprintf(stderr, "compare: %zu of %zu graph materials differ from glTF\n", differing,
                     total - fallbacks.size());
    else
        std::fprintf(stderr, "materials: %zu of %zu from node graphs (%zu as bytecode)\n", used, total, used_svm);
    for (const std::string& f : fallbacks)
        std::fprintf(stderr, "  glTF for %s\n", f.c_str());
    add_svm_tangents(scene);
    return true;
}

bool load_cli_scene(const CliOptions& o, Scene& scene)
{
    if (o.scene_path.empty()) {
        scene = make_demo_scene();
    } else {
        std::string err;
        std::vector<std::string> warnings;
        if (!load_gltf(o.scene_path, scene, &err, &warnings)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return false;
        }
        for (const std::string& w : warnings)
            std::fprintf(stderr, "warning: %s\n", w.c_str());
        scene.environment = Environment{}; // glTF has no world: black unless given
    }
    if (!o.hdri_path.empty()) {
        std::string err;
        if (!load_environment(o.hdri_path, o.hdri_strength, scene.environment, &err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return false;
        }
    } else if (o.world_color) {
        scene.environment = Environment::constant(*o.world_color);
    }
    for (Material& m : scene.materials) {
        auto it = o.material_multiscatter.find(m.name);
        if (it != o.material_multiscatter.end())
            m.multiscatter = it->second;
        if (o.multiscatter)
            m.multiscatter = *o.multiscatter;
        if (auto mi = o.material_inputs.find(m.name); mi != o.material_inputs.end()) {
            const CliOptions::MaterialInputs& v = mi->second;
            if (v.ior) m.ior = *v.ior;
            if (v.specular_ior_level) m.specular_ior_level = *v.specular_ior_level;
            if (v.coat_ior) m.coat_ior = *v.coat_ior;
            if (v.coat_roughness) m.coat_roughness = *v.coat_roughness;
            if (v.specular_tint) m.specular_tint = *v.specular_tint;
            if (v.coat_tint) m.coat_tint = *v.coat_tint;
            if (v.thin_film_thickness) m.thin_film_thickness = *v.thin_film_thickness;
            if (v.thin_film_ior) m.thin_film_ior = *v.thin_film_ior;
            if (v.anisotropic) m.anisotropic = *v.anisotropic;
            if (v.anisotropic_rotation) m.anisotropic_rotation = *v.anisotropic_rotation;
            if (v.sheen_weight) m.sheen_weight = *v.sheen_weight;
            if (v.sheen_roughness) m.sheen_roughness = *v.sheen_roughness;
            if (v.sheen_tint) m.sheen_tint = *v.sheen_tint;
            if (v.flake_scale) m.flake_scale = *v.flake_scale;
            if (v.flake_density) m.flake_density = *v.flake_density;
            if (v.flake_spread) m.flake_spread = *v.flake_spread;
            if (v.flake_roughness) m.flake_roughness = *v.flake_roughness;
            if (v.flake_color) m.flake_color = *v.flake_color;
            if (v.base_color) m.base_color = *v.base_color;
            if (v.metallic) m.metallic = *v.metallic;
            if (v.roughness) m.roughness = *v.roughness;
            if (v.subsurface_weight) m.subsurface_weight = *v.subsurface_weight;
            if (v.subsurface_radius) m.subsurface_radius = *v.subsurface_radius;
            if (v.subsurface_scale) m.subsurface_scale = *v.subsurface_scale;
            if (v.subsurface_anisotropy) m.subsurface_anisotropy = *v.subsurface_anisotropy;
            if (v.subsurface_ior) m.subsurface_ior = *v.subsurface_ior;
            if (v.subsurface_skin) m.subsurface_skin = *v.subsurface_skin;
            if (v.volume) {
                const CliOptions::MaterialInputs::Volume& vol = *v.volume;
                m.has_volume = true;
                m.volume_only = vol.only;
                m.volume_color = vol.color;
                m.volume_density = vol.density;
                m.volume_absorption_color = vol.absorption_color;
                m.volume_anisotropy = vol.anisotropy;
                m.volume_emission = vol.emission;
                if (!vol.grid_path.empty()) {
                    Grid g;
                    for (int k = 0; k < 3; k++)
                        g.dims[k] = vol.grid_dims[k];
                    for (int r = 0; r < 4; r++)
                        for (int c = 0; c < 4; c++)
                            g.world_to_index.columns[c][r] = vol.world_to_index[r * 4 + c];
                    g.values.resize(size_t(g.dims[0]) * g.dims[1] * g.dims[2]);
                    std::ifstream gf(vol.grid_path, std::ios::binary);
                    if (!gf.read(reinterpret_cast<char*>(g.values.data()), std::streamsize(g.values.size() * 4))) {
                        std::fprintf(stderr, "cannot read volume grid %s\n", vol.grid_path.c_str());
                        return false;
                    }
                    m.volume_grid = int32_t(scene.grids.size());
                    scene.grids.push_back(std::move(g));
                }
            }
        }
    }
    if (!apply_graph_materials(o, scene))
        return false;
    if (o.closure_list)
        for (Material& m : scene.materials)
            m.closure_list = true;
    return true;
}

} // namespace helios
