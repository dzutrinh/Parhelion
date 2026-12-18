#include "scene/displace.h"
#include "app/cli.h"
#include "app/blend.h"
#include "kernel/passes.h"

#include "scene/blend_data.h"
#include "scene/gltf.h"
#include "scene/json.h"
#include "scene/svm_compiler.h"

#include <cctype>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>

namespace parhelion {

namespace fs = std::filesystem;

// Comma-separated words.
static std::vector<std::string> split_list(const std::string& list)
{
    std::vector<std::string> out;
    for (size_t b = 0; b <= list.size();) {
        size_t e = list.find(',', b);
        if (e == std::string::npos)
            e = list.size();
        if (e > b)
            out.push_back(list.substr(b, e - b));
        b = e + 1;
    }
    return out;
}

// --passes words for the extended passes (K_FP_*), K_FP_UNUSED if none.
static uint32_t extended_pass_id(const std::string& w)
{
    static const struct {
        const char* name;
        uint32_t id;
    } table[] = {{"emission", K_FP_EMISSION},
                 {"environment", K_FP_BACKGROUND},
                 {"ao", K_FP_AO},
                 {"diffuse_direct", K_FP_DIFF_DIR},
                 {"diffuse_indirect", K_FP_DIFF_IND},
                 {"diffuse_color", K_FP_DIFF_COL},
                 {"glossy_direct", K_FP_GLOSS_DIR},
                 {"glossy_indirect", K_FP_GLOSS_IND},
                 {"glossy_color", K_FP_GLOSS_COL},
                 {"transmission_direct", K_FP_TRANS_DIR},
                 {"transmission_indirect", K_FP_TRANS_IND},
                 {"transmission_color", K_FP_TRANS_COL},
                 {"volume_direct", K_FP_VOL_DIR},
                 {"volume_indirect", K_FP_VOL_IND},
                 {"mist", K_FP_MIST},
                 {"object_index", K_FP_OBJECT_ID},
                 {"material_index", K_FP_MATERIAL_ID},
                 {"uv", K_FP_UV},
                 {"denoising_specular_albedo", K_FP_DN_SPEC},
                 {"denoising_roughness", K_FP_DN_RD},
                 {"denoising_depth", K_FP_DN_RD}};
    for (const auto& t : table)
        if (w == t.name)
            return t.id;
    return K_FP_UNUSED;
}

static bool parse_rgb(const char* s, float3& out)
{
    float r, g, b;
    if (std::sscanf(s, "%f,%f,%f", &r, &g, &b) != 3)
        return false;
    out = float3{r, g, b};
    return true;
}

// Cycles' pixel filter names (scene.cycles.pixel_filter_type).
// Cycles' material Emission Sampling enum name (Material.cycles.emission_sampling).
static uint8_t emission_sampling_mode(const std::string& es)
{
    return es == "NONE"         ? Material::kEmissionNone
           : es == "FRONT"      ? Material::kEmissionFront
           : es == "BACK"       ? Material::kEmissionBack
           : es == "FRONT_BACK" ? Material::kEmissionFrontBack
                                : Material::kEmissionAuto;
}

static bool parse_filter(const std::string& s, RenderSettings::Filter& f)
{
    if (s == "BOX" || s == "box")
        f = RenderSettings::Filter::Box;
    else if (s == "GAUSSIAN" || s == "gaussian")
        f = RenderSettings::Filter::Gaussian;
    else if (s == "BLACKMAN_HARRIS" || s == "blackman-harris")
        f = RenderSettings::Filter::BlackmanHarris;
    else
        return false;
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
    if (m["blend_data"].is_object()) {
        o.blend_data = m["blend_data"];
        o.blend_data_dir = dir.string();
    }
    if (m["resolution"].is_array()) {
        o.render.width = uint32_t(m["resolution"][0].num(o.render.width));
        o.render.height = uint32_t(m["resolution"][1].num(o.render.height));
    }
    o.spp = uint32_t(m["samples"].num(o.spp));
    o.render.max_bounces = uint32_t(m["max_bounces"].num(o.render.max_bounces));
    o.render.max_volume_bounces = uint32_t(m["volume_bounces"].num(o.render.max_volume_bounces));
    o.render.max_diffuse_bounces = uint32_t(m["diffuse_bounces"].num(o.render.max_diffuse_bounces));
    o.render.max_glossy_bounces = uint32_t(m["glossy_bounces"].num(o.render.max_glossy_bounces));
    o.render.max_transmission_bounces = uint32_t(m["transmission_bounces"].num(o.render.max_transmission_bounces));
    o.render.max_transparent_bounces = uint32_t(m["transparent_max_bounces"].num(o.render.max_transparent_bounces));
    o.render.seed = uint32_t(m["seed"].num(o.render.seed));
    // Cycles' caustics controls; absent = off.
    o.render.blur_glossy = float(m["blur_glossy"].num(o.render.blur_glossy));
    o.render.clamp_direct = float(m["sample_clamp_direct"].num(o.render.clamp_direct));
    o.render.clamp_indirect = float(m["sample_clamp_indirect"].num(o.render.clamp_indirect));
    if (m["use_light_tree"].type() == json::Value::Type::Bool) { // Cycles' default: on
        o.light_tree = m["use_light_tree"].boolean();
        o.cycles_distribution = !o.light_tree;
    }
    o.render.caustics_reflective = m["caustics_reflective"].boolean(o.render.caustics_reflective);
    o.render.caustics_refractive = m["caustics_refractive"].boolean(o.render.caustics_refractive);
    // Depth of field (Cycles' camera sync; make_reference_scenes.py camera_dof); absent = pinhole.
    o.render.aperture = float(m["dof_aperture_size"].num(o.render.aperture));
    o.render.focus_distance = float(m["dof_focus_distance"].num(o.render.focus_distance));
    o.render.blades = uint32_t(m["dof_blades"].num(o.render.blades));
    o.render.blade_rotation = float(m["dof_rotation"].num(o.render.blade_rotation));
    o.render.aperture_ratio = float(m["dof_ratio"].num(o.render.aperture_ratio));
    // Blender's view transform and exposure (Looks and gamma are reported as unsupported).
    if (m["view_transform"].type() == json::Value::Type::String && !parse_view(m["view_transform"].str(), o.view))
        std::fprintf(stderr, "%s: unknown view_transform %s\n", path.c_str(), m["view_transform"].str().c_str());
    if (m["view_lut"].type() == json::Value::Type::String) {
        o.view = View::lut;
        o.view_lut = (dir / m["view_lut"].str()).string();
        o.view_lut_lo = float(m["view_lut_range"][0].num(-12.0));
        o.view_lut_hi = float(m["view_lut_range"][1].num(6.5));
    }
    if (m.has("exposure")) // Blender: stops
        o.exposure = std::exp2(float(m["exposure"].num(0.0)));
    if (m["pixel_filter"].type() == json::Value::Type::String && !parse_filter(m["pixel_filter"].str(), o.render.filter))
        std::fprintf(stderr, "%s: unknown pixel_filter %s\n", path.c_str(), m["pixel_filter"].str().c_str());
    o.render.filter_width = float(m["filter_width"].num(o.render.filter_width));
    o.render.adaptive_threshold = float(m["adaptive_threshold"].num(o.render.adaptive_threshold));
    o.render.film_exposure = float(m["film_exposure"].num(o.render.film_exposure));
    o.render.min_light_bounces = uint32_t(std::max(0.0, m["min_light_bounces"].num(0.0)));
    o.render.film_transparent = m["film_transparent"].boolean(false);
    if (m["working_space"].type() == json::Value::Type::String &&
        !working_space_from_name(m["working_space"].str(), o.working_space))
        std::fprintf(stderr, "%s: unknown working_space %s; Linear Rec.709 used\n", path.c_str(),
                     m["working_space"].str().c_str());
    o.render.shadow_catcher_pass = m["use_pass_shadow_catcher"].boolean(false);
    o.render.denoise_follow_reflections = m["denoising_pass_follow_reflections"].boolean(true);
    o.render.denoise_roughness_weighting = m["denoising_pass_use_albedo_roughness_weighting"].boolean(true);
    // The view layer's passes beyond Combined (blender/parhelion/passes.py manifest_passes).
    if (const json::Value& pp = m["passes"]; pp.is_object()) {
        for (size_t i = 0; i < pp["passes"].size(); i++) {
            const std::string w = pp["passes"][i].str();
            if (w == "sample_count")
                o.render.sample_count_pass = true;
            else if (w == "render_time")
                o.render.render_time_pass = true;
            else if (w == "vector")
                o.render.vector_pass = true;
            else if (w == "shadow_catcher")
                o.render.shadow_catcher_pass = true;
            else if (uint32_t fp = extended_pass_id(w); fp != K_FP_UNUSED) {
                o.render.fpasses |= 1u << fp;
                if (fp == K_FP_DN_SPEC || fp == K_FP_DN_RD)
                    o.render.passes |= K_PASS_DENOISE; // the features they come with
            } else
                std::fprintf(stderr, "%s: unknown pass %s\n", path.c_str(), w.c_str());
        }
        o.render.pass_alpha_threshold = float(pp["pass_alpha_threshold"].num(o.render.pass_alpha_threshold));
        if (const json::Value& mi = pp["mist"]; mi.is_array() && mi.size() == 3) {
            o.render.mist_start = float(mi[0].num(o.render.mist_start));
            o.render.mist_depth = float(mi[1].num(o.render.mist_depth));
            o.render.mist_falloff = float(mi[2].num(o.render.mist_falloff));
        }
        for (size_t i = 0; i < pp["cryptomatte"].size(); i++) {
            const std::string t = pp["cryptomatte"][i].str();
            o.render.crypto_types |= t == "object" ? K_CRYPTO_OBJECT : t == "material" ? K_CRYPTO_MATERIAL
                                   : t == "asset"  ? K_CRYPTO_ASSET : 0u;
        }
        if (o.render.crypto_types != 0u)
            o.render.crypto_depth = uint32_t(std::clamp(pp["cryptomatte_depth"].num(3.0), 1.0, 8.0));
        for (size_t i = 0; i < pp["aovs"].size(); i++) {
            RenderSettings::Aov aov;
            aov.name = pp["aovs"][i]["name"].str();
            aov.color = pp["aovs"][i]["color"].boolean(true);
            o.render.aovs.push_back(aov);
        }
        for (size_t i = 0; i < pp["light_groups"].size(); i++)
            o.render.light_groups.push_back(pp["light_groups"][i].str());
        if (pp["world_lightgroup"].type() == json::Value::Type::String)
            o.world_lightgroup = pp["world_lightgroup"].str();
    }
    // Fast GI (the add-on's settings: Cycles' Blender sync of use_fast_gi, fast_gi_method,
    // ao_bounces_render and the world's AO Factor and Distance).
    if (const json::Value& fg = m["fast_gi"]; fg.is_object()) {
        o.render.ao_bounces = uint32_t(std::max(0.0, fg["bounces"].num(0.0)));
        const float f = float(fg["ao_factor"].num(0.0));
        const bool add = fg["method"].type() == json::Value::Type::String && fg["method"].str() == "ADD";
        o.render.ao_factor = add ? 0.0f : f;
        o.render.ao_additive_factor = add ? f : 0.0f;
        o.render.ao_distance = float(fg["ao_distance"].num(10.0));
    }
    if (m["film_transparent_glass"].boolean(false))
        o.render.transparent_glass_roughness = float(m["film_transparent_roughness"].num(0.1));
    o.render.sample_subset_offset = uint32_t(std::max(0.0, m["sample_offset"].num(0.0)));
    // Sample Subset: the render's full sample count (Cycles' aa_samples), which sizes the sample
    // sequence and scales the adaptive threshold; 0: the subset is the render.
    o.samples_total = uint32_t(std::max(0.0, m["samples_total"].num(0.0)));
    o.texture_limit = uint32_t(std::max(0.0, m["texture_limit"].num(0.0)));
    o.texture_resolution = float(m["texture_resolution"].num(1.0));
    if (m["sampling_pattern"].type() == json::Value::Type::String) { // Cycles' enum (blender/sync.cpp)
        const std::string sp = m["sampling_pattern"].str();
        if (sp == "TABULATED_SOBOL")
            o.render.tabulated_sobol = true;
        else if (sp == "AUTOMATIC")
            o.render.blue_noise_first = 2;
        else if (sp == "BLUE_NOISE_FIRST")
            o.render.blue_noise_first = 1;
        else {
            o.render.blue_noise_first = 0;
            if (sp != "BLUE_NOISE") {
                std::string note = "sampling pattern " + sp + " is not supported; Blue-Noise (pure) is used";
                std::fprintf(stderr, "%s\n", note.c_str());
                add_note(o.load_notes, note);
            }
        }
    }
    o.render.adaptive_min_samples = uint32_t(m["adaptive_min_samples"].num(o.render.adaptive_min_samples));
    // Scrambling Distance: the exporter's final value (Cycles' blender/sync.cpp: Automatic scales
    // it by 4 / sqrt(samples); 1 unless Tabulated Sobol).
    o.render.scrambling_distance = std::max(0.0f, float(m["scrambling_distance"].num(1.0)));
    o.render.light_threshold = std::max(0.0f, float(m["light_sampling_threshold"].num(0.0)));
    o.render.min_transparent_bounces = uint32_t(std::clamp(m["min_transparent_bounces"].num(0.0), 0.0, 1024.0));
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
            if (rec["graph_of"].type() == json::Value::Type::String)
                o.material_graph_of[key] = rec["graph_of"].str();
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
            if (rec["cycles_emission_sampling"].type() == json::Value::Type::String)
                mi.emission_sampling = rec["cycles_emission_sampling"].str();
            if (const json::Value& vo = rec["parhelion_volume"]; vo.is_object()) {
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
                for (const auto& [gname, g] : vo["grids"].members()) {
                    CliOptions::MaterialInputs::Volume::NamedGrid ng;
                    ng.name = gname;
                    ng.path = (dir / g["file"].str()).string();
                    for (int k = 0; k < 3; k++)
                        ng.dims[k] = uint32_t(g["dims"][k].num());
                    for (int k = 0; k < 16; k++)
                        ng.world_to_index[k] = float(g["world_to_index"][k / 4][k % 4].num());
                    v.grids.push_back(ng);
                }
                mi.volume = v;
            }
            if (const json::Value& fl = rec["parhelion_flakes"]; fl.is_object()) {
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

// Cycles' bake_setup_pass (blender/session.cpp) on the render settings: the type's pass, its
// Contributions as closure filters (Integrator use_diffuse, ...), direct and indirect light, and
// Film > Transparent; a 1 px box filter (the texel's jitter is its own) and no adaptive sampling.
static bool bake_settings(CliOptions& o)
{
    static const std::pair<const char*, uint32_t> types[] = {
        {"COMBINED", K_BAKE_COMBINED}, {"AO", K_BAKE_AO}, {"SHADOW", K_BAKE_SHADOW}, {"POSITION", K_BAKE_POSITION},
        {"NORMAL", K_BAKE_NORMAL}, {"UV", K_BAKE_UV}, {"ROUGHNESS", K_BAKE_ROUGHNESS}, {"EMIT", K_BAKE_EMIT},
        {"ENVIRONMENT", K_BAKE_ENVIRONMENT}, {"DIFFUSE", K_BAKE_DIFFUSE}, {"GLOSSY", K_BAKE_GLOSSY},
        {"TRANSMISSION", K_BAKE_TRANSMISSION}};
    std::string t = o.bake_type;
    for (char& c : t)
        c = char(std::toupper(static_cast<unsigned char>(c)));
    uint32_t type = 0;
    for (const auto& [name, v] : types)
        if (t == name)
            type = v;
    if (type == 0) {
        std::fprintf(stderr, "--bake-type: unknown type '%s'\n", o.bake_type.c_str());
        return false;
    }
    if (o.bake_object.empty()) {
        std::fprintf(stderr, "--bake needs --bake-object\n");
        return false;
    }
    RenderSettings& rs = o.render;
    const uint32_t f = o.bake_filter;
    bool direct = false, indirect = false;
    bool diffuse = true, glossy = true, transmission = true, emission = true;
    if (type == K_BAKE_SHADOW) {
        direct = indirect = true;
        rs.shadow_catcher_pass = true; // the target is a catcher for it (load_cli_scene)
    } else if (type == K_BAKE_COMBINED) {
        direct = (f & kBakeFilterDirect) != 0u;
        indirect = (f & kBakeFilterIndirect) != 0u;
        diffuse = (f & kBakeFilterDiffuse) != 0u;
        glossy = (f & kBakeFilterGlossy) != 0u;
        transmission = (f & kBakeFilterTransmission) != 0u;
        emission = (f & kBakeFilterEmit) != 0u;
    } else if (type == K_BAKE_DIFFUSE || type == K_BAKE_GLOSSY || type == K_BAKE_TRANSMISSION) {
        direct = (f & kBakeFilterDirect) != 0u;
        indirect = (f & kBakeFilterIndirect) != 0u;
        diffuse = type == K_BAKE_DIFFUSE;
        glossy = type == K_BAKE_GLOSSY;
        transmission = type == K_BAKE_TRANSMISSION;
        const uint32_t base = type == K_BAKE_DIFFUSE ? K_FP_DIFF_DIR : type == K_BAKE_GLOSSY ? K_FP_GLOSS_DIR : K_FP_TRANS_DIR;
        rs.fpasses |= (1u << base) | (1u << (base + 1u)) | (1u << (base + 2u));
    } else if (type == K_BAKE_AO) {
        rs.fpasses |= 1u << K_FP_AO;
    } else if (type == K_BAKE_EMIT) {
        rs.fpasses |= 1u << K_FP_EMISSION;
    } else if (type == K_BAKE_ENVIRONMENT) {
        rs.fpasses |= 1u << K_FP_BACKGROUND;
    }
    rs.bake = type | (o.bake_camera ? K_BAKE_USE_CAMERA : 0u) | (o.bake_seed ? K_BAKE_SEED : 0u);
    if (o.bake_seed) // Cycles' sync: vertex colours are unrelated "pixels", Tabulated Sobol
        rs.tabulated_sobol = true;
    rs.bake_filter_blender = f;
    rs.bake_filter = (direct ? 0u : K_BAKE_NO_DIRECT) | (emission ? 0u : K_BAKE_NO_EMISSION) |
                     (diffuse ? 0u : K_EXCL_DIFFUSE) | (glossy ? 0u : K_EXCL_GLOSSY) |
                     (transmission ? 0u : K_EXCL_TRANSMIT);
    if (!indirect) { // Cycles: min_bounce = max_bounce = 1 (one bounce past the texel's)
        rs.max_bounces = 0;
        rs.min_light_bounces = 0;
    }
    rs.film_transparent = true;
    rs.passes |= K_PASS_ALPHA;
    rs.filter = RenderSettings::Filter::Box;
    rs.filter_width = 1.0f;
    rs.adaptive_threshold = 0.0f;
    rs.integrator = RenderSettings::Integrator::Megakernel;
    return true;
}

bool parse_cli(int argc, char** argv, CliOptions& o)
{
    // Pass 1: the manifest, so explicit options can override it. A .blend
    // (as --manifest or on its own) is exported by Blender first (app/blend.h).
    bool reexport = false;
    for (int i = 1; i < argc; i++)
        reexport = reexport || std::string(argv[i]) == "--reexport";
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        bool as_manifest = a == "--manifest" && i + 1 < argc;
        std::string path = as_manifest ? argv[i + 1] : a;
        bool blend = path.ends_with(".blend") && (as_manifest || (a[0] != '-' && (i == 1 || std::string(argv[i - 1]) != "--manifest")));
        if (!as_manifest && !blend)
            continue;
        if (blend) {
            std::string err;
            if (!blend_to_manifest(path, path, reexport, &err)) {
                std::fprintf(stderr, "%s\n", err.c_str());
                return false;
            }
        }
        o.manifest_path = path;
        if (!apply_manifest(o.manifest_path, o))
            return false;
        if (as_manifest)
            i++;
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
        auto next_f = [&](float& v) {
            const char* s = next();
            if (!s)
                return false;
            v = std::strtof(s, nullptr);
            return true;
        };
        if (a == "--manifest") {
            i++;
        } else if (a == "--reexport" || (a.size() > 6 && a[0] != '-' && a.ends_with(".blend"))) {
            // handled in pass 1
        } else if (a == "--hdri") {
            const char* s = next();
            if (!s) return false;
            o.hdri_path = s;
            o.world_color.reset();
        } else if (a == "--hdri-strength") {
            const char* s = next();
            if (!s) return false;
            o.hdri_strength = std::strtof(s, nullptr);
        } else if (a == "--camera-view") {
            const char* s = next();
            if (!s) return false;
            o.camera_view = s;
            // The view's own depth of field (a multi-view camera's, a stereo eye's focus).
            if (const json::Value& v = o.blend_data["camera"]["views"][o.camera_view];
                v.is_object() && v.has("dof_aperture_size")) {
                o.render.aperture = float(v["dof_aperture_size"].num());
                o.render.focus_distance = float(v["dof_focus_distance"].num(o.render.focus_distance));
                o.render.blades = uint32_t(v["dof_blades"].num(0.0));
                o.render.blade_rotation = float(v["dof_rotation"].num(0.0));
                o.render.aperture_ratio = float(v["dof_ratio"].num(1.0));
            }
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
        } else if (a == "--resolution-percentage") {
            if (!next_u(o.resolution_percentage)) return false;
        } else if (a == "--spp") {
            if (!next_u(o.spp)) return false;
        } else if (a == "--bounces") {
            if (!next_u(o.render.max_bounces)) return false;
        } else if (a == "--volume-bounces") {
            if (!next_u(o.render.max_volume_bounces)) return false;
        } else if (a == "--blur-glossy" || a == "--clamp-direct" || a == "--clamp-indirect") {
            const char* s = next();
            if (!s) return false;
            float v = std::strtof(s, nullptr);
            (a == "--blur-glossy" ? o.render.blur_glossy : a == "--clamp-direct" ? o.render.clamp_direct
                                                                                 : o.render.clamp_indirect) = v;
        } else if (a == "--caustics") {
            // reflective,refractive | reflective | refractive | none
            const char* s = next();
            std::string v = s ? s : "";
            o.render.caustics_reflective = v == "all" || v.find("reflective") != std::string::npos;
            o.render.caustics_refractive = v == "all" || v.find("refractive") != std::string::npos;
            if (!(v == "all" || v == "none" || v.find("reflective") != std::string::npos ||
                  v.find("refractive") != std::string::npos)) {
                std::fprintf(stderr, "--caustics needs all, none, reflective, refractive or reflective,refractive\n");
                return false;
            }
        } else if (a == "--denoiser") {
            const char* s = next();
            if (!s) return false;
            o.denoiser = s;
            if (o.denoiser == "none")
                o.denoiser.clear();
        } else if (a == "--denoise-quality" || a == "--denoise-prefilter" || a == "--denoise-guides") {
            const char* s = next();
            if (!s || !set_denoise_setting(o.denoise, a.substr(10), s)) {
                std::fprintf(stderr, "%s: unknown value %s\n", a.c_str(), s ? s : "(none)");
                return false;
            }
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
            o.light_tree_flag = true;
        } else if (a == "--no-light-tree") {
            o.light_tree_flag = false;
        } else if (a == "--seed") {
            if (!next_u(o.render.seed)) return false;
        } else if (a == "--aperture") {
            if (!next_f(o.render.aperture)) return false;
        } else if (a == "--focus-distance") {
            if (!next_f(o.render.focus_distance)) return false;
        } else if (a == "--blades") {
            if (!next_u(o.render.blades)) return false;
        } else if (a == "--blade-rotation") {
            float deg = 0.0f;
            if (!next_f(deg)) return false;
            o.render.blade_rotation = deg * 0.0174532925f;
        } else if (a == "--aperture-ratio") {
            if (!next_f(o.render.aperture_ratio)) return false;
        } else if (a == "--sampler") {
            const char* s = next();
            if (!s) return false;
            std::string v = s;
            if (v != "sobol" && v != "pcg") {
                std::fprintf(stderr, "--sampler: sobol or pcg\n");
                return false;
            }
            o.render.sobol = v == "sobol";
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
                else if (w == "sample_count") o.render.sample_count_pass = true;
                else if (w == "render_time") o.render.render_time_pass = true;
                else if (w == "vector") o.render.vector_pass = true;
                else if (w == "shadow_catcher") o.render.shadow_catcher_pass = true;
                else if (uint32_t fp = extended_pass_id(w); fp != K_FP_UNUSED) {
                    o.render.fpasses |= 1u << fp;
                    if (fp == K_FP_DN_SPEC || fp == K_FP_DN_RD)
                        mask |= K_PASS_DENOISE;
                }
                else {
                    std::fprintf(stderr,
                                 "--passes: unknown pass '%s' (depth, position, normal, denoise, all, mist, uv, "
                                 "object_index, material_index, emission, environment, ao, render_time, shadow_catcher, vector, denoising_specular_albedo, "
                                 "denoising_roughness, denoising_depth, diffuse_direct, "
                                 "diffuse_indirect, diffuse_color, glossy_*, transmission_*, volume_direct, "
                                 "volume_indirect, sample_count)\n",
                                 w.c_str());
                    return false;
                }
                b = e + 1;
            }
            o.render.passes |= mask;
        } else if (a == "--aovs") {
            // Comma-separated name:value or name:color (the view layer's AOVs, in order).
            const char* s = next();
            if (!s) return false;
            for (const std::string& w : split_list(s)) {
                size_t c = w.rfind(':');
                RenderSettings::Aov aov;
                aov.name = w.substr(0, c);
                aov.color = c == std::string::npos || w.substr(c + 1) != "value";
                o.render.aovs.push_back(aov);
            }
        } else if (a == "--cryptomatte") {
            // Comma-separated: object, material, asset.
            const char* s = next();
            if (!s) return false;
            for (const std::string& w : split_list(s)) {
                if (w == "object") o.render.crypto_types |= K_CRYPTO_OBJECT;
                else if (w == "material") o.render.crypto_types |= K_CRYPTO_MATERIAL;
                else if (w == "asset") o.render.crypto_types |= K_CRYPTO_ASSET;
                else {
                    std::fprintf(stderr, "--cryptomatte: unknown type '%s' (object, material, asset)\n", w.c_str());
                    return false;
                }
            }
            if (o.render.crypto_depth == 0)
                o.render.crypto_depth = 3; // Blender's default levels, 6
        } else if (a == "--cryptomatte-levels") {
            // Blender's levels: (min(16, levels) + 1) / 2 slots per type (Cycles' list_render_passes).
            uint32_t levels = 0;
            if (!next_u(levels)) return false;
            o.render.crypto_depth = (std::min(16u, levels) + 1u) / 2u;
        } else if (a == "--world-lightgroup") {
            const char* s = next();
            if (!s) return false;
            o.world_lightgroup = s;
        } else if (a == "--light-groups") {
            const char* s = next();
            if (!s) return false;
            o.render.light_groups = split_list(s);
        } else if (a == "--mist") {
            // start,depth,falloff (the world's Mist Pass; falloff 1 linear, 2 quadratic, 0.5 inverse quadratic).
            const char* s = next();
            if (!s || std::sscanf(s, "%f,%f,%f", &o.render.mist_start, &o.render.mist_depth, &o.render.mist_falloff) != 3) {
                std::fprintf(stderr, "--mist: expected start,depth,falloff\n");
                return false;
            }
        } else if (a == "--pass-alpha-threshold") {
            const char* s = next();
            if (!s) return false;
            o.render.pass_alpha_threshold = std::strtof(s, nullptr);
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
                std::fprintf(stderr, "--view needs agx, standard or filmic\n");
                return false;
            }
        } else if (a == "--filter") {
            const char* s = next();
            if (!s || !parse_filter(s, o.render.filter)) {
                std::fprintf(stderr, "--filter needs box, gaussian or blackman-harris\n");
                return false;
            }
        } else if (a == "--filter-width") {
            const char* s = next();
            if (!s) return false;
            o.render.filter_width = std::strtof(s, nullptr);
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
        } else if (a == "--bake") {
            const char* s = next();
            if (!s) return false;
            o.bake_file = s;
        } else if (a == "--bake-type") {
            const char* s = next();
            if (!s) return false;
            o.bake_type = s;
        } else if (a == "--bake-object") {
            const char* s = next();
            if (!s) return false;
            o.bake_object = s;
        } else if (a == "--bake-filter") {
            if (!next_u(o.bake_filter)) return false;
        } else if (a == "--bake-size") {
            if (!next_u(o.render.width) || !next_u(o.render.height)) return false;
            o.resolution_percentage = 100;
        } else if (a == "--bake-camera") {
            o.bake_camera = true;
        } else if (a == "--bake-seed") {
            o.bake_seed = true;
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
    o.render.sample_budget = o.spp;
    if (o.samples_total > o.spp) {
        // Cycles (scene/integrator.cpp): the sequence covers every sample of the full render, so
        // subsets merge into it; the threshold shrinks with the subset's share of the noise.
        o.render.sample_budget = o.samples_total;
        const uint32_t subset = std::min(o.render.sample_subset_offset + o.spp, o.samples_total) -
                                std::min(o.render.sample_subset_offset, o.samples_total);
        o.render.adaptive_threshold *= std::sqrt(float(subset) / float(o.samples_total));
    }
    if (!o.bake_file.empty() && !bake_settings(o))
        return false;
    if (o.resolution_percentage != 100) { // Blender's render size: integer W * P / 100
        o.render.width = o.render.width * o.resolution_percentage / 100u;
        o.render.height = o.render.height * o.resolution_percentage / 100u;
    }
    if (o.render.width == 0 || o.render.height == 0 || o.spp == 0) {
        std::fprintf(stderr, "width, height and spp must be positive\n");
        return false;
    }
    if (o.light_tree_flag)
        o.light_tree = *o.light_tree_flag;
    return true;
}

ViewTransform make_view(const CliOptions& o)
{
    ViewTransform v;
    v.exposure = o.exposure;
    v.view = o.view;
    v.working_space = o.working_space;
    if (o.view == View::lut) {
        std::string err;
        if (!v.load_lut(o.view_lut, o.view_lut_lo, o.view_lut_hi, &err)) {
            std::fprintf(stderr, "warning: %s; using AgX\n", err.c_str());
            v.view = View::agx;
        }
    }
    if (v.view == View::agx) {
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
static std::vector<std::pair<std::string, bool>> aov_pairs(const RenderSettings& rs)
{
    std::vector<std::pair<std::string, bool>> out;
    for (const RenderSettings::Aov& a : rs.aovs)
        out.emplace_back(a.name, a.color);
    return out;
}

static bool apply_graph_materials(const CliOptions& o, Scene& scene)
{
    const std::vector<std::pair<std::string, bool>> aov_list = aov_pairs(o.render);
    using MS = CliOptions::MaterialSource;
    if (o.material_source == MS::gltf || o.graphs.materials.empty())
        return true;
    if (o.blend_data.is_null()) // the Blender exporter gives these with the geometry
        apply_graph_geometry(o.graphs, scene);
    GraphImages images;
    images.preload(o.graphs);
    size_t total = 0, used = 0, used_svm = 0, differing = 0;
    std::vector<std::string> fallbacks;
    for (Material& m : scene.materials) {
        auto alias = o.material_graph_of.find(m.name);
        auto it = o.graphs.materials.find(alias != o.material_graph_of.end() ? alias->second : m.name);
        if (it == o.graphs.materials.end())
            continue;
        total++;
        Material gm;
        std::string why, why_svm;
        bool fixed = false, svm = false;
        // Named grids only (a Volume object's, from the blend export): the fixed path has
        // no Density Attribute lookup, compile_svm_material's volume path has.
        const bool named_grids = m.volume_grid < 0 && !m.volume_grids.empty();
        // AOV Output nodes need the shader program (the fixed Principled path has none).
        const bool aov_nodes = !o.render.aovs.empty() && !it->second.aov_outputs.empty();
        if (o.material_source != MS::svm && !named_grids && !aov_nodes)
            fixed = principled_from_graph(it->second, o.graphs.base_dir, scene, images, gm, why);
        if (!fixed && o.material_source != MS::compare) {
            SvmCompileInputs in;
            in.notes = o.load_notes;
            in.base_dir = o.graphs.base_dir;
            in.objects = &o.graphs.objects;
            in.scene_frame = float(o.graphs.scene_time["frame"].num(1.0));
            in.scene_seconds = float(o.graphs.scene_time["seconds"].num(1.0 / 24.0));
            in.view_layer_attributes = &o.graphs.view_layer_attributes;
            in.aovs = &aov_list;
            auto pi = o.graphs.pass_index.find(m.name);
            in.pass_index = pi != o.graphs.pass_index.end() ? pi->second : 0.0f;
            in.grids = &m.volume_grids;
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
        if (svm && std::getenv("PARHELION_DUMP_SVM")) {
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
            t.svm_volume = gm.svm_volume;
            t.svm_volume_ops = gm.svm_volume_ops;
            t.svm_volume_stack = gm.svm_volume_stack;
            t.svm_volume_features = gm.svm_volume_features;
            t.svm_volume_varying = gm.svm_volume_varying;
            t.volume_grid = gm.volume_grid;
            t.volume_cubic = gm.volume_cubic;
            t.volume_sampling = gm.volume_sampling;
            t.transparent_shadow = gm.transparent_shadow;
            t.bump_map_correction = gm.bump_map_correction;
            gm = t;
        }
        gm.name = m.name;
        gm.pass_index = m.pass_index; // Material Index and Cryptomatte (the export's, not the graph's)
        gm.crypto_id = m.crypto_id;
        // Cycles' material settings, whichever path compiled the graph.
        gm.transparent_shadow = it->second.transparent_shadow;
        gm.bump_map_correction = it->second.bump_map_correction;
        gm.volume_cubic = it->second.volume_interpolation == "CUBIC";
        gm.emission_sampling = emission_sampling_mode(it->second.emission_sampling);
        gm.volume_sampling = it->second.volume_sampling == "DISTANCE" ? 1 : it->second.volume_sampling == "EQUIANGULAR" ? 2 : 0;
        if (gm.has_volume) {
            if (gm.volume_grid < 0) // grids come from the manifest's parhelion_volume
                gm.volume_grid = m.volume_grid;
            gm.volume_grids = m.volume_grids;
        }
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
    for (const std::string& f : fallbacks) {
        std::fprintf(stderr, "  %s for %s\n", o.blend_data.is_null() ? "glTF" : "viewport colours", f.c_str());
        if (o.load_notes)
            o.load_notes->push_back("material " + f + " (rendered with its " +
                                    (o.blend_data.is_null() ? "glTF material)" : "viewport colour)"));
    }
    add_svm_tangents(scene);
    return true;
}

// The world's node graph (M5 step 7), when the manifest gives no HDRI or
// world colour: a Background with constant inputs becomes a constant
// environment; any other graph is compiled and evaluated per ray, with a
// baked importance map (scene/pack.h bake_world).
// The direction to a Sky Texture's sun in Blender's axes (Cycles' device_update_background):
// elevation and rotation, through the inverse of the node's Texture Mapping. False: a mapping
// this does not follow (axis remaps, Normal type); the caller samples the map instead.
static bool sky_sun_direction(const ShaderNode& n, float3& d)
{
    // Cycles' SkyTextureNode::simplified_sun_position: elevation into [-pi/2, pi/2], the
    // rotation then mirrored (2 pi - r), as light.cpp's device_update_background reads it.
    const float pi = float(M_PI);
    float lat = std::fmod(float(n.props["sun_elevation"].num(0.2618)), 2.0f * pi);
    float srot = float(n.props["sun_rotation"].num(0.0));
    if (std::fabs(lat) >= pi)
        lat -= std::copysign(2.0f, lat) * pi;
    if (lat >= 0.5f * pi || lat <= -0.5f * pi) {
        lat = std::copysign(pi, lat) - lat;
        srot += pi;
    }
    srot = std::fmod(srot, 2.0f * pi);
    if (srot < 0.0f)
        srot += 2.0f * pi;
    srot = 2.0f * pi - srot;
    const float lon = srot + 0.5f * pi;
    d = float3{std::cos(lat) * std::cos(lon), std::cos(lat) * std::sin(lon), std::sin(lat)};
    const json::Value& tm = n.props["texture_mapping"];
    if (!tm.is_object())
        return true;
    auto vec = [&](const char* k, float dflt) {
        const json::Value& a = tm[k];
        return a.is_array() && a.size() == 3 ? float3{float(a[0].num(dflt)), float(a[1].num(dflt)), float(a[2].num(dflt))}
                                             : float3{dflt, dflt, dflt};
    };
    auto axis = [&](const char* k, const char* dflt) { return tm[k].type() == json::Value::Type::String ? tm[k].str() : std::string(dflt); };
    if (axis("mapping_x", "X") != "X" || axis("mapping_y", "Y") != "Y" || axis("mapping_z", "Z") != "Z")
        return false;
    const std::string type = tm["vector_type"].type() == json::Value::Type::String ? tm["vector_type"].str() : "POINT";
    const float3 r = vec("rotation", 0.0f), s = vec("scale", 1.0f);
    // Euler XYZ: R = Rz Ry Rx.
    auto rot = [](float3 v, float3 e, bool inverse) {
        auto rx = [](float3 v, float a) { return float3{v.x, std::cos(a) * v.y - std::sin(a) * v.z, std::sin(a) * v.y + std::cos(a) * v.z}; };
        auto ry = [](float3 v, float a) { return float3{std::cos(a) * v.x + std::sin(a) * v.z, v.y, -std::sin(a) * v.x + std::cos(a) * v.z}; };
        auto rz = [](float3 v, float a) { return float3{std::cos(a) * v.x - std::sin(a) * v.y, std::sin(a) * v.x + std::cos(a) * v.y, v.z}; };
        return inverse ? rx(ry(rz(v, -e.z), -e.y), -e.x) : rz(ry(rx(v, e.x), e.y), e.z);
    };
    if (type == "POINT" || type == "VECTOR") { // T R S: the inverse direction S^-1 R^-1
        if (s.x == 0.0f || s.y == 0.0f || s.z == 0.0f)
            return false;
        d = rot(d, r, true) / s;
    } else if (type == "TEXTURE") { // (T R S)^-1: its inverse is R S
        d = rot(d * s, r, false);
    } else {
        return false;
    }
    const float len = simd::length(d);
    if (!(len > 0.0f))
        return false;
    d /= len;
    return true;
}

static bool apply_graph_world(const CliOptions& o, Scene& scene)
{
    using MS = CliOptions::MaterialSource;
    if (o.material_source == MS::gltf || o.material_source == MS::compare)
        return true;
    if (const json::Value& cy = o.graphs.world_cycles; cy.is_object()) {
        scene.world_max_bounces = uint32_t(std::clamp(cy["max_bounces"].num(1024.0), 0.0, 65535.0));
        scene.world_cast_shadow = cy["use_shadows"].boolean(true);
        scene.world_caustics = cy["is_caustics_light"].boolean(false);
    }
    // Ray visibility (world.cycles_visibility, Cycles' scene/background.cpp).
    if (const json::Value& vis = o.graphs.world_visibility; vis.is_object()) {
        scene.world_visible_camera = vis["camera"].boolean(true);
        scene.world_excl = (vis["diffuse"].boolean(true) ? 0u : K_EXCL_DIFFUSE) |
                           (vis["glossy"].boolean(true) ? 0u : K_EXCL_GLOSSY) |
                           (vis["transmission"].boolean(true) ? 0u : K_EXCL_TRANSMIT) |
                           (vis["scatter"].boolean(true) ? 0u : K_EXCL_SCATTER);
    }
    if (!o.graphs.world.empty()) {
        // The world's Volume output: a medium every camera path starts in (Cycles' background
        // volume shader), whatever gives the background.
        const ShaderGraph& vg = o.graphs.world.front();
        SvmCompileInputs vin;
        vin.notes = o.load_notes;
        vin.base_dir = o.graphs.base_dir;
        vin.objects = &o.graphs.objects;
        vin.scene_frame = float(o.graphs.scene_time["frame"].num(1.0));
        vin.scene_seconds = float(o.graphs.scene_time["seconds"].num(1.0 / 24.0));
        vin.view_layer_attributes = &o.graphs.view_layer_attributes;
        GraphImages vimages;
        Material vm;
        vm.name = "\x03world volume";
        std::string why;
        if (compile_svm_world_volume(vg, vin, scene, vimages, vm, why)) {
            if (vm.svm_volume_varying)
                add_note(o.load_notes, "world: the volume varies in space; rendered as its value at the origin");
            scene.world_volume = int32_t(scene.materials.size());
            scene.materials.push_back(std::move(vm));
        } else if (!why.empty()) {
            add_note(o.load_notes, "world: volume " + why + " (no world volume)");
        }
    }
    if (o.graphs.world.empty() || !o.hdri_path.empty() || o.world_color)
        return true;
    const ShaderGraph& g = o.graphs.world.front();
    const ShaderNode* out = g.node(g.output);
    const ShaderLink* sl = out ? g.link_to(out->id, "Surface") : nullptr;
    if (!sl)
        return true; // black
    const ShaderNode* bg = g.node(sl->from);
    if (bg && bg->type == "ShaderNodeBackground" && !g.link_to(bg->id, "Color") && !g.link_to(bg->id, "Strength")) {
        const json::Value& c = bg->inputs["Color"];
        float s = float(bg->inputs["Strength"].num(1.0));
        float3 col{float(c[0].num()), float(c[1].num()), float(c[2].num())};
        if (s * std::max({col.x, col.y, col.z}) > 0.0f)
            scene.environment = Environment::constant(col * s);
        return true;
    }
    SvmCompileInputs in;
    in.notes = o.load_notes;
    in.base_dir = o.graphs.base_dir;
    in.objects = &o.graphs.objects;
    in.scene_frame = float(o.graphs.scene_time["frame"].num(1.0));
    in.scene_seconds = float(o.graphs.scene_time["seconds"].num(1.0 / 24.0));
    in.view_layer_attributes = &o.graphs.view_layer_attributes;
    const std::vector<std::pair<std::string, bool>> aov_list = aov_pairs(o.render);
    in.aovs = &aov_list;
    GraphImages images;
    Material wm;
    wm.name = "\x03world";
    std::string why;
    const size_t images_before = scene.images.size();
    if (!compile_svm_material(g, in, scene, images, wm, why, true) || wm.svm.empty()) {
        if (o.material_source == MS::graph) {
            std::fprintf(stderr, "world: %s\n", why.c_str());
            return false;
        }
        std::fprintf(stderr, "world: %s; black instead\n", why.empty() ? "no bytecode" : why.c_str());
        add_note(o.load_notes, "world: " + (why.empty() ? std::string("no bytecode") : why) + " (rendered black)");
        return true;
    }
    scene.world_material = int32_t(scene.materials.size());
    scene.materials.push_back(std::move(wm));
    // Importance map size (Cycles' LightManager::device_update_background): Manual's resolution;
    // Automatic: the largest Environment Texture image, at least 4096 x 2048 with a sky's sun disc
    // (Cycles' fallback when its Sun guiding is not used), else 1024 x 512. Sampling None: the
    // world is not sampled as a light (BSDF rays alone reach it).
    uint32_t mw = 0, mh = 0;
    const json::Value& cy = o.graphs.world_cycles;
    const std::string method = cy.is_object() && cy["sampling_method"].type() == json::Value::Type::String
                                   ? cy["sampling_method"].str()
                                   : std::string("AUTOMATIC");
    scene.world_mis = method != "NONE";
    if (method == "MANUAL") {
        mw = uint32_t(std::clamp(cy["sample_map_resolution"].num(1024.0), 4.0, 16384.0));
        mh = mw / 2u;
    } else {
        for (const ShaderNode& n : g.nodes)
            if (n.type == "ShaderNodeTexEnvironment")
                for (size_t k = images_before; k < scene.images.size(); k++) {
                    mw = std::max(mw, scene.images[k].width);
                    mh = std::max(mh, scene.images[k].height);
                }
    }
    // Sun guiding (Cycles' device_update_background): one Sky Texture with its sun disc on and
    // its Vector from Generated coordinates (or unlinked) is sampled as a cone toward the sun,
    // with a 512 x 256 map beside it; more suns, or a transformed vector, take the map alone at
    // 4096 x 2048.
    int suns = 0;
    bool sun_map = false;
    for (const ShaderNode& n : g.nodes) {
        if (n.type != "ShaderNodeTexSky" ||
            !(n.props["sun_disc"].type() == json::Value::Type::Bool ? n.props["sun_disc"].boolean() : true))
            continue;
        if (const ShaderLink* l = g.link_to(n.id, "Vector")) {
            const ShaderNode* src = g.node(l->from);
            if (!src || src->type != "ShaderNodeTexCoord" || l->from_socket != "Generated") {
                sun_map = true;
                continue;
            }
        }
        float3 d;
        if (!sky_sun_direction(n, d)) {
            sun_map = true;
            continue;
        }
        const float half = 0.5f * float(n.props["sun_size"].num(0.009512));
        scene.world_sun = simd_make_float4(d.x, d.z, -d.y, half); // Blender axes to PARHELION's
        suns++;
        if (method != "MANUAL") {
            mw = std::max(mw, 512u);
            mh = std::max(mh, 256u);
        }
    }
    scene.world_sun_guiding = suns == 1;
    if ((suns > 1 || sun_map) && method != "MANUAL") {
        mw = std::max(mw, 4096u);
        mh = std::max(mh, 2048u);
    }
    if (mw == 0 || mh == 0) {
        mw = 1024;
        mh = 512;
    }
    scene.environment.width = mw;
    scene.environment.height = mh;
    scene.environment.pixels.assign(size_t(mw) * mh, float3{0, 0, 0});
    std::fprintf(stderr, "world: node graph as bytecode\n");
    return true;
}

// Light objects from the manifest (M5 step 8): Blender's light settings,
// as Cycles reads them, replace the glTF lights (which have no size).
// Strength: point and spot lights store intensity (W/sr), suns irradiance,
// area lights radiance; kernel/lights.h divides point and spot lights by
// their disk area pi r^2 (Normalize off: Cycles' invarea = 1, undone here).
static bool apply_graph_lights(const CliOptions& o, Scene& scene)
{
    using MS = CliOptions::MaterialSource;
    const json::Value& objs = o.graphs.light_objects;
    if (o.material_source == MS::gltf || o.material_source == MS::compare || !objs.is_array())
        return true;
    // Blender axes to PARHELION (glTF) axes: (x, y, z) -> (x, z, -y).
    simd_float4x4 C = simd_matrix(simd_make_float4(1, 0, 0, 0), simd_make_float4(0, 0, -1, 0),
                                  simd_make_float4(0, 1, 0, 0), simd_make_float4(0, 0, 0, 1));
    std::vector<Light> lights;
    for (size_t i = 0; i < objs.size(); i++) {
        const json::Value& r = objs[i];
        const std::string name = r["name"].str();
        const std::string type = r["type"].str();
        auto unsupported = [&](const char* what) {
            std::fprintf(stderr, "light '%s': %s not supported, ignored\n", name.c_str(), what);
            add_note(o.load_notes, "light " + name + ": " + what + " not supported, ignored");
        };
        const json::Value& mw = r["matrix_world"];
        if (!mw.is_array() || mw.size() != 16) {
            std::fprintf(stderr, "light '%s': no matrix_world\n", name.c_str());
            return false;
        }
        simd_float4x4 mb;
        for (int rr = 0; rr < 4; rr++)
            for (int c = 0; c < 4; c++)
                mb.columns[c][rr] = float(mw[size_t(rr * 4 + c)].num());
        // The frame for the graph's Object and Normal coordinates converts
        // local axes too (as glTF meshes do; the kernel maps back with
        // to_blender); the light's own axes are Blender's local ones.
        simd_float4x4 a = simd_mul(C, mb);
        simd_float4x4 m = simd_mul(a, simd_inverse(C));
        float3 X = simd_make_float3(a.columns[0]), Y = simd_make_float3(a.columns[1]), Z = simd_make_float3(a.columns[2]);
        if (r["is_portal"].boolean(false)) {
            // A light portal (Cycles' Light::copy_to_kernel, is_portal): an area light's shape
            // that guides world sampling (kernel world_light_sample), facing -Z.
            if (type != "AREA") {
                unsupported(("portal of type " + type).c_str());
                continue;
            }
            const std::string shape = r["shape"].str();
            const float size = float(r["size"].num(1.0));
            const bool two = shape == "RECTANGLE" || shape == "ELLIPSE";
            Portal pt;
            pt.centre = simd_make_float3(a.columns[3]);
            pt.extent_u = X * size;
            pt.extent_v = Y * (two ? float(r["size_y"].num(size)) : size);
            pt.dir = simd::length(Z) > 0.0f ? -simd::normalize(Z) : float3{0, 0, 0};
            pt.ellipse = shape == "DISK" || shape == "ELLIPSE";
            scene.portals.push_back(pt);
            continue;
        }
        const json::Value& col = r["color"];
        float3 tint{1, 1, 1};
        if (r["use_temperature"].boolean(false)) {
            const json::Value& tc = r["temperature_color"];
            if (tc.is_array() && tc.size() == 3)
                tint = float3{float(tc[0].num(1)), float(tc[1].num(1)), float(tc[2].num(1))};
            else
                unsupported("temperature (re-export the scene)");
        }
        float3 P = tint * float3{float(col[0].num(1)), float(col[1].num(1)), float(col[2].num(1))} *
                   float(r["energy"].num(10.0) * std::exp2(r["exposure"].num(0.0)));
        bool normalize = r["normalize"].boolean(true);
        Light lt;
        lt.from_manifest = true;
        lt.xform = m;
        lt.position = simd_make_float3(m.columns[3]);
        lt.direction = simd::normalize(-Z);
        lt.camera = r["visible_camera"].boolean(true);
        lt.mis = r["use_mis"].boolean(true);
        lt.shadow = r["use_shadow"].boolean(true);
        lt.caustics = r["is_caustics_light"].boolean(false);
        // Cycles' light_object_visibility_flags (scene/light.cpp).
        lt.excl = (r["visible_diffuse"].boolean(true) ? 0u : K_EXCL_DIFFUSE) |
                  (r["visible_glossy"].boolean(true) ? 0u : K_EXCL_GLOSSY) |
                  (r["visible_transmission"].boolean(true) ? 0u : K_EXCL_TRANSMIT) |
                  (r["visible_volume_scatter"].boolean(true) ? 0u : K_EXCL_SCATTER);
        lt.max_bounces = uint32_t(std::clamp(r["max_bounces"].num(1024.0), 0.0, 65535.0));
        lt.lightgroup = r["lightgroup"].str();
        // Light and shadow linking (blender/parhelion/light_linking.py): the light's memberships.
        if (const json::Value& ll = r["light_linking"]; ll.is_array() && ll.size() == 6) {
            lt.light_membership = uint64_t(ll[2].num(4294967295.0)) | (uint64_t(ll[3].num(4294967295.0)) << 32);
            lt.shadow_membership = uint64_t(ll[4].num(4294967295.0)) | (uint64_t(ll[5].num(4294967295.0)) << 32);
        }
        const float pi = float(M_PI);
        if (type == "POINT" || type == "SPOT") {
            lt.type = type == "POINT" ? Light::Type::point : Light::Type::spot;
            lt.radius = std::max(float(r["radius"].num(0.0)), 0.0f);
            lt.sphere = !r["use_soft_falloff"].boolean(true);
            lt.intensity = P / (4.0f * pi);
            if (!normalize && lt.radius > 0.0f)
                lt.intensity *= pi * lt.radius * lt.radius;
            if (lt.type == Light::Type::spot) {
                // use_square is a viewport-only setting Cycles does not read.
                float half = 0.5f * float(r["spot_size"].num(M_PI / 4));
                float ch = std::cos(half);
                lt.spot_cos_outer = ch;
                // Object scale shapes the cone (Cycles scene/light.cpp:180-195).
                float u2 = simd::length_squared(X), v2 = simd::length_squared(Y), w2 = simd::length_squared(Z);
                if (w2 > 0.0f && u2 > 0.0f && v2 > 0.0f) {
                    float s2 = std::max(u2, v2), t = std::tan(half);
                    if (std::abs(u2 - v2) > 1e-4f * s2) { // an elliptical cone: each axis its own scale
                        lt.spot_k = w2 / u2;
                        lt.spot_k_y = w2 / v2;
                        lt.spot_axis_x = simd::normalize(X);
                        lt.spot_cos_spread = 1.0f / std::sqrt(1.0f + t * t * s2 / w2);
                    } else if (std::abs(w2 - s2) > 1e-6f * s2) {
                        lt.spot_k = w2 / s2;
                        lt.spot_cos_spread = 1.0f / std::sqrt(1.0f + t * t * s2 / w2);
                    }
                }
                lt.spot_smooth = (1.0f - ch) * float(r["spot_blend"].num(0.15));
            }
        } else if (type == "SUN") {
            lt.type = Light::Type::sun;
            lt.half_angle = 0.5f * std::max(float(r["angle"].num(0.0)), 0.0f);
            lt.intensity = P;
        } else if (type == "AREA") {
            lt.type = Light::Type::area;
            const std::string shape = r["shape"].str();
            float size = float(r["size"].num(1.0));
            bool two = shape == "RECTANGLE" || shape == "ELLIPSE";
            lt.ellipse = shape == "DISK" || shape == "ELLIPSE";
            lt.axis_u = simd::normalize(X);
            lt.axis_v = simd::normalize(Y);
            lt.size_u = size * simd::length(X);
            lt.size_v = (two ? float(r["size_y"].num(size)) : size) * simd::length(Y);
            lt.spread = float(r["spread"].num(M_PI));
            float area = lt.size_u * lt.size_v * (lt.ellipse ? 0.25f * pi : 1.0f);
            lt.intensity = P / (pi * (normalize && area > 0.0f ? area : 1.0f));
        } else {
            unsupported(("type " + type).c_str());
            continue;
        }
        // Node graph: a constant Emission folds into the strength (Cycles
        // multiplies the light's strength by the shader's emission).
        auto gi = o.graphs.lights.find(r["data"].str());
        if (r["use_nodes"].boolean(false) && gi != o.graphs.lights.end()) {
            const ShaderGraph& g = gi->second;
            const ShaderNode* out = g.node(g.output);
            const ShaderLink* sl = out ? g.link_to(out->id, "Surface") : nullptr;
            const ShaderNode* em = sl ? g.node(sl->from) : nullptr;
            if (!sl) {
                lt.intensity = float3{0, 0, 0};
            } else if (em && em->type == "ShaderNodeEmission" && !g.link_to(em->id, "Color") &&
                       !g.link_to(em->id, "Strength")) {
                const json::Value& c = em->inputs["Color"];
                lt.intensity *= float3{float(c[0].num()), float(c[1].num()), float(c[2].num())} *
                                float(em->inputs["Strength"].num(1.0));
            } else {
                SvmCompileInputs in;
                in.notes = o.load_notes;
                in.base_dir = o.graphs.base_dir;
                in.objects = &o.graphs.objects;
                in.scene_frame = float(o.graphs.scene_time["frame"].num(1.0));
                in.scene_seconds = float(o.graphs.scene_time["seconds"].num(1.0 / 24.0));
                in.view_layer_attributes = &o.graphs.view_layer_attributes;
                GraphImages images;
                Material lm;
                lm.name = "\x04light:" + name;
                std::string why;
                if (!compile_svm_material(g, in, scene, images, lm, why) || lm.svm.empty()) {
                    std::fprintf(stderr, "light '%s': %s\n", name.c_str(), why.empty() ? "no bytecode" : why.c_str());
                    add_note(o.load_notes, "light " + name + ": " + (why.empty() ? std::string("no bytecode") : why) +
                                               " (node tree ignored)");
                    if (o.material_source == MS::graph || o.material_source == MS::svm)
                        return false;
                } else {
                    lt.material = int32_t(scene.materials.size());
                    scene.materials.push_back(std::move(lm));
                }
            }
        }
        // Cycles' Light::has_contribution: no strength, a zero-size area light or a constant
        // black emission contributes nothing and is left out (no light samples wasted on it).
        const bool zero = [](float3 v) { return v.x == 0.0f && v.y == 0.0f && v.z == 0.0f; }(P) ||
                          (lt.type == Light::Type::area && !(lt.size_u * lt.size_v > 0.0f)) ||
                          (lt.material < 0 && lt.intensity.x == 0.0f && lt.intensity.y == 0.0f && lt.intensity.z == 0.0f);
        if (zero)
            continue;
        lights.push_back(lt);
    }
    scene.lights = std::move(lights);
    std::fprintf(stderr, "lights: %zu from the manifest\n", scene.lights.size());
    return true;
}

// Baking: the texels (--bake) and the target, the first instance of the object (Cycles bakes one
// object, the first whose real object is the target); for the Shadow bake a shadow catcher.
static bool load_bake(const CliOptions& o, Scene& scene)
{
    const size_t n = size_t(o.render.width) * o.render.height;
    std::ifstream in(o.bake_file, std::ios::binary);
    std::vector<float> raw(n * 8);
    if (!in || !in.read(reinterpret_cast<char*>(raw.data()), std::streamsize(raw.size() * sizeof(float))) ||
        in.peek() != std::char_traits<char>::eof()) {
        std::fprintf(stderr, "%s: not %ux%u bake texels (8 float32 each)\n", o.bake_file.c_str(), o.render.width,
                     o.render.height);
        return false;
    }
    for (size_t i = 0; i < scene.instances.size(); i++)
        if (scene.instances[i].name == o.bake_object) {
            scene.bake_target = int32_t(i);
            break;
        }
    if (scene.bake_target < 0) {
        std::fprintf(stderr, "bake: no object '%s' in the scene (hidden from renders?)\n", o.bake_object.c_str());
        return false;
    }
    Instance& target = scene.instances[size_t(scene.bake_target)];
    if (const Mesh& m = scene.meshes[target.mesh]; m.is_curves() || m.is_points()) {
        std::fprintf(stderr, "bake: '%s' is not a mesh\n", o.bake_object.c_str());
        return false;
    }
    if ((o.render.bake & K_BAKE_TYPE_MASK) == K_BAKE_SHADOW) // Cycles marks it a catcher for the bake
        target.visibility |= K_VIS_CATCHER;
    const uint32_t tris = uint32_t(scene.meshes[target.mesh].tri_material.size());
    scene.bake_px.resize(n * 2);
    for (size_t i = 0; i < n; i++) {
        const float* t = &raw[i * 8];
        int32_t prim;
        std::memcpy(&prim, &t[2], 4);
        if (prim >= int32_t(tris)) {
            std::fprintf(stderr, "bake: texel %zu is on triangle %d of %u: the exported mesh is not Blender's\n", i,
                         prim, tris);
            return false;
        }
        scene.bake_px[i * 2] = float4{t[0], t[1], t[2], t[3]};
        scene.bake_px[i * 2 + 1] = float4{t[4], t[5], t[6], t[7]};
    }
    return true;
}

bool load_cli_scene(const CliOptions& o, Scene& scene)
{
    scene.working_space = o.working_space;
    if (!o.blend_data.is_null()) {
        using MS = CliOptions::MaterialSource;
        if (o.material_source == MS::gltf || o.material_source == MS::compare) {
            std::fprintf(stderr, "--materials gltf and compare need a glTF scene (PARHELION_BLEND_EXPORT=gltf)\n");
            return false;
        }
        std::string err;
        std::vector<std::string> warnings;
        if (!load_blend_data(o.blend_data, o.blend_data_dir, scene, &err, &warnings, o.blend_mesh_cache,
                             o.camera_view, o.render.width, o.render.height)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return false;
        }
        for (const std::string& w : warnings)
            std::fprintf(stderr, "warning: %s\n", w.c_str());
        size_t verts = 0, tris = 0;
        for (const Mesh& m : scene.meshes) {
            verts += m.positions.size();
            tris += m.tri_material.size();
        }
        std::fprintf(stderr, "blend data: %zu meshes (%zu vertices, %zu triangles), %zu instances\n",
                     scene.meshes.size(), verts, tris, scene.instances.size());
    } else if (o.scene_path.empty()) {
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
            if (v.emission_sampling) m.emission_sampling = emission_sampling_mode(*v.emission_sampling);
            if (v.volume) {
                const CliOptions::MaterialInputs::Volume& vol = *v.volume;
                m.has_volume = true;
                m.volume_only = vol.only;
                m.volume_color = vol.color;
                m.volume_density = vol.density;
                m.volume_absorption_color = vol.absorption_color;
                m.volume_anisotropy = vol.anisotropy;
                m.volume_emission = vol.emission;
                auto load_grid = [&](const std::string& path, const uint32_t dims[3], const float w2i[16]) {
                    Grid g;
                    for (int k = 0; k < 3; k++)
                        g.dims[k] = dims[k];
                    for (int r = 0; r < 4; r++)
                        for (int c = 0; c < 4; c++)
                            g.world_to_index.columns[c][r] = w2i[r * 4 + c];
                    g.values.resize(size_t(g.dims[0]) * g.dims[1] * g.dims[2]);
                    std::ifstream gf(path, std::ios::binary);
                    if (!gf.read(reinterpret_cast<char*>(g.values.data()), std::streamsize(g.values.size() * 4))) {
                        std::fprintf(stderr, "cannot read volume grid %s\n", path.c_str());
                        return -1;
                    }
                    scene.grids.push_back(std::move(g));
                    return int32_t(scene.grids.size() - 1);
                };
                if (!vol.grid_path.empty()) {
                    m.volume_grid = load_grid(vol.grid_path, vol.grid_dims, vol.world_to_index);
                    if (m.volume_grid < 0)
                        return false;
                }
                for (const auto& ng : vol.grids) {
                    int32_t gi = load_grid(ng.path, ng.dims, ng.world_to_index);
                    if (gi < 0)
                        return false;
                    m.volume_grids[ng.name] = gi;
                }
                // The single grid of the older layout is the density grid
                // (Principled Volume's default Density Attribute).
                if (m.volume_grid >= 0)
                    m.volume_grids.try_emplace("density", m.volume_grid);
            }
        }
    }
    apply_object_settings(o.graphs, scene);
    if (!apply_graph_materials(o, scene))
        return false;
    if (!apply_graph_lights(o, scene))
        return false;
    // Light linking: a medium receives light as the default set here (Cycles: as its object).
    for (const Instance& in : scene.instances) {
        if (in.receiver_set == 0 || in.mesh >= scene.meshes.size())
            continue;
        for (uint32_t mi : scene.meshes[in.mesh].tri_material)
            if (mi < scene.materials.size() && scene.materials[mi].has_volume) {
                add_note(o.load_notes, "object " + in.name +
                                           ": its volume is lit as if not light linked (light linking applies to its surface)");
                break;
            }
    }
    if (!apply_graph_world(o, scene))
        return false;
    if (int n = apply_texture_limit(scene, o.texture_limit, o.texture_resolution); n > 0)
        std::fprintf(stderr, "texture limit: %d image(s) scaled down\n", n);
    if (o.closure_list)
        for (Material& m : scene.materials)
            m.closure_list = true;
    // True displacement (Displacement Only, Displacement and Bump), once
    // the materials are compiled.
    std::vector<std::string> displace_notes;
    displace_meshes(scene, &displace_notes);
    for (const std::string& n : displace_notes) {
        std::fprintf(stderr, "warning: %s\n", n.c_str());
        if (o.load_notes)
            o.load_notes->push_back(n);
    }
    scene.light_groups = o.render.light_groups; // pack_scene's light group indices
    scene.world_lightgroup = o.world_lightgroup;
    if (!o.bake_file.empty() && !load_bake(o, scene))
        return false;
    return true;
}

uint32_t alpha_passes(const CliOptions& o, const Scene& scene)
{
    bool holdout = false, catcher = false;
    for (const Instance& in : scene.instances) {
        holdout = holdout || in.holdout;
        catcher = catcher || (in.visibility & K_VIS_CATCHER) != 0u;
    }
    for (const Material& m : scene.materials)
        holdout = holdout || m.svm_holdout;
    // Shadow catchers: their sums, and the composite's alpha (compose_shadow_catcher).
    if (catcher && o.render.integrator == RenderSettings::Integrator::Wavefront)
        std::fprintf(stderr, "note: shadow catchers render with the single-kernel integrator (the wavefront one "
                             "has no path split)\n");
    return (o.render.film_transparent || holdout || catcher ? K_PASS_ALPHA : 0u) | (catcher ? K_PASS_CATCHER : 0u);
}

} // namespace parhelion
