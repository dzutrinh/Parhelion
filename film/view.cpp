#include "film/view.h"

#include "kernel/display.h"

#include <simd/simd.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace parhelion {

namespace fs = std::filesystem;

static std::string find_blender_lut()
{
    std::error_code ec;
    std::vector<fs::path> found;
    for (const auto& app : fs::directory_iterator("/Applications", ec)) {
        std::string name = app.path().filename().string();
        if (name.rfind("Blender", 0) != 0 || app.path().extension() != ".app")
            continue;
        fs::path res = app.path() / "Contents" / "Resources";
        for (const auto& ver : fs::directory_iterator(res, ec)) {
            fs::path lut = ver.path() / "datafiles" / "colormanagement" / "luts" / "AgX_Base_sRGB.cube";
            if (fs::exists(lut, ec))
                found.push_back(lut);
        }
    }
    if (found.empty())
        return {};
    std::sort(found.begin(), found.end()); // version folders sort as "5.2" > "4.5"
    return found.back().string();
}

bool ViewTransform::load_agx(const std::string& path, std::string* error)
{
    std::string p = path;
    if (p.empty())
        if (const char* env = std::getenv("PARHELION_AGX_LUT"))
            p = env;
    if (p.empty())
        p = find_blender_lut();
    if (p.empty()) {
        if (error)
            *error = "AgX LUT not found (install Blender, or set PARHELION_AGX_LUT to AgX_Base_sRGB.cube)";
        return false;
    }
    return read_cube(p, error);
}

bool ViewTransform::load_lut(const std::string& p, float lo, float hi, std::string* error)
{
    lut_lo = lo;
    lut_hi = hi;
    return read_cube(p, error);
}

bool ViewTransform::read_cube(const std::string& p, std::string* error)
{
    std::ifstream f(p);
    if (!f) {
        if (error)
            *error = "cannot open " + p;
        return false;
    }
    uint32_t n = 0;
    std::vector<kernel::float4> data;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#')
            continue;
        std::istringstream is(line);
        if (line.rfind("LUT_3D_SIZE", 0) == 0) {
            std::string key;
            is >> key >> n;
            data.reserve(size_t(n) * n * n);
            continue;
        }
        if (!std::isdigit(static_cast<unsigned char>(line[0])) && line[0] != '-' && line[0] != '.')
            continue; // TITLE, DOMAIN_MIN, DOMAIN_MAX (all [0, 1] here)
        float r, g, b;
        if (is >> r >> g >> b)
            data.push_back(kernel::float4{r, g, b, 0.0f});
    }
    if (n < 2 || data.size() != size_t(n) * n * n) {
        if (error)
            *error = p + ": not a 3D .cube LUT";
        return false;
    }
    lut = std::move(data);
    lut_size = n;
    lut_path = p;
    return true;
}

kernel::DisplayParams ViewTransform::params(uint32_t width, uint32_t height) const
{
    kernel::DisplayParams dp{};
    dp.width = width;
    dp.height = height;
    dp.exposure = exposure;
    dp.view = view == View::filmic ? K_VIEW_FILMIC
              : !lut_size         ? K_VIEW_STANDARD
              : view == View::agx ? K_VIEW_AGX
              : view == View::lut ? K_VIEW_LUT
                                  : K_VIEW_STANDARD;
    dp.lut_lo = lut_lo;
    dp.lut_hi = lut_hi;
    dp.lut_size = lut_size;
    dp.edr = edr ? 1u : 0u;

    // Linear Rec.709 -> XYZ D65 (inverse of Blender's XYZ -> Rec.709 matrix)
    // -> linear FilmLight E-Gamut (Blender's XYZ -> E-Gamut matrix).
    simd_float3x3 xyz_to_709 = simd_matrix_from_rows(simd_make_float3(3.2409699f, -1.5373832f, -0.4986108f),
                                                     simd_make_float3(-0.9692436f, 1.8759675f, 0.0415551f),
                                                     simd_make_float3(0.0556301f, -0.2039770f, 1.0569715f));
    simd_float3x3 xyz_to_e = simd_matrix_from_rows(simd_make_float3(1.5250528f, -0.3159135f, -0.1226583f),
                                                   simd_make_float3(-0.5091526f, 1.3333274f, 0.1382844f),
                                                   simd_make_float3(0.0957153f, 0.0508974f, 0.7879558f));
    // The working space to Rec.709 first (the inverse of its rec709_to_rgb).
    float w2r[3][3];
    mat3_inverse(working_space_matrices(working_space).rec709_to_rgb, w2r);
    simd_float3x3 ws_to_709 = simd_matrix_from_rows(simd_make_float3(w2r[0][0], w2r[0][1], w2r[0][2]),
                                                    simd_make_float3(w2r[1][0], w2r[1][1], w2r[1][2]),
                                                    simd_make_float3(w2r[2][0], w2r[2][1], w2r[2][2]));
    simd_float3x3 m = simd_mul(simd_mul(xyz_to_e, simd_inverse(xyz_to_709)), ws_to_709);
    if (dp.view != K_VIEW_AGX && working_space != WorkingSpace::Rec709) {
        m = ws_to_709; // the other views take Rec.709 (K_DISPLAY_IN_MATRIX)
        dp.edr |= K_DISPLAY_IN_MATRIX;
    }
    for (int r = 0; r < 3; r++)
        dp.agx_in[r] = kernel::float4{m.columns[0][r], m.columns[1][r], m.columns[2][r], 0.0f};
    return dp;
}

std::vector<kernel::float3> ViewTransform::apply(const std::vector<kernel::float3>& rgb, uint32_t width,
                                                 uint32_t height) const
{
    kernel::DisplayParams dp = params(width, height);
    dp.edr &= ~1u;
    std::vector<kernel::float3> out(rgb.size());
    for (size_t i = 0; i < rgb.size(); i++)
        out[i] = kernel::view_transform(dp, lut.data(), rgb[i]);
    return out;
}

bool parse_view(const std::string& s, View& v)
{
    if (s == "standard")
        v = View::standard;
    else if (s == "agx")
        v = View::agx;
    else if (s == "filmic")
        v = View::filmic;
    else
        return false;
    return true;
}

} // namespace parhelion
