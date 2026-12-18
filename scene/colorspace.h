#pragma once
// The working colour space: Blender's file working space (bpy.data.colorspace.working_space),
// which is Cycles' scene linear. Node colours, float images and the render are in it; Cycles
// converts XYZ (sky, wavelength, dispersion, thin film) and Rec.709 (blackbody, sRGB and
// Rec.709 images) into it. The matrices are Blender 5.3's OCIO config's (Linear CIE-XYZ D65
// and Linear Rec.709 to each space), as Cycles reads them from it.

#include <cstdint>
#include <string>

namespace parhelion {

enum class WorkingSpace : uint32_t { Rec709 = 0, Rec2020 = 1, ACEScg = 2 };

struct WorkingSpaceMatrices {
    float xyz_to_rgb[3][3];
    float rec709_to_rgb[3][3];
    float rgb_to_y[3];
};

inline const WorkingSpaceMatrices& working_space_matrices(WorkingSpace ws)
{
    static const WorkingSpaceMatrices k[3] = {
        {{{3.2409698963165283f, -1.5373831987380981f, -0.49861079454421997f},
          {-0.969243586063385f, 1.8759675025939941f, 0.041555099189281464f},
          {0.05563009902834892f, -0.20397700369358063f, 1.056971549987793f}},
         {{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}},
         {0.21263899f, 0.71516865f, 0.07219229f}},
        {{{1.7166512f, -0.3556708f, -0.2533663f}, {-0.6666844f, 1.6164812f, 0.0157685f}, {0.0176399f, -0.0427706f, 0.9421031f}},
         {{0.6274039f, 0.32928306f, 0.043313064f},
          {0.06909725f, 0.91954035f, 0.011362221f},
          {0.016391458f, 0.08801335f, 0.89559525f}},
         {0.26270023f, 0.6779981f, 0.05930176f}},
        {{{1.6605853f, -0.31529555f, -0.24150933f},
          {-0.65992606f, 1.6083915f, 0.017298594f},
          {0.009002569f, -0.003566876f, 0.9136433f}},
         {{0.6130974f, 0.33952317f, 0.047379464f},
          {0.07019371f, 0.9163539f, 0.013452359f},
          {0.020615593f, 0.109569795f, 0.86981463f}},
         {0.26767218f, 0.67433995f, 0.05798783f}},
    };
    return k[uint32_t(ws) < 3u ? uint32_t(ws) : 0u];
}

// Blender's name ("Linear Rec.709", "Linear Rec.2020", "ACEScg"); false for others.
inline bool working_space_from_name(const std::string& n, WorkingSpace& ws)
{
    if (n == "Linear Rec.709")
        ws = WorkingSpace::Rec709;
    else if (n == "Linear Rec.2020")
        ws = WorkingSpace::Rec2020;
    else if (n == "ACEScg")
        ws = WorkingSpace::ACEScg;
    else
        return false;
    return true;
}

inline void mat3_mul(const float m[3][3], const float v[3], float out[3])
{
    for (int i = 0; i < 3; i++)
        out[i] = m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2];
}

// Inverse of a 3x3 matrix (double precision).
inline void mat3_inverse(const float m[3][3], float out[3][3])
{
    const double a = m[0][0], b = m[0][1], c = m[0][2], d = m[1][0], e = m[1][1], f = m[1][2], g = m[2][0],
                 h = m[2][1], i = m[2][2];
    const double det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    const double r[3][3] = {{e * i - f * h, c * h - b * i, b * f - c * e},
                            {f * g - d * i, a * i - c * g, c * d - a * f},
                            {d * h - e * g, b * g - a * h, a * e - b * d}};
    for (int y = 0; y < 3; y++)
        for (int x = 0; x < 3; x++)
            out[y][x] = float(r[y][x] / det);
}

} // namespace parhelion
