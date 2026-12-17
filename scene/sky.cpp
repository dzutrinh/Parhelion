// Sky Texture host precompute (M5 sky step); PARHELION's own.
//
// Hosek-Wilkie: L. Hosek, A. Wilkie, "An Analytic Model for Full Spectral
// Sky-Dome Radiance" (SIGGRAPH 2012), XYZ version: the parameter sets blend
// the fitted datasets (scene/sky_hosek_data.inc, BSD-3-Clause) with a
// quintic Bernstein in the cube root of the solar elevation, linearly in
// ground albedo and turbidity, as the authors' sample code that Blender
// ships (intern/sky); the sun angles as Cycles' sky_texture_precompute_hosek.
//
// Preetham: A. J. Preetham, P. Shirley, B. Smits, "A Practical Analytic
// Model for Daylight" (SIGGRAPH 1999), Appendix A: zenith luminance and
// chromaticity, and the Perez distribution coefficients, as functions of
// turbidity.
//
// Single Scattering: T. Nishita, T. Sirai, K. Tadamura, E. Nakamae,
// "Display of the Earth Taking into Account Atmospheric Scattering"
// (SIGGRAPH 1993): sunlight scattered once by air (Rayleigh) and aerosols
// (Mie) along the view ray, attenuated on the way in and out, in 21
// wavelengths from 380 to 780 nm, then CIE 1931 XYZ. Layer profiles,
// coefficients, step counts and the LUT layout were measured on Cycles 5.3
// renders (docs/PLAN.md): Rayleigh 8 km and Mie 1.2 km scale heights, ozone
// a 10-25-40 km tent, Cornette-Shanks Mie phase g = 0.76, 32 view steps, a
// 6360 km Earth in a 6420 km atmosphere, Planck 5778 K sunlight. The ozone
// absorption spectrum is a fit to those renders.

#include "scene/sky.h"

#include <algorithm>
#include <cmath>
#include <thread>

namespace parhelion {

namespace {

constexpr double kPi = 3.14159265358979323846;

#include "scene/sky_hosek_data.inc"

// One Hosek-Wilkie coefficient (element k of rows `stride` wide; stride 9 for
// the parameter sets, 1 for the radiance): the elevation blend of the
// dataset's six control points at both albedos and the two bracketing
// turbidities (ArHosekSkyModel_CookConfiguration and _CookRadianceConfiguration).
double hosek_cook(const double* dataset, int stride, int k, double turbidity, double albedo, double elevation)
{
    int t = int(turbidity);
    double tr = turbidity - double(t);
    double s = std::pow(elevation / (kPi / 2.0), 1.0 / 3.0), u = 1.0 - s;
    const double b[6] = {std::pow(u, 5.0),
                         5.0 * std::pow(u, 4.0) * s,
                         10.0 * std::pow(u, 3.0) * std::pow(s, 2.0),
                         10.0 * std::pow(u, 2.0) * std::pow(s, 3.0),
                         5.0 * u * std::pow(s, 4.0),
                         std::pow(s, 5.0)};
    auto blend = [&](int turb, int alb) {
        const double* m = dataset + stride * 6 * (10 * alb + turb - 1);
        double r = 0.0;
        for (int j = 0; j < 6; j++)
            r += b[j] * m[k + stride * j];
        return r;
    };
    double res = (1.0 - albedo) * (1.0 - tr) * blend(t, 0) + albedo * (1.0 - tr) * blend(t, 1);
    if (t == 10)
        return res;
    return res + (1.0 - albedo) * tr * blend(t + 1, 0) + albedo * tr * blend(t + 1, 1);
}

double perez(const double c[5], double theta, double gamma)
{
    return (1.0 + c[0] * std::exp(c[1] / std::cos(theta))) *
           (1.0 + c[2] * std::exp(c[3] * gamma) + c[4] * std::cos(gamma) * std::cos(gamma));
}

// ---- atmosphere

constexpr int kWavelengths = 21; // 380..780 nm, 20 nm apart
constexpr double kEarthRadius = 6360e3, kAtmosphereRadius = 6420e3;
constexpr double kRayleighHeight = 8e3, kMieHeight = 1.2e3;
constexpr double kMieScattering = 2e-5, kMieExtinction = 1.11 * 2e-5, kMieG = 0.76;
constexpr int kViewSteps = 32;
constexpr int kLightNodes = 32; // Gauss-Legendre on the sun ray

// CIE 1931 2-degree colour-matching functions at 380..780 nm in 20 nm steps.
constexpr double kCmf[kWavelengths][3] = {
    {0.001368, 0.000039, 0.006450}, {0.014310, 0.000396, 0.067850}, {0.134380, 0.004000, 0.645600},
    {0.348280, 0.023000, 1.747060}, {0.290800, 0.060000, 1.669200}, {0.095640, 0.139020, 0.812950},
    {0.004900, 0.323000, 0.272000}, {0.063270, 0.710000, 0.078250}, {0.290400, 0.954000, 0.020300},
    {0.594500, 0.995000, 0.003900}, {0.916300, 0.870000, 0.001650}, {1.062200, 0.631000, 0.000800},
    {0.854450, 0.381000, 0.000190}, {0.447900, 0.175000, 0.000020}, {0.164900, 0.061000, 0.0},
    {0.046770, 0.017000, 0.0},      {0.011359, 0.004102, 0.0},      {0.002899, 0.001047, 0.0},
    {0.000690, 0.000249, 0.0},      {0.000166, 0.000060, 0.0},      {0.000042, 0.000015, 0.0}};

// Ozone absorption per metre at unit density, fitted to Cycles renders.
constexpr double kOzone[kWavelengths] = {4.2713e-11, 4.6982e-10, 5.1444e-09, 4.6255e-08, 2.2427e-07, 5.4459e-07,
                                         4.3577e-07, 1.0619e-06, 1.6362e-06, 2.2172e-06, 2.5905e-06, 2.5722e-06,
                                         2.1664e-06, 1.8209e-06, 2.1247e-06, 9.8092e-10, 1e-12,      1e-12,
                                         1e-12,      1e-12,      1e-12};

struct Spectra {
    double rayleigh[kWavelengths]; // per metre at sea level
    double sun_sky[kWavelengths];  // irradiance scattered into the sky
    double sun_disc[kWavelengths]; // irradiance seen in the disc
};

// Planck 5778 K seen from 1 AU, W / m^2 / nm.
double planck_irradiance(double lambda_m)
{
    constexpr double h = 6.62607015e-34, c = 299792458.0, k = 1.380649e-23;
    constexpr double ratio = 6.957e8 / 1.495978707e11; // solar radius / AU
    double b = 2.0 * h * c * c / std::pow(lambda_m, 5.0) / (std::exp(h * c / (lambda_m * k * 5778.0)) - 1.0);
    return b * 1e-9 * kPi * ratio * ratio;
}

const Spectra& spectra()
{
    static const Spectra s = [] {
        Spectra r{};
        // Rayleigh: 8 pi^3 (n^2 - 1)^2 / (3 N lambda^4), n = 1.0002926,
        // N = 2.504e25 m^-3 (1.236e-5 per metre at 550 nm).
        constexpr double n2 = 1.0002926 * 1.0002926 - 1.0, N = 2.504e25;
        for (int i = 0; i < kWavelengths; i++) {
            double l = (380.0 + 20.0 * i) * 1e-9;
            r.rayleigh[i] = 8.0 * kPi * kPi * kPi * n2 * n2 / (3.0 * N * l * l * l * l);
            double e = planck_irradiance(l);
            r.sun_sky[i] = e * 0.99935;  // scales measured on Cycles' sky and disc
            r.sun_disc[i] = e * 0.998065;
        }
        return r;
    }();
    return s;
}

struct Densities {
    double rayleigh, mie, ozone;
};

Densities densities(double height)
{
    double oz = height < 10000.0 || height >= 40000.0 ? 0.0
                : height < 25000.0                    ? height / 15000.0 - 2.0 / 3.0
                                                      : 8.0 / 3.0 - height / 15000.0;
    return {std::exp(-height / kRayleighHeight), std::exp(-height / kMieHeight), oz};
}

struct V3 {
    double x, y, z;
};
V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
V3 operator*(V3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
double dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

// Distance along d from p to the sphere of radius r (the far side).
double sphere_exit(V3 p, V3 d, double r)
{
    double b = dot(p, d), c = dot(p, p) - r * r;
    return -b + std::sqrt(std::max(b * b - c, 0.0));
}

bool hits_ground(V3 p, V3 d)
{
    double b = dot(p, d), c = dot(p, p) - kEarthRadius * kEarthRadius;
    double disc = b * b - c;
    return disc >= 0.0 && -b - std::sqrt(disc) > 0.0;
}

struct GaussLegendre {
    double x[kLightNodes], w[kLightNodes];
    GaussLegendre()
    {
        for (int i = 0; i < kLightNodes; i++) {
            double z = std::cos(kPi * (i + 0.75) / (kLightNodes + 0.5)), dp = 1.0;
            for (int it = 0; it < 100; it++) {
                double p0 = 1.0, p1 = z;
                for (int k = 2; k <= kLightNodes; k++) {
                    double p2 = ((2.0 * k - 1.0) * z * p1 - (k - 1.0) * p0) / k;
                    p0 = p1;
                    p1 = p2;
                }
                dp = kLightNodes * (z * p1 - p0) / (z * z - 1.0);
                double dz = p1 / dp;
                z -= dz;
                if (std::fabs(dz) < 1e-15)
                    break;
            }
            x[i] = 0.5 * (z + 1.0); // on [0, 1]
            w[i] = 1.0 / ((1.0 - z * z) * dp * dp);
        }
    }
};

// Optical depth (Rayleigh, Mie, ozone column) from p along d to the top of
// the atmosphere; t = L u^2 puts the nodes where the air is dense.
Densities optical_depth(V3 p, V3 d)
{
    static const GaussLegendre gl;
    double L = sphere_exit(p, d, kAtmosphereRadius);
    Densities od{0.0, 0.0, 0.0};
    for (int i = 0; i < kLightNodes; i++) {
        double u = gl.x[i], t = L * u * u, w = L * 2.0 * u * gl.w[i];
        V3 q = p + d * t;
        Densities n = densities(std::sqrt(dot(q, q)) - kEarthRadius);
        od.rayleigh += n.rayleigh * w;
        od.mie += n.mie * w;
        od.ozone += n.ozone * w;
    }
    return od;
}

double clamp_altitude(double a) { return std::clamp(a, 1.0, kAtmosphereRadius - kEarthRadius - 1.0); }

void spectrum_to_xyz(const double s[kWavelengths], double xyz[3])
{
    xyz[0] = xyz[1] = xyz[2] = 0.0;
    for (int i = 0; i < kWavelengths; i++)
        for (int k = 0; k < 3; k++)
            xyz[k] += s[i] * kCmf[i][k] * 20.0;
}

// Single-scattered radiance (XYZ) looking along `dir` from `cam`.
void single_scattering(const SkySingleScattering& p, V3 cam, V3 dir, V3 sun, double xyz[3])
{
    const Spectra& sp = spectra();
    double len = sphere_exit(cam, dir, kAtmosphereRadius);
    double seg = len / kViewSteps;
    double mu = dot(dir, sun);
    double phase_r = 3.0 / (16.0 * kPi) * (1.0 + mu * mu);
    double g2 = kMieG * kMieG;
    double phase_m = 3.0 * (1.0 - g2) * (1.0 + mu * mu) /
                     (8.0 * kPi * (2.0 + g2) * std::pow(1.0 + g2 - 2.0 * kMieG * mu, 1.5));
    double spec[kWavelengths] = {};
    Densities view{0.0, 0.0, 0.0};
    for (int i = 0; i < kViewSteps; i++) {
        V3 q = cam + dir * (seg * (i + 0.5));
        Densities n = densities(std::sqrt(dot(q, q)) - kEarthRadius);
        n.rayleigh *= p.air_density;
        n.mie *= p.aerosol_density;
        n.ozone *= p.ozone_density;
        view.rayleigh += n.rayleigh * seg;
        view.mie += n.mie * seg;
        view.ozone += n.ozone * seg;
        if (hits_ground(q, sun))
            continue;
        Densities light = optical_depth(q, sun);
        double tr = view.rayleigh + light.rayleigh * p.air_density;
        double tm = view.mie + light.mie * p.aerosol_density;
        double to = view.ozone + light.ozone * p.ozone_density;
        for (int w = 0; w < kWavelengths; w++) {
            double att = std::exp(-(tr * sp.rayleigh[w] + tm * kMieExtinction + to * kOzone[w]));
            double sca = phase_r * n.rayleigh * sp.rayleigh[w] + phase_m * n.mie * kMieScattering;
            spec[w] += att * sca * sp.sun_sky[w] * seg;
        }
    }
    spectrum_to_xyz(spec, xyz);
}

// ---- Multiple Scattering (an approximation; docs/PLAN.md, step 8b)
//
// After S. Hillaire, "A Scalable and Production Ready Sky and Atmosphere
// Rendering Technique" (EGSR 2020): a transmittance table, and a 32 x 32
// table of the multiple-scattering transfer Psi_ms = L_2nd-order / (1 -
// f_ms) (its Eq. 5-10: isotropic phase, a 0.3-albedo diffuse ground, 72
// directions), added along the view ray as sigma_s * Psi_ms (its Eq. 11).
// Cycles 5.3's version is spectral with four wavelengths and an "ad-hoc"
// XYZ matrix (F. Garcia Linan, https://fgarlin.com/blog/spectral-sky, and
// A. Pavanello's notes on Blender PR 140480); the constants below were fitted
// to Cycles renders (in linear RGB, low suns weighted up) instead of read
// from it, so it matches Cycles only approximately: about 4-10% rms on
// everyday skies, 15-25% in very thin air, at 20 km and above, or with the
// sun below the horizon (docs/PLAN.md, step 8b).

constexpr double kMsAtmosphereRadius = 6460e3;
constexpr double kMsMaxAltitude = 100e3;
constexpr int kMsViewSteps = 40;
constexpr double kMsRayleighScale = 0.9481; // on Hillaire's Rayleigh
constexpr double kMsMieScattering = 27.0911e-6, kMsMieAbsorption = 0.3234e-6; // at 550 nm
constexpr double kMsMieAngstrom = 1.1069, kMsMieHeight = 839.8, kMsMieG = 0.7434;
constexpr double kMsOzoneScale = 1.2419; // on the Single Scattering ozone spectrum
// Per-channel XYZ scales on the single- and the multiple-scattered light.
constexpr double kMsSingle[3] = {1.0141, 1.0355, 1.0514}, kMsMultiple[3] = {0.9173, 0.821, 1.1566};
// The sun disc: four wavelengths and an XYZ matrix (radiance for the
// default 0.009512 rad disc), fitted to Cycles' disc.
constexpr double kMsDiscLambda[4] = {645.02, 534.426, 471.143, 398.332}; // nm
constexpr double kMsDiscRayleighScale = 1.063, kMsDiscMieExtinction = 20.024e-6, kMsDiscMieAngstrom = 1.187;
constexpr double kMsDiscMieHeight = 941.0, kMsDiscOzoneScale = 1.223;
constexpr double kMsDiscMatrix[3][4] = {{17.935e5, 7.648e5, 1.44e5, 1.186e5},
                                        {10.311e5, 23.973e5, -5.722e5, 0.854e5},
                                        {1.376e5, -3.768e5, 29.258e5, 2.43e5}};
constexpr double kMsDiscSize = 0.009512;

// Rayleigh scattering per metre at sea level: Hillaire's 5.802e-6 at 680 nm
// (his Table 1), as lambda^-4.
double ms_rayleigh(double lambda_nm)
{
    double l = lambda_nm / 680.0;
    return 5.802e-6 / (l * l * l * l);
}

double ms_ozone_at(double lambda_nm) // the Single Scattering ozone spectrum, interpolated
{
    double f = std::clamp((lambda_nm - 380.0) / 20.0, 0.0, double(kWavelengths - 1));
    int i = std::min(int(f), kWavelengths - 2);
    return kOzone[i] + (kOzone[i + 1] - kOzone[i]) * (f - i);
}

struct MsMedium {
    double rayleigh[kWavelengths], mie_sca[kWavelengths], mie_ext[kWavelengths], ozone[kWavelengths];
};

MsMedium ms_medium(double air, double aerosol, double ozone)
{
    MsMedium m{};
    for (int w = 0; w < kWavelengths; w++) {
        double l = 380.0 + 20.0 * w, a = std::pow(l / 550.0, -kMsMieAngstrom);
        m.rayleigh[w] = air * kMsRayleighScale * ms_rayleigh(l);
        m.mie_sca[w] = aerosol * kMsMieScattering * a;
        m.mie_ext[w] = aerosol * (kMsMieScattering + kMsMieAbsorption) * a;
        m.ozone[w] = ozone * kMsOzoneScale * kOzone[w];
    }
    return m;
}

// Layer densities; below the ground (a sun ray through the planet) they
// stay at their ground values, which is how the fit sees Cycles' sky.
Densities ms_densities(double height, double mie_height)
{
    double h = std::max(height, 0.0);
    double oz = std::max(0.0, 1.0 - std::fabs(h - 25e3) / 15e3);
    return {std::exp(-h / kRayleighHeight), std::exp(-h / mie_height), oz};
}

double ms_exit(double r, double mu)
{
    return -r * mu + std::sqrt(std::max(r * r * (mu * mu - 1.0) + kMsAtmosphereRadius * kMsAtmosphereRadius, 0.0));
}

// The transmittance table: altitude 0..100 km x cos(zenith) -1..1, to the
// top of the atmosphere, 40 midpoint steps.
struct MsTransmittance {
    static constexpr int kH = 64, kMu = 256, kSteps = 40;
    std::vector<double> t; // [h][mu][w]
    void build(const MsMedium& m)
    {
        t.assign(size_t(kH) * kMu * kWavelengths, 0.0);
        for (int i = 0; i < kH; i++)
            for (int j = 0; j < kMu; j++) {
                double r = kEarthRadius + kMsMaxAltitude * i / (kH - 1), mu = -1.0 + 2.0 * j / (kMu - 1);
                double seg = ms_exit(r, mu) / kSteps, od[3] = {0.0, 0.0, 0.0};
                for (int s = 0; s < kSteps; s++) {
                    double x = seg * (s + 0.5);
                    Densities n = ms_densities(std::sqrt(r * r + x * x + 2.0 * r * mu * x) - kEarthRadius, kMsMieHeight);
                    od[0] += n.rayleigh * seg;
                    od[1] += n.mie * seg;
                    od[2] += n.ozone * seg;
                }
                double* o = &t[(size_t(i) * kMu + j) * kWavelengths];
                for (int w = 0; w < kWavelengths; w++)
                    o[w] = std::exp(-std::min(od[0] * m.rayleigh[w] + od[1] * m.mie_ext[w] + od[2] * m.ozone[w], 700.0));
            }
    }
    void lookup(double height, double mu, double out[kWavelengths]) const
    {
        double fi = std::clamp(height / kMsMaxAltitude * (kH - 1), 0.0, kH - 1 - 1e-9);
        double fj = std::clamp((mu + 1.0) * 0.5 * (kMu - 1), 0.0, kMu - 1 - 1e-9);
        int i = int(fi), j = int(fj);
        double a = fi - i, b = fj - j;
        const double* p00 = &t[(size_t(i) * kMu + j) * kWavelengths];
        const double* p01 = p00 + kWavelengths;
        const double* p10 = p00 + size_t(kMu) * kWavelengths;
        const double* p11 = p10 + kWavelengths;
        for (int w = 0; w < kWavelengths; w++)
            out[w] = (p00[w] * (1 - b) + p01[w] * b) * (1 - a) + (p10[w] * (1 - b) + p11[w] * b) * a;
    }
};

// Hillaire's Psi_ms table: altitude 0..100 km x cos(sun zenith) -1..1. It
// is built once, for the default atmosphere (air 1, no aerosols, no ozone),
// whatever the node's densities: that fits Cycles best (PLAN, step 8b).
struct MsPsi {
    static constexpr int kN = 32, kSteps = 20, kDirsTheta = 6;
    std::vector<double> t; // [h][mu][w]
    MsPsi()
    {
        MsMedium m = ms_medium(1.0, 0.0, 0.0);
        MsTransmittance tr;
        tr.build(m);
        std::vector<V3> dirs;
        for (int a = 0; a < kDirsTheta; a++)
            for (int b = 0; b < 2 * kDirsTheta; b++) {
                double ct = (a + 0.5) / kDirsTheta * 2.0 - 1.0, st = std::sqrt(1.0 - ct * ct);
                double ph = (b + 0.5) / (2 * kDirsTheta) * 2.0 * kPi;
                dirs.push_back(V3{st * std::cos(ph), st * std::sin(ph), ct});
            }
        const double pu = 1.0 / (4.0 * kPi), dw = 4.0 * kPi / double(dirs.size()), albedo = 0.3;
        t.assign(size_t(kN) * kN * kWavelengths, 0.0);
        for (int i = 0; i < kN; i++) {
            double r = kEarthRadius + kMsMaxAltitude * i / (kN - 1);
            V3 x0{0.0, 0.0, r};
            for (int j = 0; j < kN; j++) {
                double ms = -1.0 + 2.0 * j / (kN - 1);
                V3 sun{std::sqrt(std::max(0.0, 1.0 - ms * ms)), 0.0, ms};
                double l2[kWavelengths] = {}, f[kWavelengths] = {};
                for (const V3& d : dirs) {
                    double b = r * d.z, c = r * r - kEarthRadius * kEarthRadius, disc = b * b - c;
                    bool ground = d.z < 0.0 && disc >= 0.0;
                    double len = ground ? -b - std::sqrt(disc) : ms_exit(r, d.z), seg = len / kSteps;
                    double tv[kWavelengths], ts[kWavelengths];
                    std::fill(tv, tv + kWavelengths, 1.0);
                    for (int s = 0; s < kSteps; s++) {
                        V3 q = x0 + d * (seg * (s + 0.5));
                        double rq = std::sqrt(dot(q, q));
                        Densities n = ms_densities(rq - kEarthRadius, kMsMieHeight);
                        tr.lookup(rq - kEarthRadius, dot(q, sun) / rq, ts);
                        for (int w = 0; w < kWavelengths; w++) {
                            double sca = n.rayleigh * m.rayleigh[w] + n.mie * m.mie_sca[w];
                            double ext = n.rayleigh * m.rayleigh[w] + n.mie * m.mie_ext[w] + n.ozone * m.ozone[w];
                            double tm = tv[w] * std::exp(-ext * seg * 0.5);
                            l2[w] += tm * sca * ts[w] * pu * seg * dw;
                            f[w] += tm * sca * seg * dw;
                            tv[w] *= std::exp(-ext * seg);
                        }
                    }
                    if (ground) {
                        V3 g = x0 + d * len;
                        V3 ng = g * (1.0 / std::sqrt(dot(g, g)));
                        double cs = std::max(dot(ng, sun), 0.0);
                        tr.lookup(0.0, dot(ng, sun), ts);
                        for (int w = 0; w < kWavelengths; w++)
                            l2[w] += tv[w] * ts[w] * cs * albedo / kPi * dw;
                    }
                }
                double* o = &t[(size_t(i) * kN + j) * kWavelengths];
                for (int w = 0; w < kWavelengths; w++)
                    o[w] = l2[w] * pu / (1.0 - f[w] * pu);
            }
        }
    }
    void lookup(double height, double mu, double out[kWavelengths]) const
    {
        double fi = std::clamp(height / kMsMaxAltitude * (kN - 1), 0.0, kN - 1 - 1e-9);
        double fj = std::clamp((mu + 1.0) * 0.5 * (kN - 1), 0.0, kN - 1 - 1e-9);
        int i = int(fi), j = int(fj);
        double a = fi - i, b = fj - j;
        const double* p00 = &t[(size_t(i) * kN + j) * kWavelengths];
        const double* p01 = p00 + kWavelengths;
        const double* p10 = p00 + size_t(kN) * kWavelengths;
        const double* p11 = p10 + kWavelengths;
        for (int w = 0; w < kWavelengths; w++)
            out[w] = (p00[w] * (1 - b) + p01[w] * b) * (1 - a) + (p10[w] * (1 - b) + p11[w] * b) * a;
    }
};

const MsPsi& ms_psi()
{
    static const MsPsi p;
    return p;
}

// Single plus multiple scattering (XYZ) looking along `dir` from `cam`; a
// ray into the ground stops there (the ground itself is black).
void multiple_scattering(const MsMedium& m, const MsTransmittance& tr, V3 cam, V3 dir, V3 sun, double xyz[3])
{
    const MsPsi& psi = ms_psi();
    double r = std::sqrt(dot(cam, cam)), b = dot(cam, dir), disc = b * b - (r * r - kEarthRadius * kEarthRadius);
    double len = disc >= 0.0 && b < 0.0 ? -b - std::sqrt(disc) : ms_exit(r, b / r);
    double seg = len / kMsViewSteps, mu = dot(dir, sun);
    double phase_r = 3.0 / (16.0 * kPi) * (1.0 + mu * mu);
    double g2 = kMsMieG * kMsMieG;
    double phase_m = 3.0 * (1.0 - g2) * (1.0 + mu * mu) /
                     (8.0 * kPi * (2.0 + g2) * std::pow(1.0 + g2 - 2.0 * kMsMieG * mu, 1.5));
    double single[kWavelengths] = {}, multi[kWavelengths] = {}, tv[kWavelengths], ts[kWavelengths], ps[kWavelengths];
    std::fill(tv, tv + kWavelengths, 1.0);
    for (int i = 0; i < kMsViewSteps; i++) {
        V3 q = cam + dir * (seg * (i + 0.5));
        double rq = std::sqrt(dot(q, q)), h = rq - kEarthRadius, mus = dot(q, sun) / rq;
        Densities n = ms_densities(h, kMsMieHeight);
        tr.lookup(h, mus, ts);
        psi.lookup(h, mus, ps);
        for (int w = 0; w < kWavelengths; w++) {
            double sr = n.rayleigh * m.rayleigh[w], sm = n.mie * m.mie_sca[w];
            double ext = sr + n.mie * m.mie_ext[w] + n.ozone * m.ozone[w];
            double tm = tv[w] * std::exp(-ext * seg * 0.5);
            single[w] += tm * (sr * phase_r + sm * phase_m) * ts[w] * seg;
            multi[w] += tm * (sr + sm) * ps[w] * seg;
            tv[w] *= std::exp(-ext * seg);
        }
    }
    double a[3], c[3];
    for (int w = 0; w < kWavelengths; w++) {
        double e = planck_irradiance((380.0 + 20.0 * w) * 1e-9);
        single[w] *= e;
        multi[w] *= e;
    }
    spectrum_to_xyz(single, a);
    spectrum_to_xyz(multi, c);
    for (int k = 0; k < 3; k++)
        xyz[k] = kMsSingle[k] * a[k] + kMsMultiple[k] * c[k];
}

double ms_clamp_altitude(double a) { return std::clamp(a, 1.0, kMsMaxAltitude - 1.0); }

} // namespace

void sky_preetham(float3 sun_direction, float turbidity, float out[20])
{
    double sx = sun_direction.x, sy = sun_direction.y, sz = sun_direction.z;
    double l = std::sqrt(sx * sx + sy * sy + sz * sz);
    if (l > 0.0) {
        sx /= l;
        sy /= l;
        sz /= l;
    }
    double theta = std::min(std::acos(std::clamp(sz, -1.0, 1.0)), kPi / 2.0);
    double phi = std::atan2(sx, sy);
    double T = turbidity, t = theta, t2 = t * t, t3 = t2 * t, T2 = T * T;

    double chi = (4.0 / 9.0 - T / 120.0) * (kPi - 2.0 * theta);
    double Yz = ((4.0453 * T - 4.9710) * std::tan(chi) - 0.2155 * T + 2.4192) * 0.06;
    double xz = T2 * (0.00166 * t3 - 0.00375 * t2 + 0.00209 * t) +
                T * (-0.02903 * t3 + 0.06377 * t2 - 0.03202 * t + 0.00394) +
                (0.11693 * t3 - 0.21196 * t2 + 0.06052 * t + 0.25886);
    double yz = T2 * (0.00275 * t3 - 0.00610 * t2 + 0.00317 * t) +
                T * (-0.04214 * t3 + 0.08970 * t2 - 0.04153 * t + 0.00516) +
                (0.15346 * t3 - 0.26756 * t2 + 0.06670 * t + 0.26688);

    const double cY[5] = {0.1787 * T - 1.4630, -0.3554 * T + 0.4275, -0.0227 * T + 5.3251, 0.1206 * T - 2.5771,
                          -0.0670 * T + 0.3703};
    const double cx[5] = {-0.0193 * T - 0.2592, -0.0665 * T + 0.0008, -0.0004 * T + 0.2125, -0.0641 * T - 0.8989,
                          -0.0033 * T + 0.0452};
    const double cy[5] = {-0.0167 * T - 0.2608, -0.0950 * T + 0.0092, -0.0079 * T + 0.2102, -0.0441 * T - 1.6537,
                          -0.0109 * T + 0.0529};

    out[0] = float(phi);
    out[1] = float(theta);
    out[2] = float(Yz / perez(cY, 0.0, theta));
    out[3] = float(xz / perez(cx, 0.0, theta));
    out[4] = float(yz / perez(cy, 0.0, theta));
    for (int i = 0; i < 5; i++) {
        out[5 + i] = float(cY[i]);
        out[10 + i] = float(cx[i]);
        out[15 + i] = float(cy[i]);
    }
}

void sky_hosek(float3 sun_direction, float turbidity, float ground_albedo, float out[32])
{
    static const double* const kXYZ[3] = {kHosekDatasetXYZ1, kHosekDatasetXYZ2, kHosekDatasetXYZ3};
    static const double* const kRad[3] = {kHosekDatasetXYZRad1, kHosekDatasetXYZRad2, kHosekDatasetXYZRad3};
    double sx = sun_direction.x, sy = sun_direction.y, sz = sun_direction.z;
    double l = std::sqrt(sx * sx + sy * sy + sz * sz);
    if (l > 0.0) {
        sx /= l;
        sy /= l;
        sz /= l;
    }
    double theta = std::clamp(std::acos(std::clamp(sz, -1.0, 1.0)), 0.0, kPi / 2.0);
    // Cycles clamps turbidity to [0, 10]; below 1 the datasets have no row
    // (Blender's property stops at 1).
    double T = std::clamp(double(turbidity), 1.0, 10.0), A = ground_albedo, elevation = kPi / 2.0 - theta;
    out[0] = float(std::atan2(sx, sy));
    out[1] = float(theta);
    for (int c = 0; c < 3; c++) {
        out[2 + c] = float(hosek_cook(kRad[c], 1, 0, T, A, elevation));
        for (int i = 0; i < 9; i++)
            out[5 + 9 * c + i] = float(hosek_cook(kXYZ[c], 9, i, T, A, elevation));
    }
}

float sky_earth_intersection_angle(float altitude, bool multiple_scattering)
{
    double a = multiple_scattering ? ms_clamp_altitude(altitude) : clamp_altitude(altitude);
    return float(-std::acos(kEarthRadius / (kEarthRadius + a)));
}

void sky_single_scattering_sun(const SkySingleScattering& p, float bottom[3], float top[3])
{
    const Spectra& sp = spectra();
    double half = 0.5 * p.sun_size;
    double solid_angle = 2.0 * kPi * (1.0 - std::cos(half));
    V3 cam{0.0, 0.0, kEarthRadius + clamp_altitude(p.altitude)};
    for (int k = 0; k < 2; k++) {
        double e = std::max(p.sun_elevation + (k == 0 ? -half : half), 0.0);
        Densities od = optical_depth(cam, V3{std::cos(e), 0.0, std::sin(e)});
        double spec[kWavelengths];
        for (int w = 0; w < kWavelengths; w++)
            spec[w] = sp.sun_disc[w] *
                      std::exp(-(od.rayleigh * p.air_density * sp.rayleigh[w] +
                                 od.mie * p.aerosol_density * kMieExtinction)) /
                      solid_angle;
        double xyz[3];
        spectrum_to_xyz(spec, xyz);
        float* o = k == 0 ? bottom : top;
        for (int c = 0; c < 3; c++)
            o[c] = float(xyz[c]);
    }
}

void sky_single_scattering_lut(const SkySingleScattering& p, std::vector<float4>& out)
{
    const int W = int(kSkyLutWidth), H = int(kSkyLutHeight), half_w = W / 2, half_h = H / 2;
    out.assign(size_t(W) * H, float4{0.0f, 0.0f, 0.0f, 1.0f});
    V3 cam{0.0, 0.0, kEarthRadius + clamp_altitude(p.altitude)};
    V3 sun{std::cos(double(p.sun_elevation)), 0.0, std::sin(double(p.sun_elevation))};
    // Row j counts from the bottom (v = (j + 0.5) / H); out is top first.
    auto at = [&](int j, int x) -> float4& { return out[size_t(H - 1 - j) * W + x]; };
    // The upper half: latitude pi/2 (y / half_h)^2, longitudes mirrored
    // about the sun.
    auto row = [&](int y) {
        double lat = kPi / 2.0 * (double(y) / half_h) * (double(y) / half_h);
        for (int x = 0; x < half_w; x++) {
            double lon = 2.0 * kPi / W * x - kPi;
            V3 dir{std::cos(lat) * std::cos(lon), std::cos(lat) * std::sin(lon), std::sin(lat)};
            double xyz[3];
            single_scattering(p, cam, dir, sun, xyz);
            float4 v{float(xyz[0]), float(xyz[1]), float(xyz[2]), 1.0f};
            at(half_h + y, x) = v;
            at(half_h + y, W - 1 - x) = v;
        }
    };
    unsigned n = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < n; t++)
        pool.emplace_back([&, t] {
            for (int y = int(t); y < half_h; y += int(n))
                row(y);
        });
    for (std::thread& th : pool)
        th.join();
    // The lower half: the horizon row fading to black at -pi/8 (as Cycles).
    for (int k = 1; k <= half_h; k++) {
        double lat = -kPi / 2.0 * (double(k) / half_h) * (double(k) / half_h);
        double f = std::max(1.0 + 2.5 * std::sin(lat), 0.0);
        f = f * f * f;
        for (int x = 0; x < W; x++) {
            float4 h = at(half_h, x);
            at(half_h - k, x) = float4{float(h.x * f), float(h.y * f), float(h.z * f), 1.0f};
        }
    }
}

void sky_multiple_scattering_lut(const SkySingleScattering& p, std::vector<float4>& out)
{
    const int W = int(kSkyLutWidth), H = int(kSkyLutHeight), half_w = W / 2, half_h = H / 2;
    out.assign(size_t(W) * H, float4{0.0f, 0.0f, 0.0f, 1.0f});
    MsMedium m = ms_medium(p.air_density, p.aerosol_density, p.ozone_density);
    MsTransmittance tr;
    tr.build(m);
    ms_psi();
    V3 cam{0.0, 0.0, kEarthRadius + ms_clamp_altitude(p.altitude)};
    V3 sun{std::cos(double(p.sun_elevation)), 0.0, std::sin(double(p.sun_elevation))};
    auto at = [&](int j, int x) -> float4& { return out[size_t(H - 1 - j) * W + x]; };
    // Row j (from the bottom) looks at latitude +-pi/2 ((j - half_h) /
    // half_h)^2, both halves traced (rays below the horizon end on the
    // ground); longitudes mirrored about the sun.
    auto row = [&](int j) {
        double s = double(j - half_h) / half_h;
        double lat = kPi / 2.0 * s * std::fabs(s);
        for (int x = 0; x < half_w; x++) {
            double lon = 2.0 * kPi / W * x - kPi;
            V3 dir{std::cos(lat) * std::cos(lon), std::cos(lat) * std::sin(lon), std::sin(lat)};
            double xyz[3];
            multiple_scattering(m, tr, cam, dir, sun, xyz);
            float4 v{float(xyz[0]), float(xyz[1]), float(xyz[2]), 1.0f};
            at(j, x) = v;
            at(j, W - 1 - x) = v;
        }
    };
    unsigned n = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < n; t++)
        pool.emplace_back([&, t] {
            for (int j = int(t); j < H; j += int(n))
                row(j);
        });
    for (std::thread& th : pool)
        th.join();
}

void sky_multiple_scattering_sun(const SkySingleScattering& p, float bottom[3], float top[3])
{
    double half = 0.5 * p.sun_size;
    double sa0 = 2.0 * kPi * (1.0 - std::cos(0.5 * kMsDiscSize)), sa = 2.0 * kPi * (1.0 - std::cos(half));
    double r = kEarthRadius + ms_clamp_altitude(p.altitude);
    double ray[4], mie[4], oz[4];
    for (int i = 0; i < 4; i++) {
        double l = kMsDiscLambda[i];
        ray[i] = p.air_density * kMsDiscRayleighScale * ms_rayleigh(l);
        mie[i] = p.aerosol_density * kMsDiscMieExtinction * std::pow(l / 550.0, -kMsDiscMieAngstrom);
        oz[i] = p.ozone_density * kMsDiscOzoneScale * ms_ozone_at(l);
    }
    for (int k = 0; k < 2; k++) {
        double e = std::max(p.sun_elevation + (k == 0 ? -half : half), 0.0), mu = std::sin(e);
        // Optical depth to the top, 800 steps packed near the observer.
        constexpr int kSteps = 800;
        double len = ms_exit(r, mu), od[3] = {0.0, 0.0, 0.0};
        for (int s = 0; s < kSteps; s++) {
            double u = (s + 0.5) / kSteps, x = len * u * u, w = len * 2.0 * u / kSteps;
            Densities n = ms_densities(std::sqrt(r * r + x * x + 2.0 * r * mu * x) - kEarthRadius, kMsDiscMieHeight);
            od[0] += n.rayleigh * w;
            od[1] += n.mie * w;
            od[2] += n.ozone * w;
        }
        float* o = k == 0 ? bottom : top;
        for (int c = 0; c < 3; c++) {
            double v = 0.0;
            for (int i = 0; i < 4; i++)
                v += kMsDiscMatrix[c][i] * std::exp(-(od[0] * ray[i] + od[1] * mie[i] + od[2] * oz[i]));
            o[c] = float(v * sa0 / sa);
        }
    }
}

} // namespace parhelion
