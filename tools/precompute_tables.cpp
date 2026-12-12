// Computes the BSDF lookup tables in kernel/lut.h by Monte Carlo
// integration of PARHELION's own GGX code (kernel/bsdf.h), on the grid Cycles
// 5.2 reads its tables with. Writes scene/bsdf_tables.inc.
//
//   parhelion-tables [out.inc] [--reuse old.inc]
//
// --reuse copies the GGX/glass/Schlick tables (the slow ones) from an
// earlier output and computes only THIN_FILM. The sheen table (Cycles' fitted
// LTC) is not computed here: scene/pack.cpp appends scene/sheen_ltc_table.inc.
//
// Definitions (per cell, N = +z, wi = (sqrt(1 - mu^2), 0, mu)):
//   roughness = max(x / (nx - 1), 1e-4), mu = max(y / (ny - 1), 1e-4)
//   z axis:     z = clamp(k / (nz - 1), 1e-4, 0.99), F0 = z^4,
//               eta = ior_from_F0(F0)
//   GGX_E       mean of eval / pdf, GGX reflection without Fresnel
//               (rejected samples count as 0)
//   GGX_EAVG    integral of 2 mu E(mu) dmu
//   GLASS_E     the same for GGX glass with real Fresnel at eta (INV: 1/eta)
//   SCHLICK_IOR_S  mean over VNDF samples of
//               saturate((F(cos_HI, eta) - F0(eta)) / (1 - F0(eta)))
//   SCHLICK_S   mean of (1 - cos_HI)^e, e = 5 (1 - z) / z
//   THIN_FILM   sum over 360..830 nm (1 nm steps) of s_c(l) * (cos, -sin)(2 pi OPD / l),
//               s = linear Rec.709 from the CIE 1931 2-degree observer, using the
//               analytic fit of Wyman, Sloan and Shirley 2013 ("Simple Analytic
//               Approximations to the CIE XYZ Color Matching Functions"); each
//               channel normalised to sum 1 (OPD 0 gives white)
// Every cell but THIN_FILM is clamped to [0, 1].

#include "kernel/bsdf.h"

#include <atomic>
#include <cmath>
#include <string>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <thread>
#include <vector>

using namespace parhelion::kernel;

namespace {

struct Pcg {
    uint64_t state;
    explicit Pcg(uint64_t seed) : state(seed * 6364136223846793005ull + 1442695040888963407ull) {}
    float next()
    {
        uint64_t old = state;
        state = old * 6364136223846793005ull + 1442695040888963407ull;
        uint32_t x = uint32_t(((old >> 18u) ^ old) >> 27u);
        uint32_t r = uint32_t(old >> 59u);
        x = (x >> r) | (x << ((32u - r) & 31u));
        return float(x >> 8) * (1.0f / 16777216.0f);
    }
};

Closure make_closure(uint type, uint fresnel, float rough, float ior)
{
    Closure c{};
    c.weight = one3();
    c.N = make_float3(0, 0, 1);
    c.f0 = zero3();
    c.b = zero3();
    c.trans_tint = zero3();
    c.type = type;
    c.fresnel = fresnel;
    c.alpha = rough * rough;
    c.alpha_y = c.alpha;
    c.ior = ior;
    c.energy_scale = 1.0f;
    c.sample_weight = 1.0f;
    return c;
}

float axis(int i, int n) { return float(i) / float(n - 1); }
float rough_at(int i, int n) { return max(axis(i, n), 1e-4f); }
float mu_at(int i, int n) { return max(axis(i, n), 1e-4f); }
float eta_at(int i, int n)
{
    float z = kclamp(axis(i, n), 1e-4f, 0.99f);
    return ior_from_F0(z * z * z * z);
}

float3 wi_from_mu(float mu) { return make_float3(sqrt(max(1.0f - mu * mu, 0.0f)), 0.0f, mu); }

// Mean of eval / pdf (average over channels) for closure c.
double albedo(const Closure& c, float mu, int samples, uint64_t seed)
{
    Pcg rng(seed);
    float3 wi = wi_from_mu(mu);
    float3 Ng = make_float3(0, 0, 1);
    double sum = 0.0;
    for (int i = 0; i < samples; i++) {
        float u1 = rng.next(), u2 = rng.next(), u3 = rng.next();
        float3 eval, wo;
        float pdf;
        bool singular;
        if (!microfacet_sample(nullptr, c, Ng, wi, u1, u2, u3, eval, wo, pdf, singular) || !(pdf > 0.0f))
            continue;
        float v = avg3(eval) / pdf;
        if (std::isfinite(v))
            sum += v;
    }
    return sum / samples;
}

// Mean over reflected VNDF samples of f(cos_HI); rejected samples count 0.
double mean_s(float rough, float mu, int samples, uint64_t seed, const std::function<float(float)>& f)
{
    Closure c = make_closure(K_CL_GGX, K_FR_NONE, rough, 1.0f);
    Pcg rng(seed);
    float3 wi = wi_from_mu(mu);
    float3 Ng = make_float3(0, 0, 1);
    double sum = 0.0;
    for (int i = 0; i < samples; i++) {
        float u1 = rng.next(), u2 = rng.next(), u3 = rng.next();
        float3 eval, wo;
        float pdf;
        bool singular;
        if (!microfacet_sample(nullptr, c, Ng, wi, u1, u2, u3, eval, wo, pdf, singular))
            continue;
        float3 H = normalize(wi + wo);
        sum += saturatef(f(dot(H, wi)));
    }
    return sum / samples;
}

// Wyman, Sloan and Shirley 2013, multi-lobe fit of the CIE 1931 functions.
double cie_g(double l, double mu, double s1, double s2)
{
    double t = (l - mu) / (l < mu ? s1 : s2);
    return std::exp(-0.5 * t * t);
}

void cie_xyz(double l, double& x, double& y, double& z)
{
    x = 1.056 * cie_g(l, 599.8, 37.9, 31.0) + 0.362 * cie_g(l, 442.0, 16.0, 26.7) - 0.065 * cie_g(l, 501.1, 20.4, 26.2);
    y = 0.821 * cie_g(l, 568.8, 46.9, 40.5) + 0.286 * cie_g(l, 530.9, 16.3, 31.1);
    z = 1.217 * cie_g(l, 437.0, 11.8, 36.0) + 0.681 * cie_g(l, 459.0, 26.0, 13.8);
}

void parallel_for(int n, const std::function<void(int)>& body)
{
    std::atomic<int> next{0};
    std::vector<std::thread> pool;
    unsigned nt = std::max(1u, std::thread::hardware_concurrency());
    for (unsigned t = 0; t < nt; t++)
        pool.emplace_back([&] {
            for (int i; (i = next++) < n;)
                body(i);
        });
    for (auto& t : pool)
        t.join();
}

} // namespace

int main(int argc, char** argv)
{
    const char* out_path = "scene/bsdf_tables.inc";
    const char* reuse = nullptr;
    for (int i = 1; i < argc; i++) {
        if (std::string(argv[i]) == "--reuse" && i + 1 < argc)
            reuse = argv[++i];
        else
            out_path = argv[i];
    }
    std::vector<float> t(K_LUT_GENERATED_SIZE, 0.0f);
    auto put = [&](int idx, double v) { t[idx] = saturatef(float(v)); };

    const int e_samples = 1 << 22;
    const int avg_samples = 1 << 24;
    const int s_samples = 1 << 20;

    if (reuse) {
        FILE* r = std::fopen(reuse, "r");
        if (!r) {
            std::perror(reuse);
            return 1;
        }
        char line[256];
        std::fgets(line, sizeof line, r); // header
        for (int i = 0; i < K_LUT_THIN_FILM; i++)
            if (std::fscanf(r, " %f,", &t[i]) != 1) {
                std::fprintf(stderr, "%s: short table\n", reuse);
                return 1;
            }
        std::fclose(r);
    } else {
    std::fprintf(stderr, "GGX_E\n");
    parallel_for(32 * 32, [&](int cell) {
        int x = cell % 32, y = cell / 32;
        Closure c = make_closure(K_CL_GGX, K_FR_NONE, rough_at(x, 32), 1.0f);
        put(K_LUT_GGX_E + cell, albedo(c, mu_at(y, 32), e_samples, 1000 + cell));
    });
    std::fprintf(stderr, "GGX_EAVG\n");
    parallel_for(32, [&](int x) {
        Closure c = make_closure(K_CL_GGX, K_FR_NONE, rough_at(x, 32), 1.0f);
        // Integral of 2 mu E(mu): midpoint rule over mu, MC within.
        const int nmu = 256;
        double sum = 0.0;
        for (int m = 0; m < nmu; m++) {
            float mu = (m + 0.5f) / nmu;
            sum += 2.0 * mu * albedo(c, mu, avg_samples / nmu, 50000 + x * nmu + m);
        }
        put(K_LUT_GGX_EAVG + x, sum / nmu);
    });

    for (int inv = 0; inv < 2; inv++) {
        int ofs = inv ? K_LUT_GLASS_INV_E : K_LUT_GLASS_E;
        int avg_ofs = inv ? K_LUT_GLASS_INV_EAVG : K_LUT_GLASS_EAVG;
        std::fprintf(stderr, "GLASS%s_E\n", inv ? "_INV" : "");
        parallel_for(16 * 16 * 16, [&](int cell) {
            int x = cell % 16, y = (cell / 16) % 16, z = cell / 256;
            float eta = eta_at(z, 16);
            Closure c = make_closure(K_CL_GGX_GLASS, K_FR_DIELECTRIC, rough_at(x, 16), inv ? 1.0f / eta : eta);
            put(ofs + cell, albedo(c, mu_at(y, 16), s_samples, 200000 + inv * 10000 + cell));
        });
        std::fprintf(stderr, "GLASS%s_EAVG\n", inv ? "_INV" : "");
        parallel_for(16 * 16, [&](int cell) {
            int x = cell % 16, z = cell / 16;
            float eta = eta_at(z, 16);
            Closure c = make_closure(K_CL_GGX_GLASS, K_FR_DIELECTRIC, rough_at(x, 16), inv ? 1.0f / eta : eta);
            const int nmu = 128;
            double sum = 0.0;
            for (int m = 0; m < nmu; m++) {
                float mu = (m + 0.5f) / nmu;
                sum += 2.0 * mu * albedo(c, mu, (1 << 22) / nmu, 300000 + inv * 100000 + cell * nmu + m);
            }
            put(avg_ofs + cell, sum / nmu);
        });
    }

    std::fprintf(stderr, "SCHLICK_IOR_S\n");
    parallel_for(16 * 16 * 16, [&](int cell) {
        int x = cell % 16, y = (cell / 16) % 16, z = cell / 256;
        float eta = eta_at(z, 16);
        float F0 = F0_from_ior(eta);
        put(K_LUT_SCHLICK_IOR_S + cell, mean_s(rough_at(x, 16), mu_at(y, 16), s_samples, 600000 + cell, [&](float c) {
                float ct = 0.0f;
                return (fresnel_dielectric(c, eta, ct) - F0) / (1.0f - F0);
            }));
    });
    std::fprintf(stderr, "SCHLICK_S\n");
    parallel_for(16 * 16 * 16, [&](int cell) {
        int x = cell % 16, y = (cell / 16) % 16, z = cell / 256;
        float zz = kclamp(axis(z, 16), 1e-4f, 0.99f);
        float e = 5.0f * (1.0f - zz) / zz;
        put(K_LUT_SCHLICK_S + cell, mean_s(rough_at(x, 16), mu_at(y, 16), s_samples, 700000 + cell,
                                           [&](float c) { return pow(saturatef(1.0f - c), e); }));
    });
    }

    std::fprintf(stderr, "THIN_FILM\n");
    {
        const double M[3][3] = {{3.2404542, -1.5371385, -0.4985314},
                                {-0.9692660, 1.8760108, 0.0415560},
                                {0.0556434, -0.2040259, 1.0572252}};
        std::vector<double> sens[3];
        double norm[3] = {0, 0, 0};
        for (int l = 360; l <= 830; l++) {
            double x, y, z;
            cie_xyz(l, x, y, z);
            for (int c = 0; c < 3; c++) {
                double v = M[c][0] * x + M[c][1] * y + M[c][2] * z;
                sens[c].push_back(v);
                norm[c] += v;
            }
        }
        const int n = K_LUT_THIN_FILM_SIZE;
        for (int i = 0; i < n; i++) {
            double opd = double(i) / (n - 1) * 60000.0 / (2.0 * M_PI);
            for (int c = 0; c < 3; c++) {
                double re = 0.0, im = 0.0;
                for (int l = 360; l <= 830; l++) {
                    double ph = 2.0 * M_PI * opd / l;
                    re += sens[c][l - 360] * std::cos(ph);
                    im -= sens[c][l - 360] * std::sin(ph); // the sign Cycles' Airy summation expects
                }
                t[K_LUT_THIN_FILM + c * n + i] = float(re / norm[c]);
                t[K_LUT_THIN_FILM + (c + 3) * n + i] = float(im / norm[c]);
            }
        }
    }

    FILE* f = std::fopen(out_path, "w");
    if (!f) {
        std::perror(out_path);
        return 1;
    }
    std::fprintf(f, "// Generated by tools/precompute_tables.cpp. Do not edit. Layout: kernel/lut.h.\n");
    for (int i = 0; i < K_LUT_GENERATED_SIZE; i++)
        std::fprintf(f, "%.7g,%s", t[i], (i % 8 == 7) ? "\n" : " ");
    std::fprintf(f, "\n");
    std::fclose(f);
    std::fprintf(stderr, "wrote %s (%d values)\n", out_path, K_LUT_GENERATED_SIZE);
    return 0;
}
