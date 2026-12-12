#include "scene/ies.h"

#include <cmath>
#include <sstream>

namespace parhelion {

// Cycles' IES Texture output per candela, measured (7.066508 for 100 cd).
static constexpr float kIesScale = 0.07066508f;

bool parse_ies(const std::string& text, IesTable& out, std::string& why)
{
    // Keyword lines up to TILT=, then whitespace-separated numbers.
    size_t tilt = text.find("TILT=");
    if (tilt == std::string::npos) {
        why = "no TILT= line";
        return false;
    }
    size_t eol = text.find('\n', tilt);
    std::string mode = text.substr(tilt + 5, eol == std::string::npos ? std::string::npos : eol - tilt - 5);
    while (!mode.empty() && (mode.back() == '\r' || mode.back() == ' '))
        mode.pop_back();
    std::istringstream in(eol == std::string::npos ? std::string() : text.substr(eol + 1));
    auto num = [&](double& v) {
        if (!(in >> v)) {
            why = "truncated photometric data";
            return false;
        }
        return true;
    };
    double d;
    if (mode == "INCLUDE") {
        // Lamp-to-luminaire geometry, pair count, angles and factors.
        double geom, pairs;
        if (!num(geom) || !num(pairs))
            return false;
        for (int i = 0; i < 2 * int(pairs); i++)
            if (!num(d))
                return false;
    }
    double lamps, lumens, mult, v_num, h_num, type, units, w, l, hgt, ballast, photometric, watts;
    if (!num(lamps) || !num(lumens) || !num(mult) || !num(v_num) || !num(h_num) || !num(type) || !num(units) ||
        !num(w) || !num(l) || !num(hgt) || !num(ballast) || !num(photometric) || !num(watts))
        return false;
    if (int(type) != 1) {
        why = "only Type C photometry is supported (as in Cycles)";
        return false;
    }
    int nv = int(v_num), nh = int(h_num);
    if (nv < 1 || nh < 1 || nv > 4096 || nh > 4096) {
        why = "bad angle counts";
        return false;
    }
    std::vector<double> va(static_cast<size_t>(nv)), ha(static_cast<size_t>(nh));
    for (double& a : va)
        if (!num(a))
            return false;
    for (double& a : ha)
        if (!num(a))
            return false;
    std::vector<std::vector<float>> cd(static_cast<size_t>(nh), std::vector<float>(static_cast<size_t>(nv)));
    float scale = float(mult * ballast * photometric) * kIesScale;
    for (auto& row : cd)
        for (float& c : row) {
            if (!num(d))
                return false;
            c = float(d) * scale;
        }

    // Type C horizontal symmetry (LM-63): one plane (rotationally
    // symmetric), 0-90 (quadrants), 0-180 (bilateral) or 0-360; files
    // stored from 90 to 270 are turned to start at 0.
    if (ha[0] == 90.0)
        for (double& a : ha)
            a -= 90.0;
    if (ha[0] != 0.0) {
        why = "horizontal angles must start at 0 or 90";
        return false;
    }
    if (ha.size() == 1) {
        ha.push_back(360.0);
        cd.push_back(cd[0]);
    }
    if (ha.back() == 90.0)
        for (int i = int(ha.size()) - 2; i >= 0; i--) {
            ha.push_back(180.0 - ha[size_t(i)]);
            cd.push_back(cd[size_t(i)]);
        }
    if (ha.back() == 180.0)
        for (int i = int(ha.size()) - 2; i >= 0; i--) {
            ha.push_back(360.0 - ha[size_t(i)]);
            cd.push_back(cd[size_t(i)]);
        }
    if (ha.back() != 360.0) {
        // 360 is the 0 plane again; some files leave it out.
        double gap = 360.0 - ha.back();
        size_t n = ha.size();
        if (n >= 2 && (gap == ha[n - 1] - ha[n - 2] || gap == ha[1] - ha[0])) {
            ha.push_back(360.0);
            cd.push_back(cd[0]);
        } else {
            why = "horizontal angles do not cover a known symmetry";
            return false;
        }
    }
    if (!(va[0] == 0.0 || (va[0] == 90.0 && va.back() == 180.0))) {
        why = "vertical angles must start at 0, or span 90 to 180";
        return false;
    }

    const double rad = M_PI / 180.0;
    out.h.clear();
    out.v.clear();
    out.values.clear();
    for (double a : ha)
        out.h.push_back(float(a * rad));
    for (double a : va)
        out.v.push_back(float(a * rad));
    for (const auto& row : cd)
        out.values.insert(out.values.end(), row.begin(), row.end());
    return true;
}

} // namespace parhelion
