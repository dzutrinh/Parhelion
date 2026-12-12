#pragma once

// IES photometric files (IESNA LM-63) for the IES Texture node (M5 step 8).
// PARHELION's own parser, written from the LM-63 format; the behaviour
// matches Cycles as measured with headless renders (docs/PLAN.md, step 8).

#include <string>
#include <vector>

namespace parhelion {

// Candela table in Cycles' lookup layout: angles in radians, h ascending
// from 0 to 2 pi after symmetry expansion, v ascending; values h-major
// (values[h * v.size() + v]), already scaled to the IES node's output.
struct IesTable {
    std::vector<float> h, v, values;
};

// False (with why) for anything Cycles does not light: no photometric
// data, or Type A or B photometry (Cycles outputs 0 for those).
bool parse_ies(const std::string& text, IesTable& out, std::string& why);

} // namespace parhelion
