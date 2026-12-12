// Radial Tiling shader node (rounded r-gon tiling of the XY plane).
// Ported from Cycles 5.2 kernel/svm/radial_tiling.h and radial_tiling_shared.h
// (ADAPT_TO_SVM variant), plus helpers from util/math_base.h. Apache-2.0,
// Copyright Blender Authors; porting approved. Operation order and constants
// follow Cycles so results match its renders.
//
// Naming as in Cycles: l_x = length of x, x_A_y = ccw angle from x to y,
// x_SA_y = signed angle, x_MSA_y = mirrored signed angle, z_R_w = ratio z/w.

#ifndef PARHELION_KERNEL_SVM_RADIAL_TILING_H
#define PARHELION_KERNEL_SVM_RADIAL_TILING_H

#include "../compat.h"
#include "math.h"

K_NAMESPACE_BEGIN

// Cycles' M_PI_F / M_2PI_F (util/math_base.h).
#define RT_PI_F (3.1415926535897932f)
#define RT_2PI_F (6.2831853071795864f)

K_INLINE float rt_sqr(float a) { return a * a; }
K_INLINE float rt_fract(float x) { return x - floor(x); }
K_INLINE float rt_mix(float a, float b, float t) { return a + t * (b - a); }
K_INLINE float rt_bool_to_float(bool b) { return b ? 1.0f : 0.0f; }
// Cycles' fmaxf and its CPU clamp (min/max as ternaries), kept for NaN parity.
K_INLINE float rt_fmaxf(float a, float b) { return (a > b || b != b) ? a : b; }
K_INLINE float rt_clamp(float a, float mn, float mx)
{
    float t = (a > mn) ? a : mn;
    return (t < mx) ? t : mx;
}

// calculate_out_variables_irregular_circular: non-integer side count with
// roundness in (0, 1]. Returns (l_angle_bisector, r_gon_parameter,
// max_unit_parameter, x_axis_A_angle_bisector).
K_INLINE float4 rt_out_variables_irregular_circular(bool normalize_r_gon_parameter,
                                                    float r_gon_sides,
                                                    float r_gon_roundness,
                                                    float2 coord,
                                                    float l_coord)
{
    float x_axis_A_coord = atan2(coord.y, coord.x) + rt_bool_to_float(coord.y < 0.0f) * RT_2PI_F;
    float segment_divider_A_angle_bisector = RT_PI_F / r_gon_sides;
    float segment_divider_A_next_segment_divider = 2.0f * segment_divider_A_angle_bisector;
    float segment_id = floor(x_axis_A_coord / segment_divider_A_next_segment_divider);
    float segment_divider_A_coord = x_axis_A_coord -
                                    segment_id * segment_divider_A_next_segment_divider;
    float segment_divider_A_bevel_start = segment_divider_A_angle_bisector -
                                          atan((1.0f - r_gon_roundness) *
                                               tan(segment_divider_A_angle_bisector));

    float last_angle_bisector_A_x_axis = RT_PI_F -
                                         floor(r_gon_sides) * segment_divider_A_angle_bisector;
    float last_segment_divider_A_x_axis = 2.0f * last_angle_bisector_A_x_axis;
    float inner_last_bevel_start_A_x_axis = last_angle_bisector_A_x_axis -
                                            atan((1.0f - r_gon_roundness) *
                                                 tan(last_angle_bisector_A_x_axis));
    float l_last_circle_radius = r_gon_roundness * tan(last_angle_bisector_A_x_axis) /
                                 tan(0.5f * (segment_divider_A_angle_bisector +
                                             last_angle_bisector_A_x_axis));
    float2 last_circle_center = make_float2(
        (cos(inner_last_bevel_start_A_x_axis) /
         cos(last_angle_bisector_A_x_axis - inner_last_bevel_start_A_x_axis)) -
            l_last_circle_radius * cos(last_angle_bisector_A_x_axis),
        l_last_circle_radius * sin(last_angle_bisector_A_x_axis) -
            (sin(inner_last_bevel_start_A_x_axis) /
             cos(last_angle_bisector_A_x_axis - inner_last_bevel_start_A_x_axis)));
    float2 outer_last_bevel_start = last_circle_center +
                                    l_last_circle_radius *
                                        make_float2(cos(segment_divider_A_angle_bisector),
                                                    sin(segment_divider_A_angle_bisector));
    float x_axis_A_outer_last_bevel_start = atan(outer_last_bevel_start.y /
                                                 outer_last_bevel_start.x);
    float outer_last_bevel_start_A_angle_bisector = segment_divider_A_angle_bisector -
                                                    x_axis_A_outer_last_bevel_start;

    if ((x_axis_A_coord >= x_axis_A_outer_last_bevel_start) &&
        (x_axis_A_coord < RT_2PI_F - last_segment_divider_A_x_axis - x_axis_A_outer_last_bevel_start))
    {
        float bevel_start_A_angle_bisector = segment_divider_A_angle_bisector -
                                             segment_divider_A_bevel_start;

        if (((segment_divider_A_coord >= segment_divider_A_bevel_start) &&
             (segment_divider_A_coord <
              segment_divider_A_next_segment_divider - segment_divider_A_bevel_start)) ||
            (x_axis_A_coord >= RT_2PI_F - last_segment_divider_A_x_axis - segment_divider_A_bevel_start) ||
            (x_axis_A_coord < segment_divider_A_bevel_start))
        {
            // Regular straight part. Cycles first computes r_gon_parameter in
            // two sub-branches and then unconditionally recomputes it below;
            // only that final computation is kept (identical result).
            float l_angle_bisector = l_coord *
                                     cos(segment_divider_A_angle_bisector - segment_divider_A_coord);
            float spline_start_A_bevel_start = (1.0f - r_gon_roundness) * segment_divider_A_bevel_start;

            float r_gon_parameter = l_angle_bisector *
                                    tan(fabs(segment_divider_A_angle_bisector - segment_divider_A_coord));
            if (segment_divider_A_coord < segment_divider_A_angle_bisector)
                r_gon_parameter *= -1.0f;

            if (normalize_r_gon_parameter) {
                if ((x_axis_A_coord >=
                     RT_2PI_F - last_segment_divider_A_x_axis - segment_divider_A_angle_bisector) ||
                    (x_axis_A_coord < segment_divider_A_angle_bisector))
                {
                    // Irregular rounded outer part.
                    float effective_roundness = 1.0f - tan(segment_divider_A_angle_bisector -
                                                           x_axis_A_outer_last_bevel_start) /
                                                           tan(segment_divider_A_angle_bisector);
                    float spline_start_outer_last_bevel_start = (1.0f - effective_roundness) *
                                                                x_axis_A_outer_last_bevel_start;
                    float normalize_based_on_l_angle_bisector =
                        l_angle_bisector * tan(outer_last_bevel_start_A_angle_bisector) +
                        spline_start_outer_last_bevel_start * (0.5f * l_angle_bisector + 0.5f) +
                        effective_roundness * x_axis_A_outer_last_bevel_start;
                    r_gon_parameter /= normalize_based_on_l_angle_bisector;
                }
                else {
                    // Regular straight part.
                    float normalize_based_on_l_angle_bisector =
                        l_angle_bisector * tan(bevel_start_A_angle_bisector) +
                        spline_start_A_bevel_start * (0.5f * l_angle_bisector + 0.5f) +
                        r_gon_roundness * segment_divider_A_bevel_start;
                    r_gon_parameter /= normalize_based_on_l_angle_bisector;
                }
            }
            float max_unit_parameter = tan(bevel_start_A_angle_bisector) + spline_start_A_bevel_start +
                                       r_gon_roundness * segment_divider_A_bevel_start;
            return make_float4(l_angle_bisector,
                               r_gon_parameter,
                               max_unit_parameter,
                               segment_id * segment_divider_A_next_segment_divider +
                                   segment_divider_A_angle_bisector);
        }
        else {
            // Regular rounded part.
            float nearest_segment_divider_SA_coord =
                segment_divider_A_coord -
                rt_bool_to_float(segment_divider_A_coord > segment_divider_A_angle_bisector) *
                    segment_divider_A_next_segment_divider;

            float l_circle_center = (1.0f - r_gon_roundness) / cos(segment_divider_A_angle_bisector);
            float l_coord_R_l_bevel_start = cos(nearest_segment_divider_SA_coord) * l_circle_center +
                                            sqrt(rt_sqr(cos(nearest_segment_divider_SA_coord) *
                                                        l_circle_center) +
                                                 rt_sqr(r_gon_roundness) - rt_sqr(l_circle_center));

            float l_angle_bisector = l_coord / l_coord_R_l_bevel_start;
            float spline_start_A_bevel_start = (1.0f - r_gon_roundness) * segment_divider_A_bevel_start;

            float coord_A_bevel_start = segment_divider_A_bevel_start -
                                        fabs(nearest_segment_divider_SA_coord);
            float r_gon_parameter = l_coord * sin(bevel_start_A_angle_bisector);

            if (coord_A_bevel_start < spline_start_A_bevel_start) {
                r_gon_parameter += l_coord * cos(bevel_start_A_angle_bisector) * coord_A_bevel_start +
                                   0.5f * (1.0f - l_coord * cos(bevel_start_A_angle_bisector)) *
                                       rt_sqr(coord_A_bevel_start) / spline_start_A_bevel_start;
            }
            else {
                r_gon_parameter += spline_start_A_bevel_start *
                                       (0.5f * l_coord * cos(bevel_start_A_angle_bisector) - 0.5f) +
                                   coord_A_bevel_start;
            }
            if (segment_divider_A_coord < segment_divider_A_angle_bisector)
                r_gon_parameter *= -1.0f;
            if (normalize_r_gon_parameter) {
                float normalize_based_on_l_angle_bisector =
                    l_angle_bisector * tan(bevel_start_A_angle_bisector) +
                    spline_start_A_bevel_start * (0.5f * l_angle_bisector + 0.5f) +
                    r_gon_roundness * segment_divider_A_bevel_start;
                float normalize_based_on_l_coord =
                    l_coord * sin(bevel_start_A_angle_bisector) +
                    spline_start_A_bevel_start * (0.5f * l_coord * cos(bevel_start_A_angle_bisector) + 0.5f) +
                    r_gon_roundness * segment_divider_A_bevel_start;
                r_gon_parameter /= rt_mix(normalize_based_on_l_angle_bisector,
                                          normalize_based_on_l_coord,
                                          coord_A_bevel_start / segment_divider_A_bevel_start);
            }
            float max_unit_parameter = tan(bevel_start_A_angle_bisector) + spline_start_A_bevel_start +
                                       r_gon_roundness * segment_divider_A_bevel_start;
            return make_float4(l_angle_bisector,
                               r_gon_parameter,
                               max_unit_parameter,
                               segment_id * segment_divider_A_next_segment_divider +
                                   segment_divider_A_angle_bisector);
        }
    }
    else {
        float inner_last_bevel_start_A_last_angle_bisector = last_angle_bisector_A_x_axis -
                                                             inner_last_bevel_start_A_x_axis;

        if ((x_axis_A_coord >= RT_2PI_F - last_segment_divider_A_x_axis + inner_last_bevel_start_A_x_axis) &&
            (x_axis_A_coord < RT_2PI_F - inner_last_bevel_start_A_x_axis))
        {
            // Irregular straight part.
            float l_angle_bisector_R_l_last_angle_bisector = cos(segment_divider_A_angle_bisector) /
                                                             cos(last_angle_bisector_A_x_axis);
            float l_last_angle_bisector = l_coord *
                                          cos(last_angle_bisector_A_x_axis - segment_divider_A_coord);

            float l_angle_bisector = l_angle_bisector_R_l_last_angle_bisector * l_last_angle_bisector;
            float spline_start_A_bevel_start = (1.0f - r_gon_roundness) * inner_last_bevel_start_A_x_axis;

            float r_gon_parameter = l_angle_bisector_R_l_last_angle_bisector * l_last_angle_bisector *
                                    tan(fabs(last_angle_bisector_A_x_axis - segment_divider_A_coord));
            if (segment_divider_A_coord < last_angle_bisector_A_x_axis)
                r_gon_parameter *= -1.0f;
            if (normalize_r_gon_parameter) {
                float normalize_based_on_l_l_angle_bisector =
                    l_angle_bisector_R_l_last_angle_bisector *
                    (l_last_angle_bisector * tan(inner_last_bevel_start_A_last_angle_bisector) +
                     spline_start_A_bevel_start * (0.5f * l_last_angle_bisector + 0.5f) +
                     r_gon_roundness * inner_last_bevel_start_A_x_axis);
                r_gon_parameter /= normalize_based_on_l_l_angle_bisector;
            }
            float max_unit_parameter =
                tan(inner_last_bevel_start_A_last_angle_bisector) +
                l_angle_bisector_R_l_last_angle_bisector *
                    (spline_start_A_bevel_start * ((0.5f / l_angle_bisector_R_l_last_angle_bisector) + 0.5f) +
                     r_gon_roundness * inner_last_bevel_start_A_x_axis);
            return make_float4(l_angle_bisector,
                               r_gon_parameter,
                               max_unit_parameter,
                               segment_id * segment_divider_A_next_segment_divider +
                                   last_angle_bisector_A_x_axis);
        }
        else {
            // Irregular rounded part. MSA values are mirrored around the last
            // angle bisector to avoid a case distinction.
            float nearest_segment_divider_MSA_coord = atan2(coord.y, coord.x);
            if ((x_axis_A_coord >=
                 RT_2PI_F - last_segment_divider_A_x_axis - x_axis_A_outer_last_bevel_start) &&
                (x_axis_A_coord < RT_2PI_F - last_angle_bisector_A_x_axis))
            {
                nearest_segment_divider_MSA_coord += last_segment_divider_A_x_axis;
                nearest_segment_divider_MSA_coord *= -1.0f;
            }
            float r_gon_parameter = 0.0f;
            float max_unit_parameter = 0.0f;
            float x_axis_A_angle_bisector = 0.0f;

            float l_coord_R_l_last_angle_bisector =
                sin(nearest_segment_divider_MSA_coord) * last_circle_center.y +
                cos(nearest_segment_divider_MSA_coord) * last_circle_center.x +
                sqrt(rt_sqr(sin(nearest_segment_divider_MSA_coord) * last_circle_center.y +
                            cos(nearest_segment_divider_MSA_coord) * last_circle_center.x) +
                     rt_sqr(l_last_circle_radius) - rt_sqr(last_circle_center.x) -
                     rt_sqr(last_circle_center.y));
            float l_angle_bisector_R_l_last_angle_bisector = cos(segment_divider_A_angle_bisector) /
                                                             cos(last_angle_bisector_A_x_axis);
            float l_last_angle_bisector = l_coord / l_coord_R_l_last_angle_bisector;

            float l_angle_bisector = l_angle_bisector_R_l_last_angle_bisector * l_last_angle_bisector;

            if (nearest_segment_divider_MSA_coord < 0.0f) {
                // Irregular rounded inner part.
                float spline_start_A_bevel_start = (1.0f - r_gon_roundness) *
                                                   inner_last_bevel_start_A_x_axis;

                float coord_A_bevel_start = inner_last_bevel_start_A_x_axis -
                                            fabs(nearest_segment_divider_MSA_coord);
                r_gon_parameter = l_angle_bisector_R_l_last_angle_bisector * l_coord *
                                  sin(inner_last_bevel_start_A_last_angle_bisector);

                if (coord_A_bevel_start < spline_start_A_bevel_start) {
                    r_gon_parameter +=
                        l_angle_bisector_R_l_last_angle_bisector *
                        (l_coord * cos(inner_last_bevel_start_A_last_angle_bisector) * coord_A_bevel_start +
                         0.5f * (1.0f - l_coord * cos(inner_last_bevel_start_A_last_angle_bisector)) *
                             rt_sqr(coord_A_bevel_start) / spline_start_A_bevel_start);
                }
                else {
                    r_gon_parameter +=
                        l_angle_bisector_R_l_last_angle_bisector *
                        (spline_start_A_bevel_start *
                             (0.5f * l_coord * cos(inner_last_bevel_start_A_last_angle_bisector) - 0.5f) +
                         coord_A_bevel_start);
                }
                if (segment_divider_A_coord < last_angle_bisector_A_x_axis)
                    r_gon_parameter *= -1.0f;
                if (normalize_r_gon_parameter) {
                    float normalize_based_on_l_l_angle_bisector =
                        l_last_angle_bisector * tan(inner_last_bevel_start_A_last_angle_bisector) +
                        spline_start_A_bevel_start * (0.5f * l_last_angle_bisector + 0.5f) +
                        r_gon_roundness * inner_last_bevel_start_A_x_axis;
                    float normalize_based_on_l_coord =
                        l_coord * sin(inner_last_bevel_start_A_last_angle_bisector) +
                        spline_start_A_bevel_start *
                            (0.5f * l_coord * cos(inner_last_bevel_start_A_last_angle_bisector) + 0.5f) +
                        r_gon_roundness * inner_last_bevel_start_A_x_axis;
                    r_gon_parameter /= l_angle_bisector_R_l_last_angle_bisector *
                                       rt_mix(normalize_based_on_l_l_angle_bisector,
                                              normalize_based_on_l_coord,
                                              coord_A_bevel_start / inner_last_bevel_start_A_x_axis);
                }
                max_unit_parameter =
                    tan(inner_last_bevel_start_A_last_angle_bisector) +
                    l_angle_bisector_R_l_last_angle_bisector *
                        (spline_start_A_bevel_start * ((0.5f / l_angle_bisector_R_l_last_angle_bisector) + 0.5f) +
                         r_gon_roundness * inner_last_bevel_start_A_x_axis);
                x_axis_A_angle_bisector = segment_id * segment_divider_A_next_segment_divider +
                                          last_angle_bisector_A_x_axis;
            }
            else {
                // Irregular rounded outer part.
                float effective_roundness = 1.0f - tan(segment_divider_A_angle_bisector -
                                                       x_axis_A_outer_last_bevel_start) /
                                                       tan(segment_divider_A_angle_bisector);
                float spline_start_outer_last_bevel_start = (1.0f - effective_roundness) *
                                                            x_axis_A_outer_last_bevel_start;

                float coord_A_bevel_start = x_axis_A_outer_last_bevel_start -
                                            fabs(nearest_segment_divider_MSA_coord);
                r_gon_parameter = l_coord * sin(outer_last_bevel_start_A_angle_bisector);

                if (coord_A_bevel_start < spline_start_outer_last_bevel_start) {
                    r_gon_parameter += l_coord * cos(outer_last_bevel_start_A_angle_bisector) *
                                           coord_A_bevel_start +
                                       0.5f * (1.0f - l_coord * cos(outer_last_bevel_start_A_angle_bisector)) *
                                           rt_sqr(coord_A_bevel_start) / spline_start_outer_last_bevel_start;
                }
                else {
                    r_gon_parameter += spline_start_outer_last_bevel_start *
                                           (0.5f * l_coord * cos(outer_last_bevel_start_A_angle_bisector) - 0.5f) +
                                       coord_A_bevel_start;
                }
                if (segment_divider_A_coord < segment_divider_A_angle_bisector)
                    r_gon_parameter *= -1.0f;
                if (normalize_r_gon_parameter) {
                    float normalize_based_on_l_angle_bisector =
                        l_angle_bisector * tan(outer_last_bevel_start_A_angle_bisector) +
                        spline_start_outer_last_bevel_start * (0.5f * l_angle_bisector + 0.5f) +
                        effective_roundness * x_axis_A_outer_last_bevel_start;
                    float normalize_based_on_l_coord =
                        l_coord * sin(outer_last_bevel_start_A_angle_bisector) +
                        spline_start_outer_last_bevel_start *
                            (0.5f * l_coord * cos(outer_last_bevel_start_A_angle_bisector) + 0.5f) +
                        effective_roundness * x_axis_A_outer_last_bevel_start;
                    r_gon_parameter /= rt_mix(normalize_based_on_l_angle_bisector,
                                              normalize_based_on_l_coord,
                                              coord_A_bevel_start / x_axis_A_outer_last_bevel_start);
                }
                float bevel_start_A_angle_bisector = segment_divider_A_angle_bisector -
                                                     segment_divider_A_bevel_start;
                float spline_start_A_bevel_start = (1.0f - r_gon_roundness) * segment_divider_A_bevel_start;
                max_unit_parameter = tan(bevel_start_A_angle_bisector) + spline_start_A_bevel_start +
                                     r_gon_roundness * segment_divider_A_bevel_start;
                x_axis_A_angle_bisector = segment_id * segment_divider_A_next_segment_divider +
                                          segment_divider_A_angle_bisector;
            }
            return make_float4(l_angle_bisector, r_gon_parameter, max_unit_parameter, x_axis_A_angle_bisector);
        }
    }
}

// calculate_out_variables. Returns (l_angle_bisector [-1 if not normalized],
// r_gon_parameter, max_unit_parameter, x_axis_A_angle_bisector).
K_INLINE float4 rt_out_variables(bool normalize_r_gon_parameter,
                                 float r_gon_sides,
                                 float r_gon_roundness,
                                 float2 coord)
{
    float l_coord = sqrt(rt_sqr(coord.x) + rt_sqr(coord.y));
    float4 out_variables;

    if (rt_fract(r_gon_sides) == 0.0f) {
        float x_axis_A_coord = atan2(coord.y, coord.x) + rt_bool_to_float(coord.y < 0.0f) * RT_2PI_F;
        float segment_divider_A_angle_bisector = RT_PI_F / r_gon_sides;
        float segment_divider_A_next_segment_divider = 2.0f * segment_divider_A_angle_bisector;
        float segment_id = floor(x_axis_A_coord / segment_divider_A_next_segment_divider);
        float segment_divider_A_coord = x_axis_A_coord -
                                        segment_id * segment_divider_A_next_segment_divider;

        if (r_gon_roundness == 0.0f) {
            // Regular straight part.
            float l_angle_bisector = l_coord *
                                     cos(segment_divider_A_angle_bisector - segment_divider_A_coord);

            float r_gon_parameter = l_angle_bisector *
                                    tan(fabs(segment_divider_A_angle_bisector - segment_divider_A_coord));
            if (segment_divider_A_coord < segment_divider_A_angle_bisector)
                r_gon_parameter *= -1.0f;
            if (normalize_r_gon_parameter && (r_gon_sides != 2.0f))
                r_gon_parameter /= l_angle_bisector * tan(segment_divider_A_angle_bisector);
            float max_unit_parameter = (r_gon_sides != 2.0f) ? tan(segment_divider_A_angle_bisector) : 0.0f;
            out_variables = make_float4(l_angle_bisector,
                                        r_gon_parameter,
                                        max_unit_parameter,
                                        segment_id * segment_divider_A_next_segment_divider +
                                            segment_divider_A_angle_bisector);
        }
        else if (r_gon_roundness == 1.0f) {
            // Regular rounded part.
            float r_gon_parameter = fabs(segment_divider_A_angle_bisector - segment_divider_A_coord);
            if (segment_divider_A_coord < segment_divider_A_angle_bisector)
                r_gon_parameter *= -1.0f;
            if (normalize_r_gon_parameter)
                r_gon_parameter /= segment_divider_A_angle_bisector;
            out_variables = make_float4(l_coord,
                                        r_gon_parameter,
                                        segment_divider_A_angle_bisector,
                                        segment_id * segment_divider_A_next_segment_divider +
                                            segment_divider_A_angle_bisector);
        }
        else {
            float segment_divider_A_bevel_start = segment_divider_A_angle_bisector -
                                                  atan((1.0f - r_gon_roundness) *
                                                       tan(segment_divider_A_angle_bisector));
            float bevel_start_A_angle_bisector = segment_divider_A_angle_bisector -
                                                 segment_divider_A_bevel_start;

            if ((segment_divider_A_coord >=
                 segment_divider_A_next_segment_divider - segment_divider_A_bevel_start) ||
                (segment_divider_A_coord < segment_divider_A_bevel_start))
            {
                // Regular rounded part.
                float nearest_segment_divider_SA_coord =
                    segment_divider_A_coord -
                    rt_bool_to_float(segment_divider_A_coord > segment_divider_A_angle_bisector) *
                        segment_divider_A_next_segment_divider;

                float l_circle_center = (1.0f - r_gon_roundness) / cos(segment_divider_A_angle_bisector);
                float l_coord_R_l_bevel_start = cos(nearest_segment_divider_SA_coord) * l_circle_center +
                                                sqrt(rt_sqr(cos(nearest_segment_divider_SA_coord) *
                                                            l_circle_center) +
                                                     rt_sqr(r_gon_roundness) - rt_sqr(l_circle_center));

                float l_angle_bisector = l_coord / l_coord_R_l_bevel_start;
                float spline_start_A_bevel_start = (1.0f - r_gon_roundness) * segment_divider_A_bevel_start;

                float coord_A_bevel_start = segment_divider_A_bevel_start -
                                            fabs(nearest_segment_divider_SA_coord);
                float r_gon_parameter = l_coord * sin(bevel_start_A_angle_bisector);

                if (coord_A_bevel_start < spline_start_A_bevel_start) {
                    r_gon_parameter += l_coord * cos(bevel_start_A_angle_bisector) * coord_A_bevel_start +
                                       0.5f * (1.0f - l_coord * cos(bevel_start_A_angle_bisector)) *
                                           rt_sqr(coord_A_bevel_start) / spline_start_A_bevel_start;
                }
                else {
                    r_gon_parameter += spline_start_A_bevel_start *
                                           (0.5f * l_coord * cos(bevel_start_A_angle_bisector) - 0.5f) +
                                       coord_A_bevel_start;
                }
                if (segment_divider_A_coord < segment_divider_A_angle_bisector)
                    r_gon_parameter *= -1.0f;
                if (normalize_r_gon_parameter) {
                    float normalize_based_on_l_angle_bisector =
                        l_angle_bisector * tan(bevel_start_A_angle_bisector) +
                        spline_start_A_bevel_start * (0.5f * l_angle_bisector + 0.5f) +
                        r_gon_roundness * segment_divider_A_bevel_start;
                    float normalize_based_on_l_coord =
                        l_coord * sin(bevel_start_A_angle_bisector) +
                        spline_start_A_bevel_start * (0.5f * l_coord * cos(bevel_start_A_angle_bisector) + 0.5f) +
                        r_gon_roundness * segment_divider_A_bevel_start;
                    r_gon_parameter /= rt_mix(normalize_based_on_l_angle_bisector,
                                              normalize_based_on_l_coord,
                                              coord_A_bevel_start / segment_divider_A_bevel_start);
                }
                float max_unit_parameter = tan(bevel_start_A_angle_bisector) + spline_start_A_bevel_start +
                                           r_gon_roundness * segment_divider_A_bevel_start;
                out_variables = make_float4(l_angle_bisector,
                                            r_gon_parameter,
                                            max_unit_parameter,
                                            segment_id * segment_divider_A_next_segment_divider +
                                                segment_divider_A_angle_bisector);
            }
            else {
                // Regular straight part.
                float l_angle_bisector = l_coord *
                                         cos(segment_divider_A_angle_bisector - segment_divider_A_coord);
                float spline_start_A_bevel_start = (1.0f - r_gon_roundness) * segment_divider_A_bevel_start;

                float r_gon_parameter = l_angle_bisector *
                                        tan(fabs(segment_divider_A_angle_bisector - segment_divider_A_coord));
                if (segment_divider_A_coord < segment_divider_A_angle_bisector)
                    r_gon_parameter *= -1.0f;
                if (normalize_r_gon_parameter) {
                    float normalize_based_on_l_angle_bisector =
                        l_angle_bisector * tan(bevel_start_A_angle_bisector) +
                        spline_start_A_bevel_start * (0.5f * l_angle_bisector + 0.5f) +
                        r_gon_roundness * segment_divider_A_bevel_start;
                    r_gon_parameter /= normalize_based_on_l_angle_bisector;
                }
                float max_unit_parameter = tan(bevel_start_A_angle_bisector) + spline_start_A_bevel_start +
                                           r_gon_roundness * segment_divider_A_bevel_start;
                out_variables = make_float4(l_angle_bisector,
                                            r_gon_parameter,
                                            max_unit_parameter,
                                            segment_id * segment_divider_A_next_segment_divider +
                                                segment_divider_A_angle_bisector);
            }
        }
    }
    else {
        if (r_gon_roundness == 0.0f) {
            float x_axis_A_coord = atan2(coord.y, coord.x) + rt_bool_to_float(coord.y < 0.0f) * RT_2PI_F;
            float segment_divider_A_angle_bisector = RT_PI_F / r_gon_sides;
            float segment_divider_A_next_segment_divider = 2.0f * segment_divider_A_angle_bisector;
            float segment_id = floor(x_axis_A_coord / segment_divider_A_next_segment_divider);
            float segment_divider_A_coord = x_axis_A_coord -
                                            segment_id * segment_divider_A_next_segment_divider;

            float last_angle_bisector_A_x_axis = RT_PI_F -
                                                 floor(r_gon_sides) * segment_divider_A_angle_bisector;
            float last_segment_divider_A_x_axis = 2.0f * last_angle_bisector_A_x_axis;

            if (x_axis_A_coord < RT_2PI_F - last_segment_divider_A_x_axis) {
                // Regular straight part.
                float l_angle_bisector = l_coord *
                                         cos(segment_divider_A_angle_bisector - segment_divider_A_coord);
                float r_gon_parameter = l_angle_bisector *
                                        tan(fabs(segment_divider_A_angle_bisector - segment_divider_A_coord));
                if (segment_divider_A_coord < segment_divider_A_angle_bisector)
                    r_gon_parameter *= -1.0f;
                if (normalize_r_gon_parameter)
                    r_gon_parameter /= l_angle_bisector * tan(segment_divider_A_angle_bisector);
                float max_unit_parameter = tan(segment_divider_A_angle_bisector);
                out_variables = make_float4(l_angle_bisector,
                                            r_gon_parameter,
                                            max_unit_parameter,
                                            segment_id * segment_divider_A_next_segment_divider +
                                                segment_divider_A_angle_bisector);
            }
            else {
                // Irregular straight part.
                float l_angle_bisector_R_l_last_angle_bisector = cos(segment_divider_A_angle_bisector) /
                                                                 cos(last_angle_bisector_A_x_axis);
                float l_last_angle_bisector = l_coord *
                                              cos(last_angle_bisector_A_x_axis - segment_divider_A_coord);

                float l_angle_bisector = l_angle_bisector_R_l_last_angle_bisector * l_last_angle_bisector;

                float r_gon_parameter = l_angle_bisector_R_l_last_angle_bisector * l_last_angle_bisector *
                                        tan(fabs(last_angle_bisector_A_x_axis - segment_divider_A_coord));
                if (segment_divider_A_coord < last_angle_bisector_A_x_axis)
                    r_gon_parameter *= -1.0f;
                if (normalize_r_gon_parameter) {
                    r_gon_parameter /= l_angle_bisector_R_l_last_angle_bisector * l_last_angle_bisector *
                                       tan(last_angle_bisector_A_x_axis);
                }
                float max_unit_parameter = tan(last_angle_bisector_A_x_axis);
                out_variables = make_float4(l_angle_bisector,
                                            r_gon_parameter,
                                            max_unit_parameter,
                                            segment_id * segment_divider_A_next_segment_divider +
                                                last_angle_bisector_A_x_axis);
            }
        }
        else {
            // The full-roundness shortcut exists only in Blender's geometry
            // nodes; SVM always takes the general path.
            out_variables = rt_out_variables_irregular_circular(
                normalize_r_gon_parameter, r_gon_sides, r_gon_roundness, coord, l_coord);
        }
    }

    if ((coord.x == 0.0f) && (coord.y == 0.0f)) {
        // r_gon_parameter is defined as 0 at the origin.
        out_variables.y = 0.0f;
    }

    if (normalize_r_gon_parameter) {
        // Map r_gon_parameter from [-1, 1] to [0, 1].
        out_variables.y = 0.5f * out_variables.y + 0.5f;
    }
    else {
        out_variables.x -= 1.0f;
    }

    return out_variables;
}

// calculate_out_segment_id.
K_INLINE float rt_out_segment_id(float r_gon_sides, float2 coord)
{
    return floor(r_gon_sides *
                 ((atan2(coord.y, coord.x) / RT_2PI_F) + rt_bool_to_float(coord.y < 0.0f)));
}

// svm_node_radial_tiling minus stack I/O. Blender node "Radial Tiling":
// inputs Vector, Sides, Roundness; option Normalize (use_normalize);
// outputs Segment Coordinates, Segment ID, Segment Width
// (max_unit_parameter), Segment Rotation (x_axis_angle_bisector).
// Wanted outputs do not depend on which other outputs are wanted.
K_INLINE void svm_radial_tiling(float3 vector,
                                float sides,
                                float roundness,
                                bool normalize,
                                bool want_segment_coordinates,
                                bool want_segment_id,
                                bool want_max_unit_parameter,
                                bool want_x_axis_angle_bisector,
                                K_OUT(float3) segment_coordinates,
                                K_OUT(float) segment_id,
                                K_OUT(float) max_unit_parameter,
                                K_OUT(float) x_axis_angle_bisector)
{
    segment_coordinates = make_float3(0.0f, 0.0f, 0.0f);
    segment_id = 0.0f;
    max_unit_parameter = 0.0f;
    x_axis_angle_bisector = 0.0f;

    float2 coord = make_float2(vector.x, vector.y);

    if (want_segment_coordinates || want_max_unit_parameter || want_x_axis_angle_bisector) {
        float4 out_variables = rt_out_variables(normalize,
                                                rt_fmaxf(sides, 2.0f),
                                                rt_clamp(roundness, 0.0f, 1.0f),
                                                coord);
        if (want_segment_coordinates)
            segment_coordinates = make_float3(out_variables.y, out_variables.x, 0.0f);
        if (want_max_unit_parameter)
            max_unit_parameter = out_variables.z;
        if (want_x_axis_angle_bisector)
            x_axis_angle_bisector = out_variables.w;
    }

    if (want_segment_id)
        segment_id = rt_out_segment_id(rt_fmaxf(sides, 2.0f), coord);
}

K_NAMESPACE_END

#endif
