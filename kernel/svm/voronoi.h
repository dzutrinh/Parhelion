// Voronoi Texture node, ported from Cycles 5.2 (kernel/svm/voronoi.h,
// kernel/svm/types.h, util/math*.h; Apache-2.0, porting approved). Smooth F1
// and Distance to Edge are based on Inigo Quilez's work (MIT), as in Cycles.
//
// 1D-4D, features F1 / F2 / Smooth F1 / Distance to Edge / N-Sphere Radius,
// metrics Euclidean / Manhattan / Chebychev / Minkowski, fractal octaves and
// Normalize. Operation order and constants follow Cycles' GPU (Metal) path so
// results match Cycles renders. Integer cell coordinates are separate int
// components (int vectors are not portable here). Cycles' templates over the
// coordinate type are replaced by overloads; the fractal loops take the
// coordinate packed in a float4 (1D: x; 2D: xy; 3D: xyz; 4D: xyzw) and
// dispatch on the dimension count. Local names follow Cycles for diffing.

#ifndef PARHELION_KERNEL_SVM_VORONOI_H
#define PARHELION_KERNEL_SVM_VORONOI_H

#include "../compat.h"
#include "hash.h"
#include "math.h"

K_NAMESPACE_BEGIN

// Features (Cycles NodeVoronoiFeature).
#define K_VORONOI_F1 0u
#define K_VORONOI_F2 1u
#define K_VORONOI_SMOOTH_F1 2u
#define K_VORONOI_DISTANCE_TO_EDGE 3u
#define K_VORONOI_N_SPHERE_RADIUS 4u

// Distance metrics (Cycles NodeVoronoiDistanceMetric).
#define K_VORONOI_EUCLIDEAN 0u
#define K_VORONOI_MANHATTAN 1u
#define K_VORONOI_CHEBYCHEV 2u
#define K_VORONOI_MINKOWSKI 3u

#define K_VORONOI_FLT_MAX 3.402823466e+38f

struct VoronoiParams {
    float scale;
    float detail;
    float roughness;
    float lacunarity;
    float smoothness;
    float exponent;
    float randomness;
    float max_distance;
    bool normalize;
    uint feature;
    uint metric;
};

struct VoronoiOutput {
    float distance;
    float3 color;
    float4 position;
};

K_INLINE VoronoiOutput voronoi_output_zero()
{
    VoronoiOutput o;
    o.distance = 0.0f;
    o.color = make_float3(0.0f, 0.0f, 0.0f);
    o.position = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return o;
}

// ------------------------------------------------------------ helpers

K_INLINE float voronoi_mix(float a, float b, float t) { return a + t * (b - a); }
K_INLINE float2 voronoi_mix(float2 a, float2 b, float t) { return a + t * (b - a); }
K_INLINE float3 voronoi_mix(float3 a, float3 b, float t) { return a + t * (b - a); }
K_INLINE float4 voronoi_mix(float4 a, float4 b, float t) { return a + t * (b - a); }

K_INLINE float voronoi_smoothstep(float edge0, float edge1, float x)
{
    if (x < edge0)
        return 0.0f;
    if (x >= edge1)
        return 1.0f;
    float t = (x - edge0) / (edge1 - edge0);
    return (3.0f - 2.0f * t) * (t * t);
}

K_INLINE float2 voronoi_floor(float2 a) { return make_float2(floor(a.x), floor(a.y)); }
K_INLINE float3 voronoi_floor(float3 a) { return make_float3(floor(a.x), floor(a.y), floor(a.z)); }
K_INLINE float4 voronoi_floor(float4 a) { return make_float4(floor(a.x), floor(a.y), floor(a.z), floor(a.w)); }

// Euclidean length: native for 2D/3D (Cycles uses Metal's distance), and
// Cycles' own sqrt(dot) for 4D.
K_INLINE float voronoi_len(float2 a) { return length(a); }
K_INLINE float voronoi_len(float3 a) { return length(a); }
K_INLINE float voronoi_len(float4 a) { return sqrt(dot(a, a)); }

// Cycles: native normalize for 2D/3D, a / len(a) for 4D.
K_INLINE float2 voronoi_normalize(float2 a) { return normalize(a); }
K_INLINE float3 voronoi_normalize(float3 a) { return normalize(a); }
K_INLINE float4 voronoi_normalize(float4 a) { return a / voronoi_len(a); }

// ------------------------------------------------------------ distances

K_INLINE float voronoi_distance(float a, float b) { return fabs(b - a); }

K_INLINE float voronoi_distance(float2 a, float2 b, K_THREAD_REF(VoronoiParams) params)
{
    float2 d = a - b;
    float x = fabs(d.x), y = fabs(d.y);
    if (params.metric == K_VORONOI_EUCLIDEAN)
        return voronoi_len(d);
    if (params.metric == K_VORONOI_MANHATTAN)
        return x + y;
    if (params.metric == K_VORONOI_CHEBYCHEV)
        return max(x, y);
    if (params.metric == K_VORONOI_MINKOWSKI)
        return pow(pow(x, params.exponent) + pow(y, params.exponent), 1.0f / params.exponent);
    return 0.0f;
}

K_INLINE float voronoi_distance(float3 a, float3 b, K_THREAD_REF(VoronoiParams) params)
{
    float3 d = a - b;
    float x = fabs(d.x), y = fabs(d.y), z = fabs(d.z);
    if (params.metric == K_VORONOI_EUCLIDEAN)
        return voronoi_len(d);
    if (params.metric == K_VORONOI_MANHATTAN)
        return x + y + z;
    if (params.metric == K_VORONOI_CHEBYCHEV)
        return max(max(x, y), z);
    if (params.metric == K_VORONOI_MINKOWSKI)
        return pow(pow(x, params.exponent) + pow(y, params.exponent) + pow(z, params.exponent),
                   1.0f / params.exponent);
    return 0.0f;
}

K_INLINE float voronoi_distance(float4 a, float4 b, K_THREAD_REF(VoronoiParams) params)
{
    float4 d = a - b;
    float x = fabs(d.x), y = fabs(d.y), z = fabs(d.z), w = fabs(d.w);
    if (params.metric == K_VORONOI_EUCLIDEAN)
        return voronoi_len(d);
    if (params.metric == K_VORONOI_MANHATTAN)
        return x + y + z + w;
    if (params.metric == K_VORONOI_CHEBYCHEV)
        return max(max(x, y), max(z, w));
    if (params.metric == K_VORONOI_MINKOWSKI)
        return pow(pow(x, params.exponent) + pow(y, params.exponent) + pow(z, params.exponent) +
                       pow(w, params.exponent),
                   1.0f / params.exponent);
    return 0.0f;
}

// Cheaper distance with the same ordering (squared Euclidean, Minkowski
// without the root).
K_INLINE float voronoi_distance_bound(float2 a, float2 b, K_THREAD_REF(VoronoiParams) params)
{
    float2 d = a - b;
    float x = fabs(d.x), y = fabs(d.y);
    if (params.metric == K_VORONOI_EUCLIDEAN)
        return dot(d, d);
    if (params.metric == K_VORONOI_MANHATTAN)
        return x + y;
    if (params.metric == K_VORONOI_CHEBYCHEV)
        return max(x, y);
    if (params.metric == K_VORONOI_MINKOWSKI)
        return pow(x, params.exponent) + pow(y, params.exponent);
    return 0.0f;
}

K_INLINE float voronoi_distance_bound(float3 a, float3 b, K_THREAD_REF(VoronoiParams) params)
{
    float3 d = a - b;
    float x = fabs(d.x), y = fabs(d.y), z = fabs(d.z);
    if (params.metric == K_VORONOI_EUCLIDEAN)
        return dot(d, d);
    if (params.metric == K_VORONOI_MANHATTAN)
        return x + y + z;
    if (params.metric == K_VORONOI_CHEBYCHEV)
        return max(max(x, y), z);
    if (params.metric == K_VORONOI_MINKOWSKI)
        return pow(x, params.exponent) + pow(y, params.exponent) + pow(z, params.exponent);
    return 0.0f;
}

K_INLINE float voronoi_distance_bound(float4 a, float4 b, K_THREAD_REF(VoronoiParams) params)
{
    float4 d = a - b;
    float x = fabs(d.x), y = fabs(d.y), z = fabs(d.z), w = fabs(d.w);
    if (params.metric == K_VORONOI_EUCLIDEAN)
        return dot(d, d);
    if (params.metric == K_VORONOI_MANHATTAN)
        return x + y + z + w;
    if (params.metric == K_VORONOI_CHEBYCHEV)
        return max(max(x, y), max(z, w));
    if (params.metric == K_VORONOI_MINKOWSKI)
        return pow(x, params.exponent) + pow(y, params.exponent) + pow(z, params.exponent) +
               pow(w, params.exponent);
    return 0.0f;
}

// ------------------------------------------------------------ 1D

K_INLINE float4 voronoi_position(float coord) { return make_float4(0.0f, 0.0f, 0.0f, coord); }

K_INLINE VoronoiOutput voronoi_f1(K_THREAD_REF(VoronoiParams) params, float coord)
{
    float cellPosition = floor(coord);
    float localPosition = coord - cellPosition;

    float minDistance = K_VORONOI_FLT_MAX;
    float targetOffset = 0.0f;
    float targetPosition = 0.0f;
    for (int i = -1; i <= 1; i++) {
        float cellOffset = float(i);
        float pointPosition = cellOffset + hash_float_to_float(cellPosition + cellOffset) * params.randomness;
        float distanceToPoint = voronoi_distance(pointPosition, localPosition);
        if (distanceToPoint < minDistance) {
            targetOffset = cellOffset;
            minDistance = distanceToPoint;
            targetPosition = pointPosition;
        }
    }

    VoronoiOutput octave;
    octave.distance = minDistance;
    octave.color = hash_float_to_float3(cellPosition + targetOffset);
    octave.position = voronoi_position(targetPosition + cellPosition);
    return octave;
}

K_INLINE VoronoiOutput voronoi_smooth_f1(K_THREAD_REF(VoronoiParams) params, float coord)
{
    float cellPosition = floor(coord);
    float localPosition = coord - cellPosition;

    float smoothDistance = 0.0f;
    float smoothPosition = 0.0f;
    float3 smoothColor = make_float3(0.0f, 0.0f, 0.0f);
    float h = -1.0f;
    for (int i = -2; i <= 2; i++) {
        float cellOffset = float(i);
        float pointPosition = cellOffset + hash_float_to_float(cellPosition + cellOffset) * params.randomness;
        float distanceToPoint = voronoi_distance(pointPosition, localPosition);
        h = h == -1.0f ? 1.0f
                       : voronoi_smoothstep(0.0f, 1.0f,
                                            0.5f + 0.5f * (smoothDistance - distanceToPoint) / params.smoothness);
        float correctionFactor = params.smoothness * h * (1.0f - h);
        smoothDistance = voronoi_mix(smoothDistance, distanceToPoint, h) - correctionFactor;
        correctionFactor /= 1.0f + 3.0f * params.smoothness;
        float3 cellColor = hash_float_to_float3(cellPosition + cellOffset);
        smoothColor = voronoi_mix(smoothColor, cellColor, h) - correctionFactor;
        smoothPosition = voronoi_mix(smoothPosition, pointPosition, h) - correctionFactor;
    }

    VoronoiOutput octave;
    octave.distance = smoothDistance;
    octave.color = smoothColor;
    octave.position = voronoi_position(cellPosition + smoothPosition);
    return octave;
}

K_INLINE VoronoiOutput voronoi_f2(K_THREAD_REF(VoronoiParams) params, float coord)
{
    float cellPosition = floor(coord);
    float localPosition = coord - cellPosition;

    float distanceF1 = K_VORONOI_FLT_MAX;
    float distanceF2 = K_VORONOI_FLT_MAX;
    float offsetF1 = 0.0f;
    float positionF1 = 0.0f;
    float offsetF2 = 0.0f;
    float positionF2 = 0.0f;
    for (int i = -1; i <= 1; i++) {
        float cellOffset = float(i);
        float pointPosition = cellOffset + hash_float_to_float(cellPosition + cellOffset) * params.randomness;
        float distanceToPoint = voronoi_distance(pointPosition, localPosition);
        if (distanceToPoint < distanceF1) {
            distanceF2 = distanceF1;
            distanceF1 = distanceToPoint;
            offsetF2 = offsetF1;
            offsetF1 = cellOffset;
            positionF2 = positionF1;
            positionF1 = pointPosition;
        }
        else if (distanceToPoint < distanceF2) {
            distanceF2 = distanceToPoint;
            offsetF2 = cellOffset;
            positionF2 = pointPosition;
        }
    }

    VoronoiOutput octave;
    octave.distance = distanceF2;
    octave.color = hash_float_to_float3(cellPosition + offsetF2);
    octave.position = voronoi_position(positionF2 + cellPosition);
    return octave;
}

K_INLINE float voronoi_distance_to_edge(K_THREAD_REF(VoronoiParams) params, float coord)
{
    float cellPosition = floor(coord);
    float localPosition = coord - cellPosition;

    float midPointPosition = hash_float_to_float(cellPosition) * params.randomness;
    float leftPointPosition = -1.0f + hash_float_to_float(cellPosition - 1.0f) * params.randomness;
    float rightPointPosition = 1.0f + hash_float_to_float(cellPosition + 1.0f) * params.randomness;
    float distanceToMidLeft = fabs((midPointPosition + leftPointPosition) / 2.0f - localPosition);
    float distanceToMidRight = fabs((midPointPosition + rightPointPosition) / 2.0f - localPosition);

    return min(distanceToMidLeft, distanceToMidRight);
}

K_INLINE float voronoi_n_sphere_radius(K_THREAD_REF(VoronoiParams) params, float coord)
{
    float cellPosition = floor(coord);
    float localPosition = coord - cellPosition;

    float closestPoint = 0.0f;
    float closestPointOffset = 0.0f;
    float minDistance = K_VORONOI_FLT_MAX;
    for (int i = -1; i <= 1; i++) {
        float cellOffset = float(i);
        float pointPosition = cellOffset + hash_float_to_float(cellPosition + cellOffset) * params.randomness;
        float distanceToPoint = fabs(pointPosition - localPosition);
        if (distanceToPoint < minDistance) {
            minDistance = distanceToPoint;
            closestPoint = pointPosition;
            closestPointOffset = cellOffset;
        }
    }

    minDistance = K_VORONOI_FLT_MAX;
    float closestPointToClosestPoint = 0.0f;
    for (int i = -1; i <= 1; i++) {
        if (i == 0)
            continue;
        float cellOffset = float(i) + closestPointOffset;
        float pointPosition = cellOffset + hash_float_to_float(cellPosition + cellOffset) * params.randomness;
        float distanceToPoint = fabs(closestPoint - pointPosition);
        if (distanceToPoint < minDistance) {
            minDistance = distanceToPoint;
            closestPointToClosestPoint = pointPosition;
        }
    }

    return fabs(closestPointToClosestPoint - closestPoint) / 2.0f;
}

// ------------------------------------------------------------ 2D

K_INLINE float4 voronoi_position(float2 coord) { return make_float4(coord.x, coord.y, 0.0f, 0.0f); }

K_INLINE VoronoiOutput voronoi_f1(K_THREAD_REF(VoronoiParams) params, float2 coord)
{
    float2 cellPosition_f = voronoi_floor(coord);
    float2 localPosition = coord - cellPosition_f;
    int cx = int(cellPosition_f.x), cy = int(cellPosition_f.y);

    float minDistance = K_VORONOI_FLT_MAX;
    int tx = 0, ty = 0;
    float2 targetPosition = make_float2(0.0f, 0.0f);
    for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
            float2 pointPosition =
                make_float2(float(i), float(j)) + hash_int2_to_float2(cx + i, cy + j) * params.randomness;
            float distanceToPoint = voronoi_distance_bound(pointPosition, localPosition, params);
            if (distanceToPoint < minDistance) {
                tx = i;
                ty = j;
                minDistance = distanceToPoint;
                targetPosition = pointPosition;
            }
        }
    }

    VoronoiOutput octave;
    octave.distance = voronoi_distance(targetPosition, localPosition, params);
    octave.color = hash_int2_to_float3(cx + tx, cy + ty);
    octave.position = voronoi_position(targetPosition + cellPosition_f);
    return octave;
}

K_INLINE VoronoiOutput voronoi_smooth_f1(K_THREAD_REF(VoronoiParams) params, float2 coord)
{
    float2 cellPosition_f = voronoi_floor(coord);
    float2 localPosition = coord - cellPosition_f;
    int cx = int(cellPosition_f.x), cy = int(cellPosition_f.y);

    float smoothDistance = 0.0f;
    float3 smoothColor = make_float3(0.0f, 0.0f, 0.0f);
    float2 smoothPosition = make_float2(0.0f, 0.0f);
    float h = -1.0f;
    for (int j = -2; j <= 2; j++) {
        for (int i = -2; i <= 2; i++) {
            float2 pointPosition =
                make_float2(float(i), float(j)) + hash_int2_to_float2(cx + i, cy + j) * params.randomness;
            float distanceToPoint = voronoi_distance(pointPosition, localPosition, params);
            h = h == -1.0f ? 1.0f
                           : voronoi_smoothstep(0.0f, 1.0f,
                                                0.5f + 0.5f * (smoothDistance - distanceToPoint) / params.smoothness);
            float correctionFactor = params.smoothness * h * (1.0f - h);
            smoothDistance = voronoi_mix(smoothDistance, distanceToPoint, h) - correctionFactor;
            correctionFactor /= 1.0f + 3.0f * params.smoothness;
            float3 cellColor = hash_int2_to_float3(cx + i, cy + j);
            smoothColor = voronoi_mix(smoothColor, cellColor, h) - correctionFactor;
            smoothPosition = voronoi_mix(smoothPosition, pointPosition, h) - correctionFactor;
        }
    }

    VoronoiOutput octave;
    octave.distance = smoothDistance;
    octave.color = smoothColor;
    octave.position = voronoi_position(cellPosition_f + smoothPosition);
    return octave;
}

K_INLINE VoronoiOutput voronoi_f2(K_THREAD_REF(VoronoiParams) params, float2 coord)
{
    float2 cellPosition_f = voronoi_floor(coord);
    float2 localPosition = coord - cellPosition_f;
    int cx = int(cellPosition_f.x), cy = int(cellPosition_f.y);

    float distanceF1 = K_VORONOI_FLT_MAX;
    float distanceF2 = K_VORONOI_FLT_MAX;
    int f1x = 0, f1y = 0;
    float2 positionF1 = make_float2(0.0f, 0.0f);
    int f2x = 0, f2y = 0;
    float2 positionF2 = make_float2(0.0f, 0.0f);
    for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
            float2 pointPosition =
                make_float2(float(i), float(j)) + hash_int2_to_float2(cx + i, cy + j) * params.randomness;
            float distanceToPoint = voronoi_distance(pointPosition, localPosition, params);
            if (distanceToPoint < distanceF1) {
                distanceF2 = distanceF1;
                distanceF1 = distanceToPoint;
                f2x = f1x;
                f2y = f1y;
                f1x = i;
                f1y = j;
                positionF2 = positionF1;
                positionF1 = pointPosition;
            }
            else if (distanceToPoint < distanceF2) {
                distanceF2 = distanceToPoint;
                f2x = i;
                f2y = j;
                positionF2 = pointPosition;
            }
        }
    }

    VoronoiOutput octave;
    octave.distance = distanceF2;
    octave.color = hash_int2_to_float3(cx + f2x, cy + f2y);
    octave.position = voronoi_position(positionF2 + cellPosition_f);
    return octave;
}

K_INLINE float voronoi_distance_to_edge(K_THREAD_REF(VoronoiParams) params, float2 coord)
{
    float2 cellPosition_f = voronoi_floor(coord);
    float2 localPosition = coord - cellPosition_f;
    int cx = int(cellPosition_f.x), cy = int(cellPosition_f.y);

    float2 vectorToClosest = make_float2(0.0f, 0.0f);
    float minDistance = K_VORONOI_FLT_MAX;
    for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
            float2 vectorToPoint = make_float2(float(i), float(j)) +
                                   hash_int2_to_float2(cx + i, cy + j) * params.randomness - localPosition;
            float distanceToPoint = dot(vectorToPoint, vectorToPoint);
            if (distanceToPoint < minDistance) {
                minDistance = distanceToPoint;
                vectorToClosest = vectorToPoint;
            }
        }
    }

    minDistance = K_VORONOI_FLT_MAX;
    for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
            float2 vectorToPoint = make_float2(float(i), float(j)) +
                                   hash_int2_to_float2(cx + i, cy + j) * params.randomness - localPosition;
            float2 perpendicularToEdge = vectorToPoint - vectorToClosest;
            if (dot(perpendicularToEdge, perpendicularToEdge) > 0.0001f) {
                float distanceToEdge =
                    dot((vectorToClosest + vectorToPoint) / 2.0f, voronoi_normalize(perpendicularToEdge));
                minDistance = min(minDistance, distanceToEdge);
            }
        }
    }

    return minDistance;
}

K_INLINE float voronoi_n_sphere_radius(K_THREAD_REF(VoronoiParams) params, float2 coord)
{
    float2 cellPosition_f = voronoi_floor(coord);
    float2 localPosition = coord - cellPosition_f;
    int cx = int(cellPosition_f.x), cy = int(cellPosition_f.y);

    float2 closestPoint = make_float2(0.0f, 0.0f);
    int ox = 0, oy = 0;
    float minDistanceSq = K_VORONOI_FLT_MAX;
    for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
            float2 pointPosition =
                make_float2(float(i), float(j)) + hash_int2_to_float2(cx + i, cy + j) * params.randomness;
            float2 d = pointPosition - localPosition;
            float distanceToPointSq = dot(d, d);
            if (distanceToPointSq < minDistanceSq) {
                minDistanceSq = distanceToPointSq;
                closestPoint = pointPosition;
                ox = i;
                oy = j;
            }
        }
    }

    minDistanceSq = K_VORONOI_FLT_MAX;
    float2 closestPointToClosestPoint = make_float2(0.0f, 0.0f);
    for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
            if (i == 0 && j == 0)
                continue;
            int ii = i + ox, jj = j + oy;
            float2 pointPosition =
                make_float2(float(ii), float(jj)) + hash_int2_to_float2(cx + ii, cy + jj) * params.randomness;
            float2 d = closestPoint - pointPosition;
            float distanceToPointSq = dot(d, d);
            if (distanceToPointSq < minDistanceSq) {
                minDistanceSq = distanceToPointSq;
                closestPointToClosestPoint = pointPosition;
            }
        }
    }

    return voronoi_len(closestPointToClosestPoint - closestPoint) / 2.0f;
}

// ------------------------------------------------------------ 3D

// w = 1 as in Cycles' make_float4(float3); it leaks into the W output.
K_INLINE float4 voronoi_position(float3 coord) { return make_float4(coord.x, coord.y, coord.z, 1.0f); }

K_INLINE VoronoiOutput voronoi_f1(K_THREAD_REF(VoronoiParams) params, float3 coord)
{
    float3 cellPosition_f = voronoi_floor(coord);
    float3 localPosition = coord - cellPosition_f;
    int cx = int(cellPosition_f.x), cy = int(cellPosition_f.y), cz = int(cellPosition_f.z);

    float minDistance = K_VORONOI_FLT_MAX;
    int tx = 0, ty = 0, tz = 0;
    float3 targetPosition = make_float3(0.0f, 0.0f, 0.0f);
    for (int k = -1; k <= 1; k++) {
        for (int j = -1; j <= 1; j++) {
            for (int i = -1; i <= 1; i++) {
                float3 pointPosition = make_float3(float(i), float(j), float(k)) +
                                       hash_int3_to_float3(cx + i, cy + j, cz + k) * params.randomness;
                float distanceToPoint = voronoi_distance_bound(pointPosition, localPosition, params);
                if (distanceToPoint < minDistance) {
                    tx = i;
                    ty = j;
                    tz = k;
                    minDistance = distanceToPoint;
                    targetPosition = pointPosition;
                }
            }
        }
    }

    VoronoiOutput octave;
    octave.distance = voronoi_distance(targetPosition, localPosition, params);
    octave.color = hash_int3_to_float3(cx + tx, cy + ty, cz + tz);
    octave.position = voronoi_position(targetPosition + cellPosition_f);
    return octave;
}

K_INLINE VoronoiOutput voronoi_smooth_f1(K_THREAD_REF(VoronoiParams) params, float3 coord)
{
    float3 cellPosition_f = voronoi_floor(coord);
    float3 localPosition = coord - cellPosition_f;
    int cx = int(cellPosition_f.x), cy = int(cellPosition_f.y), cz = int(cellPosition_f.z);

    float smoothDistance = 0.0f;
    float3 smoothColor = make_float3(0.0f, 0.0f, 0.0f);
    float3 smoothPosition = make_float3(0.0f, 0.0f, 0.0f);
    float h = -1.0f;
    for (int k = -2; k <= 2; k++) {
        for (int j = -2; j <= 2; j++) {
            for (int i = -2; i <= 2; i++) {
                float3 pointPosition = make_float3(float(i), float(j), float(k)) +
                                       hash_int3_to_float3(cx + i, cy + j, cz + k) * params.randomness;
                float distanceToPoint = voronoi_distance(pointPosition, localPosition, params);
                h = h == -1.0f
                        ? 1.0f
                        : voronoi_smoothstep(0.0f, 1.0f,
                                             0.5f + 0.5f * (smoothDistance - distanceToPoint) / params.smoothness);
                float correctionFactor = params.smoothness * h * (1.0f - h);
                smoothDistance = voronoi_mix(smoothDistance, distanceToPoint, h) - correctionFactor;
                correctionFactor /= 1.0f + 3.0f * params.smoothness;
                float3 cellColor = hash_int3_to_float3(cx + i, cy + j, cz + k);
                smoothColor = voronoi_mix(smoothColor, cellColor, h) - correctionFactor;
                smoothPosition = voronoi_mix(smoothPosition, pointPosition, h) - correctionFactor;
            }
        }
    }

    VoronoiOutput octave;
    octave.distance = smoothDistance;
    octave.color = smoothColor;
    octave.position = voronoi_position(cellPosition_f + smoothPosition);
    return octave;
}

K_INLINE VoronoiOutput voronoi_f2(K_THREAD_REF(VoronoiParams) params, float3 coord)
{
    float3 cellPosition_f = voronoi_floor(coord);
    float3 localPosition = coord - cellPosition_f;
    int cx = int(cellPosition_f.x), cy = int(cellPosition_f.y), cz = int(cellPosition_f.z);

    float distanceF1 = K_VORONOI_FLT_MAX;
    float distanceF2 = K_VORONOI_FLT_MAX;
    int f1x = 0, f1y = 0, f1z = 0;
    float3 positionF1 = make_float3(0.0f, 0.0f, 0.0f);
    int f2x = 0, f2y = 0, f2z = 0;
    float3 positionF2 = make_float3(0.0f, 0.0f, 0.0f);
    for (int k = -1; k <= 1; k++) {
        for (int j = -1; j <= 1; j++) {
            for (int i = -1; i <= 1; i++) {
                float3 pointPosition = make_float3(float(i), float(j), float(k)) +
                                       hash_int3_to_float3(cx + i, cy + j, cz + k) * params.randomness;
                float distanceToPoint = voronoi_distance(pointPosition, localPosition, params);
                if (distanceToPoint < distanceF1) {
                    distanceF2 = distanceF1;
                    distanceF1 = distanceToPoint;
                    f2x = f1x;
                    f2y = f1y;
                    f2z = f1z;
                    f1x = i;
                    f1y = j;
                    f1z = k;
                    positionF2 = positionF1;
                    positionF1 = pointPosition;
                }
                else if (distanceToPoint < distanceF2) {
                    distanceF2 = distanceToPoint;
                    f2x = i;
                    f2y = j;
                    f2z = k;
                    positionF2 = pointPosition;
                }
            }
        }
    }

    VoronoiOutput octave;
    octave.distance = distanceF2;
    octave.color = hash_int3_to_float3(cx + f2x, cy + f2y, cz + f2z);
    octave.position = voronoi_position(positionF2 + cellPosition_f);
    return octave;
}

K_INLINE float voronoi_distance_to_edge(K_THREAD_REF(VoronoiParams) params, float3 coord)
{
    float3 cellPosition_f = voronoi_floor(coord);
    float3 localPosition = coord - cellPosition_f;
    int cx = int(cellPosition_f.x), cy = int(cellPosition_f.y), cz = int(cellPosition_f.z);

    float3 vectorToClosest = make_float3(0.0f, 0.0f, 0.0f);
    float minDistance = K_VORONOI_FLT_MAX;
    for (int k = -1; k <= 1; k++) {
        for (int j = -1; j <= 1; j++) {
            for (int i = -1; i <= 1; i++) {
                float3 vectorToPoint = make_float3(float(i), float(j), float(k)) +
                                       hash_int3_to_float3(cx + i, cy + j, cz + k) * params.randomness -
                                       localPosition;
                float distanceToPoint = dot(vectorToPoint, vectorToPoint);
                if (distanceToPoint < minDistance) {
                    minDistance = distanceToPoint;
                    vectorToClosest = vectorToPoint;
                }
            }
        }
    }

    minDistance = K_VORONOI_FLT_MAX;
    for (int k = -1; k <= 1; k++) {
        for (int j = -1; j <= 1; j++) {
            for (int i = -1; i <= 1; i++) {
                float3 vectorToPoint = make_float3(float(i), float(j), float(k)) +
                                       hash_int3_to_float3(cx + i, cy + j, cz + k) * params.randomness -
                                       localPosition;
                float3 perpendicularToEdge = vectorToPoint - vectorToClosest;
                if (dot(perpendicularToEdge, perpendicularToEdge) > 0.0001f) {
                    float distanceToEdge =
                        dot((vectorToClosest + vectorToPoint) / 2.0f, voronoi_normalize(perpendicularToEdge));
                    minDistance = min(minDistance, distanceToEdge);
                }
            }
        }
    }

    return minDistance;
}

K_INLINE float voronoi_n_sphere_radius(K_THREAD_REF(VoronoiParams) params, float3 coord)
{
    float3 cellPosition_f = voronoi_floor(coord);
    float3 localPosition = coord - cellPosition_f;
    int cx = int(cellPosition_f.x), cy = int(cellPosition_f.y), cz = int(cellPosition_f.z);

    float3 closestPoint = make_float3(0.0f, 0.0f, 0.0f);
    int ox = 0, oy = 0, oz = 0;
    float minDistanceSq = K_VORONOI_FLT_MAX;
    for (int k = -1; k <= 1; k++) {
        for (int j = -1; j <= 1; j++) {
            for (int i = -1; i <= 1; i++) {
                float3 pointPosition = make_float3(float(i), float(j), float(k)) +
                                       hash_int3_to_float3(cx + i, cy + j, cz + k) * params.randomness;
                float3 d = pointPosition - localPosition;
                float distanceToPointSq = dot(d, d);
                if (distanceToPointSq < minDistanceSq) {
                    minDistanceSq = distanceToPointSq;
                    closestPoint = pointPosition;
                    ox = i;
                    oy = j;
                    oz = k;
                }
            }
        }
    }

    minDistanceSq = K_VORONOI_FLT_MAX;
    float3 closestPointToClosestPoint = make_float3(0.0f, 0.0f, 0.0f);
    for (int k = -1; k <= 1; k++) {
        for (int j = -1; j <= 1; j++) {
            for (int i = -1; i <= 1; i++) {
                if (i == 0 && j == 0 && k == 0)
                    continue;
                int ii = i + ox, jj = j + oy, kk = k + oz;
                float3 pointPosition = make_float3(float(ii), float(jj), float(kk)) +
                                       hash_int3_to_float3(cx + ii, cy + jj, cz + kk) * params.randomness;
                float3 d = closestPoint - pointPosition;
                float distanceToPointSq = dot(d, d);
                if (distanceToPointSq < minDistanceSq) {
                    minDistanceSq = distanceToPointSq;
                    closestPointToClosestPoint = pointPosition;
                }
            }
        }
    }

    return voronoi_len(closestPointToClosestPoint - closestPoint) / 2.0f;
}

// ------------------------------------------------------------ 4D

K_INLINE float4 voronoi_position(float4 coord) { return coord; }

K_INLINE VoronoiOutput voronoi_f1(K_THREAD_REF(VoronoiParams) params, float4 coord)
{
    float4 cellPosition_f = voronoi_floor(coord);
    float4 localPosition = coord - cellPosition_f;
    int cx = int(cellPosition_f.x), cy = int(cellPosition_f.y);
    int cz = int(cellPosition_f.z), cw = int(cellPosition_f.w);

    float minDistance = K_VORONOI_FLT_MAX;
    int tx = 0, ty = 0, tz = 0, tw = 0;
    float4 targetPosition = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int u = -1; u <= 1; u++) {
        for (int k = -1; k <= 1; k++) {
            for (int j = -1; j <= 1; j++) {
                for (int i = -1; i <= 1; i++) {
                    float4 pointPosition = make_float4(float(i), float(j), float(k), float(u)) +
                                           hash_int4_to_float4(cx + i, cy + j, cz + k, cw + u) * params.randomness;
                    float distanceToPoint = voronoi_distance_bound(pointPosition, localPosition, params);
                    if (distanceToPoint < minDistance) {
                        tx = i;
                        ty = j;
                        tz = k;
                        tw = u;
                        minDistance = distanceToPoint;
                        targetPosition = pointPosition;
                    }
                }
            }
        }
    }

    VoronoiOutput octave;
    octave.distance = voronoi_distance(targetPosition, localPosition, params);
    octave.color = hash_int4_to_float3(cx + tx, cy + ty, cz + tz, cw + tw);
    octave.position = voronoi_position(targetPosition + cellPosition_f);
    return octave;
}

K_INLINE VoronoiOutput voronoi_smooth_f1(K_THREAD_REF(VoronoiParams) params, float4 coord)
{
    float4 cellPosition_f = voronoi_floor(coord);
    float4 localPosition = coord - cellPosition_f;
    int cx = int(cellPosition_f.x), cy = int(cellPosition_f.y);
    int cz = int(cellPosition_f.z), cw = int(cellPosition_f.w);

    float smoothDistance = 0.0f;
    float3 smoothColor = make_float3(0.0f, 0.0f, 0.0f);
    float4 smoothPosition = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float h = -1.0f;
    for (int u = -2; u <= 2; u++) {
        for (int k = -2; k <= 2; k++) {
            for (int j = -2; j <= 2; j++) {
                for (int i = -2; i <= 2; i++) {
                    float4 pointPosition = make_float4(float(i), float(j), float(k), float(u)) +
                                           hash_int4_to_float4(cx + i, cy + j, cz + k, cw + u) * params.randomness;
                    float distanceToPoint = voronoi_distance(pointPosition, localPosition, params);
                    h = h == -1.0f ? 1.0f
                                   : voronoi_smoothstep(
                                         0.0f, 1.0f,
                                         0.5f + 0.5f * (smoothDistance - distanceToPoint) / params.smoothness);
                    float correctionFactor = params.smoothness * h * (1.0f - h);
                    smoothDistance = voronoi_mix(smoothDistance, distanceToPoint, h) - correctionFactor;
                    correctionFactor /= 1.0f + 3.0f * params.smoothness;
                    float3 cellColor = hash_int4_to_float3(cx + i, cy + j, cz + k, cw + u);
                    smoothColor = voronoi_mix(smoothColor, cellColor, h) - correctionFactor;
                    smoothPosition = voronoi_mix(smoothPosition, pointPosition, h) - correctionFactor;
                }
            }
        }
    }

    VoronoiOutput octave;
    octave.distance = smoothDistance;
    octave.color = smoothColor;
    octave.position = voronoi_position(cellPosition_f + smoothPosition);
    return octave;
}

K_INLINE VoronoiOutput voronoi_f2(K_THREAD_REF(VoronoiParams) params, float4 coord)
{
    float4 cellPosition_f = voronoi_floor(coord);
    float4 localPosition = coord - cellPosition_f;
    int cx = int(cellPosition_f.x), cy = int(cellPosition_f.y);
    int cz = int(cellPosition_f.z), cw = int(cellPosition_f.w);

    float distanceF1 = K_VORONOI_FLT_MAX;
    float distanceF2 = K_VORONOI_FLT_MAX;
    int f1x = 0, f1y = 0, f1z = 0, f1w = 0;
    float4 positionF1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    int f2x = 0, f2y = 0, f2z = 0, f2w = 0;
    float4 positionF2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int u = -1; u <= 1; u++) {
        for (int k = -1; k <= 1; k++) {
            for (int j = -1; j <= 1; j++) {
                for (int i = -1; i <= 1; i++) {
                    float4 pointPosition = make_float4(float(i), float(j), float(k), float(u)) +
                                           hash_int4_to_float4(cx + i, cy + j, cz + k, cw + u) * params.randomness;
                    float distanceToPoint = voronoi_distance(pointPosition, localPosition, params);
                    if (distanceToPoint < distanceF1) {
                        distanceF2 = distanceF1;
                        distanceF1 = distanceToPoint;
                        f2x = f1x;
                        f2y = f1y;
                        f2z = f1z;
                        f2w = f1w;
                        f1x = i;
                        f1y = j;
                        f1z = k;
                        f1w = u;
                        positionF2 = positionF1;
                        positionF1 = pointPosition;
                    }
                    else if (distanceToPoint < distanceF2) {
                        distanceF2 = distanceToPoint;
                        f2x = i;
                        f2y = j;
                        f2z = k;
                        f2w = u;
                        positionF2 = pointPosition;
                    }
                }
            }
        }
    }

    VoronoiOutput octave;
    octave.distance = distanceF2;
    octave.color = hash_int4_to_float3(cx + f2x, cy + f2y, cz + f2z, cw + f2w);
    octave.position = voronoi_position(positionF2 + cellPosition_f);
    return octave;
}

K_INLINE float voronoi_distance_to_edge(K_THREAD_REF(VoronoiParams) params, float4 coord)
{
    float4 cellPosition_f = voronoi_floor(coord);
    float4 localPosition = coord - cellPosition_f;
    int cx = int(cellPosition_f.x), cy = int(cellPosition_f.y);
    int cz = int(cellPosition_f.z), cw = int(cellPosition_f.w);

    float4 vectorToClosest = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float minDistance = K_VORONOI_FLT_MAX;
    for (int u = -1; u <= 1; u++) {
        for (int k = -1; k <= 1; k++) {
            for (int j = -1; j <= 1; j++) {
                for (int i = -1; i <= 1; i++) {
                    float4 vectorToPoint = make_float4(float(i), float(j), float(k), float(u)) +
                                           hash_int4_to_float4(cx + i, cy + j, cz + k, cw + u) * params.randomness -
                                           localPosition;
                    float distanceToPoint = dot(vectorToPoint, vectorToPoint);
                    if (distanceToPoint < minDistance) {
                        minDistance = distanceToPoint;
                        vectorToClosest = vectorToPoint;
                    }
                }
            }
        }
    }

    minDistance = K_VORONOI_FLT_MAX;
    for (int u = -1; u <= 1; u++) {
        for (int k = -1; k <= 1; k++) {
            for (int j = -1; j <= 1; j++) {
                for (int i = -1; i <= 1; i++) {
                    float4 vectorToPoint = make_float4(float(i), float(j), float(k), float(u)) +
                                           hash_int4_to_float4(cx + i, cy + j, cz + k, cw + u) * params.randomness -
                                           localPosition;
                    float4 perpendicularToEdge = vectorToPoint - vectorToClosest;
                    if (dot(perpendicularToEdge, perpendicularToEdge) > 0.0001f) {
                        float distanceToEdge =
                            dot((vectorToClosest + vectorToPoint) / 2.0f, voronoi_normalize(perpendicularToEdge));
                        minDistance = min(minDistance, distanceToEdge);
                    }
                }
            }
        }
    }

    return minDistance;
}

K_INLINE float voronoi_n_sphere_radius(K_THREAD_REF(VoronoiParams) params, float4 coord)
{
    float4 cellPosition_f = voronoi_floor(coord);
    float4 localPosition = coord - cellPosition_f;
    int cx = int(cellPosition_f.x), cy = int(cellPosition_f.y);
    int cz = int(cellPosition_f.z), cw = int(cellPosition_f.w);

    float4 closestPoint = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    int ox = 0, oy = 0, oz = 0, ow = 0;
    float minDistanceSq = K_VORONOI_FLT_MAX;
    for (int u = -1; u <= 1; u++) {
        for (int k = -1; k <= 1; k++) {
            for (int j = -1; j <= 1; j++) {
                for (int i = -1; i <= 1; i++) {
                    float4 pointPosition = make_float4(float(i), float(j), float(k), float(u)) +
                                           hash_int4_to_float4(cx + i, cy + j, cz + k, cw + u) * params.randomness;
                    float4 d = pointPosition - localPosition;
                    float distanceToPointSq = dot(d, d);
                    if (distanceToPointSq < minDistanceSq) {
                        minDistanceSq = distanceToPointSq;
                        closestPoint = pointPosition;
                        ox = i;
                        oy = j;
                        oz = k;
                        ow = u;
                    }
                }
            }
        }
    }

    minDistanceSq = K_VORONOI_FLT_MAX;
    float4 closestPointToClosestPoint = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int u = -1; u <= 1; u++) {
        for (int k = -1; k <= 1; k++) {
            for (int j = -1; j <= 1; j++) {
                for (int i = -1; i <= 1; i++) {
                    if (i == 0 && j == 0 && k == 0 && u == 0)
                        continue;
                    int ii = i + ox, jj = j + oy, kk = k + oz, uu = u + ow;
                    float4 pointPosition =
                        make_float4(float(ii), float(jj), float(kk), float(uu)) +
                        hash_int4_to_float4(cx + ii, cy + jj, cz + kk, cw + uu) * params.randomness;
                    float4 d = closestPoint - pointPosition;
                    float distanceToPointSq = dot(d, d);
                    if (distanceToPointSq < minDistanceSq) {
                        minDistanceSq = distanceToPointSq;
                        closestPointToClosestPoint = pointPosition;
                    }
                }
            }
        }
    }

    return voronoi_len(closestPointToClosestPoint - closestPoint) / 2.0f;
}

// ------------------------------------------------------------ dimension dispatch

// `c` is the packed coordinate (see the header comment).
K_INLINE VoronoiOutput voronoi_octave(K_THREAD_REF(VoronoiParams) params, uint dims, float4 c)
{
    if (params.feature == K_VORONOI_F2) {
        switch (dims) {
        case 1: return voronoi_f2(params, c.x);
        case 2: return voronoi_f2(params, make_float2(c.x, c.y));
        case 3: return voronoi_f2(params, make_float3(c.x, c.y, c.z));
        default: return voronoi_f2(params, c);
        }
    }
    if (params.feature == K_VORONOI_SMOOTH_F1 && params.smoothness != 0.0f) {
        switch (dims) {
        case 1: return voronoi_smooth_f1(params, c.x);
        case 2: return voronoi_smooth_f1(params, make_float2(c.x, c.y));
        case 3: return voronoi_smooth_f1(params, make_float3(c.x, c.y, c.z));
        default: return voronoi_smooth_f1(params, c);
        }
    }
    switch (dims) {
    case 1: return voronoi_f1(params, c.x);
    case 2: return voronoi_f1(params, make_float2(c.x, c.y));
    case 3: return voronoi_f1(params, make_float3(c.x, c.y, c.z));
    default: return voronoi_f1(params, c);
    }
}

K_INLINE float voronoi_edge_octave(K_THREAD_REF(VoronoiParams) params, uint dims, float4 c)
{
    switch (dims) {
    case 1: return voronoi_distance_to_edge(params, c.x);
    case 2: return voronoi_distance_to_edge(params, make_float2(c.x, c.y));
    case 3: return voronoi_distance_to_edge(params, make_float3(c.x, c.y, c.z));
    default: return voronoi_distance_to_edge(params, c);
    }
}

// ------------------------------------------------------------ fractal

// Same fractalization as fBM noise, with some additions replaced by lerps.
K_INLINE VoronoiOutput voronoi_fractal_x_fx(K_THREAD_REF(VoronoiParams) params, uint dims, float4 coord)
{
    float amplitude = 1.0f;
    float max_amplitude = 0.0f;
    float scale = 1.0f;

    VoronoiOutput output = voronoi_output_zero();
    bool zero_input = params.detail == 0.0f || params.roughness == 0.0f;

    for (int i = 0; float(i) <= ceil(params.detail); ++i) {
        VoronoiOutput octave = voronoi_octave(params, dims, coord * scale);

        if (zero_input) {
            max_amplitude = 1.0f;
            output = octave;
            break;
        }
        if (float(i) <= params.detail) {
            max_amplitude += amplitude;
            output.distance += octave.distance * amplitude;
            output.color += octave.color * amplitude;
            output.position = voronoi_mix(output.position, octave.position / scale, amplitude);
            scale *= params.lacunarity;
            amplitude *= params.roughness;
        }
        else {
            float remainder = params.detail - floor(params.detail);
            if (remainder != 0.0f) {
                max_amplitude = voronoi_mix(max_amplitude, max_amplitude + amplitude, remainder);
                output.distance =
                    voronoi_mix(output.distance, output.distance + octave.distance * amplitude, remainder);
                output.color = voronoi_mix(output.color, output.color + octave.color * amplitude, remainder);
                output.position = voronoi_mix(
                    output.position, voronoi_mix(output.position, octave.position / scale, amplitude), remainder);
            }
        }
    }

    if (params.normalize) {
        output.distance /= max_amplitude * params.max_distance;
        output.color /= max_amplitude;
    }

    // safe_divide(float4, float)
    output.position = params.scale != 0.0f ? output.position / params.scale : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    return output;
}

K_INLINE float voronoi_fractal_distance_to_edge(K_THREAD_REF(VoronoiParams) params, uint dims, float4 coord)
{
    float amplitude = 1.0f;
    float max_amplitude = params.max_distance;
    float scale = 1.0f;
    float distance = 8.0f;

    bool zero_input = params.detail == 0.0f || params.roughness == 0.0f;

    for (int i = 0; float(i) <= ceil(params.detail); ++i) {
        float octave_distance = voronoi_edge_octave(params, dims, coord * scale);

        if (zero_input) {
            distance = octave_distance;
            break;
        }
        if (float(i) <= params.detail) {
            max_amplitude = voronoi_mix(max_amplitude, params.max_distance / scale, amplitude);
            distance = voronoi_mix(distance, min(distance, octave_distance / scale), amplitude);
            scale *= params.lacunarity;
            amplitude *= params.roughness;
        }
        else {
            float remainder = params.detail - floor(params.detail);
            if (remainder != 0.0f) {
                float lerp_amplitude = voronoi_mix(max_amplitude, params.max_distance / scale, amplitude);
                max_amplitude = voronoi_mix(max_amplitude, lerp_amplitude, remainder);
                float lerp_distance = voronoi_mix(distance, min(distance, octave_distance / scale), amplitude);
                distance = voronoi_mix(distance, min(distance, lerp_distance), remainder);
            }
        }
    }

    if (params.normalize)
        distance /= max_amplitude;

    return distance;
}

// ------------------------------------------------------------ node

// Cycles' svm_node_tex_voronoi minus stack I/O. dims is 1..4; outputs the
// feature does not produce are 0. Position is xyz of the cell position and
// W its w (1D: Position = 0; 2D: W = 0; 3D: W carries Cycles' w = 1 padding
// through the octave lerps and the division by Scale).
K_INLINE void svm_voronoi_texture(uint dims, uint feature, uint metric, bool normalize, float3 co, float w,
                                  float scale, float detail, float roughness, float lacunarity, float smoothness,
                                  float exponent, float randomness, K_OUT(float) distance, K_OUT(float3) color,
                                  K_OUT(float3) position, K_OUT(float) w_out, K_OUT(float) radius)
{
    VoronoiParams params;
    params.feature = feature;
    params.metric = metric;
    params.scale = scale;
    params.detail = detail;
    params.roughness = roughness;
    params.lacunarity = lacunarity;
    params.smoothness = smoothness;
    params.exponent = exponent;
    params.randomness = randomness;
    params.max_distance = 0.0f;
    params.normalize = normalize;

    params.detail = kclamp(params.detail, 0.0f, 15.0f);
    params.roughness = kclamp(params.roughness, 0.0f, 1.0f);
    params.randomness = kclamp(params.randomness, 0.0f, 1.0f);
    params.smoothness = kclamp(params.smoothness / 2.0f, 0.0f, 0.5f);

    float3 coord = co * params.scale;
    w *= params.scale;

    distance = 0.0f;
    color = make_float3(0.0f, 0.0f, 0.0f);
    position = make_float3(0.0f, 0.0f, 0.0f);
    w_out = 0.0f;
    radius = 0.0f;

    if (dims < 1u || dims > 4u)
        return;

    // Packed coordinate: 1D x = w; 2D xy; 3D xyz; 4D xyzw.
    float4 c = dims == 1u ? make_float4(w, 0.0f, 0.0f, 0.0f) : make_float4(coord.x, coord.y, coord.z, w);

    if (feature == K_VORONOI_DISTANCE_TO_EDGE) {
        params.max_distance = 0.5f + 0.5f * params.randomness;
        distance = voronoi_fractal_distance_to_edge(params, dims, c);
        return;
    }

    if (feature == K_VORONOI_N_SPHERE_RADIUS) {
        switch (dims) {
        case 1: radius = voronoi_n_sphere_radius(params, w); break;
        case 2: radius = voronoi_n_sphere_radius(params, make_float2(coord.x, coord.y)); break;
        case 3: radius = voronoi_n_sphere_radius(params, coord); break;
        default: radius = voronoi_n_sphere_radius(params, c); break;
        }
        return;
    }

    float f2_factor = feature == K_VORONOI_F2 ? 2.0f : 1.0f;
    float r = 0.5f + 0.5f * params.randomness;
    switch (dims) {
    case 1: params.max_distance = r * f2_factor; break;
    case 2:
        params.max_distance = voronoi_distance(make_float2(0.0f, 0.0f), make_float2(r, r), params) * f2_factor;
        break;
    case 3:
        params.max_distance =
            voronoi_distance(make_float3(0.0f, 0.0f, 0.0f), make_float3(r, r, r), params) * f2_factor;
        break;
    default:
        params.max_distance =
            voronoi_distance(make_float4(0.0f, 0.0f, 0.0f, 0.0f), make_float4(r, r, r, r), params) * f2_factor;
        break;
    }

    VoronoiOutput output = voronoi_fractal_x_fx(params, dims, c);
    distance = output.distance;
    color = output.color;
    position = make_float3(output.position.x, output.position.y, output.position.z);
    w_out = output.position.w;
}

K_NAMESPACE_END

#endif
