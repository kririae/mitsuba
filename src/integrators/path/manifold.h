/*
    This file is part of Mitsuba, a physically based rendering system.

    Copyright (c) 2007-2014 by Wenzel Jakob and others.

    Mitsuba is free software; you can redistribute it and/or modify
    it under the terms of the GNU General Public License Version 3
    as published by the Free Software Foundation.

    Mitsuba is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program. If not, see <http://www.gnu.org/licenses/>.
*/

#pragma once

#include <mitsuba/render/scene.h>

MTS_NAMESPACE_BEGIN
namespace mnee {

struct Solution {
    Intersection its;
    // J = |d(slope)/dA_P| for ideal transmission, q(slope) J for rough transmission.
    Float pdf;
};

inline bool isInterface(const BSDF *bsdf) {
    if (!bsdf)
        return false;
    const std::string &name = bsdf->getClass()->getName();
    return name == "SmoothDielectric" || name == "RoughDielectric";
}

struct Seed {
    const TriMesh *mesh;
    Vector axis;
    Float ior, alpha;
};

inline bool seed(const Scene *scene, const Intersection &x, const Point &y,
        Intersection &p, Seed &start) {
    Vector delta = y - x.p;
    Float length = delta.length();
    if (!(length > 0 && std::isfinite(length)) ||
        !scene->rayIntersect(Ray(x.p, delta / length, Epsilon, length, x.time), p) ||
        p.instance || !(p.t < length))
        return false;

    const BSDF *bsdf = p.getBSDF();
    if (!isInterface(bsdf))
        return false;

    start.mesh = NULL;
    if (p.shape->getClass()->derivesFrom(MTS_CLASS(TriMesh)))
        start.mesh = static_cast<const TriMesh *>(p.shape);
    else if (p.shape->getClass()->getName() != "Rectangle")
        return false;

    start.axis = Frame(p.shFrame.n).s;
    start.ior = bsdf->getEta();
    if (!(start.ior > 0 && start.ior != 1 && std::isfinite(start.ior)))
        return false;

    if (bsdf->getType() & BSDF::EDeltaTransmission) {
        start.alpha = 0;
        return true;
    }
    start.alpha = bsdf->getRoughness(p, 1);
    return start.alpha > 0 && std::isfinite(start.alpha);
}

const Float replayTolerance = 2e-4f;

struct Constraint {
    Vector edgeU, edgeV, wi, wo;
    Vector2 slope, du, dv;
    Float det, areaJacobian, minDistance;
    bool transmits;
};

inline Float triangleDerivatives(const TriMesh &mesh, const Intersection &p,
        Constraint &c, Vector &dnu, Vector &dnv) {
    // Barycentric coordinates keep the derivatives independent of texture seams.
    const Triangle &tri = mesh.getTriangles()[p.primIndex];
    const Point *positions = mesh.getVertexPositions();
    const Point &origin = positions[tri.idx[0]];
    c.edgeU = positions[tri.idx[1]] - origin;
    c.edgeV = positions[tri.idx[2]] - origin;
    Vector normal = cross(c.edgeU, c.edgeV);
    Float area = normal.length();
    if (!(area > 0))
        return 0;

    const Normal *normals = mesh.getVertexNormals();
    if (normals) {
        const Normal &n = p.shFrame.n;
        Vector r = p.p - origin;
        Vector dual = normal / normal.lengthSquared();
        Float u = dot(cross(r, c.edgeV), dual);
        Float v = dot(cross(c.edgeU, r), dual);
        Vector n0 = normals[tri.idx[0]];
        Vector a = normals[tri.idx[1]] - n0, b = normals[tri.idx[2]] - n0;
        Float length = (n0 + a*u + b*v).length();
        if (!(length > 0))
            return 0;
        dnu = (a - n*dot(n, a)) / length;
        dnv = (b - n*dot(n, b)) / length;
    }
    return area;
}

inline bool evaluate(const Seed &start, const Point &x, const Point &y,
        const Intersection &p, Constraint &c) {
    const Normal &n = p.shFrame.n;
    Vector dnu(0.0f), dnv(0.0f);
    Float area = 1;
    if (start.mesh) {
        area = triangleDerivatives(*start.mesh, p, c, dnu, dnv);
        if (!(area > 0))
            return false;
    } else {
        Frame plane(p.geoFrame.n);
        c.edgeU = plane.s;
        c.edgeV = plane.t;
    }

    // Project the same seed axis at every iterate, including across triangle edges.
    if ((start.axis - n*dot(start.axis, n)).isZero())
        return false;
    Frame frame, du, dv;
    computeShadingFrame(n, start.axis, frame);
    computeShadingFrameDerivative(n, start.axis, dnu, dnv, du, dv);

    // The incident ray retains precision lost when subtracting world positions.
    Vector wi = p.toWorld(p.wi), wo = (y - x) + wi*p.t;
    Float ri = p.t, ro = wo.length();
    if (!(ri > 0 && ro > 0))
        return false;
    wo /= ro;
    c.wi = wi;
    c.wo = wo;
    c.minDistance = std::min(ri, ro);

    // Both endpoints must survive world-space rounding within the replay tolerance.
    Float uncertainty = std::numeric_limits<Float>::epsilon()
        * (Vector(p.p).length() + Vector(y).length());
    if (uncertainty > replayTolerance * c.minDistance)
        return false;

    Float ci = dot(n, wi), co = dot(n, wo);
    Float eta = ci > 0 ? start.ior : 1 / start.ior;
    Vector h = wi + wo*eta;
    Vector local = frame.toLocal(h);
    if (local.z == 0)
        return false;
    c.slope = Vector2(local.x, local.y) / local.z;

    auto derivative = [&](const Vector &dp, const Frame &df) {
        Vector dh = (wi*dot(wi, dp) - dp) / ri + (wo*dot(wo, dp) - dp) * (eta / ro);
        Vector d = frame.toLocal(dh) + df.toLocal(h);
        return (Vector2(d.x, d.y) - c.slope*d.z) / local.z;
    };
    c.du = derivative(c.edgeU, du);
    c.dv = derivative(c.edgeV, dv);
    c.det = c.du.x*c.dv.y - c.du.y*c.dv.x;
    c.areaJacobian = std::abs(c.det) / area;

    // The oriented microfacet and shading normal must agree on each ray's side.
    c.transmits = ci*co < 0 && ci*dot(wi, h)*local.z > 0 && co*dot(wo, h)*local.z > 0;
    return c.areaJacobian > 0 && std::isfinite(c.areaJacobian);
}

inline Float slopePdf(Float alpha, const Vector2 &slope) {
    Float a2 = alpha * alpha;
    Float denom = a2 + slope.lengthSquared();
    return INV_PI * a2 / (denom * denom);
}

inline bool solve(const Scene *scene, const Intersection &x, const Point &y,
        const Seed &start, const Vector2 &target, Intersection &p, Constraint &c) {
    const Shape *shape = p.shape;
    for (int step = 0; step < 15; ++step) {
        if (!evaluate(start, x.p, y, p, c))
            return false;
        Vector2 residual = target - c.slope;
        Float u = (residual.x*c.dv.y - residual.y*c.dv.x) / c.det;
        Float v = (c.du.x*residual.y - c.du.y*residual.x) / c.det;
        Vector offset = c.edgeU*u + c.edgeV*v;
        // Reconstructing the short outgoing segment can lose a ray-length ulp.
        Float roundoff = std::numeric_limits<Float>::epsilon() * p.t;
        Float tolerance = math::clamp(roundoff, 2e-6f * c.minDistance, 2e-5f * c.minDistance);
        if (offset.length() <= tolerance)
            return c.transmits;

        Vector delta = offset - c.wi*p.t;
        Float length = delta.length();
        if (!(length > 0 && std::isfinite(length)) ||
            !scene->rayIntersect(Ray(x.p, delta / length, x.time), p) ||
            p.shape != shape || p.instance)
            return false;
    }
    return false;
}

inline Float replayPdf(const Scene *scene, const Intersection &x, const Point &y,
        const Seed &start, const Intersection &p, const Constraint &c, Intersection &replay) {
    // Across a fold the same triangle can carry two roots with opposite orientation.
    Vector2 target = start.alpha == 0 ? Vector2(0.0f) : c.slope;
    Constraint recovered;
    if (!solve(scene, x, y, start, target, replay, recovered) ||
        (start.mesh && p.primIndex != replay.primIndex) ||
        (c.det < 0) != (recovered.det < 0))
        return 0;

    Float scale = std::min(c.minDistance, recovered.minDistance);
    if ((p.p - replay.p).length() > replayTolerance * scale ||
        (c.wi - recovered.wi).length() > replayTolerance ||
        (c.wo - recovered.wo).length() > replayTolerance)
        return 0;

    if (start.alpha == 0)
        return c.areaJacobian;
    Float density = c.areaJacobian * slopePdf(start.alpha, c.slope);
    return std::isfinite(density) ? density : 0;
}

inline bool sample(const Scene *scene, const Intersection &x, const Point &y,
        const Point2 &u, Solution &result) {
    Seed start;
    Intersection initial;
    if (!seed(scene, x, y, initial, start))
        return false;

    Vector2 target(0.0f);
    if (start.alpha > 0) {
        if (!(u.x >= 0 && u.x < 1))
            return false;
        Float radius = start.alpha * std::sqrt(u.x / (1 - u.x));
        Float phi = 2 * M_PI * u.y;
        target = Vector2(std::cos(phi), std::sin(phi)) * radius;
    }

    Constraint c;
    result.its = initial;
    if (!solve(scene, x, y, start, target, result.its, c))
        return false;

    // Only rough transmission can change its target when replaying the measured slope.
    result.pdf = start.alpha == 0 ? c.areaJacobian
        : replayPdf(scene, x, y, start, result.its, c, initial);
    return result.pdf > 0;
}

inline Float pdf(const Scene *scene, const Intersection &x, const Point &y,
        const Intersection &p) {
    Seed start;
    Intersection initial;
    if (!seed(scene, x, y, initial, start) || p.shape != initial.shape || p.instance)
        return 0;

    Constraint c;
    if (!evaluate(start, x.p, y, p, c) || !c.transmits)
        return 0;
    return replayPdf(scene, x, y, start, p, c, initial);
}

} // namespace mnee
MTS_NAMESPACE_END
