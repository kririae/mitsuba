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
#include <Eigen/LU>

MTS_NAMESPACE_BEGIN
namespace mnee {

struct Seed {
    /// NULL for a rectangle
    const TriMesh *mesh;
    Vector axis;
    Float ior, alpha;
    /// Probability of drawing the class of the scattering event
    Float classPdf;
};

/// A surface point and the class of its scattering event
struct Vertex : Intersection {
    Vertex(const Intersection &its, EMeasure measure)
        : Intersection(its), measure(measure) { }

    EMeasure measure;
};

/// Interior vertices of a connection, ordered from the receiver to the emitter
typedef std::vector<Vertex> Chain;

const Float replayTolerance = 2e-4f;

// Unaligned, so that std::vector can hold them without an aligned allocator
typedef Eigen::Matrix<double, 2, 2, Eigen::DontAlign> Block;
typedef Eigen::Matrix<double, 2, 1, Eigen::DontAlign> BlockVector;

struct Constraint {
    Vector wi, wo;
    /// Unscaled Newton step of the vertex, zero without targets
    Vector offset;
    Vector2 slope;
    Float minDistance;
    bool transmits;

    // Surface parameterization and one row of the block tridiagonal system
    Vector edgeU, edgeV, dnu, dnv;
    Float area;
    Block lower, diagonal, upper;
    BlockVector residual;
};

inline bool parameterize(const Seed &seed, const Intersection &p, Constraint &c) {
    c.dnu = c.dnv = Vector(0.0f);
    if (!seed.mesh) {
        Frame plane(p.geoFrame.n);
        c.edgeU = plane.s;
        c.edgeV = plane.t;
        c.area = 1;
        return true;
    }

    // Barycentric coordinates keep the derivatives independent of texture seams.
    const Triangle &tri = seed.mesh->getTriangles()[p.primIndex];
    const Point *positions = seed.mesh->getVertexPositions();
    const Point &origin = positions[tri.idx[0]];
    c.edgeU = positions[tri.idx[1]] - origin;
    c.edgeV = positions[tri.idx[2]] - origin;
    Vector normal = cross(c.edgeU, c.edgeV);
    c.area = normal.length();
    if (c.area == 0)
        return false;

    const Normal *normals = seed.mesh->getVertexNormals();
    if (normals) {
        const Normal &n = p.shFrame.n;
        Vector r = p.p - origin;
        Vector dual = normal / normal.lengthSquared();
        Float u = dot(cross(r, c.edgeV), dual);
        Float v = dot(cross(c.edgeU, r), dual);
        Vector n0 = normals[tri.idx[0]];
        Vector a = normals[tri.idx[1]] - n0, b = normals[tri.idx[2]] - n0;
        Float length = (n0 + a*u + b*v).length();
        if (length == 0)
            return false;
        c.dnu = (a - n*dot(n, a)) / length;
        c.dnv = (b - n*dot(n, b)) / length;
    }
    return true;
}

/**
 * \brief Linearize the half-vector slope constraints of a chain
 *
 * With P_0 = X and P_{k+1} = Y fixed, vertex i constrains the slope
 * s_i = h_xy / h_z of h = wi + eta wo in its shading frame. s_i depends only on
 * P_{i-1}, P_i and P_{i+1}, so ds/dP is block tridiagonal with 2x2 blocks.
 *
 * Every vertex of \c path carries \c t and \c wi of the segment from its
 * predecessor. \c targets is empty or holds one slope per vertex. The
 * determinant is that of the joint slope Jacobian per surface area.
 */
inline bool linearize(const Point &x, const Point &y, const std::vector<Seed> &seeds,
        const Chain &path, const std::vector<Vector2> &targets,
        std::vector<Constraint> &rows, double &determinant) {
    const size_t size = path.size();

    rows.resize(size);
    for (size_t i = 0; i < size; ++i) {
        if (!parameterize(seeds[i], path[i], rows[i]))
            return false;
    }

    for (size_t i = 0; i < size; ++i) {
        const Seed &seed = seeds[i];
        const Intersection &p = path[i];
        Constraint &c = rows[i];
        const bool last = i + 1 == size;
        const Point &next = last ? y : path[i+1].p;

        // Project the same seed axis at every iterate, including across triangle edges.
        const Normal &n = p.shFrame.n;
        if ((seed.axis - n*dot(seed.axis, n)).isZero())
            return false;
        Frame frame, du, dv;
        computeShadingFrame(n, seed.axis, frame);
        computeShadingFrameDerivative(n, seed.axis, c.dnu, c.dnv, du, dv);

        // Rays retain precision lost when subtracting world positions.
        Vector wi = p.toWorld(p.wi), wo;
        Float ri = p.t, ro;
        if (last) {
            // Sum the rays, rounded positions would not join up.
            wo = y - x;
            for (size_t j = 0; j < size; ++j)
                wo += path[j].toWorld(path[j].wi) * path[j].t;
            ro = wo.length();
            if (ro == 0)
                return false;
            wo /= ro;
        } else {
            wo = -path[i+1].toWorld(path[i+1].wi);
            ro = path[i+1].t;
        }
        c.wi = wi;
        c.wo = wo;
        c.minDistance = std::min(ri, ro);

        // Both endpoints must survive world-space rounding within the replay tolerance.
        Float uncertainty = std::numeric_limits<Float>::epsilon()
            * (Vector(p.p).length() + Vector(next).length());
        if (uncertainty > replayTolerance * c.minDistance)
            return false;

        Float ci = dot(n, wi), co = dot(n, wo);
        Float eta = ci > 0 ? seed.ior : 1 / seed.ior;
        Vector h = wi + wo*eta;
        Vector local = frame.toLocal(h);
        if (local.z == 0)
            return false;
        c.slope = Vector2(local.x, local.y) / local.z;

        // The oriented microfacet and shading normal must agree on each ray's side.
        c.transmits = ci*co < 0 && ci*dot(wi, h)*local.z > 0 && co*dot(wo, h)*local.z > 0;

        // Change of slope for a change of h in local shading coordinates
        auto differentiate = [&](const Vector &d) {
            Vector2 result = (Vector2(d.x, d.y) - c.slope*d.z) / local.z;
            return BlockVector(result.x, result.y);
        };
        auto movePrevious = [&](const Vector &dp) {
            return differentiate(frame.toLocal((dp - wi*dot(wi, dp)) / ri));
        };
        auto moveNext = [&](const Vector &dp) {
            return differentiate(frame.toLocal((dp - wo*dot(wo, dp)) * (eta / ro)));
        };
        auto moveVertex = [&](const Vector &dp, const Frame &df) {
            Vector dh = (wi*dot(wi, dp) - dp) / ri + (wo*dot(wo, dp) - dp) * (eta / ro);
            return differentiate(frame.toLocal(dh) + df.toLocal(h));
        };

        c.diagonal.col(0) = moveVertex(c.edgeU, du);
        c.diagonal.col(1) = moveVertex(c.edgeV, dv);
        if (i > 0) {
            c.lower.col(0) = movePrevious(rows[i-1].edgeU);
            c.lower.col(1) = movePrevious(rows[i-1].edgeV);
        }
        if (!last) {
            c.upper.col(0) = moveNext(rows[i+1].edgeU);
            c.upper.col(1) = moveNext(rows[i+1].edgeV);
        }

        if (targets.empty())
            c.residual.setZero();
        else
            c.residual = BlockVector(targets[i].x - c.slope.x, targets[i].y - c.slope.y);
    }

    /* Block elimination, leaving the inverse Schur complement in each diagonal.
       The determinant is the product of those of the complements, and dividing
       by each parameter area changes its measure to surface area. */
    determinant = 1;
    for (size_t i = 0; i < size; ++i) {
        Constraint &c = rows[i];
        if (i > 0) {
            const Block factor = c.lower * rows[i-1].diagonal;
            c.diagonal -= factor * rows[i-1].upper;
            c.residual -= factor * rows[i-1].residual;
        }
        const double det = c.diagonal.determinant();
        determinant *= det / c.area;
        if (det == 0)
            return false;
        c.diagonal = c.diagonal.inverse().eval();
    }

    BlockVector step = BlockVector::Zero();
    for (size_t i = size; i-- > 0;) {
        Constraint &c = rows[i];
        if (i + 1 < size)
            c.residual -= c.upper * step;
        step = c.diagonal * c.residual;
        c.offset = c.edgeU * static_cast<Float>(step.x())
            + c.edgeV * static_cast<Float>(step.y());
    }

    return true;
}

} // namespace mnee
MTS_NAMESPACE_END
