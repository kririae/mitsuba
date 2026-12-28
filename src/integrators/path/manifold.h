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

#include "constraints.h"
#include <mitsuba/render/skdtree.h>

MTS_NAMESPACE_BEGIN
namespace mnee {

/// Components of an interface that transmit, -1 where absent
struct Transmission {
    int ideal, rough;
    /// Relative index of refraction, zero if this is not a supported interface
    Float eta;
};

/* A native dielectric, or a blend of a smooth and a rough one with equal eta */
inline Transmission transmission(const BSDF *bsdf) {
    const Transmission unsupported = { -1, -1, 0 };
    const std::string &name = bsdf->getClass()->getName();
    const bool blend = name == "BlendBSDF";
    if (!blend && name != "SmoothDielectric" && name != "RoughDielectric")
        return unsupported;

    Transmission result = unsupported;
    unsigned int kinds = 0;
    for (int i = 0; i < bsdf->getComponentCount(); ++i) {
        const unsigned int kind = bsdf->getType(i) & BSDF::EAll;
        if (kind == BSDF::EDeltaTransmission)
            result.ideal = i;
        else if (kind == BSDF::EGlossyTransmission)
            result.rough = i;
        kinds |= kind;
    }
    if (blend && !(bsdf->getComponentCount() == 4 && kinds ==
            (BSDF::EDeltaReflection | BSDF::EDeltaTransmission
            | BSDF::EGlossyReflection | BSDF::EGlossyTransmission)))
        return unsupported;

    const Float eta = bsdf->getComponentEta(result.ideal >= 0 ? result.ideal : result.rough);
    if (eta == 1 || (blend && bsdf->getComponentEta(result.rough) != eta))
        return unsupported;
    result.eta = eta;
    return result;
}

inline bool isInterface(const BSDF *bsdf) {
    return transmission(bsdf).eta != 0;
}

/* GGX slope density of width alpha, which proposes the slope targets of rough
   interfaces whatever distribution their material uses */
inline Float slopePdf(Float alpha, const Vector2 &slope) {
    Float a2 = alpha * alpha;
    Float denom = a2 + slope.lengthSquared();
    return INV_PI * a2 / (denom * denom);
}

/* Collect the interfaces that the segment from x to y crosses. Each
   vertex gets the distance and direction to its predecessor. */
inline bool seed(const Scene *scene, const Intersection &x, const Point &y,
        int maxInterfaces, std::vector<Seed> &seeds, Chain &path) {
    seeds.clear();
    path.clear();
    Vector d = y - x.p;
    Float length = d.length();
    if (length == 0)
        return false;
    d /= length;

    Float mint = Epsilon, previous = 0;
    Intersection p;
    while (scene->rayIntersect(Ray(x.p, d, mint, length, x.time), p)) {
        mint = std::nextafter(p.t, std::numeric_limits<Float>::infinity());
        const BSDF *bsdf = p.getBSDF();
        const Transmission lobes = transmission(bsdf);
        if (lobes.eta == 0) {
            /* The solved path may leave x around its own surface */
            if (p.shape == x.shape && p.instance == x.instance)
                continue;
            /* The emitter itself, within rounding of y */
            if (p.shape->isEmitter() && p.t >= length * (1 - ShadowEpsilon))
                break;
            return false;
        }
        if (p.instance || (maxInterfaces >= 0 && (int) seeds.size() >= maxInterfaces))
            return false;

        Seed start;
        start.mesh = NULL;
        if (p.shape->getClass()->derivesFrom(MTS_CLASS(TriMesh)))
            start.mesh = static_cast<const TriMesh *>(p.shape);
        else if (p.shape->getClass()->getName() != "Rectangle")
            return false;

        start.axis = Frame(p.shFrame.n).s;
        start.ior = lobes.eta;
        start.classPdf = lobes.ideal >= 0 && lobes.rough >= 0 ? 0.5f : 1.0f;

        start.alpha = 0;
        if (lobes.rough >= 0) {
            start.alpha = bsdf->getRoughness(p, lobes.rough);
            /* A slope density needs a positive width */
            if (start.alpha <= 0)
                return false;
        }

        const Float distance = p.t;
        p.t -= previous;
        previous = distance;
        seeds.push_back(start);
        path.push_back(Vertex(p, lobes.rough < 0 ? EDiscrete
            : lobes.ideal < 0 ? ESolidAngle : EInvalidMeasure));
    }
    return !seeds.empty();
}

/* Move p by 'motion' and project it back onto its shape, adding the correction
   of the projection to 'motion'. 'delta' leads from the new predecessor 'ref'
   to the unprojected point, and keeps the precision that subtracting world
   positions would lose. */
inline bool project(const Scene *scene, const Seed &start, const Point &ref,
        Vector &motion, Vector delta, Intersection &p) {
    const Point query = p.p + motion;
    const Float roundoff = 4 * std::numeric_limits<Float>::epsilon()
        * (Vector(query).length() + motion.length());

    Intersection moved = p;
    if (start.mesh) {
        /* p itself lies within this radius */
        if (!scene->getKDTree()->closestPoint(start.mesh, query,
                motion.length() + roundoff, ref, p.time, moved))
            return false;
    } else {
        const Vector d = query - p.p;
        const Float du = math::clamp(p.uv.x + dot(d, p.dpdu) / p.dpdu.lengthSquared(),
                (Float) 0, (Float) 1) - p.uv.x;
        const Float dv = math::clamp(p.uv.y + dot(d, p.dpdv) / p.dpdv.lengthSquared(),
                (Float) 0, (Float) 1) - p.uv.y;
        moved.p = p.p + p.dpdu * du + p.dpdv * dv;
        moved.uv = Point2(p.uv.x + du, p.uv.y + dv);
    }

    const Vector correction = moved.p - query;
    if (correction.length() > roundoff) {
        delta += correction;
        motion += correction;
    }
    moved.t = delta.length();
    if (moved.t == 0)
        return false;
    moved.wi = moved.toLocal(-delta / moved.t);
    p = moved;
    return true;
}

/* Every segment up to the last interface reaches its vertex first */
inline bool visible(const Scene *scene, const Intersection &x,
        const std::vector<Seed> &seeds, const Chain &path,
        const std::vector<Constraint> &rows) {
    Point origin = x.p;
    Intersection hit;
    for (size_t i = 0; i < path.size(); ++i) {
        const Intersection &p = path[i];
        Ray ray(origin, -p.toWorld(p.wi), Epsilon, p.t * (1 + ShadowEpsilon), x.time);
        if (!scene->rayIntersect(ray, hit) || hit.shape != p.shape || hit.instance != p.instance ||
            (seeds[i].mesh && hit.primIndex != p.primIndex) ||
            (hit.p - p.p).length() > replayTolerance * rows[i].minDistance)
            return false;
        origin = p.p;
    }
    return true;
}

inline double slopeError(const std::vector<Vector2> &targets,
        const std::vector<Constraint> &rows) {
    double error = 0;
    for (size_t i = 0; i < rows.size(); ++i)
        error += (targets[i] - rows[i].slope).lengthSquared();
    return error;
}

/* Move all vertices together until every unscaled Newton step is negligible.
   Steps may raise the error, and grow past one while it stalls far from a root. */
inline bool solve(const Scene *scene, const Intersection &x, const Point &y,
        const std::vector<Seed> &seeds, const std::vector<Vector2> &targets,
        Chain &path, std::vector<Constraint> &rows, double &determinant) {
    if (!linearize(x.p, y, seeds, path, targets, rows, determinant))
        return false;

    Chain trial;
    std::vector<Constraint> trialRows;
    Float scale = 1;
    double error = slopeError(targets, rows);
    for (int iteration = 0;; ++iteration) {
        bool converged = true, transmits = true, nearRoot = true;
        for (size_t i = 0; i < path.size(); ++i) {
            const Float minDistance = rows[i].minDistance;
            // Reconstructing a short segment can lose a ray-length ulp.
            const Float tolerance = math::clamp(
                std::numeric_limits<Float>::epsilon() * path[i].t,
                2e-6f * minDistance, 2e-5f * minDistance);
            converged &= rows[i].offset.length() <= tolerance;
            transmits &= rows[i].transmits;
            nearRoot &= rows[i].offset.length() <= 1e-2f * minDistance;
        }
        if (converged)
            return transmits && visible(scene, x, seeds, path, rows);
        if (iteration == 15)
            return false;

        if (nearRoot)
            scale = std::min((Float) 1, scale);

        trial = path;
        bool valid = true;
        Vector predecessorMotion(0.0f);
        for (size_t i = 0; valid && i < path.size(); ++i) {
            Vector motion = rows[i].offset * scale;
            const Vector delta = motion - predecessorMotion
                - path[i].toWorld(path[i].wi) * path[i].t;
            valid = project(scene, seeds[i], i > 0 ? trial[i-1].p : x.p,
                motion, delta, trial[i]);
            predecessorMotion = motion;
        }

        double trialDeterminant;
        if (valid && linearize(x.p, y, seeds, trial, targets, trialRows, trialDeterminant)) {
            path.swap(trial);
            rows.swap(trialRows);
            determinant = trialDeterminant;

            const double previous = error;
            error = slopeError(targets, rows);
            if (error <= 0.25 * previous)
                scale = 1;
            else if (error < previous)
                scale = std::min((Float) 2, 2 * scale);
            else
                scale = std::min((Float) 1, 2 * scale);
        } else {
            scale *= 0.5f;
        }
    }
}

/* Joint density of all interface vertices P per unit area, given X and Y.
   Sampling draws a scattering class per interface and a target slope s for each
   rough one. Solving the constraints maps the slopes to P, so
       pdf(P) = |det ds/dP| * prod classPdf * prod_rough slopePdf(s_i).
   An ideal interface has the fixed target s_i = 0. It adds its rows to the
   determinant and no slope density. */
inline double areaDensity(const std::vector<Seed> &seeds,
        const std::vector<Constraint> &rows, double determinant) {
    double density = std::abs(determinant);
    for (size_t i = 0; i < seeds.size(); ++i) {
        density *= seeds[i].classPdf;
        if (seeds[i].alpha != 0)
            density *= slopePdf(seeds[i].alpha, rows[i].slope);
    }
    return density;
}

/* Density of 'path', or zero unless solving again from 'initial' recovers it.
   sample() starts every solve at 'initial', so only the roots that this solve
   reaches from their own slopes belong to its distribution. */
inline double replayPdf(const Scene *scene, const Intersection &x, const Point &y,
        const std::vector<Seed> &seeds, const Chain &initial, const Chain &path,
        const std::vector<Constraint> &rows, double determinant) {
    std::vector<Vector2> targets(seeds.size(), Vector2(0.0f));
    for (size_t i = 0; i < seeds.size(); ++i)
        if (seeds[i].alpha != 0)
            targets[i] = rows[i].slope;

    // Across a fold the same triangle can carry two roots with opposite orientation.
    Chain replay = initial;
    std::vector<Constraint> recovered;
    double recoveredDeterminant;
    if (!solve(scene, x, y, seeds, targets, replay, recovered, recoveredDeterminant) ||
        (determinant < 0) != (recoveredDeterminant < 0))
        return 0;

    for (size_t i = 0; i < seeds.size(); ++i) {
        const Float scale = std::min(rows[i].minDistance, recovered[i].minDistance);
        if ((seeds[i].mesh && path[i].primIndex != replay[i].primIndex) ||
            (path[i].p - replay[i].p).length() > replayTolerance * scale ||
            (rows[i].wi - recovered[i].wi).length() > replayTolerance ||
            (rows[i].wo - recovered[i].wo).length() > replayTolerance)
            return 0;
    }
    return areaDensity(seeds, rows, determinant);
}

/**
 * Connect x to y through the interfaces on the straight segment between them.
 * A negative 'maxInterfaces' permits any number. 'path' receives the interior
 * vertices and the drawn class of each.
 *
 * Returns the joint area density of the vertices, without the density of y, or
 * zero if there is no connection.
 */
inline double sample(const Scene *scene, const Intersection &x, const Point &y,
        Sampler *sampler, int maxInterfaces, Chain &path) {
    std::vector<Seed> seeds;
    if (!seed(scene, x, y, maxInterfaces, seeds, path))
        return 0;

    std::vector<Vector2> targets(seeds.size(), Vector2(0.0f));
    bool rough = false;
    for (size_t i = 0; i < seeds.size(); ++i) {
        if (path[i].measure == EInvalidMeasure)
            path[i].measure = sampler->next1D() < seeds[i].classPdf
                ? EDiscrete : ESolidAngle;
        if (path[i].measure == EDiscrete) {
            seeds[i].alpha = 0;
            continue;
        }
        /* Inverts the CDF of slopePdf, uniform in azimuth */
        const Point2 u = sampler->next2D();
        const Float radius = seeds[i].alpha * std::sqrt(u.x / (1 - u.x));
        const Float phi = 2 * M_PI * u.y;
        targets[i] = Vector2(std::cos(phi), std::sin(phi)) * radius;
        rough = true;
    }

    const Chain initial = path;
    std::vector<Constraint> rows;
    double determinant;
    if (!solve(scene, x, y, seeds, targets, path, rows, determinant))
        return 0;

    // Only rough transmission can change its target when replaying the measured slope.
    return rough ? replayPdf(scene, x, y, seeds, initial, path, rows, determinant)
        : areaDensity(seeds, rows, determinant);
}

/// Density with which sample() returns 'path', including its classes
inline double pdf(const Scene *scene, const Intersection &x, const Point &y,
        const Chain &path) {
    std::vector<Seed> seeds;
    Chain initial;
    if (!seed(scene, x, y, (int) path.size(), seeds, initial) || initial.size() != path.size())
        return 0;
    for (size_t i = 0; i < path.size(); ++i) {
        if (path[i].shape != initial[i].shape || path[i].instance != initial[i].instance)
            return 0;
        if (path[i].measure == EDiscrete)
            seeds[i].alpha = 0;
    }

    std::vector<Constraint> rows;
    double determinant;
    if (!linearize(x.p, y, seeds, path, std::vector<Vector2>(), rows, determinant))
        return 0;
    for (size_t i = 0; i < rows.size(); ++i)
        if (!rows[i].transmits)
            return 0;
    return replayPdf(scene, x, y, seeds, initial, path, rows, determinant);
}

} // namespace mnee
MTS_NAMESPACE_END
