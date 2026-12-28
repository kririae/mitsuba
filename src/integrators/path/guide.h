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

enum class GuideDistribution { GGX, Minimax };

inline bool isGuideGlass(const BSDF *bsdf) {
    const std::string &name = bsdf->getClass()->getName();
    return name == "SmoothDielectric" || name == "RoughDielectric";
}

/* Directions about a predicted axis with an angular width. pdf() is per unit
   solid angle and is zero below the receiver surface. sample() and pdf()
   require valid().

   GGX uses the GGX lobe about the axis with roughness = width. The caller
   rejects its draws below the surface and does not redraw them.

   Minimax maps the hemisphere about the surface normal n onto the sphere with
   toSphere, which doubles the angle to n. The inverse is normalize(s + n). On
   the sphere, t = |s - toSphere(axis)|^2 / 4 is uniform on [0, 1] for uniform
   s. The azimuth stays uniform, and t has a flat core and a long tail

       g(t) = 1 / (m I)                     t <= m
       g(t) = 0.4 sqrt(m) / (I t^(3/2))     t >  m
       I    = 1 + 0.8 (1 - sqrt(m))

   with m = min(cos(axis, n) width^2, 1). I normalizes g. Since
   ds = 4 cos(theta) dw, the density of a direction is cos(theta) g(t) / pi. */
struct DirectionGuide {
    DirectionGuide() = default;

    DirectionGuide(const Frame &surface, const Vector &axis, Float width,
            GuideDistribution distribution)
        : m_surface(surface), m_width(width), m_distribution(distribution) {
        if (distribution == GuideDistribution::GGX) {
            m_lobe = Frame(axis);
            return;
        }

        /* toSphere is one to one only above the surface */
        Vector aim = surface.toLocal(axis);
        if (aim.z <= 0) {
            m_width = 0;
            return;
        }

        m_lobe = Frame(normalize(toSphere(aim)));
        m_core = std::min(aim.z * width * width, (Float) 1);
        m_norm = 1 + (Float) 0.8 * (1 - std::sqrt(m_core));
    }

    /// Zero width marks a missing prediction
    bool valid() const {
        return m_width != 0;
    }

    /// u lies in [0, 1)^2. A zero vector is a failed draw.
    Vector sample(const Point2 &u) const {
        Float sinPhi, cosPhi;
        math::sincos(2 * M_PI * u.y, &sinPhi, &cosPhi);

        if (m_distribution == GuideDistribution::GGX) {
            Float r = m_width * std::sqrt(u.x);
            Vector local(r * cosPhi, r * sinPhi, std::sqrt(1 - u.x));
            return normalize(m_lobe.toWorld(local));
        }

        /* Invert the CDF at x = u.x I, where the core holds x <= 1. The tail
           solves sqrt(m / t) = sqrt(m) + 1.25 (I - x), written in 1 - u.x to
           keep small m accurate */
        Float x = u.x * m_norm;
        Float t = m_core * x;
        if (x > 1) {
            Float scale = std::sqrt(m_core) + (Float) 1.25 * m_norm * (1 - u.x);
            t = m_core / (scale * scale);
        }

        /* t = sin^2(angle / 2) from the lobe axis */
        Float r = 2 * std::sqrt(t * (1 - t));
        Vector s = m_lobe.toWorld(Vector(r * cosPhi, r * sinPhi, 1 - 2 * t));
        /* h = (s + n).z without cancellation. It vanishes at the south pole,
           the image of the whole horizon */
        Float h = s.z >= 0 ? 1 + s.z : (s.x * s.x + s.y * s.y) / (1 - s.z);
        if (h == 0)
            return Vector(0.0f);
        return m_surface.toWorld(normalize(Vector(s.x, s.y, h)));
    }

    Float pdf(const Vector &world) const {
        if (dot(world, m_surface.n) <= 0)
            return 0;

        if (m_distribution == GuideDistribution::GGX) {
            Vector v = m_lobe.toLocal(world);
            if (v.z <= 0)
                return 0;
            Float w2 = m_width * m_width;
            Float d = v.x * v.x + v.y * v.y + w2 * v.z * v.z;
            return INV_PI * w2 * v.z / (d * d);
        }

        Vector v = m_surface.toLocal(world);
        Float t = (toSphere(v) - m_lobe.n).lengthSquared() * (Float) 0.25;
        Float density = t <= m_core ? 1 / m_core
            : (Float) 0.4 * std::sqrt(m_core / t) / t;
        return INV_PI * v.z * density / m_norm;
    }

private:
    static Vector toSphere(const Vector &v) {
        return v * (2 * v.z) - Vector(0, 0, 1);
    }

    Frame m_surface, m_lobe;
    Float m_width = 0;
    GuideDistribution m_distribution = GuideDistribution::GGX;
    Float m_core = 0, m_norm = 0;
};

/* Predicts the direction from x through a dielectric interface to the light
   center c.

   A probe along w1 hits the interface at P. Let w2 be the unit direction from
   P to c, eta the transmitted IOR over the incident one, t = |P - x| and
   d = |c - P|.
   Snell's law holds when

       h = w1 - eta w2

   is normal to the interface. Turning w1 by dw turns w2 by about -(t / d) dw,
   so a linearized Newton step is

       w1 - h_tangent / (1 + eta t / d).

   Two probes take two steps. The width is the largest of three approximate
   angles at x from the last probe that hit glass. They are the step, the light
   radius seen through the interface, and the shift alpha |h| / (1 + eta t / d)
   from tilting the normal by the roughness alpha. */
inline DirectionGuide predictGuide(const Scene *scene, const Emitter *emitter,
        const Intersection &x, GuideDistribution distribution) {
    AABB bounds = emitter->getAABB();
    Float radius = bounds.getExtents().length() * 0.5f;
    Vector light = bounds.getCenter() - x.p;
    Float distance = light.length();
    if (distance == 0)
        return {};

    Ray ray(x.p, light / distance, Epsilon, distance, x.time);
    Float width = 0;
    for (int probe = 0; probe < 2; ++probe) {
        Intersection p;
        if (!scene->rayIntersect(ray, p))
            break;
        const BSDF *glass = p.getBSDF();
        if (!isGuideGlass(glass))
            break;

        Vector toLight = light - ray.d * p.t;
        Float d = toLight.length();
        if (d == 0)
            break;

        const Normal &n = p.shFrame.n;
        Float eta = glass->getEta();
        if (dot(ray.d, n) >= 0)
            eta = 1 / eta;
        Vector h = ray.d - (toLight / d) * eta;
        Float scale = 1 + eta * p.t / d;
        Vector corrected = ray.d - (h - n * dot(h, n)) / scale;
        Vector axis = normalize(corrected);
        Float alpha = glass->getRoughness(p, 1);
        Float spread = std::max(eta * radius / (d + eta * p.t), alpha * h.length() / scale);
        width = std::max((axis - ray.d).length(), spread);
        ray = Ray(x.p, axis, x.time);
    }
    if (width == 0)
        return {};
    return DirectionGuide(x.shFrame, ray.d, width, distribution);
}

MTS_NAMESPACE_END
