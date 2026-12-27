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
    if (!bsdf)
        return false;
    const std::string &name = bsdf->getClass()->getName();
    return name == "SmoothDielectric" || name == "RoughDielectric";
}

struct DirectionGuide {
    DirectionGuide() = default;

    DirectionGuide(const Frame &surface, const Vector &axis, Float width,
            GuideDistribution distribution)
        : m_surface(surface), m_width(width), m_distribution(distribution) {
        if (distribution == GuideDistribution::GGX) {
            m_lobe = Frame(axis);
            return;
        }

        Vector aim = surface.toLocal(axis);
        if (aim.z <= 0)
            m_width = 0;

        m_lobe = Frame(normalize(toSphere(aim)));
        m_mass = math::clamp(aim.z * width * width, (Float) 1e-12, (Float) 1);
        m_integral = 1 + (Float) 0.8 * (1 - std::sqrt(m_mass));
    }

    bool valid() const {
        return m_width > 0;
    }

    /// A zero vector consumes the draw as a failed connection.
    Vector sample(const Point2 &u) const {
        if (!valid())
            return Vector(0.0f);

        Float a = std::min(u.x, ONE_MINUS_EPS);
        Float sinPhi, cosPhi;
        math::sincos(2 * M_PI * u.y, &sinPhi, &cosPhi);

        if (m_distribution == GuideDistribution::GGX) {
            Float r = m_width * std::sqrt(a);
            Vector local(r * cosPhi, r * sinPhi, std::sqrt(1 - a));
            Vector world = normalize(m_lobe.toWorld(local));
            return dot(world, m_surface.n) > 0 ? world : Vector(0.0f);
        }

        Float x = a * m_integral;
        Float t = m_mass * x;
        if (x > 1) {
            // Invert the tail from its far end to preserve small core masses.
            Float scale = std::sqrt(m_mass) + (Float) 1.25 * m_integral * (1 - a);
            t = std::min((Float) 1, m_mass / (scale * scale));
        }

        Float r = 2 * std::sqrt(t * (1 - t));
        Vector s = m_lobe.toWorld(Vector(r * cosPhi, r * sinPhi, 1 - 2 * t));
        // Evaluate 1 + s.z without cancellation near the south pole.
        Float h = s.z >= 0 ? 1 + s.z : (s.x * s.x + s.y * s.y) / (1 - s.z);
        if (!(h > 0))
            return Vector(0.0f);
        return m_surface.toWorld(normalize(Vector(s.x, s.y, h)));
    }

    /// Solid-angle density, without conditioning on successful draws.
    Float pdf(const Vector &world) const {
        if (!valid() || dot(world, m_surface.n) <= 0)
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
        Float density = t <= m_mass ? 1 / m_mass
            : (Float) 0.4 * std::sqrt(m_mass / t) / t;
        return INV_PI * v.z * density / m_integral;
    }

private:
    static Vector toSphere(const Vector &v) {
        return v * (2 * v.z) - Vector(0, 0, 1);
    }

    Frame m_surface, m_lobe;
    Float m_width = 0;
    GuideDistribution m_distribution = GuideDistribution::GGX;
    Float m_mass = 0, m_integral = 0;
};

inline DirectionGuide predictGuide(const Scene *scene, const Emitter *emitter,
        const Intersection &x, GuideDistribution distribution) {
    AABB bounds = emitter->getAABB();
    Float radius = bounds.getExtents().length() * 0.5f;
    Vector light = bounds.getCenter() - x.p;
    Float distance = light.length();
    if (!bounds.isValid() || !(radius > 0 && distance > Epsilon)
            || !std::isfinite(radius) || !std::isfinite(distance))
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
        if (!(d > 0 && p.t > 0))
            break;

        const Normal &n = p.shFrame.n;
        Float eta = glass->getEta();
        if (dot(ray.d, n) >= 0)
            eta = 1 / eta;
        Vector h = ray.d - (toLight / d) * eta;
        Float scale = 1 + eta * p.t / d;
        Vector corrected = ray.d - (h - n * dot(h, n)) / scale;
        Float length = corrected.length();
        if (!(length > 0) || !std::isfinite(length))
            break;

        Vector axis = corrected / length;
        Float alpha = glass->getRoughness(p, 1);
        Float spread = std::max(eta * radius / (d + eta * p.t), alpha * h.length() / scale);
        Float w = std::max((axis - ray.d).length(), spread);
        if (!std::isfinite(w))
            break;
        width = std::max(w, (Float) 1e-5);
        ray = Ray(x.p, axis, x.time);
    }
    if (width == 0)
        return {};
    return DirectionGuide(x.shFrame, ray.d, width, distribution);
}

MTS_NAMESPACE_END
