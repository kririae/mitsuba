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

#include "path.h"
#include "auxiliary.h"
#include "manifold.h"

MTS_NAMESPACE_BEGIN

/*! \plugin{mnee}{Path tracer with manifold next event estimation}
 *
 * This integrator accepts the settings of \pluginref{path}. In a surface
 * scene, it attempts one additional connection from the front of a diffuse
 * surface to a point on an area light through any sequence of smooth and
 * rough dielectric transmissions, including a \pluginref{blendbsdf} of one of
 * each with equal indices of refraction. It shares a transmissive path only when
 * solving again recovers it, and the light hit lies on a rectangle or on an
 * isolated mesh whose face normal agrees with the sampled normal to
 * numerical precision.
 */
class MNEE : public SurfacePathTracer {
public:
    MNEE(const Properties &props) : SurfacePathTracer(props) { }

    MNEE(Stream *stream, InstanceManager *manager)
        : SurfacePathTracer(stream, manager) { }

    Spectrum Li(const RayDifferential &r, RadianceQueryRecord &rRec) const {
        ManifoldConnection connection(*this, rRec);
        return trace(r, rRec, 1, connection);
    }

    std::string toString() const {
        std::ostringstream oss;
        oss << "MNEE[" << endl
            << "  maxDepth = " << m_maxDepth << "," << endl
            << "  rrDepth = " << m_rrDepth << "," << endl
            << "  strictNormals = " << m_strictNormals << "," << endl
            << "  hideEmitters = " << m_hideEmitters << endl
            << "]";
        return oss.str();
    }

    MTS_DECLARE_CLASS()
private:
    class ManifoldConnection {
    public:
        ManifoldConnection(const MNEE &integrator, const RadianceQueryRecord &rRec)
            : m_integrator(integrator), m_rRec(rRec), m_scene(rRec.scene),
              m_enabled(!rRec.medium && !m_scene->hasMedia()),
              m_receiver(false), m_active(false) { }

        Spectrum begin(const Intersection &its, const BSDF *bsdf, bool canConnect) {
            /* trace overwrites its, so the suffix keeps its own vertices. */
            if (m_active && mnee::isInterface(bsdf)) {
                m_prefix *= m_pdf;
                /* Holds for emitter samples. sampled records the actual class. */
                m_path.push_back(mnee::Vertex(its, ESolidAngle));
            } else {
                m_active = false;
            }

            m_receiver = m_enabled && canConnect && Frame::cosTheta(its.wi) > 0
                && bsdf->getClass()->getName() == "SmoothDiffuse";
            return m_receiver ? connect(its, bsdf) : Spectrum(0.0f);
        }

        void sampled(const Intersection &its, const BSDFSamplingRecord &bRec,
                const Vector &, Float bsdfPdf) {
            if (m_receiver) {
                m_x = its;
                m_xPdf = bsdfPdf;
                m_path.clear();
                m_prefix = m_pdf = 1;
                m_active = true;
            } else if (m_active && (bRec.sampledType & BSDF::ETransmission)) {
                m_path.back().measure = BSDF::getMeasure(bRec.sampledType);
                m_pdf = bsdfPdf;
            } else {
                m_active = false;
            }
        }

        /* Runs before sampled for emitter samples, and after it for emitter hits.
           m_prefix excludes the last vertex in both cases. */
        Float weight(const DirectSamplingRecord &y, Float lightPdf, Float bsdfPdf) const {
            if (!m_active || m_path.empty() || !isAreaLight(y.object)
                    || !transmits(m_path.back(), y))
                return 1.0f;

            double pdf = mnee::pdf(m_scene, m_x, y.p, m_path);
            if (pdf == 0)
                return 1.0f;

            return weights(m_path, y, m_xPdf, m_prefix, lightPdf, bsdfPdf, pdf).ordinary;
        }

    private:
        static bool isAreaLight(const ConfigurableObject *emitter) {
            return emitter->getClass()->getName() == "AreaLight";
        }

        static bool transmits(const Intersection &p, const DirectSamplingRecord &y) {
            return dot(y.n, y.d) < 0 && Frame::cosTheta(p.wi) * dot(p.shFrame.n, y.d) < 0;
        }

        /* World direction from path[i] towards the light. */
        static Vector outgoing(const mnee::Chain &path, size_t i, const Vector &last) {
            return i + 1 < path.size() ? -path[i+1].toWorld(path[i+1].wi) : last;
        }

        /* kappa = |ds/domega_o| at s = 0, with s the half-vector slope of
           linearize(). An ideal transmission of probability P has the density
           P * kappa * delta(s) per solid angle, so kappa takes the delta of the
           BSDF to the slope measure of mnee::sample. */
        static double slopeJacobian(const Intersection &p, const Vector &wo) {
            double cosWi = Frame::cosTheta(p.wi);
            double cosWo = dot(p.shFrame.n, wo);
            double eta = mnee::transmission(p.getBSDF()).eta;
            if (cosWi < 0)
                eta = 1.0 / eta;
            double hz = cosWi + eta * cosWo;
            return eta * eta * std::abs(cosWo) / (hz * hz);
        }

        struct Weights {
            /* Share of light and BSDF sampling together */
            Float ordinary;
            /* Turns the throughput of connect() into the manifold estimate.
               Outside the range of Float for long chains of sharp interfaces */
            double manifoldFactor;
        };

        bool matchesEndpoint(const Intersection &hit, const DirectSamplingRecord &y) const {
            if (hit.shape->getClass()->getName() == "Rectangle")
                return true;
            if (!hit.shape->getClass()->derivesFrom(MTS_CLASS(TriMesh)))
                return false;

            /* Shape::pdfDirect projects the sampled normal, including at grazing angles. */
            const Float normalTolerance = 2e-5f;
            const Normal &n = hit.geoFrame.n;
            Vector difference = y.n - n;
            if (difference.lengthSquared() > normalTolerance * normalTolerance
                    || absDot(difference, y.d) > normalTolerance * absDot(y.n, y.d))
                return false;

            /* Project world-coordinate roundoff onto the face, then back along the ray. */
            Float scale = hit.t + std::abs(n.x * hit.p.x) + std::abs(n.y * hit.p.y)
                + std::abs(n.z * hit.p.z);
            Float tolerance = 4 * std::numeric_limits<Float>::epsilon() * scale / absDot(n, y.d);

            /* The shadow interval must cover roundoff in both the sample and the next hit. */
            if (2 * tolerance > ShadowEpsilon * hit.t || std::abs(hit.t - y.dist) > tolerance)
                return false;

            Float end = hit.t * (1 + ShadowEpsilon);
            return !m_scene->rayIntersect(Ray(y.ref, y.d, std::nextafter(hit.t, end), end, y.time));
        }

        /* Power heuristic between three strategies, with densities of (P, Y)
           per unit area given X. P_k is the last interface and
               G = |cos Y| / d^2 * prod_i |cos P_i| / d_i^2,
           times kappa at each ideal interface. xPdf is the BSDF direction
           density at X, prefix = prod_{i<k} p(P_i) and a = xPdf * prefix * G.
               light sampling at P_k   l = a * lightPdf
               BSDF sampling at P_k    b = a * bsdfPdf
               manifold connection     m = areaPdf(Y) * solutionPdf
           trace already divides the ordinary share between l and b, so that
           share is (l^2 + b^2) / (l^2 + b^2 + m^2). The manifold estimate is
           throughput * G / m, weighted by m^2 / (l^2 + b^2 + m^2). */
        Weights weights(const mnee::Chain &path, const DirectSamplingRecord &y,
                Float xPdf, double prefix, Float lightPdf, Float bsdfPdf,
                double solutionPdf) const {
            const Weights ordinaryOnly = { 1.0f, 0.0 };
            const Intersection &p = path.back();

            Ray ray(p.p, y.d, Epsilon, y.dist * (1 + ShadowEpsilon), p.time);
            Intersection hit;
            if (!m_scene->rayIntersect(ray, hit) || hit.shape->getEmitter() != y.object
                    || dot(hit.shFrame.n, y.d) >= 0 || !matchesEndpoint(hit, y))
                return ordinaryOnly;

            PositionSamplingRecord position(hit);
            position.object = hit.shape->getEmitter();
            Float areaPdf = m_scene->pdfEmitterPosition(position);

            double geometry = absDot(y.n, y.d) / ((double) y.dist * y.dist);
            for (size_t i = 0; i < path.size(); ++i) {
                const mnee::Vertex &v = path[i];
                geometry *= absDot(v.geoFrame.n, v.toWorld(v.wi)) / ((double) v.t * v.t);
                if (v.measure == EDiscrete)
                    geometry *= slopeJacobian(v, outgoing(path, i, y.d));
            }

            double a = xPdf * geometry * prefix;
            double l = a * lightPdf;
            double b = a * bsdfPdf;
            double m = areaPdf * solutionPdf;
            double ordinary = l*l + b*b;
            double sum = ordinary + m*m;
            return { (Float) (ordinary / sum), geometry * m / sum };
        }

        Spectrum connect(const Intersection &x, const BSDF *bsdf) const {
            Sampler *sampler = m_integrator.m_auxiliary.get();
            PositionSamplingRecord position(x.time);
            m_scene->sampleEmitterPosition(position, sampler->next2D());
            if (!isAreaLight(position.object))
                return Spectrum(0.0f);

            const int maxInterfaces = m_integrator.m_maxDepth < 0
                ? -1 : m_integrator.m_maxDepth - m_rRec.depth - 1;
            mnee::Chain path;
            double solutionPdf = mnee::sample(m_scene, x, position.p, sampler,
                maxInterfaces, path);
            if (solutionPdf == 0)
                return Spectrum(0.0f);

            DirectSamplingRecord y(path.back().p, x.time);
            static_cast<PositionSamplingRecord &>(y) = position;
            y.d = y.p - y.ref;
            y.dist = y.d.length();
            y.d /= y.dist;
            if (!transmits(path.back(), y))
                return Spectrum(0.0f);

            Vector wo = -path.front().toWorld(path.front().wi);
            BSDFSamplingRecord diffuse(x, x.toLocal(wo), ERadiance);
            if (m_integrator.m_strictNormals
                    && dot(x.geoFrame.n, wo) * Frame::cosTheta(diffuse.wo) <= 0)
                return Spectrum(0.0f);

            const Emitter *light = static_cast<const Emitter *>(y.object);
            /* Radiance and BSDF values along the path. weights() supplies the
               geometry and the sampling density of Y and P. */
            typedef TSpectrum<double, SPECTRUM_SAMPLES> Product;
            Product value(light->evalPosition(y) * INV_PI * bsdf->eval(diffuse));
            double prefix = 1;
            Float lastPdf = 1;
            for (size_t i = 0; i < path.size(); ++i) {
                const mnee::Vertex &p = path[i];
                wo = outgoing(path, i, y.d);
                BSDFSamplingRecord glass(p, p.toLocal(wo), ERadiance);
                if (m_integrator.m_strictNormals
                        && (dot(p.geoFrame.n, p.toWorld(p.wi)) * Frame::cosTheta(p.wi) <= 0
                            || dot(p.geoFrame.n, wo) * Frame::cosTheta(glass.wo) <= 0))
                    return Spectrum(0.0f);

                const BSDF *interfaceBSDF = p.getBSDF();
                prefix *= lastPdf;
                lastPdf = interfaceBSDF->pdf(glass, p.measure);
                value *= Product(interfaceBSDF->eval(glass, p.measure));
            }

            y.measure = ESolidAngle;
            Float lightPdf = path.back().measure == EDiscrete
                ? 0.0f : m_scene->pdfEmitterDirect(y);
            Weights w = weights(path, y, bsdf->pdf(diffuse), prefix, lightPdf,
                lastPdf, solutionPdf);
            return Spectrum(value * w.manifoldFactor);
        }

        const MNEE &m_integrator;
        const RadianceQueryRecord &m_rRec;
        const Scene *m_scene;
        const bool m_enabled;
        bool m_receiver, m_active;
        Intersection m_x;
        /* Transmissive vertices sampled since m_x, valid while m_active. */
        mnee::Chain m_path;
        Float m_xPdf, m_pdf;
        double m_prefix;
    };

    AuxiliaryStream m_auxiliary;
};

MTS_IMPLEMENT_CLASS_S(MNEE, false, MonteCarloIntegrator)
MTS_EXPORT_PLUGIN(MNEE, "Path tracer with manifold next event estimation");
MTS_NAMESPACE_END
