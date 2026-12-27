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
 * scene with one area light, it attempts one additional connection from
 * the front of a diffuse surface through one smooth or rough dielectric
 * interface. It shares transmission only for a recoverable path to a
 * rectangle or an isolated mesh light hit whose face normal agrees
 * with the sampled normal to numerical precision.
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
            : m_integrator(integrator), m_scene(rRec.scene), m_light(NULL),
              m_receiver(false) {
            const auto &emitters = m_scene->getEmitters();
            if (!rRec.medium && !m_scene->hasMedia() && emitters.size() == 1
                    && emitters[0]->getClass()->getName() == "AreaLight")
                m_light = emitters[0].get();
        }

        Spectrum begin(const Intersection &its, const BSDF *bsdf, bool canConnect) {
            /* Keep both endpoints for replay after trace overwrites its. */
            if (m_receiver && mnee::isInterface(bsdf))
                m_p = its;
            else
                m_p.shape = NULL;

            m_receiver = m_light && canConnect && Frame::cosTheta(its.wi) > 0
                && bsdf->getClass()->getName() == "SmoothDiffuse";
            return m_receiver ? connect(its, bsdf) : Spectrum(0.0f);
        }

        void sampled(const Intersection &its, const BSDFSamplingRecord &,
                const Vector &, Float bsdfPdf) {
            if (m_receiver) {
                m_x = its;
                m_xPdf = bsdfPdf;
            }
        }

        Float weight(const DirectSamplingRecord &y, Float lightPdf, Float bsdfPdf) const {
            if (!m_p.shape || y.object != m_light || !transmits(m_p, y))
                return 1.0f;

            Float pdf = mnee::pdf(m_scene, m_x, y.p, m_p);
            if (!(pdf > 0))
                return 1.0f;

            return weights(m_p, y, m_xPdf, lightPdf, bsdfPdf, pdf).ordinary;
        }

    private:
        static bool transmits(const Intersection &p, const DirectSamplingRecord &y) {
            return dot(y.n, y.d) < 0 && Frame::cosTheta(p.wi) * dot(p.shFrame.n, y.d) < 0;
        }

        struct Weights {
            Float ordinary, manifoldFactor;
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

        Weights weights(const Intersection &p,
                const DirectSamplingRecord &y, Float xPdf, Float lightPdf,
                Float bsdfPdf, Float solutionPdf) const {
            const Weights ordinaryOnly = { 1.0f, 0.0f };
            if (!(xPdf > 0 && lightPdf >= 0 && bsdfPdf >= 0
                    && solutionPdf > 0 && p.t > 0 && y.dist > Epsilon))
                return ordinaryOnly;

            Ray ray(p.p, y.d, Epsilon, y.dist * (1 + ShadowEpsilon), p.time);
            Intersection hit;
            if (!m_scene->rayIntersect(ray, hit) || hit.shape->getEmitter() != m_light
                    || dot(hit.shFrame.n, y.d) >= 0 || !matchesEndpoint(hit, y))
                return ordinaryOnly;

            Float areaPdf = m_light->pdfPosition(PositionSamplingRecord(hit));
            if (!(areaPdf > 0))
                return ordinaryOnly;

            double gXP = absDot(p.geoFrame.n, p.toWorld(p.wi)) / ((double) p.t * p.t);
            double gPY = absDot(y.n, y.d) / ((double) y.dist * y.dist);
            double geometry = gXP * gPY;

            const BSDF *interfaceBSDF = p.getBSDF();
            if (BSDF::getMeasure(interfaceBSDF->getType()) == EDiscrete) {
                /* At zero slope, d(omega_X)/dA_Y = gXP * kappa * gPY / J.
                   J is the slope Jacobian at P, included in solutionPdf.
                   The eta squared in kappa belongs to the change of variables. */
                double cosWi = Frame::cosTheta(p.wi);
                double cosWo = dot(p.shFrame.n, y.d);
                double eta = interfaceBSDF->getEta();
                if (cosWi < 0)
                    eta = 1.0 / eta;
                double hz = cosWi + eta * cosWo;
                if (hz == 0)
                    return ordinaryOnly;
                double kappa = eta * eta * std::abs(cosWo) / (hz * hz);
                geometry *= kappa;
            }

            /* trace already splits the ordinary share by the power heuristic. */
            double l = xPdf * geometry * lightPdf;
            double b = xPdf * geometry * bsdfPdf;
            double m = (double) areaPdf * solutionPdf;
            double ordinary = l*l + b*b;
            double sum = ordinary + m*m;
            if (!(geometry > 0 && sum > 0) || !std::isfinite(sum))
                return ordinaryOnly;
            return { (Float) (ordinary / sum), (Float) (geometry * m / sum) };
        }

        Spectrum connect(const Intersection &x, const BSDF *bsdf) const {
            Sampler *sampler = m_integrator.m_auxiliary.get();
            DirectSamplingRecord y(x.p, x.time);
            m_light->samplePosition(y, sampler->next2D());
            if (y.measure != EArea || !(y.pdf > 0))
                return Spectrum(0.0f);

            mnee::Solution solution;
            if (!mnee::sample(m_scene, x, y.p, sampler->next2D(), solution))
                return Spectrum(0.0f);

            const Intersection &p = solution.its;
            y.ref = p.p;
            y.d = y.p - p.p;
            y.dist = y.d.length();
            if (!(y.dist > Epsilon))
                return Spectrum(0.0f);
            y.d /= y.dist;
            if (!transmits(p, y))
                return Spectrum(0.0f);

            Vector wo = -p.toWorld(p.wi);
            BSDFSamplingRecord diffuse(x, x.toLocal(wo), ERadiance);
            BSDFSamplingRecord glass(p, p.toLocal(y.d), ERadiance);
            if (m_integrator.m_strictNormals
                    && (dot(x.geoFrame.n, wo) * Frame::cosTheta(diffuse.wo) <= 0
                        || dot(p.geoFrame.n, wo) * Frame::cosTheta(p.wi) >= 0
                        || dot(p.geoFrame.n, y.d) * Frame::cosTheta(glass.wo) <= 0))
                return Spectrum(0.0f);

            Spectrum radiance = m_light->evalPosition(y) * INV_PI;
            y.object = m_light;
            y.measure = ESolidAngle;
            const BSDF *interfaceBSDF = p.getBSDF();
            EMeasure measure = BSDF::getMeasure(interfaceBSDF->getType());
            Float lightPdf = measure == EDiscrete ? 0.0f : m_scene->pdfEmitterDirect(y);
            Weights w = weights(p, y, bsdf->pdf(diffuse), lightPdf,
                interfaceBSDF->pdf(glass, measure), solution.pdf);
            if (w.manifoldFactor == 0)
                return Spectrum(0.0f);
            return radiance * bsdf->eval(diffuse) * interfaceBSDF->eval(glass, measure)
                * w.manifoldFactor;
        }

        const MNEE &m_integrator;
        const Scene *m_scene;
        const Emitter *m_light;
        bool m_receiver;
        Intersection m_x, m_p;
        Float m_xPdf;
    };

    AuxiliaryStream m_auxiliary;
};

MTS_IMPLEMENT_CLASS_S(MNEE, false, MonteCarloIntegrator)
MTS_EXPORT_PLUGIN(MNEE, "Path tracer with manifold next event estimation");
MTS_NAMESPACE_END
