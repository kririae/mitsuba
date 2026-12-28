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
#include "guide.h"

MTS_NAMESPACE_BEGIN

/*! \plugin{guidednee}{Path tracer with guided next event estimation}
 * \order{2}
 * \parameters{
 *     \parameter{neeSamples}{\Integer}{Positive number of emitter samples
 *         per ordinary direct lighting estimate. \default{1}}
 *     \parameter{guideSamples}{\Integer}{Number of additional connection
 *         attempts per eligible vertex. Zero disables guiding. \default{1}}
 *     \parameter{guideDistribution}{\String}{Direction distribution,
 *         either \code{ggx} or \code{minimax}. The latter uses a flat-topped,
 *         long-tailed approximation to the numerical minimax solution.
 *         \default{\code{ggx}}}
 * }
 *
 * This integrator accepts the settings of \pluginref{path}. In a surface
 * scene with one finite area light, it can connect the front of a diffuse
 * surface to the light through a single dielectric or rough dielectric
 * interface. Each attempt estimates only direct transmission there.
 * Scenes with participating media or multiple emitters use ordinary path
 * tracing. The same applies at surfaces wrapped in \pluginref{twosided}.
 * Guiding leaves the direction of the ordinary random walk unchanged.
 */
class GuidedNEE : public SurfacePathTracer {
public:
    GuidedNEE(const Properties &props) : SurfacePathTracer(props) {
        setParameters(props.getLong("neeSamples", 1), props.getLong("guideSamples", 1),
            props.getString("guideDistribution", "ggx"));
    }

    GuidedNEE(Stream *stream, InstanceManager *manager)
        : SurfacePathTracer(stream, manager) {
        int neeSamples = stream->readInt();
        int guideSamples = stream->readInt();
        setParameters(neeSamples, guideSamples, stream->readString());
    }

    void serialize(Stream *stream, InstanceManager *manager) const {
        SurfacePathTracer::serialize(stream, manager);
        stream->writeInt(m_neeSamples);
        stream->writeInt(m_guideSamples);
        stream->writeString(distributionName());
    }

    Spectrum Li(const RayDifferential &r, RadianceQueryRecord &rRec) const {
        GuidedConnection connection(*this, rRec);
        return trace(r, rRec, m_neeSamples, connection);
    }

    std::string toString() const {
        std::ostringstream oss;
        oss << "GuidedNEE[" << endl
            << "  maxDepth = " << m_maxDepth << "," << endl
            << "  rrDepth = " << m_rrDepth << "," << endl
            << "  strictNormals = " << m_strictNormals << "," << endl
            << "  hideEmitters = " << m_hideEmitters << "," << endl
            << "  neeSamples = " << m_neeSamples << "," << endl
            << "  guideSamples = " << m_guideSamples << "," << endl
            << "  guideDistribution = " << distributionName() << endl
            << "]";
        return oss.str();
    }

    MTS_DECLARE_CLASS()
private:
    void setParameters(int64_t neeSamples, int64_t guideSamples,
            const std::string &distribution) {
        if (neeSamples < 1 || neeSamples > std::numeric_limits<int>::max())
            Log(EError, "neeSamples must be a positive 32-bit integer");
        if (guideSamples < 0 || guideSamples > std::numeric_limits<int>::max())
            Log(EError, "guideSamples must be a nonnegative 32-bit integer");
        m_neeSamples = (int) neeSamples;
        m_guideSamples = (int) guideSamples;

        if (distribution == "ggx")
            m_distribution = GuideDistribution::GGX;
        else if (distribution == "minimax")
            m_distribution = GuideDistribution::Minimax;
        else
            Log(EError, "Expected 'ggx' or 'minimax' for guideDistribution, got '%s'",
                distribution.c_str());
    }

    const char *distributionName() const {
        return m_distribution == GuideDistribution::GGX ? "ggx" : "minimax";
    }

    /* Estimates direct light along X -> P -> Y a second time, where X is a
       diffuse receiver, P a dielectric point and Y the area light. The one
       ordinary BSDF sample at X has density p, and the N = guideSamples guide
       samples have density q. Balance weights give the strategies these shares

           ordinary   p / (p + N q)
           guided     N q / (p + N q)

       A guided sample is one of N with throughput F / q, where F is the BSDF
       times cosine at X. With D estimating the light that P transmits, it adds

           (1 / N) (F / q) (N q / (p + N q)) D = F D / (p + N q)

       The ordinary path multiplies its own D at P by the ordinary share.
       Reflection at P and longer paths keep full weight. Guide samples use a
       separate random stream and leave the ordinary walk unchanged. */
    class GuidedConnection {
    public:
        GuidedConnection(const GuidedNEE &integrator, const RadianceQueryRecord &rRec)
            : m_integrator(integrator), m_scene(rRec.scene), m_light(NULL),
              m_nextWeight(1.0f) {
            if (integrator.m_guideSamples == 0 || rRec.medium || m_scene->hasMedia())
                return;
            const auto &emitters = m_scene->getEmitters();
            if (emitters.size() == 1 && emitters[0]->getClass()->getName() == "AreaLight")
                m_light = emitters[0].get();
        }

        Spectrum begin(const Intersection &its, const BSDF *bsdf, bool canConnect) {
            /* The share staged at X lasts one vertex and applies if that is P */
            m_weight = isGuideGlass(bsdf) ? m_nextWeight : 1.0f;
            m_nextWeight = 1.0f;
            m_normal = its.shFrame.n;
            m_cosWi = Frame::cosTheta(its.wi);
            m_sampledType = 0;

            if (!m_light || !canConnect || Frame::cosTheta(its.wi) <= 0
                    || bsdf->getClass()->getName() != "SmoothDiffuse") {
                m_guide = DirectionGuide();
                return Spectrum(0.0f);
            }

            m_guide = predictGuide(m_scene, m_light, its, m_integrator.m_distribution);
            if (!m_guide.valid())
                return Spectrum(0.0f);

            Sampler *sampler = m_integrator.m_auxiliary.get();
            Spectrum result(0.0f);
            const int count = m_integrator.m_guideSamples;
            for (int i = 0; i < count; ++i) {
                Point2 u = sampler->next2D();
                /* Jittered strata in [0, 1). A failed sample is not redrawn */
                u.x = std::min((Float) ((i + (double) u.x) / count), ONE_MINUS_EPS);
                result += connect(its, bsdf, m_guide.sample(u), sampler);
            }
            return result;
        }

        void sampled(const Intersection &, const BSDFSamplingRecord &bRec,
                const Vector &wo, Float bsdfPdf) {
            m_sampledType = bRec.sampledType;
            if (m_guide.valid())
                m_nextWeight = bsdfPdf
                    / (bsdfPdf + m_integrator.m_guideSamples * m_guide.pdf(wo));
        }

        Float weight(const DirectSamplingRecord &dRec, Float, Float) const {
            /* Light samples call this before sampled() and are classified by
               side. BSDF hits call it after and are classified by sampled type */
            bool transmitted = m_sampledType ? (m_sampledType & BSDF::ETransmission)
                : m_cosWi * dot(m_normal, dRec.d) < 0;
            return transmitted ? m_weight : 1.0f;
        }

    private:
        Spectrum connect(const Intersection &x, const BSDF *bsdf,
                const Vector &wo, Sampler *sampler) const {
            BSDFSamplingRecord bRec(x, x.toLocal(wo), ERadiance);
            Float cosTheta = Frame::cosTheta(bRec.wo);
            if (cosTheta <= 0 || (m_integrator.m_strictNormals
                    && dot(x.geoFrame.n, wo) * cosTheta <= 0))
                return Spectrum(0.0f);

            RayDifferential ray(x.p, wo, x.time);
            Intersection its;
            if (!m_scene->rayIntersect(ray, its) || (m_integrator.m_strictNormals
                    && dot(ray.d, its.geoFrame.n) * Frame::cosTheta(its.wi) >= 0))
                return Spectrum(0.0f);
            const BSDF *glass = its.getBSDF(ray);
            if (!isGuideGlass(glass))
                return Spectrum(0.0f);

            Spectrum direct(0.0f);
            if (glass->getType() & BSDF::ESmooth)
                direct = sampleLight(its, glass, sampler);
            direct += sampleBSDF(its, glass, sampler);

            Float p = bsdf->pdf(bRec), q = m_guide.pdf(wo);
            return bsdf->eval(bRec) * direct / (p + m_integrator.m_guideSamples * q);
        }

        /* D adds a light sample and a BSDF sample at P. With M = neeSamples,
           light density pl and BSDF density pb, their power weights are

               light   (M pl)^2 / ((M pl)^2 + pb^2)
               BSDF    pb^2 / ((M pl)^2 + pb^2)

           The ordinary path averages M light samples under these weights, so
           the one sample here has the same mean. An ideal dielectric takes no
           light sample and its BSDF weight is one. */
        Spectrum sampleLight(const Intersection &its, const BSDF *glass,
                Sampler *sampler) const {
            DirectSamplingRecord dRec(its);
            Spectrum value = m_scene->sampleEmitterDirect(dRec, sampler->next2D());
            if (value.isZero())
                return Spectrum(0.0f);

            BSDFSamplingRecord bRec(its, its.toLocal(dRec.d), ERadiance);
            Float cosTheta = Frame::cosTheta(bRec.wo);
            if (Frame::cosTheta(its.wi) * cosTheta >= 0 || (m_integrator.m_strictNormals
                    && dot(its.geoFrame.n, dRec.d) * cosTheta <= 0))
                return Spectrum(0.0f);

            return value * glass->eval(bRec)
                * miWeight(m_integrator.m_neeSamples * dRec.pdf, glass->pdf(bRec));
        }

        Spectrum sampleBSDF(const Intersection &its, const BSDF *glass,
                Sampler *sampler) const {
            BSDFSamplingRecord bRec(its, sampler, ERadiance);
            Float pdf;
            Spectrum value = glass->sample(bRec, pdf, sampler->next2D());
            if (value.isZero() || !(bRec.sampledType & BSDF::ETransmission))
                return Spectrum(0.0f);

            Ray ray(its.p, its.toWorld(bRec.wo), its.time);
            if (m_integrator.m_strictNormals
                    && dot(its.geoFrame.n, ray.d) * Frame::cosTheta(bRec.wo) <= 0)
                return Spectrum(0.0f);

            Intersection hit;
            if (!m_scene->rayIntersect(ray, hit) || hit.shape->getEmitter() != m_light)
                return Spectrum(0.0f);

            Spectrum radiance = hit.Le(-ray.d);
            if (bRec.sampledType & BSDF::EDelta)
                return value * radiance;

            DirectSamplingRecord dRec(its);
            dRec.setQuery(ray, hit);
            Float lightPdf = m_scene->pdfEmitterDirect(dRec);
            return value * radiance * miWeight(pdf, m_integrator.m_neeSamples * lightPdf);
        }

        const GuidedNEE &m_integrator;
        const Scene *m_scene;
        const Emitter *m_light;
        DirectionGuide m_guide;
        Float m_nextWeight, m_weight;
        Normal m_normal;
        Float m_cosWi;
        unsigned int m_sampledType;
    };

    int m_neeSamples, m_guideSamples;
    GuideDistribution m_distribution;
    AuxiliaryStream m_auxiliary;
};

MTS_IMPLEMENT_CLASS_S(GuidedNEE, false, MonteCarloIntegrator)
MTS_EXPORT_PLUGIN(GuidedNEE, "Path tracer with guided next event estimation");
MTS_NAMESPACE_END
