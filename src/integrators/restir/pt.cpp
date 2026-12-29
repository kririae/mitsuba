/*
    Spatial ReSTIR PT with random replay
    Lin et al., "Generalized Resampled Importance Sampling", 2022.
    https://graphics.cs.utah.edu/research/projects/gris/sig22_GRIS.pdf

    By default the domain starts at a fixed camera hit x. In the
    resampleCamera mode, x denotes a pixel and the stream also samples
    the film and lens. Each candidate can then see a different surface.

    Let F_x(u) be the contribution of Mitsuba's path tracer when fed
    the stream u of uniform random numbers. A candidate
    includes the contributions of the entire walk, with direct lighting,
    BSDF sampling, MIS and roulette already accounted for.

    We integrate F_x(u) over the unit hypercube. Replaying u from another
    hit y may produce a very different path, e.g. a reflection in place of
    a refraction. In primary sample space the shift is simply u -> u and
    its Jacobian is one (§8.1). Here we replay all the way to termination.
*/

#include "spatial.h"
#include <mitsuba/core/qmc.h>

MTS_NAMESPACE_BEGIN

/// The seed also determines any extra dimensions a longer walk will need.
class PathReplaySampler : public Sampler {
public:
    explicit PathReplaySampler(uint32_t seed)
        : Sampler(Properties()), m_seed(seed), m_dimension(0) { }

    Float next1D() override {
        // Four rounds visibly correlate successive dimensions through refractive water.
        return sampleTEAFloat(m_seed, m_dimension++, 8);
    }

    Point2 next2D() override {
        Float x = next1D();
        return Point2(x, next1D());
    }

private:
    uint32_t m_seed, m_dimension;
};

struct PathSample {
    uint32_t seed;
    Spectrum radiance;
};

struct PathPixel : CameraSample {
    PathSample path;
    Float contributionWeight = 0;
};

class ReSTIRPT : public SpatialIntegrator<PathPixel> {
public:
    ReSTIRPT(const Properties &props)
        : SpatialIntegrator(props), m_candidates(props.getInteger("candidates", 4)) {
        m_resampleCamera = props.getBoolean("resampleCamera", false);
        if (m_candidates < 1)
            Log(EError, "'candidates' must be positive");
    }

    bool preprocess(const Scene *scene, RenderQueue *queue, const RenderJob *job,
            int sceneID, int sensorID, int samplerID) override {
        const Film *film = scene->getFilm();
        if (m_resampleCamera && (film->hasAlpha() ||
                film->getReconstructionFilter()->getClass()->getName() != "BoxFilter"))
            Log(EError, "Camera resampling integrates a box-filtered pixel without alpha");
        return SpatialIntegrator::preprocess(scene, queue, job, sceneID, sensorID, samplerID);
    }

    void sampleCamera(const Scene *scene, Sampler *sampler, PathPixel &pixel) const override {
        if (!m_resampleCamera) {
            SpatialIntegrator::sampleCamera(scene, sampler, pixel);
            return;
        }

        // Area ReSTIR (Zhang et al., 2024, §4.1). A candidate now includes
        // the camera ray. Even the background belongs to the pixel integral.
        pixel.position += Vector2(0.5f);
        pixel.active = true;
    }

    Spectrum replay(const Scene *scene, const PathPixel &pixel, uint32_t seed) const {
        PathReplaySampler stream(seed);
        RadianceQueryRecord query(scene, &stream);

        if (m_resampleCamera) {
            // Lens vertex copy (§4.6). The film translates by an integer
            // pixel offset. Subpixel coordinates and lens position stay fixed.
            Point2 position = pixel.position + Vector2(stream.next2D()) - Vector2(0.5f);
            Point2 lens = stream.next2D();
            RayDifferential ray;
            Spectrum weight = scene->getSensor()->sampleRayDifferential(
                ray, position, lens, pixel.timeSample);
            ray.scaleDifferential(pixel.differentialScale);
            query.newQuery(RadianceQueryRecord::ERadiance, NULL);
            return weight * m_pathTracer->Li(ray, query);
        }

        // The camera pass already traced this ray and counted visible emission.
        query.newQuery(RadianceQueryRecord::ERadianceNoEmission
            & ~RadianceQueryRecord::EIntersection, NULL);
        query.its = pixel.its;
        return m_pathTracer->Li(pixel.ray, query);
    }

    void generate(const Scene *scene, Sampler *sampler, PathPixel &pixel) const override {
        // Uniform streams have unit density. Use t_x(u) = luminance(F_x(u)).
        Reservoir<PathSample> paths;
        for (int i = 0; i < m_candidates; ++i) {
            // Each coordinate supplies 16 bits of the replay seed.
            Point2 u = sampler->next2D();
            uint32_t seed = (uint32_t(u.x * 65536) << 16) | uint32_t(u.y * 65536);
            Spectrum radiance = replay(scene, pixel, seed);
            paths.update({seed, radiance}, radiance.getLuminance(), sampler->next1D());
        }

        if (paths.weightSum == 0)
            return;

        // For each selectable stream, P(select | candidates) * W = 1/C.
        pixel.path = paths.sample;
        Float target = pixel.path.radiance.getLuminance();
        pixel.contributionWeight = paths.weightSum / (paths.count * target);
    }

    Spectrum resample(const Scene *scene, Sampler *sampler, const PathPixel &pixel,
            const std::vector<const PathPixel *> &neighbors) const override {
        // Pairwise MIS (Eq. 38) splits the integral into K+1 equal shares.
        // One belongs to the center. Each neighbor competes with the center
        // for one more share, in proportion to K t_neighbor(u) and t_center(u).
        const Float K = (Float) neighbors.size();
        Float centerShares = 1;
        Reservoir<Spectrum> result;

        for (const PathPixel *neighbor : neighbors) {
            // How much of the pair's share can the neighbor's path claim?
            if (neighbor->contributionWeight > 0) {
                Spectrum shifted = replay(scene, pixel, neighbor->path.seed);
                Float atCenter = shifted.getLuminance();
                Float atNeighbor = neighbor->path.radiance.getLuminance();
                Float share = K * atNeighbor / (atCenter + K * atNeighbor);
                Spectrum contribution = shifted * (share * neighbor->contributionWeight);
                result.update(contribution, contribution.getLuminance(), sampler->next1D());
            }

            // Reverse the replay for the center's path. Even an empty neighbor
            // reservoir could have selected this path if it had drawn its seed.
            if (pixel.contributionWeight > 0) {
                Float atCenter = pixel.path.radiance.getLuminance();
                Float atNeighbor = replay(scene, *neighbor, pixel.path.seed).getLuminance();
                centerShares += atCenter / (atCenter + K * atNeighbor);
            }
        }

        if (pixel.contributionWeight > 0) {
            Spectrum contribution = pixel.path.radiance * (centerShares * pixel.contributionWeight);
            result.update(contribution, contribution.getLuminance(), sampler->next1D());
        }

        if (result.weightSum == 0)
            return Spectrum(0.0f);

        // Eq. 22. The common 1/(K+1) factor cancels during selection.
        Float selectionPdf = result.sample.getLuminance() / result.weightSum;
        return result.sample / ((K + 1) * selectionPdf);
    }

    MTS_DECLARE_CLASS()
private:
    int m_candidates;
    bool m_resampleCamera;
};

MTS_IMPLEMENT_CLASS(ReSTIRPT, false, MonteCarloIntegrator)
MTS_EXPORT_PLUGIN(ReSTIRPT, "Spatial ReSTIR path tracing with random replay")
MTS_NAMESPACE_END
