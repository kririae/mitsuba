/*
    ReSTIR DI on the unit square
    Bitterli et al., "Spatiotemporal Reservoir Resampling for Real-Time
    Ray Tracing with Dynamic Direct Lighting" (2020), Algorithm 3 and the
    MIS variant of Algorithm 6 described in Sections 4.3 and 4.4.

    A sample u is the pair of random numbers used to choose and sample a
    light. At surface x we want the integral of V_x(u) F_x(u) over that
    square. F is the unoccluded direct lighting estimate, V is visibility.

    Replaying u chooses the same light. Its sampling routine may produce
    a different endpoint at the new receiver, as for a spherical light.
    Each receiver gets its own change of measure through sampleEmitterDirect.
*/

#include "spatial.h"
#include "light.h"

MTS_NAMESPACE_BEGIN

struct DirectPixel : CameraSample {
    Reservoir<LightSample> lights;
};

class ReSTIRDI : public SpatialIntegrator<DirectPixel> {
public:
    ReSTIRDI(const Properties &props)
        : SpatialIntegrator(props), m_candidates(props.getInteger("candidates", 8)) {
        if (m_candidates < 1)
            Log(EError, "'candidates' must be positive");
    }

    Float target(const Scene *scene, const Intersection &its, const Point2 &u) const {
        return evaluateLight(scene, its, u, EUnshadowed, m_strictNormals).getLuminance();
    }

    // Streaming RIS (Algorithm 3). The proposal density on the unit square
    // is one, so the target itself is the candidate's selection weight.
    void generate(const Scene *scene, Sampler *sampler, DirectPixel &pixel) const override {
        // A light sample cannot hit an ideal mirror direction. Keep the
        // entire direct estimate local for such BSDFs, including plastic
        // where the highlight and diffuse response share the same surface.
        if (pixel.its.getBSDF()->getType() & BSDF::EDelta) {
            pixel.local += estimateDirectMIS(scene, sampler, pixel);
            return;
        }

        for (int i = 0; i < m_candidates; ++i) {
            Point2 u = sampler->next2D();
            LightSample light = { u, target(scene, pixel.its, u) };
            pixel.lights.update(light, light.target, sampler->next1D());
        }
    }

    Spectrum resample(const Scene *scene, Sampler *sampler, const DirectPixel &pixel,
            const std::vector<const DirectPixel *> &neighbors) const override {
        if (pixel.lights.count == 0)
            return Spectrum(0.0f);

        // Begin with our own candidates. Each neighbor lends a sample
        // representing M trials. Its new weight is t_here * M * W_source.
        // Substituting W_source = sum(w) / (M * t_source) leaves a ratio.
        Reservoir<LightSample> merged = pixel.lights;
        for (const DirectPixel *neighbor : neighbors) {
            const Reservoir<LightSample> &source = neighbor->lights;
            if (source.weightSum == 0)
                continue;

            Float ratio = target(scene, pixel.its, source.sample.u) / source.sample.target;
            merged.update(source.sample, source.weightSum * ratio, sampler->next1D());
        }
        if (merged.weightSum == 0)
            return Spectrum(0.0f);

        // Split the integral in proportion to M_i * target_i(u). Near a
        // glossy highlight, a neighbor that could barely sample u should
        // receive little of its contribution (Fig. 7). Evaluate all sources,
        // even one that happened to draw only zero-weight samples.
        const LightSample &winner = merged.sample;
        Float receiverTarget = target(scene, pixel.its, winner.u);
        Float targetSum = pixel.lights.count * receiverTarget;
        for (const DirectPixel *neighbor : neighbors) {
            if (neighbor->lights.count)
                targetSum += neighbor->lights.count * target(scene, neighbor->its, winner.u);
        }

        // The winner retains its source target. Its multiplicity already
        // entered the selection weight. Only this sample needs a shadow ray.
        Float misPerCandidate = winner.target / targetSum;
        Float W = merged.weightSum / receiverTarget * misPerCandidate;
        return evaluateLight(scene, pixel.its, winner.u, ETestVisibility, m_strictNormals) * W;
    }

    MTS_DECLARE_CLASS()
private:
    int m_candidates;
};

MTS_IMPLEMENT_CLASS(ReSTIRDI, false, MonteCarloIntegrator)
MTS_EXPORT_PLUGIN(ReSTIRDI, "Direct lighting with spatial reservoir resampling")
MTS_NAMESPACE_END
