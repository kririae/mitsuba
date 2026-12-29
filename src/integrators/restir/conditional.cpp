/*
    Conditional ReSTIR: borrowing a suffix after one BSDF bounce
    Kettunen et al., "Conditional Resampled Importance Sampling and
    ReSTIR" (2023), Sections 6.2–6.3 and supplemental Algorithm S.5.

    Split the path camera -> x -> y -> light at y. A prefix ends at y.
    A suffix is a pair u of random numbers for direct lighting at y.
    Let F_y(u) be the visible light estimate returned by evaluateLight.
    Given x, the indirect term for a smooth endpoint is

        E_y [ throughput(x -> y) * integral F_y(u) du ].

    Each pixel traces a supporting prefix to A and independently traces
    an integration prefix to B. We can borrow a neighbor's suffix even
    when its A and our B are on different walls.
*/

#include "spatial.h"
#include "light.h"

MTS_NAMESPACE_BEGIN

struct ConditionalPixel : CameraSample {
    Intersection support;
    Reservoir<LightSample> suffix;
};

class ConditionalReSTIR : public SpatialIntegrator<ConditionalPixel> {
public:
    ConditionalReSTIR(const Properties &props)
        : SpatialIntegrator(props), m_candidates(props.getInteger("candidates", 8)) {
        if (m_candidates < 1)
            Log(EError, "'candidates' must be positive");
        if (m_maxDepth == -1)
            m_maxDepth = 3;
        if (m_maxDepth > 3)
            Log(EError, "This example traces at most two scattering events (maxDepth=3)");
    }

    // Pass 1. Estimate direct light at x, then build a reservoir at A.
    void generate(const Scene *scene, Sampler *sampler, ConditionalPixel &pixel) const override {
        pixel.local += estimateDirectMIS(scene, sampler, pixel);
        if (m_maxDepth == 2)
            return;

        Surface A;
        Spectrum throughput = tracePrefix(scene, sampler, pixel.its, A);
        if (throughput.isZero() || !canBorrow(A.its))
            return;

        // The prefix is fixed while we sample u. Its throughput never
        // enters the suffix target (Eq. 20). We defer visibility to B.
        pixel.support = A.its;
        for (int i = 0; i < m_candidates; ++i) {
            Point2 u = sampler->next2D();
            Spectrum light = evaluateLight(scene, pixel.support, u, EUnshadowed, m_strictNormals);
            Float target = light.getLuminance();
            pixel.suffix.update(LightSample{u, target}, target, sampler->next1D());
        }
    }

    // Pass 2. Draw an independent integration prefix and gather at B.
    Spectrum resample(const Scene *scene, Sampler *sampler, const ConditionalPixel &pixel,
            const std::vector<const ConditionalPixel *> &neighbors) const override {
        if (m_maxDepth == 2)
            return Spectrum(0.0f);

        Surface B;
        Spectrum throughput = tracePrefix(scene, sampler, pixel.its, B);
        if (throughput.isZero())
            return Spectrum(0.0f);
        if (!canBorrow(B.its))
            return throughput * estimateDirectMIS(scene, sampler, B, 2);

        // Choose A by prefix geometry alone. Even a reservoir whose
        // candidates all had zero weight participates in this search.
        auto distanceSquared = [&](const ConditionalPixel *q) {
            return (q->support.p - B.its.p).lengthSquared();
        };
        const ConditionalPixel *nearest = pixel.suffix.count ? &pixel : nullptr;
        for (const ConditionalPixel *q : neighbors) {
            if (q->suffix.count && (!nearest || distanceSquared(q) < distanceSquared(nearest)))
                nearest = q;
        }

        return throughput * integrateSuffix(scene, sampler, B.its, nearest);
    }

    MTS_DECLARE_CLASS()
private:
    // Eq. 22 with one fresh (canonical) and one borrowed suffix.
    // In the unit square the shift A -> B is the identity. Each call to
    // evaluateLight converts the light sample to its receiver's measure.
    Spectrum integrateSuffix(const Scene *scene, Sampler *sampler, const Intersection &B,
            const ConditionalPixel *source) const {
        Point2 u = sampler->next2D();
        Spectrum fresh = evaluateLight(scene, B, u, ETestVisibility, m_strictNormals);
        if (!source)
            return fresh;

        // Generalized balance (Eq. 15). At any u, split the contribution
        // in proportion to t_B(u) and M * t_A(u). These shares sum to 1
        // at the same u. Each technique evaluates its own share at its
        // own sample. The fresh one covers lights behind A's surface.
        const Reservoir<LightSample> &r = source->suffix;
        Spectrum sum(0.0f);
        if (!fresh.isZero()) {
            Float tB = fresh.getLuminance();
            Spectrum atSupport = evaluateLight(scene, source->support, u, EUnshadowed, m_strictNormals);
            Float tA = atSupport.getLuminance();
            Float mis = tB / (tB + r.count * tA);
            sum += fresh * mis;
        }

        // The borrowed sample was selected at A. Its conditional weight
        // must still use A's target, even though we shade it at B.
        if (r.weightSum > 0) {
            Spectrum borrowed = evaluateLight(scene, B, r.sample.u, ETestVisibility, m_strictNormals);
            Float tB = borrowed.getLuminance();
            Float tA = r.sample.target;
            Float mis = r.count * tA / (tB + r.count * tA);
            Float W = r.weightSum / (r.count * tA);
            sum += borrowed * mis * W;
        }
        return sum;
    }

    // A direct light sample cannot capture the delta part of a BSDF.
    bool canBorrow(const Intersection &its) const {
        return !(its.getBSDF()->getType() & BSDF::EDelta) && !its.hasSubsurface();
    }

    // Emission at the endpoint is already included in direct light at x.
    Spectrum tracePrefix(const Scene *scene, Sampler *sampler,
            const Intersection &x, Surface &end) const {
        BSDFSamplingRecord bs(x, sampler);
        Spectrum throughput = x.getBSDF()->sample(bs, sampler->next2D());
        if (throughput.isZero())
            return Spectrum(0.0f);

        Vector wo = x.toWorld(bs.wo);
        if (m_strictNormals && dot(x.geoFrame.n, wo) * Frame::cosTheta(bs.wo) <= 0)
            return Spectrum(0.0f);

        end.ray = RayDifferential(x.p, wo, x.time);
        if (!scene->rayIntersect(end.ray, end.its))
            return Spectrum(0.0f);
        if (m_strictNormals && dot(end.its.geoFrame.n, wo) * Frame::cosTheta(end.its.wi) > 0)
            return Spectrum(0.0f);
        return throughput;
    }

    int m_candidates;
};

MTS_IMPLEMENT_CLASS(ConditionalReSTIR, false, MonteCarloIntegrator)
MTS_EXPORT_PLUGIN(ConditionalReSTIR, "Conditional ReSTIR with one borrowed light suffix")
MTS_NAMESPACE_END
