#pragma once

#include <mitsuba/render/scene.h>

MTS_NAMESPACE_BEGIN

// Replaying the same u at another surface can move the sampled endpoint.
// Keep the original unshadowed score for the source's share of the integral.
struct LightSample {
    Point2 u;
    Float target;  // Luminance at the owner of this reservoir
};

enum Visibility { EUnshadowed, ETestVisibility };

// DI and Conditional ReSTIR replay the same pair of random numbers u.
// sampleEmitterDirect already divides by both the probability of selecting
// the emitter and the conditional density of its sample at this receiver.
inline Spectrum evaluateLight(const Scene *scene, const Intersection &receiver,
        const Point2 &u, Visibility visibility, bool strictNormals) {
    DirectSamplingRecord light(receiver);
    Spectrum radianceOverPdf = scene->sampleEmitterDirect(light, u, visibility == ETestVisibility);
    if (radianceOverPdf.isZero())
        return Spectrum(0.0f);

    BSDFSamplingRecord bRec(receiver, receiver.toLocal(light.d));
    if (strictNormals && dot(receiver.geoFrame.n, light.d) * Frame::cosTheta(bRec.wo) <= 0)
        return Spectrum(0.0f);
    return radianceOverPdf * receiver.getBSDF()->eval(bRec);
}

MTS_NAMESPACE_END
