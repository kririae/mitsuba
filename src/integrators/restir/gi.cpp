/*
    Spatial ReSTIR GI
    Ouyang et al., "ReSTIR GI: Path Resampling for Real-Time Path Tracing"
    (2021), Algorithms 2 and 4.

    x is a camera hit. One BSDF sample at x leads to a second surface y.
    To share y with nearby camera hits, write the indirect integral over area:

        integral V(x,y) [f_x cos_x] L_o(y -> x) G(x,y) dA_y
        G(x,y) = |cos_y| / distance(x,y)^2.

    Mitsuba's BSDF evaluation includes cos_x. The same G converts both the
    integrand and the sampling density from solid angle to surface area.
*/

#include "spatial.h"

MTS_NAMESPACE_BEGIN

struct IndirectSample {
    Point p;
    Normal geometricNormal, shadingNormal;
    Spectrum radiance;  // Reflected radiance leaving this side of y
    Float areaPdf = 0;  // Zero when there is no shareable sample
};

struct IndirectPixel : CameraSample {
    IndirectSample indirect;
    Spectrum estimate;  // The original BSDF-weighted indirect contribution
};

class ReSTIRGI : public SpatialIntegrator<IndirectPixel> {
public:
    ReSTIRGI(const Properties &props)
        : SpatialIntegrator(props) { }

    void generate(const Scene *scene, Sampler *sampler, IndirectPixel &pixel) const override {
        const Intersection &x = pixel.its;
        const BSDF *bsdf = x.getBSDF();

        // Let the standard path tracer combine emitter and BSDF sampling
        // for direct light. Its BSDF ray is independent of the GI ray below.
        pixel.local += estimateDirectMIS(scene, sampler, pixel);
        if (m_maxDepth == 2)
            return;

        // Algorithm 2. Draw a direction at x and find the sample point y.
        BSDFSamplingRecord bRec(x, sampler);
        Float solidAnglePdf;
        Spectrum throughput = bsdf->sample(bRec, solidAnglePdf, sampler->next2D());
        if (throughput.isZero())
            return;
        RayDifferential ray(x.p, x.toWorld(bRec.wo), x.time);
        if (m_strictNormals && dot(ray.d, x.geoFrame.n) * bRec.wo.z <= 0)
            return;

        // Emission at y already belongs to the direct estimate at x.
        RadianceQueryRecord query(scene, sampler);
        query.newQuery(RadianceQueryRecord::ERadianceNoEmission, NULL);
        query.depth = 2;
        if (!query.rayIntersect(ray))
            return;
        const Intersection y = query.its;
        Spectrum radiance = m_pathTracer->Li(ray, query);

        // A delta event cannot move to a new direction. At a glossy y,
        // changing the direction back to the camera hit changes L_o itself.
        // Keep these paths in the pixel that traced them.
        unsigned int lobes = y.getBSDF()->getType() & (BSDF::EAll | BSDF::EAnisotropic);
        if (!(bRec.sampledType & BSDF::ESmooth) || lobes != BSDF::EDiffuseReflection
                || y.hasSubsurface()) {
            pixel.local += throughput * radiance;
            return;
        }

        if (radiance.isZero())
            return;

        // A diffuse reflector may have different materials on its two sides.
        Float side = y.wi.z > 0 ? 1.0f : -1.0f;
        IndirectSample &sample = pixel.indirect;
        sample.p = y.p;
        sample.geometricNormal = side * y.geoFrame.n;
        sample.shadingNormal = side * y.shFrame.n;
        sample.radiance = radiance;
        pixel.estimate = throughput * radiance;
        sample.areaPdf = solidAnglePdf * absDot(y.geoFrame.n, ray.d) / (y.t * y.t);
    }

    struct Connection {
        Spectrum response = Spectrum(0.0f);  // f_x cos_x G(x,y)
        Float areaPdf = 0;
    };

    // Re-evaluate the connection in the receiver's frame. Eq. 11 is the
    // ratio G(receiver,y) / G(source,y) implicit in response / source.areaPdf.
    Connection connect(const Scene *scene, const Intersection &x, const IndirectSample &y) const {
        Connection edge;
        const BSDF *bsdf = x.getBSDF();
        if (!(bsdf->getType() & BSDF::ESmooth))
            return edge;

        Vector d = y.p - x.p;
        Vector wo = normalize(d);
        if (dot(y.shadingNormal, -wo) <= 0)
            return edge;

        BSDFSamplingRecord bRec(x, x.toLocal(wo));
        if (m_strictNormals && (dot(x.geoFrame.n, wo) * bRec.wo.z <= 0
                || dot(y.geometricNormal, -wo) <= 0))
            return edge;

        // A blocked edge contributes nothing and cannot generate y.
        Spectrum bsdfCos = bsdf->eval(bRec);
        int interactions = 0;
        if (bsdfCos.isZero() || scene->evalTransmittance(x.p, true, y.p, true,
                x.time, NULL, interactions).isZero())
            return edge;

        Float G = absDot(y.geometricNormal, wo) / d.lengthSquared();
        edge.response = bsdfCos * G;
        edge.areaPdf = bsdf->pdf(bRec) * G;
        return edge;
    }

    Spectrum resample(const Scene *scene, Sampler *sampler, const IndirectPixel &pixel,
            const std::vector<const IndirectPixel *> &neighbors) const override {
        // Algorithm 4 with pairwise MIS (Lin et al., GRIS, Eq. 38).
        // Split the integral into K+1 equal shares. The center owns one.
        // Each neighbor competes with the center for one additional share.
        const Float K = (Float) neighbors.size();
        const IndirectSample &center = pixel.indirect;
        Float centerShares = 1;
        Reservoir<Spectrum> paths;

        for (const IndirectPixel *neighbor : neighbors) {
            // At the neighbor's y, its share is K q_n / (q_x + K q_n).
            // The q_n cancels the original sample's inverse area density.
            const IndirectSample &y = neighbor->indirect;
            if (y.areaPdf > 0) {
                Connection edge = connect(scene, pixel.its, y);
                Float weight = K / (edge.areaPdf + K * y.areaPdf);
                Spectrum contribution = edge.response * y.radiance * weight;
                paths.update(contribution, contribution.getLuminance(), sampler->next1D());
            }

            // At our own y, ask whether this neighbor could have generated it.
            // Even a neighbor that happened to draw a black path competes.
            if (center.areaPdf > 0) {
                Connection reverse = connect(scene, neighbor->its, center);
                centerShares += center.areaPdf / (center.areaPdf + K * reverse.areaPdf);
            }
        }

        if (center.areaPdf > 0) {
            Spectrum contribution = pixel.estimate * centerShares;
            paths.update(contribution, contribution.getLuminance(), sampler->next1D());
        }

        if (paths.weightSum == 0)
            return Spectrum(0.0f);

        // Undo selection and average the K+1 shares. With no neighbors,
        // this recovers the original BSDF sample at x.
        Float selectionPdf = paths.sample.getLuminance() / paths.weightSum;
        return paths.sample / ((K + 1) * selectionPdf);
    }

    MTS_DECLARE_CLASS()
};

MTS_IMPLEMENT_CLASS(ReSTIRGI, false, MonteCarloIntegrator)
MTS_EXPORT_PLUGIN(ReSTIRGI, "Indirect lighting with spatial reservoir resampling")
MTS_NAMESPACE_END
