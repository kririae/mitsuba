#pragma once

#include "reservoir.h"
#include <mitsuba/core/plugin.h>
#include <mitsuba/core/statistics.h>
#include <mitsuba/render/imageblock.h>
#include <mitsuba/render/renderjob.h>
#include <mitsuba/render/scene.h>
#if defined(MTS_OPENMP)
#include <omp.h>
#endif

MTS_NAMESPACE_BEGIN

struct Surface {
    RayDifferential ray;
    Intersection its;
};

/// Each estimator adds the sample that this pixel can lend to a neighbor.
struct CameraSample : Surface {
    Point2 position;
    Float timeSample, differentialScale;
    Spectrum sensorWeight = Spectrum(1.0f);
    Spectrum local = Spectrum(0.0f);  // Terms outside the resampled integral
    Float alpha = 1.0f;
    bool active = false;
};

/// One fresh screen of samples per pass. Finish generating all candidates
/// before any pixel borrows from its neighbors. Keep these sources immutable
/// throughout the second pass, including the ones that drew only black paths.
template <typename Pixel> class SpatialIntegrator : public MonteCarloIntegrator {
protected:
    SpatialIntegrator(const Properties &props) : MonteCarloIntegrator(props) {
        Properties pathProps(props);
        pathProps.setPluginName("path");
        m_pathTracer = static_cast<SamplingIntegrator *>(PluginManager::getInstance()->
            createObject(MTS_CLASS(SamplingIntegrator), pathProps));

        m_neighbors = props.getInteger("neighbors", 4);
        m_radius = props.getInteger("radius", 10);
        if (m_neighbors < 0 || m_radius < 0)
            Log(EError, "The neighbor count and radius must be nonnegative");
    }

    ref<SamplingIntegrator> m_pathTracer;

    virtual void generate(const Scene *scene, Sampler *sampler, Pixel &pixel) const = 0;
    virtual Spectrum resample(const Scene *scene, Sampler *sampler, const Pixel &pixel,
        const std::vector<const Pixel *> &neighbors) const = 0;

    // Both light sampling and BSDF hits on emitters belong to direct light.
    // Ask Mitsuba's path tracer for just these terms and their MIS weights.
    Spectrum estimateDirectMIS(const Scene *scene, Sampler *sampler,
            const Surface &pixel, int depth = 1) const {
        RadianceQueryRecord query(scene, sampler);
        query.newQuery(RadianceQueryRecord::EDirectSurfaceRadiance
            | RadianceQueryRecord::ESubsurfaceRadiance, NULL);
        query.its = pixel.its;
        query.depth = depth;
        return m_pathTracer->Li(pixel.ray, query);
    }

public:
    bool render(Scene *scene, RenderQueue *queue, const RenderJob *job,
            int sceneResID, int sensorResID, int samplerResID) override {
        Sensor *sensor = scene->getSensor();
        Film *film = sensor->getFilm();
        const Vector2i size = film->getCropSize();
        if (scene->getSampler()->getClass()->getName() != "IndependentSampler")
            Log(EError, "Spatial resampling requires the independent sampler");

        Scheduler *scheduler = Scheduler::getInstance();
        std::vector<Sampler *> samplers(scheduler->getCoreCount());
        for (size_t i = 0; i < samplers.size(); ++i)
            samplers[i] = static_cast<Sampler *>(scheduler->getResource(samplerResID, i));
        Thread::initializeOpenMP(samplers.size());

        const size_t spp = scene->getSampler()->getSampleCount();
        const Float scale = 1.0f / std::sqrt((Float) spp);
        ProgressReporter progress("Rendering", spp, job);
        ref<ImageBlock> image = new ImageBlock(Bitmap::ESpectrumAlphaWeight,
            size, film->getReconstructionFilter());
        const int pixelCount = size.x * size.y;
        std::vector<Spectrum> colors(pixelCount);
        film->clear();
        m_cancelled = job && job->isCancelRequested();

        for (size_t pass = 0; pass < spp && !m_cancelled; ++pass) {
            // Paths reconnected across the image must see the same geometry.
            Float time = sensor->needsTimeSample() ? samplers[0]->next1D() : 0.5f;
            std::vector<Pixel> pixels(pixelCount);

            #pragma omp parallel
            {
                Sampler *sampler = samplers[mts_omp_get_thread_num()];

                // Build one independent set of candidates per pixel.
                #pragma omp for
                for (int i = 0; i < pixelCount; ++i) {
                    Pixel &pixel = pixels[i];
                    pixel.position = Point2(i % size.x, i / size.x);
                    pixel.timeSample = time;
                    pixel.differentialScale = scale;
                    sampleCamera(scene, sampler, pixel);
                    if (pixel.active)
                        generate(scene, sampler, pixel);
                }

                // The implicit barrier above makes the full image available.
                std::vector<const Pixel *> neighbors;
                #pragma omp for
                for (int i = 0; i < pixelCount; ++i) {
                    const Pixel &pixel = pixels[i];
                    Spectrum radiance = pixel.local;
                    if (pixel.active) {
                        pickNeighbors(pixels, size, i, sampler, neighbors);
                        radiance += resample(scene, sampler, pixel, neighbors);
                    }
                    colors[i] = pixel.sensorWeight * radiance;
                }
            }

            // Reconstruction footprints overlap. Splat only after resampling.
            image->clear();
            for (int i = 0; i < pixelCount; ++i)
                image->put(pixels[i].position, colors[i], pixels[i].alpha);
            film->put(image);
            queue->signalRefresh(job);
            progress.update(pass + 1);
        }
        return !m_cancelled;
    }

    void cancel() override { m_cancelled = true; }

    Spectrum Li(const RayDifferential &, RadianceQueryRecord &) const override {
        Log(EError, "Spatial resampling needs a full image of camera samples");
        return Spectrum(0.0f);
    }

protected:
    virtual void sampleCamera(const Scene *scene, Sampler *sampler, Pixel &pixel) const {
        const Sensor *sensor = scene->getSensor();
        pixel.position += Vector2(sampler->next2D());
        Point2 lens = sensor->needsApertureSample() ? sampler->next2D() : Point2(0.5f);
        pixel.sensorWeight = sensor->sampleRayDifferential(
            pixel.ray, pixel.position, lens, pixel.timeSample);
        pixel.ray.scaleDifferential(pixel.differentialScale);

        Intersection &its = pixel.its;
        const RayDifferential &ray = pixel.ray;
        if (!scene->rayIntersect(ray, its)) {
            pixel.alpha = 0.0f;
            if (!m_hideEmitters)
                pixel.local = scene->evalEnvironment(ray);
            return;
        }

        if (its.isEmitter() && !m_hideEmitters)
            pixel.local = its.Le(-ray.d);
        if (m_maxDepth == 1 || (m_strictNormals &&
                dot(ray.d, its.geoFrame.n) * Frame::cosTheta(its.wi) >= 0))
            return;

        its.getBSDF(ray); // Compute texture derivatives before sharing the hit.
        pixel.active = true;
    }

private:
    void pickNeighbors(const std::vector<Pixel> &pixels, const Vector2i &size,
            int index, Sampler *sampler, std::vector<const Pixel *> &neighbors) const {
        int x = index % size.x, y = index / size.x;
        neighbors.clear();
        for (int i = 0; i < m_neighbors; ++i) {
            Point2 u = sampler->next2D();
            int nx = x + int(u.x * (2 * m_radius + 1)) - m_radius;
            int ny = y + int(u.y * (2 * m_radius + 1)) - m_radius;
            if (nx < 0 || ny < 0 || nx >= size.x || ny >= size.y || (nx == x && ny == y))
                continue;
            const Pixel &source = pixels[ny * size.x + nx];
            if (source.active)
                neighbors.push_back(&source);
        }
    }

    int m_neighbors, m_radius;
    std::atomic<bool> m_cancelled{false};
};

MTS_NAMESPACE_END
