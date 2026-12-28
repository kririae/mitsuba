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

#include <mitsuba/render/scene.h>
#include <mitsuba/render/renderjob.h>
#include <mitsuba/core/statistics.h>
#include <memory>
#include "hashgrid.h"

MTS_NAMESPACE_BEGIN

static StatsCounter avgPathLength("SHaRC", "Average camera path length", EAverage);
static StatsCounter avgUpdateLength("SHaRC", "Average update path length", EAverage);
static StatsCounter terminations("SHaRC", "Camera paths terminated by cache", EPercentage);

/*! \plugin{sharc}{Spatially hashed radiance cache}
 * \parameters{
 *     \parameter{maxDepth, rrDepth, strictNormals, hideEmitters}{}{
 *         See \pluginref{path}.
 *     }
 *     \parameter{updateFraction}{\Float}{Extra paths as a fraction of the
 *         camera sample count. Zero disables caching. \default{0.04}}
 *     \parameter{cellSize}{\Float}{Grid width in pixels at the quantized
 *         camera distance. \default{8}}
 *     \parameter{minSamples}{\Integer}{Minimum number of updates per cell
 *         before a path can terminate there. \default{4}}
 * }
 *
 * A single-frame variant of the NVIDIA SHaRC Integration Guide without
 * resampling. A sparse pass traces complete paths. The camera pass can
 * replace indirect diffuse vertices by the average scattered radiance
 * in a cell, after accounting for differences in diffuse reflectance.
 * Spatial averaging introduces bias even at high sample counts.
 *
 * For static surfaces, perspective cameras and the independent sampler.
 * No history, eviction, directional encoding, glossy or normal-mapped
 * lookups, participating media, subsurface scattering or network rendering.
 */
class SHaRCIntegrator : public MonteCarloIntegrator {
public:
    SHaRCIntegrator(const Properties &props) : MonteCarloIntegrator(props) {
        m_updateFraction = props.getFloat("updateFraction", 0.04f);
        m_cellSize = props.getFloat("cellSize", 8.0f);
        m_minSamples = props.getInteger("minSamples", 4);

        if (!(m_updateFraction >= 0 && m_updateFraction <= 1))
            Log(EError, "'updateFraction' must be in [0, 1]!");
        if (!std::isfinite(m_cellSize) || m_cellSize <= 0)
            Log(EError, "'cellSize' must be finite and greater than zero!");
        if (m_minSamples <= 0)
            Log(EError, "'minSamples' must be greater than zero!");
    }

    bool render(Scene *scene, RenderQueue *queue, const RenderJob *job,
            int sceneResID, int sensorResID, int samplerResID) {
        const Sensor *sensor = scene->getSensor();
        if (!sensor->getClass()->derivesFrom(MTS_CLASS(PerspectiveCamera))
                || sensor->needsTimeSample())
            Log(EError, "SHaRC requires a perspective camera with a closed shutter!");
        if (sensor->getSampler()->getClass()->getName() != "IndependentSampler")
            Log(EError, "SHaRC requires the independent sampler!");

        bool success = true;
        if (m_updateFraction > 0) {
            const Film *film = sensor->getFilm();
            m_pixelAngle = 2 * std::tan(degToRad(static_cast<const PerspectiveCamera *>(
                sensor)->getXFov()) / 2) / film->getSize().x;

            /* Budget eight slots per pixel independently of path depth. */
            const Vector2i size = film->getCropSize();
            if ((size_t) size.x * size.y > (1u << 28))
                Log(EError, "Too many pixels for 32-bit cell indices!");
            m_grid.reset(new HashGrid((size_t) size.x * size.y * 8));
            m_updating = true;
            success = SamplingIntegrator::render(scene, queue, job,
                sceneResID, sensorResID, samplerResID) && !job->isCancelRequested();
            m_updating = false;
        }

        /* The first render waited for every update. Resolve the means lazily. */
        if (success)
            success = SamplingIntegrator::render(scene, queue, job,
                sceneResID, sensorResID, samplerResID);
        m_grid.reset();
        return success;
    }

    void renderBlock(const Scene *scene, const Sensor *sensor, Sampler *sampler,
            ImageBlock *block, const bool &stop,
            const std::vector< TPoint2<uint8_t> > &points) const {
        if (!m_updating) {
            SamplingIntegrator::renderBlock(scene, sensor, sampler, block, stop, points);
            return;
        }

        block->clear();
        const Float scale = 1.0f / std::sqrt((Float) sampler->getSampleCount());
        const double rate = (double) m_updateFraction * sampler->getSampleCount();
        RadianceQueryRecord rRec(scene, sampler);
        std::vector<Vertex> path;

        for (size_t i = 0; i < points.size() && !stop; ++i) {
            const Point2i offset = Point2i(points[i]) + Vector2i(block->getOffset());
            sampler->generate(offset);
            const size_t count = (size_t) (rate + sampler->next1D());
            for (size_t j = 0; j < count; ++j) {
                rRec.newQuery(RadianceQueryRecord::ESensorRay, sensor->getMedium());
                const Point2 position = Point2(offset) + Vector2(rRec.nextSample2D());
                const Point2 aperture = sensor->needsApertureSample()
                    ? rRec.nextSample2D() : Point2(0.5f);
                RayDifferential ray;
                sensor->sampleRayDifferential(ray, position, aperture, 0.5f);
                ray.scaleDifferential(scale);

                path.clear();
                trace(ray, rRec, &path);
                avgUpdateLength.incrementBase();
                avgUpdateLength += rRec.depth;

                /* A vertex receives its own direct lighting and the scattered
                   light of its successor, never its own emission or the prefix. */
                Spectrum scattered(0.0f);
                for (auto it = path.rbegin(); it != path.rend(); ++it) {
                    scattered = it->direct + it->weight * scattered;
                    if (it->cell >= 0)
                        m_grid->add(it->cell, scattered / it->albedo);
                }
                sampler->advance();
            }
        }
    }

    Spectrum Li(const RayDifferential &ray, RadianceQueryRecord &rRec) const {
        Spectrum result = trace(ray, rRec, NULL);
        terminations.incrementBase();
        avgPathLength.incrementBase();
        avgPathLength += rRec.depth;
        return result;
    }

    MTS_DECLARE_CLASS()
private:
    struct Vertex {
        Spectrum direct, weight, albedo;
        int cell;

        Vertex() : direct(0.0f), weight(0.0f), albedo(0.0f), cell(-1) { }
    };

    Spectrum trace(RayDifferential ray, RadianceQueryRecord &rRec, std::vector<Vertex> *path) const {
        const Scene *scene = rRec.scene;
        Intersection &its = rRec.its;
        const Point camera = ray.o;
        Spectrum Li(0.0f), throughput(1.0f);
        bool scattered = false;
        Float eta = 1.0f;

        rRec.rayIntersect(ray);

        while (rRec.depth <= m_maxDepth || m_maxDepth < 0) {
            if (!its.isValid()) {
                if (!path && (rRec.type & RadianceQueryRecord::EEmittedRadiance)
                    && (!m_hideEmitters || scattered))
                    Li += throughput * scene->evalEnvironment(ray);
                break;
            }

            const BSDF *bsdf = its.getBSDF(ray);

            if (!path && its.isEmitter() && (rRec.type & RadianceQueryRecord::EEmittedRadiance)
                && (!m_hideEmitters || scattered))
                Li += throughput * its.Le(-ray.d);

            if ((rRec.depth >= m_maxDepth && m_maxDepth > 0)
                || (m_strictNormals && dot(ray.d, its.geoFrame.n)
                    * Frame::cosTheta(its.wi) >= 0))
                break;

            Vertex *vertex = NULL;
            if (path) {
                path->emplace_back();
                vertex = &path->back();
            }

            const unsigned int type = bsdf->getType();
            const bool front = its.wi.z > 0;
            if (m_grid && (path || rRec.depth > 1) && its.wi.z != 0
                    && (type & (BSDF::EAll | BSDF::EAnisotropic)) == BSDF::EDiffuseReflection
                    && (type & (front ? BSDF::EFrontSide : BSDF::EBackSide))) {
                const int level = std::ilogb(distance(camera, its.p) * m_pixelAngle);
                const Float width = std::ldexp(m_cellSize, level);
                /* A composite BSDF's default reflectance query assumes the front side. */
                const BSDFSamplingRecord normal(its, Vector(0, 0, front ? 1 : -1));
                const Spectrum albedo = bsdf->eval(normal) * M_PI;

                if ((path || its.t >= width) && albedo.min() > 0) {
                    const Normal n = front ? its.shFrame.n : -its.shFrame.n;
                    const int remaining = m_maxDepth < 0 ? -1 : m_maxDepth - rRec.depth;
                    const HashGridKey key = hashGridKey(its.p / width, level, n,
                        Point2(0.5f), remaining);

                    if (path) {
                        vertex->cell = m_grid->insert(key);
                        vertex->albedo = albedo;
                    } else {
                        const int cell = m_grid->lookup(key, m_minSamples);
                        if (cell >= 0) {
                            ++terminations;
                            Li += throughput * albedo * m_grid->average(cell);
                            break;
                        }
                    }
                }
            }

            DirectSamplingRecord dRec(its);

            if (rRec.type & RadianceQueryRecord::EDirectSurfaceRadiance &&
                (type & BSDF::ESmooth)) {
                Spectrum value = scene->sampleEmitterDirect(dRec, rRec.nextSample2D());
                if (!value.isZero()) {
                    const Emitter *emitter = static_cast<const Emitter *>(dRec.object);

                    BSDFSamplingRecord bRec(its, its.toLocal(dRec.d), ERadiance);

                    const Spectrum bsdfVal = bsdf->eval(bRec);

                    if (!bsdfVal.isZero() && (!m_strictNormals
                            || dot(its.geoFrame.n, dRec.d) * Frame::cosTheta(bRec.wo) > 0)) {

                        Float bsdfPdf = (emitter->isOnSurface() && dRec.measure == ESolidAngle)
                            ? bsdf->pdf(bRec) : 0;

                        Float weight = miWeight(dRec.pdf, bsdfPdf);
                        if (path)
                            vertex->direct += value * bsdfVal * weight;
                        else
                            Li += throughput * value * bsdfVal * weight;
                    }
                }
            }

            Float bsdfPdf;
            BSDFSamplingRecord bRec(its, rRec.sampler, ERadiance);
            Spectrum bsdfWeight = bsdf->sample(bRec, bsdfPdf, rRec.nextSample2D());
            if (bsdfWeight.isZero())
                break;

            scattered |= bRec.sampledType != BSDF::ENull;

            const Vector wo = its.toWorld(bRec.wo);
            Float woDotGeoN = dot(its.geoFrame.n, wo);
            if (m_strictNormals && woDotGeoN * Frame::cosTheta(bRec.wo) <= 0)
                break;

            bool hitEmitter = false;
            Spectrum value;

            ray = Ray(its.p, wo, ray.time);
            if (scene->rayIntersect(ray, its)) {
                if (its.isEmitter()) {
                    value = its.Le(-ray.d);
                    dRec.setQuery(ray, its);
                    hitEmitter = true;
                }
            } else {
                const Emitter *env = scene->getEnvironmentEmitter();

                if (env) {
                    if (m_hideEmitters && !scattered)
                        break;

                    value = env->evalEnvironment(ray);
                    if (!env->fillDirectSamplingRecord(dRec, ray))
                        break;
                    hitEmitter = true;
                } else {
                    break;
                }
            }

            throughput *= bsdfWeight;
            eta *= bRec.eta;

            if (hitEmitter &&
                (rRec.type & RadianceQueryRecord::EDirectSurfaceRadiance)) {
                const Float lumPdf = (!(bRec.sampledType & BSDF::EDelta)) ?
                    scene->pdfEmitterDirect(dRec) : 0;
                const Float weight = miWeight(bsdfPdf, lumPdf);
                if (path)
                    vertex->direct += bsdfWeight * value * weight;
                else
                    Li += throughput * value * weight;
            }

            if (!its.isValid() || !(rRec.type & RadianceQueryRecord::EIndirectSurfaceRadiance))
                break;
            rRec.type = RadianceQueryRecord::ERadianceNoEmission;

            /* Roulette applies to the continuation, never to either direct sample. */
            if (rRec.depth++ >= m_rrDepth) {
                Float q = std::min(throughput.max() * eta * eta, (Float) 0.95f);
                if (rRec.nextSample1D() >= q)
                    break;
                throughput /= q;
                if (path)
                    bsdfWeight /= q;
            }

            if (path)
                vertex->weight = bsdfWeight;
        }

        return Li;
    }

    inline Float miWeight(Float pdfA, Float pdfB) const {
        pdfA *= pdfA;
        pdfB *= pdfB;
        return pdfA / (pdfA + pdfB);
    }

    Float m_updateFraction, m_cellSize, m_pixelAngle;
    int m_minSamples;
    bool m_updating = false;
    std::unique_ptr<HashGrid> m_grid;
};

MTS_IMPLEMENT_CLASS(SHaRCIntegrator, false, MonteCarloIntegrator)
MTS_EXPORT_PLUGIN(SHaRCIntegrator, "Spatially hashed radiance cache");
MTS_NAMESPACE_END
