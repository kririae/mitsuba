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

#include <mitsuba/render/renderjob.h>
#include <mitsuba/render/renderproc.h>
#include <mitsuba/render/scene.h>
#include <mitsuba/core/statistics.h>

#include <memory>

#include "hashgrid.h"

MTS_NAMESPACE_BEGIN

/*! \plugin{psf}{Path tracer with hashed path space filtering}
 * \parameters{
 *     \parameter{maxDepth, rrDepth, strictNormals, hideEmitters}{}{
 *         See \pluginref{path}.
 *     }
 *     \parameter{samplesPerPass}{\Integer}{Number of samples per pixel that
 *         are filtered together. The passes are averaged. \default{\code{1}}
 *     }
 *     \parameter{cellSize}{\Float}{Width of the cells in the first pass, in
 *         pixels. \default{\code{8}}
 *     }
 *     \parameter{alpha}{\Float}{The cells of pass $n$ are smaller by a factor
 *         of $n^{-\alpha}$. The image only converges to the correct solution
 *         if this is greater than zero. \default{\code{0.25}}
 *     }
 *     \parameter{filterVertex}{\Integer}{Which of the sufficiently diffuse
 *         vertices of a path is filtered? With \code{2}, the direct
 *         illumination of the first one stays sharp. \default{\code{1}}
 *     }
 * }
 *
 * This integrator extends \pluginref{path} by the method of Binder, Fricke, and
 * Keller, ``Massively Parallel Path Space Filtering'' (2019): it cuts each path
 * at a diffuse vertex, averages what the rest of the paths contribute per cell
 * of a hash grid, and multiplies the average by the weight of the first part.
 * This trades noise for a bias that vanishes as the cells shrink (Keller, Dahm,
 * and Binder, ``Path Space Filtering'', 2014).
 *
 * A vertex can be filtered if its BSDF has a diffuse component whose
 * reflectance is nonzero in every channel. The average excludes this
 * reflectance, so that textures stay sharp. The other components of the BSDF
 * are not filtered.
 *
 * The following is not implemented: neighborhood search and multiple levels
 * for cells with few vertices, adaptive resolution, reuse over time and
 * eviction, glossy components with the incident angle in the key, filtering
 * again after a specular bounce at the filtered vertex, participating media,
 * similarity weights other than normal and reflectance, and network rendering.
 */
class PathSpaceFilter : public MonteCarloIntegrator {
public:
    PathSpaceFilter(const Properties &props) : MonteCarloIntegrator(props) {
        m_samplesPerPass = props.getLong("samplesPerPass", 1);
        m_initialCellSize = props.getFloat("cellSize", 8.0f);
        m_alpha = props.getFloat("alpha", 0.25f);
        m_filterVertex = props.getInteger("filterVertex", 1);

        if (m_samplesPerPass <= 0)
            Log(EError, "'samplesPerPass' must be greater than zero!");
        if (m_initialCellSize <= 0)
            Log(EError, "'cellSize' must be greater than zero!");
        if (m_alpha < 0 || m_alpha >= 1)
            Log(EError, "'alpha' must be in the interval [0, 1)!");
        if (m_filterVertex <= 0)
            Log(EError, "'filterVertex' must be greater than zero!");
    }

    bool render(Scene *scene, RenderQueue *queue, const RenderJob *job,
            int sceneResID, int sensorResID, int samplerResID) {
        ref<Scheduler> sched = Scheduler::getInstance();
        const Sensor *sensor = static_cast<Sensor *>(sched->getResource(sensorResID));
        const Film *film = sensor->getFilm();
        const size_t sampleCount = static_cast<Sampler *>(
            sched->getResource(samplerResID, 0))->getSampleCount();

        if (!sensor->getClass()->derivesFrom(MTS_CLASS(PerspectiveCamera)))
            Log(EError, "The cell size is only defined for perspective cameras!");
        m_pixelAngle = 2 * std::tan(degToRad(static_cast<const PerspectiveCamera *>(
            sensor)->getXFov()) / 2) / film->getSize().x;

        /* Films with high-quality edges also sample outside of the image */
        m_border = film->hasHighQualityEdges() ? film->getReconstructionFilter()->getBorderSize() : 0;
        const size_t width = (size_t) film->getCropSize().x + 2*m_border;
        const size_t height = (size_t) film->getCropSize().y + 2*m_border;
        m_stride = (size_t) std::min<uint64_t>(m_samplesPerPass, sampleCount);
        /* Each path reserves two table slots indexed by a signed int */
        if (m_stride > (1u << 30) / width / height)
            Log(EError, "Too many paths per pass for 32-bit cell indices!");
        m_samplesPerRow = width * m_stride;
        m_samples.resize(height * m_samplesPerRow);
        m_grid.reset(new HashGrid(2 * m_samples.size()));

        Log(EInfo, "Starting render job (%ix%i, " SIZE_T_FMT " samples) ..",
            film->getCropSize().x, film->getCropSize().y, sampleCount);
        ProgressReporter progress("Rendering", sampleCount, job);
        const int integratorResID = sched->registerResource(this);
        bool success = true;

        m_firstSample = 0;
        for (size_t pass = 1; success && m_firstSample < sampleCount; ++pass) {
            m_sampleCount = std::min(m_stride, sampleCount - m_firstSample);
            m_cellSize = m_initialCellSize * std::pow((Float) pass, -m_alpha);
            m_grid->clear();

            /* First trace all paths, then resolve them with the complete averages */
            for (int i = 0; success && i < 2; ++i) {
                m_resolve = i == 1;
                ref<BlockedRenderProcess> proc = new BlockedRenderProcess(job,
                    queue, scene->getBlockSize());
                proc->disableProgress();
                proc->bindResource("integrator", integratorResID);
                proc->bindResource("scene", sceneResID);
                proc->bindResource("sensor", sensorResID);
                proc->bindResource("sampler", samplerResID);
                scene->bindUsedResources(proc);
                bindUsedResources(proc);
                sched->schedule(proc);
                sched->wait(proc);

                /* shortcut: a cancelled job finishes tracing its current pass,
                   interrupt the process if passes ever take long */
                success = proc->getReturnStatus() == ParallelProcess::ESuccess
                    && !job->isCancelRequested();
            }

            m_firstSample += m_sampleCount;
            progress.update(m_firstSample);
        }

        sched->unregisterResource(integratorResID);
        return success;
    }

    void renderBlock(const Scene *scene, const Sensor *sensor,
            Sampler *sampler, ImageBlock *block, const bool &stop,
            const std::vector< TPoint2<uint8_t> > &points) const {
        const Float diffScaleFactor = 1.0f / std::sqrt((Float) sampler->getSampleCount());
        RadianceQueryRecord rRec(scene, sampler);
        RayDifferential sensorRay;

        uint32_t queryType = RadianceQueryRecord::ESensorRay;
        if (!sensor->getFilm()->hasAlpha()) /* Don't compute an alpha channel if we don't have to */
            queryType &= ~RadianceQueryRecord::EOpacity;

        block->clear();

        for (size_t i = 0; i < points.size() && !stop; ++i) {
            const Point2i offset = Point2i(points[i]) + Vector2i(block->getOffset());
            Sample *samples = &m_samples[(offset.y + m_border) * m_samplesPerRow
                + (offset.x + m_border) * m_stride];

            if (m_resolve) {
                for (size_t j = 0; j < m_sampleCount; ++j) {
                    const Sample &sample = samples[j];
                    Spectrum value = sample.value;
                    if (sample.cell >= 0)
                        value += sample.weight * m_grid->average(sample.cell);
                    block->put(sample.position, value, sample.alpha);
                }
                continue;
            }

            sampler->generate(offset);
            sampler->setSampleIndex(m_firstSample);

            for (size_t j = 0; j < m_sampleCount; ++j) {
                rRec.newQuery(queryType, sensor->getMedium());
                const Point2 position = Point2(offset) + Vector2(rRec.nextSample2D());
                const Point2 apertureSample = sensor->needsApertureSample()
                    ? rRec.nextSample2D() : Point2(0.5f);
                const Float timeSample = sensor->needsTimeSample()
                    ? rRec.nextSample1D() : 0.5f;

                const Spectrum importance = sensor->sampleRayDifferential(
                    sensorRay, position, apertureSample, timeSample);
                sensorRay.scaleDifferential(diffScaleFactor);

                samples[j] = trace(sensorRay, rRec);
                samples[j].position = position;
                samples[j].alpha = rRec.alpha;
                samples[j].value *= importance;
                samples[j].weight *= importance;
                sampler->advance();
            }
        }
    }

    Spectrum Li(const RayDifferential &, RadianceQueryRecord &) const {
        Log(EError, "Path space filtering needs all paths of the image and "
            "cannot be nested in another integrator!");
        return Spectrum(0.0f);
    }

    std::string toString() const {
        std::ostringstream oss;
        oss << "PathSpaceFilter[" << endl
            << "  maxDepth = " << m_maxDepth << "," << endl
            << "  rrDepth = " << m_rrDepth << "," << endl
            << "  strictNormals = " << m_strictNormals << "," << endl
            << "  samplesPerPass = " << m_samplesPerPass << "," << endl
            << "  cellSize = " << m_initialCellSize << "," << endl
            << "  alpha = " << m_alpha << "," << endl
            << "  filterVertex = " << m_filterVertex << endl
            << "]";
        return oss.str();
    }

    MTS_DECLARE_CLASS()
private:
    /// A traced path. The pixel receives value + weight * average of the cell
    struct Sample {
        Point2 position;
        Float alpha;
        Spectrum value;
        Spectrum weight;
        int cell; ///< -1 if no vertex was filtered

        Sample() : position(0.0f), alpha(0.0f), value(0.0f), weight(0.0f), cell(-1) { }
    };

    /// Same estimator as in 'path', except that it splits at the filtered vertex
    Sample trace(RayDifferential ray, RadianceQueryRecord &rRec) const {
        const Scene *scene = rRec.scene;
        Intersection &its = rRec.its;
        bool scattered = false;
        Sample sample;

        rRec.rayIntersect(ray);
        ray.mint = Epsilon;

        Spectrum throughput(1.0f);
        Float eta = 1.0f;

        /* After the filtered vertex, the path carries light that arrives through
           the diffuse component to the cell, and the rest to the pixel */
        Spectrum pixelWeight(1.0f), cellWeight(0.0f), cellValue(0.0f);
        auto add = [&](const Spectrum &radiance) {
            sample.value += pixelWeight * radiance;
            cellValue += cellWeight * radiance;
        };

        int diffuseVertices = 0;
        Float length = 0; /* From the camera to ray.o */

        while (rRec.depth <= m_maxDepth || m_maxDepth < 0) {
            if (!its.isValid()) {
                if ((rRec.type & RadianceQueryRecord::EEmittedRadiance)
                    && (!m_hideEmitters || scattered))
                    add(scene->evalEnvironment(ray));
                break;
            }

            const BSDF *bsdf = its.getBSDF(ray);

            if (its.isEmitter() && (rRec.type & RadianceQueryRecord::EEmittedRadiance)
                && (!m_hideEmitters || scattered))
                add(its.Le(-ray.d));

            if (its.hasSubsurface() && (rRec.type & RadianceQueryRecord::ESubsurfaceRadiance))
                add(its.LoSub(scene, rRec.sampler, -ray.d, rRec.depth));

            if ((rRec.depth >= m_maxDepth && m_maxDepth > 0)
                || (m_strictNormals && dot(ray.d, its.geoFrame.n)
                    * Frame::cosTheta(its.wi) >= 0))
                break;

            /* ==================================================================== */
            /*                     Selection of the filtered vertex                 */
            /* ==================================================================== */

            bool filtered = false;
            Spectrum albedo(0.0f);

            const bool front = Frame::cosTheta(its.wi) > 0;
            if (diffuseVertices < m_filterVertex && hasDiffuse(bsdf, front)) {
                albedo = bsdf->getDiffuseReflectance(its);

                /* What enters the cell is divided by the albedo */
                if (albedo.min() > 0 && ++diffuseVertices == m_filterVertex) {
                    const Point2 positionSample = rRec.nextSample2D();
                    const Point2 normalSample = rRec.nextSample2D();
                    sample.cell = m_grid->insert(hashGridKey(its.p, its.geoFrame,
                        front ? its.shFrame.n : -its.shFrame.n,
                        ray.o, length, m_pixelAngle, m_cellSize, positionSample, normalSample));
                    sample.weight = throughput * albedo;
                    filtered = sample.cell >= 0;
                }
            }

            /* ==================================================================== */
            /*                     Direct illumination sampling                     */
            /* ==================================================================== */

            DirectSamplingRecord dRec(its);

            if (rRec.type & RadianceQueryRecord::EDirectSurfaceRadiance &&
                (bsdf->getType() & BSDF::ESmooth)) {
                Spectrum value = scene->sampleEmitterDirect(dRec, rRec.nextSample2D());
                if (!value.isZero()) {
                    const Emitter *emitter = static_cast<const Emitter *>(dRec.object);
                    BSDFSamplingRecord bRec(its, its.toLocal(dRec.d), ERadiance);
                    const Spectrum bsdfVal = bsdf->eval(bRec);

                    /* Prevent light leaks due to the use of shading normals */
                    if (!bsdfVal.isZero() && (!m_strictNormals
                            || dot(its.geoFrame.n, dRec.d) * Frame::cosTheta(bRec.wo) > 0)) {
                        const Float bsdfPdf = (emitter->isOnSurface() && dRec.measure == ESolidAngle)
                            ? bsdf->pdf(bRec) : 0;

                        value *= miWeight(dRec.pdf, bsdfPdf);
                        if (filtered) {
                            cellValue += value * evalDiffuse(bsdf, bRec) / albedo;
                            sample.value += throughput * value * evalOther(bsdf, bRec);
                        } else {
                            add(value * bsdfVal);
                        }
                    }
                }
            }

            /* ==================================================================== */
            /*                            BSDF sampling                             */
            /* ==================================================================== */

            Float bsdfPdf;
            BSDFSamplingRecord bRec(its, rRec.sampler, ERadiance);
            const Spectrum bsdfWeight = bsdf->sample(bRec, bsdfPdf, rRec.nextSample2D());
            if (bsdfWeight.isZero())
                break;

            scattered |= bRec.sampledType != BSDF::ENull;

            /* Prevent light leaks due to the use of shading normals */
            const Vector wo = its.toWorld(bRec.wo);
            if (m_strictNormals && dot(its.geoFrame.n, wo) * Frame::cosTheta(bRec.wo) <= 0)
                break;

            if (filtered && (bRec.sampledType & BSDF::ESmooth)) {
                cellWeight = evalDiffuse(bsdf, bRec) / (albedo * bsdfPdf);
                pixelWeight = throughput * evalOther(bsdf, bRec) / bsdfPdf;
            } else {
                cellWeight *= bsdfWeight;
                pixelWeight *= bsdfWeight;
            }
            throughput *= bsdfWeight;
            eta *= bRec.eta;
            length += its.t;

            bool hitEmitter = false;
            Spectrum value;

            ray = Ray(its.p, wo, ray.time);
            if (scene->rayIntersect(ray, its)) {
                /* Intersected something - check if it was a luminaire */
                if (its.isEmitter()) {
                    value = its.Le(-ray.d);
                    dRec.setQuery(ray, its);
                    hitEmitter = true;
                }
            } else {
                /* Intersected nothing -- perhaps there is an environment map? */
                const Emitter *env = scene->getEnvironmentEmitter();
                if (!env || (m_hideEmitters && !scattered))
                    break;

                value = env->evalEnvironment(ray);
                if (!env->fillDirectSamplingRecord(dRec, ray))
                    break;
                hitEmitter = true;
            }

            /* If a luminaire was hit, estimate the local illumination and
               weight using the power heuristic */
            if (hitEmitter &&
                (rRec.type & RadianceQueryRecord::EDirectSurfaceRadiance)) {
                const Float lumPdf = (!(bRec.sampledType & BSDF::EDelta)) ?
                    scene->pdfEmitterDirect(dRec) : 0;
                add(value * miWeight(bsdfPdf, lumPdf));
            }

            /* ==================================================================== */
            /*                         Indirect illumination                        */
            /* ==================================================================== */

            if (!its.isValid() || !(rRec.type & RadianceQueryRecord::EIndirectSurfaceRadiance))
                break;
            rRec.type = RadianceQueryRecord::ERadianceNoEmission;

            if (rRec.depth++ >= m_rrDepth) {
                const Float q = std::min(throughput.max() * eta * eta, (Float) 0.95f);
                if (rRec.nextSample1D() >= q)
                    break;
                throughput /= q;
                pixelWeight /= q;
                cellWeight /= q;
            }
        }

        if (sample.cell >= 0)
            m_grid->add(sample.cell, cellValue);

        return sample;
    }

    static bool hasDiffuse(const BSDF *bsdf, bool front) {
        const unsigned int mask = BSDF::EDiffuseReflection
            | (front ? BSDF::EFrontSide : BSDF::EBackSide);
        for (int i = 0; i < bsdf->getComponentCount(); ++i)
            if ((bsdf->getType(i) & mask) == mask)
                return true;
        return false;
    }

    static Spectrum evalDiffuse(const BSDF *bsdf, BSDFSamplingRecord &bRec) {
        bRec.typeMask = BSDF::EDiffuseReflection;
        return bsdf->eval(bRec);
    }

    /// The difference of the whole BSDF and evalDiffuse() could round to a negative value
    static Spectrum evalOther(const BSDF *bsdf, BSDFSamplingRecord &bRec) {
        bRec.typeMask = BSDF::EAll & ~BSDF::EDiffuseReflection;
        return bsdf->eval(bRec);
    }

    inline Float miWeight(Float pdfA, Float pdfB) const {
        pdfA *= pdfA;
        pdfB *= pdfB;
        return pdfA / (pdfA + pdfB);
    }

    int64_t m_samplesPerPass;
    Float m_initialCellSize, m_alpha, m_pixelAngle;
    int m_filterVertex, m_border;

    /* The current pass */
    size_t m_firstSample, m_sampleCount, m_samplesPerRow, m_stride;
    Float m_cellSize;
    bool m_resolve;
    mutable std::vector<Sample> m_samples;
    std::unique_ptr<HashGrid> m_grid;
};

MTS_IMPLEMENT_CLASS(PathSpaceFilter, false, MonteCarloIntegrator)
MTS_EXPORT_PLUGIN(PathSpaceFilter, "Path tracer with hashed path space filtering");
MTS_NAMESPACE_END
