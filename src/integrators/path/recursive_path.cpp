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

/* Authors' integrator of Rath et al., "EARS: Efficiency-Aware Russian Roulette
   and Splitting" (2022), from https://github.com/iRath96/ears at 4bf4049e */

#include <mitsuba/core/plugin.h>
#include <mitsuba/core/statistics.h>
#include <mitsuba/render/renderjob.h>
#include <mitsuba/render/renderproc.h>
#include <mitsuba/render/scene.h>

#include <chrono>
#include <mutex>

#include "octtree.h"

MTS_NAMESPACE_BEGIN

/* The cost heuristic counts rays; the unit is that of the reference, in seconds */
static const Float COST_NEE  = 0.3e-7f;
static const Float COST_BSDF = 0.3e-7f;

/**
 * Helper class to build averages that discared a given amount of outliers.
 * Used for our image variance estimate.
 */
class OutlierRejectedAverage {
public:
    struct Sample {
        Spectrum secondMoment;
        Float cost;

        Sample()
        : secondMoment(Spectrum(0.f)), cost(0) {}

        Sample(const Spectrum &sm, Float cost)
        : secondMoment(sm), cost(cost) {}

        void operator+=(const Sample &other) {
            secondMoment += other.secondMoment;
            cost += other.cost;
        }

        void operator-=(const Sample &other) {
            secondMoment -= other.secondMoment;
            cost -= other.cost;
        }

        Sample operator-(const Sample &other) const {
            Sample s = *this;
            s -= other;
            return s;
        }

        Sample operator/(Float weight) const {
            return Sample {
                secondMoment / weight,
                cost / weight
            };
        }

        bool operator>=(const Sample &other) const {
            return secondMoment.average() >= other.secondMoment.average();
        }
    };

    /**
     * Resizes the history buffer to account for up to \c length outliers.
     */
    void resize(int length) {
        m_length = length;
        m_history.resize(length);
        reset();
    }

    /**
     * Resets all statistics, including outlier history and current average.
     */
    void reset() {
        m_index = 0;
        m_knownMinimum = Sample();
        m_accumulation = Sample();
        m_weight = 0;
        m_outlierAccumulation = Sample();
        m_outlierWeight = 0;
    }

    /**
     * Returns whether a lower bound can be given on what will definitely not count as outlier.
     */
    bool hasOutlierLowerBound() const {
        return m_length > 0 && m_index >= m_length;
    }

    /**
     * Returns the lower bound of what will definitely count as outlier.
     * Useful if multiple \c OutlierRejectedAverage from different threads will be combined.
     */
    Sample outlierLowerBound() const {
        return m_history[m_index - 1];
    }

    /**
     * Sets a manual lower bound of what will count as outlier.
     * This avoids wasting time on adding samples to the outlier history that are known to be less significant
     * than outliers that have already been collected by other instances of \c OutlierRejectedAverage that
     * will eventually be merged.
     */
    void setRemoteOutlierLowerBound(const Sample &minimum) {
        m_knownMinimum = minimum;
    }

    /**
     * Records one sample.
     */
    void operator+=(Sample sample) {
        m_weight += 1;
        m_accumulation += sample;

        if (m_knownMinimum >= sample) {
            return;
        }

        int insertionPoint = m_index;

        while (insertionPoint > 0 && sample >= m_history[insertionPoint - 1]) {
            if (insertionPoint < m_length) {
                m_history[insertionPoint] = m_history[insertionPoint - 1];
            }
            insertionPoint--;
        }

        if (insertionPoint < m_length) {
            m_history[insertionPoint] = sample;
            if (m_index < m_length) {
                ++m_index;
            }
        }
    }

    /**
     * Merges the statistics of another \c OutlierRejectedAverage into this instance.
     */
    void operator+=(const OutlierRejectedAverage &other) {
        int m_writeIndex = m_index + other.m_index;
        int m_readIndexLocal = m_index - 1;
        int m_readIndexOther = other.m_index - 1;

        while (m_writeIndex > 0) {
            Sample sample;
            if (m_readIndexOther < 0 || (m_readIndexLocal >= 0 && other.m_history[m_readIndexOther] >= m_history[m_readIndexLocal])) {
                /// we take the local sample next
                sample = m_history[m_readIndexLocal--];
            } else {
                /// we take the other sample next
                sample = other.m_history[m_readIndexOther--];
            }

            if (--m_writeIndex < m_length) {
                m_history[m_writeIndex] = sample;
            }
        }

        m_index = std::min(m_index + other.m_index, m_length);
        m_weight += other.m_weight;
        m_accumulation += other.m_accumulation;
    }

    void computeOutlierContribution() {
        for (int i = 0; i < m_index; ++i) {
            m_outlierAccumulation += m_history[i];
        }
        m_outlierWeight += m_index;

        /// reset ourselves
        m_index = 0;
    }

    Sample average() const {
        /* A tiny image can consist of outliers only */
        if (m_weight <= m_outlierWeight)
            return averageWithoutRejection();

        return (m_accumulation - m_outlierAccumulation) / (m_weight - m_outlierWeight);
    }

    Sample averageWithoutRejection() const {
        return m_accumulation / std::max(m_weight, 1l);
    }

    long weight() const {
        return m_weight;
    }

private:
    long m_weight;
    int m_index;
    int m_length;
    Sample m_accumulation;
    Sample m_knownMinimum;
    std::vector<Sample> m_history;

    Sample m_outlierAccumulation;
    long m_outlierWeight;
};

/**
 * Turn a noisy image into the pixel estimate that steers roulette and splitting:
 * three box filters, wider for images with many black pixels, edges clamped.
 *
 * shortcut: box-filtered pixel estimate instead of a denoiser, on cbox at
 * 128x128 and 5 s the EARS factor is 11% lower and rays per sample 2% lower than
 * with the authors' denoiser at the same relMSE within 0.3%, not measured beyond cbox,
 * upgrade to a denoiser if textured or high-contrast scenes show worse splitting
 */
static void boxFilterPixelEstimate(Bitmap *image) {
    const Vector2i size = image->getSize();
    const size_t pixelCount = size.x * (size_t) size.y;
    float *data = image->getFloat32Data();

    size_t blackPixels = 0;
    for (size_t i = 0; i < pixelCount; ++i) {
        bool isBlack = true;
        for (int c = 0; c < SPECTRUM_SAMPLES; ++c)
            isBlack &= data[i * SPECTRUM_SAMPLES + c] == 0;
        blackPixels += isBlack;
    }

    const Float blackDensity = 1 / (std::sqrt(1 - blackPixels / (Float) pixelCount) + 1e-3f);
    const int radius = std::max(std::min(int(3 * blackDensity), std::min(size.x, size.y) - 1), 1);

    std::vector<float> line(std::max(size.x, size.y));
    auto filterLine = [&](float *values, int n, size_t stride) {
        for (int i = 0; i < n; ++i)
            line[i] = values[i * stride];
        auto at = [&](int i) { return (double) line[std::max(0, std::min(i, n - 1))]; };

        double sum = 0;
        for (int i = -radius; i <= radius; ++i)
            sum += at(i);
        for (int i = 0; i < n; ++i) {
            /* Rounding can leave a negative residue in a running sum */
            values[i * stride] = (float) std::max(sum / (2 * radius + 1), 0.0);
            sum += at(i + radius + 1) - at(i - radius);
        }
    };

    const size_t rowStride = size.x * (size_t) SPECTRUM_SAMPLES;
    for (int c = 0; c < SPECTRUM_SAMPLES; ++c) {
        for (int iteration = 0; iteration < 3; ++iteration) {
            for (int y = 0; y < size.y; ++y)
                filterLine(data + y * rowStride + c, size.x, SPECTRUM_SAMPLES);
            for (int x = 0; x < size.x; ++x)
                filterLine(data + x * SPECTRUM_SAMPLES + c, size.y, rowStride);
        }
    }
}

/**
 * Recursive path tracer with efficiency-aware Russian roulette and splitting.
 * It renders for \c budget seconds with the independent sampler.
 *
 * Parameters besides \c maxDepth, \c strictNormals and \c hideEmitters:
 * \c rrsStrategy (noRR, classicRR, classicRRS, ADRR, ADRRS, EAR, EARS), \c rrDepth (5;
 * use 2 for ADRRS and 1 for EARS), \c splittingMin (0.05), \c splittingMax (20),
 * \c budget (30), \c useIncrementalTraining (true), \c outlierRejection (10).
 *
 * This integrator does not handle participating media.
 */
class RecursivePathTracer : public MonteCarloIntegrator {
private:
    struct RRSMethod {
        enum ETechnique {
            ENone,
            EClassic,
            EADRRS,
            EEARS
        } technique;

        Float splittingMin;
        Float splittingMax;

        int rrDepth;
        bool useAbsoluteThroughput;

        RRSMethod() { }

        RRSMethod(const Properties &props, int rrDepth) : rrDepth(rrDepth), useAbsoluteThroughput(false) {
            splittingMin = props.getFloat("splittingMin", 0.05f);
            splittingMax = props.getFloat("splittingMax", 20);

            const std::string name = props.getString("rrsStrategy", "noRR");
            bool splitting = false;
            if (name == "noRR") {
                technique = ENone;
            } else if (name == "classicRR" || name == "classicRRS") {
                technique = EClassic;
                /* The only splitting which no inverse variance weighting hides */
                splitting = name == "classicRRS";
            } else if (name == "ADRR" || name == "ADRRS") {
                technique = EADRRS;
                splitting = name == "ADRRS";
            } else if (name == "EAR" || name == "EARS") {
                technique = EEARS;
                splitting = name == "EARS";
            } else {
                SLog(EError, "Unknown rrsStrategy \"%s\"", name.c_str());
            }

            if (!splitting)
                splittingMax = std::min(splittingMax, (Float) 1);

            if (!(splittingMin >= 0 && splittingMin <= splittingMax && std::isfinite(splittingMax)))
                SLog(EError, "Expected 0 <= splittingMin <= splittingMax");
            /* A cache that wrongly predicts no contribution must not end all paths */
            if (needsTrainingPhase() && !(splittingMin > 0))
                SLog(EError, "splittingMin must be positive for %s", name.c_str());

            if (technique == EEARS && rrDepth != 1)
                SLog(EWarn, "EARS should ideally be used with rrDepth 1");
            if (technique == EADRRS && rrDepth != 2)
                SLog(EWarn, "ADRRS should ideally be used with rrDepth 2");
        }

        static RRSMethod Classic() {
            RRSMethod rrs;
            rrs.technique    = EClassic;
            rrs.splittingMin = 0;
            rrs.splittingMax = 0.95f;
            rrs.rrDepth      = 5;
            rrs.useAbsoluteThroughput = true;
            return rrs;
        }

        Float evaluate(
            const Octtree::SamplingNode *samplingNode,
            Float imageEarsFactor,
            const Spectrum &albedo,
            const Spectrum &throughput,
            bool bsdfHasSmoothComponent,
            int depth
        ) const {
            if (depth < rrDepth) {
                /// do not perform RR or splitting at this depth.
                return 1;
            }

            switch (technique) {
            case ENone: {
                /// the simplest mode of all. perform no splitting and no RR.
                return clamp(1);
            }

            case EClassic: {
                /// Classic RR(S) based on throughput weight
                if (albedo.isZero())
                    /// avoid bias for materials that might report their reflectance incorrectly
                    return clamp(0.1f);
                return clamp((throughput * albedo).average());
            }

            case EADRRS: {
                /// "Adjoint-driven Russian Roulette and Splitting"
                const Spectrum LiEstimate = samplingNode->lrEstimate;
                if (bsdfHasSmoothComponent && LiEstimate.max() > 0) {
                    return clamp(weightWindow((throughput * LiEstimate).average()));
                } else {
                    return clamp(1);
                }
            }

            case EEARS: {
                /// "Efficiency-Aware Russian Roulette and Splitting"
                if (bsdfHasSmoothComponent) {
                    const Float splittingFactorS = std::sqrt( (throughput * throughput * samplingNode->earsFactorS).average() ) * imageEarsFactor;
                    const Float splittingFactorR = std::sqrt( (throughput * throughput * samplingNode->earsFactorR).average() ) * imageEarsFactor;

                    if (splittingFactorR > 1) {
                        if (splittingFactorS < 1) {
                            /// second moment and variance disagree on whether to split or RR, resort to doing nothing.
                            return clamp(1);
                        } else {
                            /// use variance only if both modes recommend splitting.
                            return clamp(splittingFactorS);
                        }
                    } else {
                        /// use second moment only if it recommends RR.
                        return clamp(splittingFactorR);
                    }
                } else {
                    return clamp(1);
                }
            }
            }

            /// make gcc happy
            return 0;
        }

        bool needsTrainingPhase() const {
            return technique == EADRRS || technique == EEARS;
        }

    private:
        Float clamp(Float splittingFactor) const {
            /// not using std::clamp here since that's C++17
            splittingFactor = std::min(splittingFactor, splittingMax);
            splittingFactor = std::max(splittingFactor, splittingMin);
            return splittingFactor;
        }

        Float weightWindow(Float splittingFactor, Float weightWindowSize = 5) const {
            const float dminus = 2 / (1 + weightWindowSize);
            const float dplus = dminus * weightWindowSize;

            if (splittingFactor < dminus) {
                /// russian roulette
                return splittingFactor / dminus;
            } else if (splittingFactor > dplus) {
                /// splitting
                return splittingFactor / dplus;
            } else {
                /// within weight window
                return 1;
            }
        }
    };

    struct LiInput {
        Spectrum weight;
        RayDifferential ray;
        RadianceQueryRecord rRec;
        bool scattered { false };
        Float eta { 1.f };
    };

    struct LiOutput {
        Spectrum reflected { 0.f };
        Spectrum emitted { 0.f };
        Float cost { 0.f };

        int numSamples { 0 };
        Float depthAcc { 0.f };
        Float depthWeight { 0.f };

        void markAsLeaf(int depth) {
            depthAcc = depth;
            depthWeight = 1;
        }

        Spectrum totalContribution() const {
            return reflected + emitted;
        }
    };

public:
    RecursivePathTracer(const Properties &props)
    : MonteCarloIntegrator(props) {
        m_renderingRRSMethod = RRSMethod(props, m_rrDepth);

        m_budget = props.getFloat("budget", 30.0f);
        if (!(m_budget >= 1 && m_budget <= 1e9f))
            Log(EError, "budget must lie in [1, 1e9] seconds");
        m_useIncrementalTraining = props.getBoolean("useIncrementalTraining", true);

        m_outlierRejection = props.getInteger("outlierRejection", 10);
        if (m_outlierRejection < 0)
            Log(EError, "outlierRejection must not be negative");
    }

    bool preprocess(const Scene *scene, RenderQueue *queue, const RenderJob *job,
        int sceneResID, int sensorResID, int samplerResID) {
        if (!MonteCarloIntegrator::preprocess(scene, queue, job, sceneResID, sensorResID, samplerResID))
            return false;

        /* Only render() sets up the statistics, so Li() cannot serve another integrator */
        if (scene->getIntegrator() != this)
            Log(EError, "The recursive path tracer cannot be nested in another integrator");
        /* renderBlock() draws samples without calling Sampler::generate() */
        if (scene->getSensor()->getSampler()->getClass()->getName() != "IndependentSampler")
            Log(EError, "The recursive path tracer requires the independent sampler");
        /* The combination of the images drops the alpha channel */
        if (scene->getFilm()->hasAlpha())
            Log(EError, "The recursive path tracer does not support films with alpha");
        /* Forget the requests of earlier jobs, but not one that this job received
           before this point. RenderJob::cancel() records it before calling
           cancel(), which takes the same lock. */
        std::lock_guard<std::mutex> lock(m_cancelMutex);
        m_cancelled = job != NULL && job->isCancelRequested();
        return true;
    }

    void cancel() {
        const auto& scheduler = Scheduler::getInstance();
        ref<BlockedRenderProcess> process;
        {
            std::lock_guard<std::mutex> lock(m_cancelMutex);
            m_cancelled = true;
            process = m_process;
        }
        if (process)
            scheduler->cancel(process);
    }

    ref<BlockedRenderProcess> renderPass(Scene *scene,
        RenderQueue *queue, const RenderJob *job,
        int sceneResID, int sensorResID, int samplerResID, int integratorResID) {

        /* This is a sampling-based integrator - parallelize */
        ref<BlockedRenderProcess> proc = new BlockedRenderProcess(job,
            queue, scene->getBlockSize());

        proc->disableProgress();

        proc->bindResource("integrator", integratorResID);
        proc->bindResource("scene", sceneResID);
        proc->bindResource("sensor", sensorResID);
        proc->bindResource("sampler", samplerResID);

        scene->bindUsedResources(proc);
        bindUsedResources(proc);

        return proc;
    }

    bool renderIterationTime(Float until, int &passesRenderedLocal, Scene *scene, RenderQueue *queue, const RenderJob *job,
        int sceneResID, int sensorResID, int samplerResID, int integratorResID) {

        ref<Scheduler> sched = Scheduler::getInstance();

        Log(EInfo, "ITERATION %d, until %.1f seconds", m_iteration, until);

        passesRenderedLocal = 0;

        bool result = true;
        /* One pass at a time: concurrent passes would merge into the same film */
        while (true) {
            ref<BlockedRenderProcess> process = renderPass(scene, queue, job, sceneResID, sensorResID, samplerResID, integratorResID);
            {
                std::lock_guard<std::mutex> lock(m_cancelMutex);
                if (m_cancelled) {
                    result = false;
                    break;
                }
                m_process = process;
                sched->schedule(process);
            }
            sched->wait(process);
            {
                std::lock_guard<std::mutex> lock(m_cancelMutex);
                m_process = NULL;
            }

            if (process->getReturnStatus() != ParallelProcess::ESuccess) {
                result = false;
                break;
            }

            m_imageStatistics.applyOutlierRejection();

            ++passesRenderedLocal;
            ++m_passesRenderedGlobal;

            const Float progress = computeElapsedSeconds(m_startTime);
            m_progress->update(std::min(progress, m_budget));
            if (progress > until) {
                break;
            }
        }

        Log(EInfo, "  %.2f seconds elapsed, passes this iteration: %d, total passes: %d",
            computeElapsedSeconds(m_startTime), passesRenderedLocal, m_passesRenderedGlobal);

        return result;
    }

    static Float computeElapsedSeconds(std::chrono::steady_clock::time_point start) {
        auto current = std::chrono::steady_clock::now();
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(current - start);
        return (Float)ms.count() / 1000;
    }

    bool renderTime(Scene *scene, RenderQueue *queue, const RenderJob *job,
        int sceneResID, int sensorResID, int samplerResID, int integratorResID) {

        ref<Scheduler> sched = Scheduler::getInstance();
        ref<Sensor> sensor = static_cast<Sensor *>(sched->getResource(sensorResID));
        ref<Film> film = sensor->getFilm();

        m_progress = std::unique_ptr<ProgressReporter>(new ProgressReporter("Rendering", (int)m_budget, job));

        Float iterationTime = 1;
        m_cache.configuration.leafDecay = m_useIncrementalTraining ? 1 : 0;

        int spp;
        Float until = 0;
        for (m_iteration = 0;; m_iteration++) {
            const Float timeBeforeIter = computeElapsedSeconds(m_startTime);
            if (timeBeforeIter >= m_budget) {
                /// note that we always do at least one sample per pixel per training iteration,
                /// which can sometimes be significantly longer than the budget for that iteration.
                /// this means we can exhaust the training budget before all iterations have finished
                /// (typically due to excessive amounts of splitting)
                break;
            }

            film->clear();

            /// don't use learning based methods unless caches have somewhat converged
            /* EARS also needs a nonzero image variance, which a black image lacks */
            const bool isPretraining = m_iteration < 3 ||
                (m_renderingRRSMethod.technique == RRSMethod::EEARS && m_imageEarsFactor == 0);
            m_currentRRSMethod = isPretraining ? RRSMethod::Classic() : m_renderingRRSMethod;

            until += iterationTime;
            if (until > m_budget - iterationTime) {
                /// since the budget would be exhausted in the next iteration anyway, we exhaust it fully now.
                /// this way we can avoid final iterations that are shorter than "iterationTime" and are not worth the overhead.
                until = m_budget;
            }

            if (!renderIterationTime(until, spp, scene, queue, job, sceneResID, sensorResID, samplerResID, integratorResID)) {
                return false;
            }

            if (m_renderingRRSMethod.needsTrainingPhase())
                m_cache.build(true);
            updateImageStatistics(computeElapsedSeconds(m_startTime) - timeBeforeIter);

            /* The first iteration has no pixel estimate to measure its variance against */
            m_finalImage.add(
                film, spp,
                m_renderingRRSMethod.needsTrainingPhase() ?
                    (m_iteration > 0 ? m_imageStatistics.squareError().average() : 0) :
                    1
            );

            computePixelEstimate(film);

            if (m_iteration % 8 == 7) {
                /// double the duration of a render pass every 8 passes.
                iterationTime *= 2;
            }
        }

        return true;
    }

    bool render(Scene *scene, RenderQueue *queue, const RenderJob *job,
        int sceneResID, int sensorResID, int samplerResID) {

        ref<Scheduler> sched = Scheduler::getInstance();

        size_t nCores = sched->getCoreCount();
        ref<Sensor> sensor = static_cast<Sensor *>(sched->getResource(sensorResID));
        ref<Film> film = sensor->getFilm();

        m_cache = Octtree();
        m_cache.setMaximumMemory(long(24)*1024*1024); /// 24 MiB
        m_imageStatistics.clear(m_outlierRejection);
        m_imageEarsFactor = 0;
        m_pixelEstimate = NULL;
        m_finalImage.clear();
        m_passesRenderedGlobal = 0;

        m_startTime = std::chrono::steady_clock::now();

        Log(EInfo, "Starting render job (%ix%i, " SIZE_T_FMT " %s, " SSE_STR ") ..", film->getCropSize().x, film->getCropSize().y, nCores, nCores == 1 ? "core" : "cores");

        Thread::initializeOpenMP(nCores);

        /* Releases what belongs to this render, also when a pass throws */
        struct JobScope {
            RecursivePathTracer *self;
            Scheduler *sched;
            int integratorResID;

            ~JobScope() {
                sched->unregisterResource(integratorResID);
                self->m_progress = nullptr;
                std::lock_guard<std::mutex> lock(self->m_cancelMutex);
                self->m_process = NULL;
            }
        };

        bool result;
        {
            const int integratorResID = sched->registerResource(this);
            const JobScope scope = { this, sched.get(), integratorResID };
            result = renderTime(scene, queue, job, sceneResID, sensorResID, samplerResID, integratorResID);
        }

        /* A render cancelled during its first iteration keeps the partial film */
        if (m_finalImage.hasSamples()) {
            ref<Bitmap> finalBitmap = new Bitmap(Bitmap::ESpectrum, Bitmap::EFloat32, film->getCropSize());
            m_finalImage.develop(finalBitmap.get());
            film->setBitmap(finalBitmap);
        }

        return result;
    }

    void renderBlock(const Scene *scene, const Sensor *sensor,
        Sampler *sampler, ImageBlock *block, const bool &stop,
        const std::vector< TPoint2<uint8_t> > &points) const {

        OutlierRejectedAverage blockStatistics;
        blockStatistics.resize(m_outlierRejection);
        m_imageStatistics.shareOutlierLowerBound(blockStatistics);

        bool needsApertureSample = sensor->needsApertureSample();
        bool needsTimeSample = sensor->needsTimeSample();

        RadianceQueryRecord rRec(scene, sampler);
        Point2 apertureSample(0.5f);
        Float timeSample = 0.5f;
        RayDifferential sensorRay;

        block->clear();

        uint32_t queryType = RadianceQueryRecord::ESensorRay;

        if (!sensor->getFilm()->hasAlpha()) // Don't compute an alpha channel if we don't have to
            queryType &= ~RadianceQueryRecord::EOpacity;

        Float depthAcc = 0;
        Float depthWeight = 0;
        Float primarySplit = 0;
        Float samplesTaken = 0;

        for (size_t i = 0; i < points.size(); ++i) {
            Point2i offset = Point2i(points[i]) + Vector2i(block->getOffset());
            if (stop)
                break;

            Spectrum pixelEstimate { 0.5f };
            if (m_pixelEstimate.get()) {
                /* Films with highQualityEdges also sample outside the image */
                const Vector2i size = m_pixelEstimate->getSize();
                pixelEstimate = m_pixelEstimate->getPixel(Point2i(
                    math::clamp(offset.x, 0, size.x - 1), math::clamp(offset.y, 0, size.y - 1)));
            }

            const Spectrum metricNorm = pixelEstimate + Spectrum { 1e-2f };
            const Spectrum expectedContribution = pixelEstimate / metricNorm;

            rRec.newQuery(queryType, sensor->getMedium());
            Point2 samplePos(Point2(offset) + Vector2(rRec.nextSample2D()));

            if (needsApertureSample)
                apertureSample = rRec.nextSample2D();
            if (needsTimeSample)
                timeSample = rRec.nextSample1D();

            Spectrum spec = sensor->sampleRayDifferential(
                sensorRay, samplePos, apertureSample, timeSample);

            LiInput input;
            input.weight = spec;
            input.ray = sensorRay;
            input.rRec = rRec;
            if (!m_currentRRSMethod.useAbsoluteThroughput)
                input.weight /= metricNorm;

            LiOutput output = Li(input);
            block->put(samplePos, spec * output.totalContribution(), input.rRec.alpha);
            sampler->advance();

            const Spectrum pixelContribution = (spec / metricNorm) * output.totalContribution();
            const Spectrum diff = pixelContribution - expectedContribution;

            blockStatistics += OutlierRejectedAverage::Sample {
                diff * diff,
                output.cost
            };

            depthAcc += output.depthAcc;
            depthWeight += output.depthWeight;
            primarySplit += output.numSamples;
            samplesTaken += 1;
        }

        m_imageStatistics += blockStatistics;
        m_imageStatistics.splatDepthAcc(depthAcc, depthWeight, primarySplit, samplesTaken);
    }

    Vector3f mapPointToUnitCube(const Scene *scene, const Point3 &point) const {
        AABB aabb = scene->getAABB();
        Vector3f size = aabb.getExtents();
        Vector3f result = point - aabb.min;
        for (int i = 0; i < 3; ++i)
            result[i] /= size[i];
        return result;
    }

    Point2 dirToCanonical(const Vector& d) const {
        if (!std::isfinite(d.x) || !std::isfinite(d.y) || !std::isfinite(d.z)) {
            return {0, 0};
        }

        const Float cosTheta = std::min(std::max(d.z, -1.0f), 1.0f);
        Float phi = std::atan2(d.y, d.x);
        while (phi < 0)
            phi += 2.0 * M_PI;

        return {(cosTheta + 1) / 2, phi / (2 * M_PI)};
    }

    int mapOutgoingDirectionToHistogramBin(const Vector3f &wo) const {
        const Point2 p = dirToCanonical(wo);
        const int res = Octtree::HISTOGRAM_RESOLUTION;
        const int result =
            std::min(int(p.x * res), res - 1) +
            std::min(int(p.y * res), res - 1) * res;
        return result;
    }

    Spectrum Li(const RayDifferential &r, RadianceQueryRecord &rRec) const {
        Log(EError, "The recursive path tracer can only be used through render()");
        return Spectrum { 0.f };
    }

    LiOutput Li(LiInput &input) const {
        LiOutput output;

        if (m_maxDepth >= 0 && input.rRec.depth > m_maxDepth) {
            // maximum depth reached
            output.markAsLeaf(input.rRec.depth);
            return output;
        }

        /* Some aliases and local variables */
        RadianceQueryRecord &rRec = input.rRec;
        Intersection &its = rRec.its;
        const Scene *scene = rRec.scene;
        RayDifferential ray(input.ray);

        /* Perform the first ray intersection (or ignore if the
           intersection has already been provided). */
        if (rRec.type & RadianceQueryRecord::EIntersection) {
            rRec.rayIntersect(ray);
            output.cost += COST_BSDF;
        }

        if (!its.isValid()) {
            /* If no intersection could be found, potentially return
                radiance from a environment luminaire if it exists */
            if ((rRec.type & RadianceQueryRecord::EEmittedRadiance)
                && (!m_hideEmitters || input.scattered))
                output.emitted += scene->evalEnvironment(ray);
            output.markAsLeaf(rRec.depth);
            return output;
        }

        const BSDF *bsdf = its.getBSDF();
        const bool bsdfHasSmoothComponent = bsdf->getType() & BSDF::ESmooth;

        /* Possibly include emitted radiance if requested */
        if (its.isEmitter() && (rRec.type & RadianceQueryRecord::EEmittedRadiance)
            && (!m_hideEmitters || input.scattered))
            output.emitted += its.Le(-ray.d);

        /* Include radiance from a subsurface scattering model if requested */
        if (its.hasSubsurface() && (rRec.type & RadianceQueryRecord::ESubsurfaceRadiance))
            output.emitted += its.LoSub(scene, rRec.sampler, -ray.d, rRec.depth);

        const Float wiDotGeoN = -dot(its.geoFrame.n, ray.d);
        const Float wiDotShN = Frame::cosTheta(its.wi);
        if ((rRec.depth >= m_maxDepth && m_maxDepth > 0)
            || (m_strictNormals && wiDotGeoN * wiDotShN < 0)) {

            /* Only continue if:
                1. The current path length is below the specifed maximum
                2. If 'strictNormals'=true, when the geometric and shading
                    normals classify the incident direction to the same side */
            output.markAsLeaf(rRec.depth);
            return output;
        }

        /* ==================================================================== */
        /*                 Compute reflected radiance estimate                  */
        /* ==================================================================== */

        const Spectrum albedo = bsdf->getDiffuseReflectance(its) + bsdf->getSpecularReflectance(its);

        /// look up the intersection point in our spatial cache
        const Octtree::SamplingNode *samplingNode = nullptr;
        Octtree::TrainingNode *trainingNode = nullptr;

        const bool needsCaches = m_renderingRRSMethod.needsTrainingPhase();
        if (needsCaches) {
            m_cache.lookup(mapPointToUnitCube(scene, its.p),
                mapOutgoingDirectionToHistogramBin(input.ray.d), samplingNode, trainingNode);
        }

        /// compute splitting factor
        Float splittingFactor = m_currentRRSMethod.evaluate(
            samplingNode, m_imageEarsFactor,
            albedo, input.weight, bsdfHasSmoothComponent,
            rRec.depth
        );

        /* Delta materials never get roulette from ADRRS and EARS, and a mirror of
           unit albedo none from the others, so without a maxDepth the recursion
           would overflow the stack. Roulette keeps the estimate unbiased. */
        if (rRec.depth > 100)
            splittingFactor = std::min(splittingFactor, (Float) 0.95f);

        Spectrum lrSum(0.f);
        Spectrum lrSumSquares(0.f);
        Float lrSumCosts = 0.f;

        /// actual number of samples is the stochastic rounding of our splittingFactor
        const int numSamples = int(splittingFactor + rRec.nextSample1D());
        output.numSamples = numSamples;
        for (int sampleIndex = 0; sampleIndex < numSamples; ++sampleIndex) {
            Spectrum LrEstimate(0.f);
            Float LrCost(0.f);

            /* ==================================================================== */
            /*                     Direct illumination sampling                     */
            /* ==================================================================== */

            DirectSamplingRecord dRec(its);

            /* Estimate the direct illumination if this is requested */
            if ((rRec.type & RadianceQueryRecord::EDirectSurfaceRadiance) &&
                (bsdf->getType() & BSDF::ESmooth)) {
                LrCost += COST_NEE;

                Spectrum value = scene->sampleEmitterDirect(dRec, rRec.nextSample2D());
                if (!value.isZero()) {
                    const Emitter *emitter = static_cast<const Emitter *>(dRec.object);

                    /* Allocate a record for querying the BSDF */
                    BSDFSamplingRecord bRec(its, its.toLocal(dRec.d), ERadiance);

                    /* Evaluate BSDF * cos(theta) */
                    Spectrum bsdfVal = bsdf->eval(bRec);

                    /* Prevent light leaks due to the use of shading normals */
                    if (!bsdfVal.isZero() && (!m_strictNormals
                        || dot(its.geoFrame.n, dRec.d) * Frame::cosTheta(bRec.wo) > 0)) {

                        /* Calculate prob. of having generated that direction
                            using BSDF sampling */
                        Float bsdfPdf = (emitter->isOnSurface() && dRec.measure == ESolidAngle)
                            ? bsdf->pdf(bRec) : 0;

                        /* Weight using the power heuristic */
                        Float misWeight = miWeight(dRec.pdf, bsdfPdf);

                        LrEstimate += bsdfVal * value * misWeight;
                    }
                }
            }

            /* ==================================================================== */
            /*                            BSDF sampling                             */
            /* ==================================================================== */

            Spectrum bsdfWeight(0.f);
            Float bsdfPdf;

            do {
                LiInput inputNested  = input;
                inputNested.weight *= 1.f / splittingFactor;
                /* Copying a RadianceQueryRecord leaves the intersection behind */
                inputNested.rRec.its = rRec.its;

                RadianceQueryRecord &rRec = inputNested.rRec;
                Intersection &its = rRec.its;
                RayDifferential &ray = inputNested.ray;

                /* Sample BSDF * cos(theta) */
                BSDFSamplingRecord bRec(its, rRec.sampler, ERadiance);
                bsdfWeight = bsdf->sample(bRec, bsdfPdf, rRec.nextSample2D());
                if (bsdfWeight.isZero())
                    break;

                inputNested.scattered |= bRec.sampledType != BSDF::ENull;

                /* Prevent light leaks due to the use of shading normals */
                const Vector wo = its.toWorld(bRec.wo);
                Float woDotGeoN = dot(its.geoFrame.n, wo);
                if (m_strictNormals && woDotGeoN * Frame::cosTheta(bRec.wo) <= 0)
                    break;

                bool hitEmitter = false;
                Spectrum value;

                /* Trace a ray in this direction */
                ray = Ray(its.p, wo, ray.time);
                LrCost += COST_BSDF;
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

                    if (env) {
                        if (m_hideEmitters && !inputNested.scattered)
                            break;

                        value = env->evalEnvironment(ray);
                        if (!env->fillDirectSamplingRecord(dRec, ray))
                            break;
                        hitEmitter = true;
                    } else {
                        break;
                    }
                }

                /* Keep track of the throughput, medium, and relative
                refractive index along the path */
                inputNested.weight *= bsdfWeight;
                inputNested.eta *= bRec.eta;

                /* If a luminaire was hit, estimate the local illumination and
                    weight using the power heuristic */
                if (hitEmitter &&
                    (rRec.type & RadianceQueryRecord::EDirectSurfaceRadiance)) {
                    /* Compute the prob. of generating that direction using the
                        implemented direct illumination sampling technique */
                    Float lumPdf = (!(bRec.sampledType & BSDF::EDelta)) ? scene->pdfEmitterDirect(dRec) : 0;
                    Float misWeight = miWeight(bsdfPdf, lumPdf);
                    LrEstimate += bsdfWeight * value * misWeight;
                }

                /* ==================================================================== */
                /*                         Indirect illumination                        */
                /* ==================================================================== */

                /* Set the recursive query type. Stop if no surface was hit by the
                    BSDF sample or if indirect illumination was not requested */
                if (!its.isValid() || !(rRec.type & RadianceQueryRecord::EIndirectSurfaceRadiance))
                    break;
                rRec.type = RadianceQueryRecord::ERadianceNoEmission & ~RadianceQueryRecord::EIntersection;
                rRec.depth++;

                LiOutput outputNested = this->Li(inputNested);
                LrEstimate += bsdfWeight * outputNested.totalContribution();
                LrCost += outputNested.cost;

                output.depthAcc += outputNested.depthAcc;
                output.depthWeight += outputNested.depthWeight;
            } while (false);

            output.reflected += LrEstimate / splittingFactor;
            output.cost += LrCost;

            if (needsCaches) {
                lrSum += LrEstimate;
                lrSumSquares += LrEstimate * LrEstimate;
                lrSumCosts += LrCost;
            }
        }

        if (needsCaches && numSamples > 0) {
            trainingNode->splatLrEstimate(
                lrSum,
                lrSumSquares,
                lrSumCosts,
                numSamples
            );
        }

        if (output.depthAcc == 0) {
            /// all BSDF samples have failed :-(
            output.markAsLeaf(rRec.depth);
        }

        return output;
    }

    inline Float miWeight(Float pdfA, Float pdfB) const {
        pdfA *= pdfA;
        pdfB *= pdfB;
        return pdfA / (pdfA + pdfB);
    }

    std::string toString() const {
        std::ostringstream oss;
        oss << "RecursivePathTracer[" << endl
            << "  maxDepth = " << m_maxDepth << "," << endl
            << "  rrDepth = " << m_rrDepth << "," << endl
            << "  strictNormals = " << m_strictNormals << "," << endl
            << "  budget = " << m_budget << endl
            << "]";
        return oss.str();
    }

    void updateImageStatistics(Float actualTotalCost) {
        m_imageStatistics.reset(actualTotalCost);
        m_imageEarsFactor = m_imageStatistics.earsFactor();
    }

    void computePixelEstimate(const ref<Film> &film) {
        const Vector2i size = film->getCropSize();
        if (!m_pixelEstimate)
            m_pixelEstimate = new Bitmap(Bitmap::ESpectrum, Bitmap::EFloat32, size);

        if (m_finalImage.hasData())
            m_finalImage.develop(m_pixelEstimate.get());
        else
            film->develop(Point2i(0, 0), size, Point2i(0, 0), m_pixelEstimate);

        boxFilterPixelEstimate(m_pixelEstimate.get());
    }

private:
    mutable Octtree m_cache;

    struct WeightedBitmapAccumulator {
        void clear() {
            m_scrap = nullptr;
            m_bitmap = nullptr;
            m_spp = 0;
            m_weight = 0;
        }

        /// Is there an image with a known variance?
        bool hasData() const {
            return m_weight > 0;
        }

        bool hasSamples() const {
            return m_spp > 0;
        }

        void add(const ref<Film> &film, int spp, Float avgVariance) {
            if (!(avgVariance > 0 && std::isfinite(avgVariance))) {
                /* An image without a usable inverse weight cannot join weighted ones */
                if (m_weight > 0)
                    return;
                avgVariance = 0;
            }

            const Vector2i size = film->getCropSize();
            const long floatCount = size.x * size.y * long(SPECTRUM_SAMPLES);

            if (!m_scrap) {
                m_scrap = new Bitmap(Bitmap::ESpectrum, Bitmap::EFloat32, size);
                m_bitmap = new Bitmap(Bitmap::ESpectrum, Bitmap::EFloat32, size);
                m_bitmap->clear();
            }
            film->develop(Point2i(0, 0), size, Point2i(0, 0), m_scrap);

            Float *m_bitmapData = m_bitmap->getFloat32Data();
            if (avgVariance > 0 && m_weight == 0 && m_spp > 0) {
                /// reweight previous frames that had unknown variance with our current variance estimate
                const Float reweight = 1 / avgVariance;
                for (long i = 0; i < floatCount; ++i) {
                    m_bitmapData[i] *= reweight;
                }
                m_weight += m_spp * reweight;
            }

            const Float weight = avgVariance > 0 ? spp / avgVariance : spp;
            const Float *m_scrapData = m_scrap->getFloat32Data();
            for (long i = 0; i < floatCount; ++i) {
                m_bitmapData[i] += m_scrapData[i] * weight;
            }

            m_weight += avgVariance > 0 ? weight : 0;
            m_spp += spp;
        }

        void develop(Bitmap *dest) const {
            const Vector2i size = m_bitmap->getSize();
            const long floatCount = size.x * size.y * long(SPECTRUM_SAMPLES);

            const Float weight = m_weight == 0 ? m_spp : m_weight;
            Float *m_destData = dest->getFloat32Data();
            const Float *m_bitmapData = m_bitmap->getFloat32Data();
            for (long i = 0; i < floatCount; ++i) {
                m_destData[i] = weight > 0 ? m_bitmapData[i] / weight : 0;
            }
        }

    private:
        ref<Bitmap> m_scrap;
        ref<Bitmap> m_bitmap;
        Float m_weight;
        int m_spp;
    } m_finalImage;

    RRSMethod m_currentRRSMethod;
    RRSMethod m_renderingRRSMethod;

    int m_iteration;
    int m_passesRenderedGlobal;

    bool m_useIncrementalTraining;
    Float m_budget;
    int m_outlierRejection;

    std::unique_ptr<ProgressReporter> m_progress;
    std::chrono::steady_clock::time_point m_startTime;

    mutable struct ImageStatistics {
        void clear(int outlierRejectionCount) {
            m_average.resize(outlierRejectionCount);
            m_depthAcc = m_depthWeight = m_primarySplit = m_primarySamples = 0;
        }

        void applyOutlierRejection() {
            m_average.computeOutlierContribution();
        }

        Float cost() const {
            return m_lastStats.cost;
        }

        Spectrum squareError() const {
            return m_lastStats.squareError;
        }

        /// Zero if the image has no variance to weigh the cost against
        Float earsFactor() const {
            const Float factor = std::sqrt( cost() / squareError().average() );
            return std::isfinite(factor) && factor > 0 ? factor : 0;
        }

        Float efficiency() const {
            return 1 / (cost() * squareError().average());
        }

        void reset(Float actualTotalCost) {
            auto weight = m_average.weight();
            auto avgNoReject = m_average.averageWithoutRejection();
            auto avg = m_average.average();
            m_lastStats.squareError = avg.secondMoment;
            m_lastStats.cost = avg.cost;

            m_average.reset();

            Float earsFactorNoReject = std::sqrt( avgNoReject.cost / avgNoReject.secondMoment.average() );

            SLog(EInfo, "Average path count:  %.3f", m_primarySamples > 0 ? m_depthWeight / m_primarySamples : 0);
            SLog(EInfo, "Average path length: %.3f", m_depthWeight > 0 ? m_depthAcc / m_depthWeight : 0);
            SLog(EInfo, "Average primary split: %.3f", m_primarySamples > 0 ? m_primarySplit / m_primarySamples : 0);
            SLog(EInfo, "Statistics:\n"
                "  (values in brackets are without outlier rejection)\n"
                "  Estimated Cost    = %.3e (%.3e)\n"
                "  Actual Cost       = %.3e (  n. a.  )\n"
                "  Variance per SPP  = %.3e (%.3e)\n"
                "  Est. Cost per SPP = %.3e (%.3e)\n"
                "  Est. Efficiency   = %.3e (%.3e)\n"
                "  Act. Efficiency   = %.3e (%.3e)\n"
                "  EARS multiplier   = %.3e (%.3e)\n",
                avg.cost * weight, avgNoReject.cost * weight,
                actualTotalCost,
                squareError().average(), avgNoReject.secondMoment.average(),
                cost(), avgNoReject.cost,
                efficiency(), 1 / (avgNoReject.cost * avgNoReject.secondMoment.average()),
                1 / (actualTotalCost / weight * squareError().average()), 1 / (actualTotalCost / weight * avgNoReject.secondMoment.average()),
                earsFactor(), earsFactorNoReject
            );

            m_depthAcc = 0;
            m_depthWeight = 0;
            m_primarySplit = 0;
            m_primarySamples = 0;
        }

        void operator+=(const OutlierRejectedAverage &blockStatistics) {
            std::lock_guard<std::mutex> lock(m_averageMutex);
            m_average += blockStatistics;
        }

        void splatDepthAcc(Float depthAcc, Float depthWeight, Float primarySplit, Float primarySamples) {
            atomicAdd(&m_depthAcc, depthAcc);
            atomicAdd(&m_depthWeight, depthWeight);
            atomicAdd(&m_primarySplit, primarySplit);
            atomicAdd(&m_primarySamples, primarySamples);
        }

        /// Other workers merge into the history while a block starts
        void shareOutlierLowerBound(OutlierRejectedAverage &blockStatistics) {
            std::lock_guard<std::mutex> lock(m_averageMutex);
            if (m_average.hasOutlierLowerBound())
                blockStatistics.setRemoteOutlierLowerBound(m_average.outlierLowerBound());
        }

    private:
        std::mutex m_averageMutex;
        OutlierRejectedAverage m_average;
        Float m_depthAcc;
        Float m_depthWeight;
        Float m_primarySplit;
        Float m_primarySamples;

        struct {
            Spectrum squareError;
            Float cost;
        } m_lastStats;
    } m_imageStatistics;

    Float m_imageEarsFactor;
    ref<Bitmap> m_pixelEstimate;

    /// The pass in flight and the cancel request, both guarded by m_cancelMutex
    ref<BlockedRenderProcess> m_process;
    bool m_cancelled = false;
    std::mutex m_cancelMutex;

public:
    MTS_DECLARE_CLASS()
};

MTS_IMPLEMENT_CLASS(RecursivePathTracer, false, MonteCarloIntegrator)
MTS_EXPORT_PLUGIN(RecursivePathTracer, "Recursive path tracer with EARS");
MTS_NAMESPACE_END
