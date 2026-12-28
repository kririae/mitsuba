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

#pragma once
#if !defined(__HASHGRID_H)
#define __HASHGRID_H

#include <atomic>
#include <mitsuba/core/atomic.h>
#include <mitsuba/core/spectrum.h>
#include <mitsuba/core/frame.h>
#include <mitsuba/core/qmc.h>
#include <mitsuba/core/warp.h>

MTS_NAMESPACE_BEGIN

/// The two hashes of a jittered and quantized vertex
struct HashGridKey {
    /// Where to start probing
    uint32_t index;
    /// Stands for the whole key in comparisons. Zero marks an empty cell
    int32_t fingerprint;
};

/// Hash a position in cell units, its grid level, normal and optional depth budget
inline HashGridKey hashGridKey(const Point &cell, int level, const Normal &n,
        const Point2 &normalSample, int remainingDepth = -1) {
    /* Steps of a quarter turn in azimuth and of 1/2 in height, so that the
       normals of axis-aligned surfaces are not split over several cells */
    const Float phi = (n.x == 0 && n.y == 0) ? 0 : std::atan2(n.y, n.x);
    const int azimuth = math::modulo(math::floorToInt(
        phi * 4 * INV_TWOPI + normalSample.x), 4);
    const int height = n.z >= 0.5f ? 3 : math::floorToInt((n.z + 1) * 2 + normalSample.y);

    /* Keep the low bits, since tiny cells can exceed the range of an integer */
    auto word = [](Float x) { return (uint32_t) (int64_t) std::floor(x); };
    uint64_t hash = sampleTEA(word(cell.x), word(cell.y));
    hash = sampleTEA((uint32_t) hash ^ word(cell.z),
        (uint32_t) (hash >> 32) ^ (uint32_t) (level * 16 + height * 4 + azimuth));

    if (remainingDepth > 0)
        hash = sampleTEA((uint32_t) hash, (uint32_t) (hash >> 32) ^ remainingDepth);

    const int32_t fingerprint = (int32_t) (hash >> 32);
    return HashGridKey { (uint32_t) hash, fingerprint != 0 ? fingerprint : 1 };
}

/**
 * \brief Compute the key of a vertex, following Algorithm 1 of "Massively
 * Parallel Path Space Filtering" by Binder, Fricke, and Keller
 *
 * A cell is \c cellSize times as wide as the footprint of a pixel, where the
 * footprint is rounded down to a power of two.
 *
 * \param p              Position of the vertex
 * \param tangentFrame   Its tangent plane, in which the position is jittered
 * \param n              Its normal, on the side that the path arrives from
 * \param origin         Previous vertex of the path
 * \param length         Length of the path from the camera to \c origin
 * \param pixelAngle     Width of a pixel at unit distance from the camera
 * \param cellSize       Width of a cell in pixels
 * \param positionSample Random numbers that jitter the position
 * \param normalSample   Random numbers that round the normal
 */
inline HashGridKey hashGridKey(const Point &p, const Frame &tangentFrame,
        const Normal &n, const Point &origin, Float length, Float pixelAngle,
        Float cellSize, const Point2 &positionSample, const Point2 &normalSample) {
    /* std::ilogb() is floor(log2()) */
    int level = std::ilogb((length + distance(origin, p)) * pixelAngle);
    const Point2 disk = warp::squareToUniformDisk(positionSample);
    const Point jittered = p + tangentFrame.toWorld(Vector(disk.x, disk.y, 0))
        * std::ldexp(cellSize, level);

    level = std::ilogb((length + distance(origin, jittered)) * pixelAngle);
    const Point cell = jittered / std::ldexp(cellSize, level);

    return hashGridKey(cell, level, n, normalSample);
}

/// Concurrent hash table that averages values over the vertices with equal keys
class HashGrid {
public:
    /// The number of cells is \c capacity, rounded up to a power of two
    HashGrid(size_t capacity) : m_cells(math::roundToPowerOfTwo(capacity)) { }

    void clear() {
        for (Cell &cell : m_cells) {
            cell.fingerprint.store(0, std::memory_order_relaxed);
            cell.count = 0;
            cell.sum = Spectrum(0.0f);
        }
    }

    /**
     * \brief Find or create the cell of \c key and count a vertex in it
     *
     * \return The index of the cell, or -1 if there was none within the
     *         permitted number of probing steps
     */
    int insert(const HashGridKey &key) {
        for (uint32_t i = 0; i < maxProbes; ++i) {
            const size_t index = (key.index + i) & (m_cells.size() - 1);
            Cell &cell = m_cells[index];

            /* Losing the race is fine if the winner has the same key */
            int32_t empty = 0;
            if (cell.fingerprint.compare_exchange_strong(empty, key.fingerprint,
                    std::memory_order_relaxed) || empty == key.fingerprint) {
                atomicAdd(&cell.count, 1);
                return (int) index;
            }
        }
        return -1;
    }

    /// Read a frozen table without creating cells or counting queries
    int lookup(const HashGridKey &key, int minSamples) const {
        for (uint32_t i = 0; i < maxProbes; ++i) {
            const size_t index = (key.index + i) & (m_cells.size() - 1);
            const Cell &cell = m_cells[index];
            const int32_t fingerprint = cell.fingerprint.load(std::memory_order_relaxed);
            if (fingerprint == 0)
                break;
            if (fingerprint == key.fingerprint)
                return cell.count >= minSamples ? (int) index : -1;
        }
        return -1;
    }

    /// Add to the sum of a cell
    void add(int index, const Spectrum &value) {
        for (int i = 0; i < SPECTRUM_SAMPLES; ++i)
            atomicAdd(&m_cells[index].sum[i], value[i]);
    }

    /// Average over the vertices of a cell, once all of them have been added
    Spectrum average(int index) const {
        return m_cells[index].sum / (Float) m_cells[index].count;
    }

private:
    static const uint32_t maxProbes = 32;

    struct Cell {
        std::atomic<int32_t> fingerprint;
        int32_t count;
        Spectrum sum;

        Cell() : fingerprint(0), count(0), sum(0.0f) { }
    };

    std::vector<Cell> m_cells;
};

MTS_NAMESPACE_END

#endif /* __HASHGRID_H */
