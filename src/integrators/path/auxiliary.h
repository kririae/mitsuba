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

#include <mitsuba/render/sampler.h>
#include <mitsuba/core/thread.h>
#include <mitsuba/core/tls.h>

MTS_NAMESPACE_BEGIN

class AuxiliarySampler : public Sampler {
public:
    AuxiliarySampler() : Sampler(Properties()),
        m_random(new Random(0x4e45450000000000ULL | (uint32_t) Thread::getID())) { }

    Float next1D() {
        return m_random->nextFloat();
    }

    Point2 next2D() {
        Float x = next1D();
        Float y = next1D();
        return Point2(x, y);
    }

private:
    ref<Random> m_random;
};

class AuxiliaryStream {
public:
    Sampler *get() const {
        Sampler *sampler = m_sampler.get();
        if (!sampler) {
            sampler = new AuxiliarySampler();
            m_sampler.set(sampler);
        }
        return sampler;
    }

private:
    mutable ThreadLocal<Sampler> m_sampler;
};

MTS_NAMESPACE_END
