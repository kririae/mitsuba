# What can one pixel lend another?

Start with [the gallery](../../../data/tests/restir/gallery.xml). A strip light makes
a sharp highlight on the copper sphere. A pixel that found the strip can tell its
neighbor **how it sampled the light**. The neighbor still has to evaluate its own
reflection and cast its own shadow ray.

The four integrators differ in what crosses that pixel boundary. All use the
`independent` sampler, surface transport and one spatial pass per camera sample.
They average fresh images as in [Lin et al., §6.5](https://graphics.cs.utah.edu/research/projects/gris/sig22_GRIS.pdf#page=12).
There is no history from previous frames. These are local CPU implementations.

| Start here | Sample shared | What to look for |
| --- | --- | --- |
| [restir_di](di.cpp) · [gallery](../../../data/tests/restir/gallery.xml) | Two numbers that sample a light | Highlights and shadows under many lights |
| [restir_gi](gi.cpp) · [room](../../../data/tests/restir/room.xml) | A surface point and its reflected radiance | Colored light on the shaded stairs |
| [restir_pt](pt.cpp) · [lens](../../../data/tests/restir/lens.xml) | The random stream of a path tracer | The inverted skyline inside the glass and the disks of light outside |
| [restir_conditional](conditional.cpp) · [ceiling](../../../data/tests/restir/ceiling.xml) | A light sample drawn after another path's first bounce | Two matching rows of spots reflected by a mirror and by rough metal |

Read `generate` and `resample` in each file side by side. [The render loop](spatial.h)
finishes the first call across the entire image before starting the second.
`pixel.local` holds contributions outside the resampled integral, such as an
emitter already visible to the camera. The second pass reads the frozen samples and writes to a separate image.

## 1. Pick a light, then borrow a choice

In [weighted reservoir sampling](reservoir.h), a trial of weight $w$ replaces
the current sample with probability $w/S$, where $S$ includes the new weight.
The previous winner survives with probability $(S-w)/S$. This multiplies
every earlier candidate's probability by the same factor, changing its
denominator from $S-w$ to $S$. One stored sample suffices for the entire stream.

In [DI](di.cpp) a trial is a uniform point $u$ on the unit square.
[The light sampler](light.h) maps it to a light and a direction at surface $x$.
Mitsuba's `sampleEmitterDirect` already divides by the probability of choosing
and sampling the light. Multiply by the BSDF including cosine to get the
unshadowed RGB estimate $F_x(u)$. Use its luminance $t_x(u)$ to choose a winner.
The proposal density **on the square** is one.

For $M$ trials, the chosen sample carries the contribution weight

$$W = \frac{S}{M t_x(u)}.$$

For each selectable candidate, multiply its selection probability by $W$.
The result is $1/M$, exactly its share in the ordinary Monte Carlo average.
For example, suppose two candidates have targets 1 and 3. Their selection
probabilities are $1/4$ and $3/4$. Their respective values of $W$ are 2
and $2/3$. Either way, the product is $1/2$. Zero-weight trials count
toward $M$. An all-black stream has no winner.

**Try it.** Give each gallery pixel one candidate, then two. In the
third render keep the two local candidates and borrow from neighbors.
Repeat the last two renders with eight candidates. A neighbor that is
useful when the pixel often misses its light can add noise once local
sampling already finds the highlight.

```sh
mitsuba -Dcandidates=1 -Dneighbors=0 -o one.pfm data/tests/restir/gallery.xml
mitsuba -Dcandidates=2 -Dneighbors=0 -o ris.pfm data/tests/restir/gallery.xml
mitsuba -Dcandidates=2 -o spatial.pfm data/tests/restir/gallery.xml
```

Source $i$ lends its $u_i$. Replaying it at $x$ can change the point on a
spherical light. The stream enters the second reservoir with weight
$M_i W_i t_x(u_i) = S_i t_x(u_i)/t_i(u_i)$. Keep the original $t_i$ as well.
For the winner $u$, split the integral among sources in proportion to
$M_i t_i(u)$. The multiplicity $M_i$ already entered the selection weight,
so with merged weight sum $S'$ the final estimate is

$$V_x(u) F_x(u) \frac{S'}{t_x(u)} \frac{t_i(u)}{\sum_j M_j t_j(u)}.$$

Only the winner needs a visibility test $V_x$. A source that drew black
candidates still participates in the denominator if it could have selected
this winner. [The crease test](../../../data/tests/restir/crease.xml) shows the
opposite case. The right face cannot sample a positive contribution from the
light. It must have zero share even for pixels right against the fold.

This is the MIS variant of [Bitterli et al., §§4.3–4.4](https://research.nvidia.com/sites/default/files/pubs/2020-07_Spatiotemporal-reservoir-resampling/ReSTIR.pdf#page=9)
with a common random-number domain. DI estimates direct illumination. For a
material with a delta lobe, including smooth plastic, the local path tracer
combines light and BSDF sampling so an ideal reflection can still see a light.

## 2. Move the first edge of an indirect path

In [GI](gi.cpp), let $x$ be the primary hit and $y$ a point on the ceiling
found by sampling the BSDF at $x$. Direct lighting at $x$ already includes
emission at $y$. Trace only **reflected** radiance from $y$ onward.

```text
camera ---- x -------- y ---- rest of the path
                     /
neighbor -- r ------
```

A neighbor sees the same patch of ceiling under a different solid angle.
Both pixels can instead express their integrals per unit area at $y$.

$$G_x(y) = \frac{|n_y \cdot \omega_{yx}|}{\|x-y\|^2},
\qquad q_x(y)=p_x^\omega(\omega_{xy}) G_x(y).$$

The BSDF times cosine in the integrand also picks up $G_x$. When source $i$
lends its endpoint to $x$, the ratio $G_x/G_i$ remains. That is the change
of variables in [Ouyang et al., Fig. 6 and Eq. 11](https://d1qx31qr3h6wln.cloudfront.net/publications/ReSTIR%20GI.pdf#page=6).
A blocked connection has zero density. We share radiance only from the
same side of a diffuse reflector. A glossy second hit or a delta first bounce
keeps its original path in the source pixel.

**Try it.** Set `-Ddepth=2` in the room to see direct illumination. At depth
3 the first indirect bounce lights the stairs. The default allows longer walks.

### Why also connect in reverse?

Both GI and PT use [pairwise MIS, Lin et al., Eq. 38](https://graphics.cs.utah.edu/research/projects/gris/sig22_GRIS.pdf#page=10).
With $K$ accepted neighbors, divide the integral into $K+1$ equal shares. One goes
to the center unconditionally. Split each remaining share between the center
and a neighbor according to their scores at the **same** sample $y$.

$$a_i(y) = \frac{K q_i(y)}{q_x(y) + K q_i(y)},\qquad
b_i(y) = \frac{q_x(y)}{q_x(y) + K q_i(y)}.$$

The two fractions sum to one. For a neighbor's draw, evaluate $a_i$ by
connecting it to the center. For the center's draw, evaluate $b_i$ by
connecting it back to the neighbor. Even if the neighbor missed the ceiling
this time, it might have reached the center's point. The reverse connection
accounts for that possibility.

The last reservoir selects one weighted RGB contribution $C$ by luminance.
Dividing by its selection probability estimates the sum of all contributions.
Dividing by $K+1$ then averages the shares.

## 3. Replay a walk, optionally starting at the lens

[PT](pt.cpp) lends a seed. Its stream drives [Mitsuba's path tracer](../path/path.cpp),
including direct lighting, BSDF sampling, MIS and roulette. A neighboring
ray can refract where the original ray reflected. Both walks use the same
coordinates in random-number space, so the Jacobian there is one.
The pairwise scores are now path luminances. With four initial candidates
and four neighbors, a pixel may evaluate twelve walks, including reverse
replays. This example uses full random replay from [Lin et al., §§7–8](https://graphics.cs.utah.edu/research/projects/gris/sig22_GRIS.pdf#page=15)
and omits the hybrid reconnection shift.

**Try it.** The lens scene enables `resampleCamera`. Turn it off with
`-DresampleCamera=false` to hold the film and aperture samples fixed within
each pass. Look at the lights behind the glass. With the option enabled,
each stream also chooses a subpixel offset and a lens position. Copy these
coordinates to the receiving pixel and trace a new camera ray. It can see
another object, an emitter or the environment. The sensor weight belongs
inside this larger integral.

This implements the spatial lens-copy shift of [Area ReSTIR, Zhang et al., §§4.5–4.6](https://graphics.cs.utah.edu/research/projects/area-restir/AreaReSTIR-SIGGRAPH2024.pdf#page=6)
for a box-filtered pixel without alpha. It omits primary-hit reconnection
and motion reprojection. By default PT samples one camera ray per pixel per pass.

## 4. Borrow just the last light sample

[Conditional ReSTIR](conditional.cpp) traces two independent prefixes from $x$.
The first ends at $A$, where a reservoir learns which lights matter. The
second ends at $B$, where we need the lighting. Pick the closest supporting
point $A$ to $B$ from the pixel and its neighbors using geometry alone.
Choosing a point because its reservoir looks bright would also condition
the distribution of its stored light sample.

Given both prefixes, draw a fresh uniform point on the unit square at $B$.
This covers samples with positive contribution at $B$ but zero target at $A$.
At any $u$, split the contribution between this fresh
sample and the borrowed one in proportion to $t_B(u)$ and $M t_A(u)$.
Here $t_A$ omits visibility and $t_B$ includes it. Evaluate each share at
its own sample. The borrowed share still carries $W_A$. Finally multiply
by the throughput of the path to $B$. This is a two-scattering-event
specialization of [Kettunen et al., §6.3, Eq. 22](https://research.nvidia.com/labs/rtr/publication/kettunen2023conditional/kettunen2023conditional.pdf#page=6).

**Try it.** Set `-Dneighbors=0` in the ceiling scene. The mirror in the
upper half sends both prefixes to the same point, so its own reservoir
already wins the distance test. On the rough lower half the two points
can be far apart. This is where a neighbor can help.

## Parameters

The sampler's `sampleCount` counts passes. Each pass attempts `neighbors`
random offsets (default 4) within a square of `radius` pixels (default 10).
The center, out-of-image offsets and inactive pixels are skipped. The
same neighbor can be drawn twice. Set `neighbors=0` on the integrator to
see the local estimator. The gallery and ceiling scenes expose this setting
as `-Dneighbors=0`.

DI and Conditional draw 8 light `candidates` by default. PT draws 4 path
candidates. GI traces one initial indirect path. Conditional supports depths 1 through 3, default 3.
The examples write linear RGB PFM images. Equal camera sample counts can
represent very different ray counts.
