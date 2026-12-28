"""Check the path space filter against the path tracer with mitsuba on PATH."""
import math
from pathlib import Path
import statistics
import struct
import subprocess
import tempfile

SIZE = 64

FURNACE = """
    <shape type="sphere">
        <float name="radius" value="10"/>
        <boolean name="flipNormals" value="true"/>
        <bsdf type="diffuse"><rgb name="reflectance" value="0.5"/></bsdf>
        <emitter type="area"><rgb name="radiance" value="0.5"/></emitter>
    </shape>"""

# Every way to split a path: a texture, a specular and a rough coating, direct
# light with a shadow, and paths which leave the scene
OBJECTS = """
    <shape type="rectangle">
        <transform name="toWorld"><scale value="4"/><rotate x="1" angle="-90"/>
            <translate y="-1" z="6"/></transform>
        <bsdf type="diffuse"><texture name="reflectance" type="checkerboard">
            <rgb name="color0" value="0.8, 0.3, 0.1"/><rgb name="color1" value="0.1, 0.4, 0.7"/>
            <float name="uscale" value="8"/><float name="vscale" value="8"/>
        </texture></bsdf>
    </shape>
    <shape type="sphere">
        <point name="center" x="-1.1" y="0" z="6"/>
        <bsdf type="plastic"><rgb name="diffuseReflectance" value="0.2, 0.5, 0.6"/></bsdf>
    </shape>
    <shape type="sphere">
        <point name="center" x="1.1" y="0" z="6"/>
        <bsdf type="roughplastic"><rgb name="diffuseReflectance" value="0.6, 0.5, 0.2"/>
            <float name="alpha" value="0.2"/></bsdf>
    </shape>
    <shape type="rectangle">
        <transform name="toWorld"><scale value="0.6"/><rotate x="1" angle="90"/>
            <translate y="2.2" z="5"/></transform>
        <bsdf type="twosided"><bsdf type="diffuse"/></bsdf>
    </shape>
    <shape type="rectangle">
        <transform name="toWorld"><rotate x="1" angle="90"/><translate y="4" z="5"/></transform>
        <emitter type="area"><rgb name="radiance" value="8"/></emitter>
    </shape>
    <emitter type="constant"><rgb name="radiance" value="0.125"/></emitter>"""


def render(shapes, plugin, samples, parameters="", threads=4):
    scene = f"""\
<scene version="0.6.0">
    <integrator type="{plugin}">
        <integer name="maxDepth" value="{3 if shapes is FURNACE else 6}"/>
        <integer name="rrDepth" value="2"/>{parameters}
    </integrator>
    <sensor type="perspective">
        <sampler type="independent"><integer name="sampleCount" value="{samples}"/></sampler>
        <film type="hdrfilm">
            <integer name="width" value="{SIZE}"/>
            <integer name="height" value="{SIZE}"/>
            <string name="componentFormat" value="float32"/>
            <boolean name="banner" value="false"/>
            <string name="fileFormat" value="pfm"/>
            <rfilter type="box"/>
        </film>
    </sensor>{shapes}
</scene>
"""

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "scene.xml").write_text(scene)
        process = subprocess.run(
            ["mitsuba", "-p", str(threads), "-z", "scene.xml"],
            cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
        image = root / "scene.pfm"
        log = process.stdout.decode(errors="replace")
        # Mitsuba can write a partial image and exit successfully after a render error.
        if (process.returncode or not image.is_file() or "Invalid sample value" in log
                or "did not complete successfully" in log):
            raise SystemExit(f"Render failed (exit {process.returncode})\n{log}")
        header, size, scale, pixels = image.read_bytes().split(b"\n", 3)

    if header != b"PF" or size != b"%d %d" % (SIZE, SIZE) or scale not in (b"-1", b"1"):
        raise SystemExit(f"Expected a {SIZE} x {SIZE} RGB PFM with unit scale")
    order = "<" if scale == b"-1" else ">"
    rgb = struct.unpack(f"{order}{SIZE * SIZE * 3}f", pixels)
    if any(x < 0 or not math.isfinite(x) for x in rgb):
        raise SystemExit(f"{plugin}: negative or non-finite radiance")
    return rgb


# A tilted normal turns some checks away from the camera. Their black backs
# must not receive light from the neighboring front-facing checks.
mapped = """
    <shape type="rectangle">
        <transform name="toWorld"><scale value="4"/><rotate y="1" angle="180"/>
            <translate z="5"/></transform>
        <bsdf type="normalmap">
            <texture name="normal" type="checkerboard">
                <rgb name="color0" value="0.99, 0.5, 0.6"/><rgb name="color1" value="0.5, 0.5, 1"/>
                <float name="uscale" value="4"/><float name="vscale" value="4"/>
            </texture>
            <bsdf type="diffuse"/>
        </bsdf>
    </shape>
    <emitter type="constant"><rgb name="radiance" value="1"/></emitter>"""
plain = render(mapped, "path", 8, threads=1)
filtered = render(mapped, "psf", 8, '<integer name="samplesPerPass" value="8"/>', threads=1)
if min(plain) != 0 or any(y != 0 for x, y in zip(plain, filtered) if x == 0):
    raise SystemExit("Normal-mapped back faces must stay black")

# Emission plus two reflections
expected = 0.5 * (1 + 0.5 + 0.5 * 0.5)
# The final pass is shorter than the others.
mean = statistics.fmean(render(FURNACE, "psf", 64, '<integer name="samplesPerPass" value="3"/>'))
print(f"furnace: mean {mean:.6f}, expected {expected:.6f}")
if abs(mean - expected) > 0.001 * expected:
    raise SystemExit("The mean radiance is off by more than 0.1%")

# With a single vertex per cell, the filter must not change the expected value
reference = render(OBJECTS, "path", 4096)
for vertex in (1, 2):
    unfiltered = render(OBJECTS, "psf", 1024, f"""
        <float name="cellSize" value="0.001"/>
        <integer name="filterVertex" value="{vertex}"/>""")
    # At this scale the pixels effectively sample independent cells.
    for i, channel in enumerate("RGB"):
        differences = [x - y for x, y in zip(unfiltered[i::3], reference[i::3])]
        delta = statistics.fmean(differences)
        se = statistics.stdev(differences) / math.sqrt(len(differences))
        print(f"filterVertex {vertex}, {channel}: mean difference {delta:.6g}, SE {se:.6g}")
        if abs(delta) > 4 * se:
            raise SystemExit("The mean differs from path by more than four standard errors")

# Relative MSE keeps a few bright specular reflections from dominating the check.
errors = {}
for plugin in ("path", "psf"):
    image = render(OBJECTS, plugin, 8)
    mse = statistics.fmean((x - y) ** 2 for x, y in zip(image, reference))
    errors[plugin] = statistics.fmean((x - y) ** 2 / (y*y + 0.01) for x, y in zip(image, reference))
    print(f"{plugin} at 8 spp: MSE {mse:.6f}, relMSE {errors[plugin]:.6f}")
if errors["psf"] > 0.8 * errors["path"]:
    raise SystemExit("The filter did not reduce relative MSE by at least 20%")
