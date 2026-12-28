"""Check a glass caustic away from the origin with mitsuba on PATH."""
import argparse
import math
from pathlib import Path
import statistics
import struct
import subprocess
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("integrator", help="installed Mitsuba integrator plugin name")
args = parser.parse_args()
training = args.integrator == "guided_path"


def glass(shape, geometry, alpha=0):
    kind = "roughdielectric" if alpha else "dielectric"
    roughness = f'<float name="alpha" value="{alpha}"/>' if alpha else ""
    return f"""
    <shape type="{shape}">{geometry}
        <bsdf type="{kind}">{roughness}
            <float name="intIOR" value="1.5"/>
            <float name="extIOR" value="1"/>
        </bsdf>
    </shape>"""


def plate(z, flip, alpha=0):
    flipped = '<boolean name="flipNormals" value="true"/>' if flip else ""
    return glass("rectangle", f"""
        <transform name="toWorld"><scale value="0.21875"/><translate x="10" y="10" z="{z}"/></transform>
        {flipped}""", alpha)


# A closed box with outward normals, from z = 11 to z = 11.2.
SLAB = ("ply\nformat ascii 1.0\nelement vertex 8\n"
        "property float x\nproperty float y\nproperty float z\n"
        "element face 6\nproperty list uchar int vertex_indices\nend_header\n"
        + "".join(f"{10 + 0.21875 * x} {10 + 0.21875 * y} {z}\n"
                  for z in (11, 11.2) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1)))
        + "4 0 3 2 1\n4 4 5 6 7\n4 0 1 5 4\n4 1 2 6 5\n4 2 3 7 6\n4 3 0 4 7\n")


def render(spp, radiance=1, inversevar=False, surfaces=plate(11, True), depth=3):
    eye, target = (11.5, 12) if inversevar else (10.25, 10)
    budget = f"""
        <string name="budgetType" value="spp"/>
        <float name="budget" value="{spp}"/>
        <integer name="sppPerPass" value="{1 if inversevar else 4}"/>""" if training else ""
    if inversevar:
        budget += '<string name="sampleCombination" value="inversevar"/>'
    scene = f"""\
<scene version="0.6.0">
    <integrator type="$integrator">
        <integer name="maxDepth" value="{depth}"/>
        <boolean name="strictNormals" value="true"/>{budget}
    </integrator>
    <sensor type="perspective">
        <transform name="toWorld">
            <lookat origin="10,10,{eye}" target="10,10,{target}" up="0,1,0"/>
        </transform>
        <float name="fov" value="0.01"/>
        <sampler type="independent"><integer name="sampleCount" value="{spp}"/></sampler>
        <film type="hdrfilm">
            <integer name="width" value="32"/>
            <integer name="height" value="32"/>
            <string name="componentFormat" value="float32"/>
            <boolean name="banner" value="false"/>
            <string name="fileFormat" value="pfm"/>
            <rfilter type="box"/>
        </film>
    </sensor>
    <shape type="rectangle">
        <transform name="toWorld"><translate x="10" y="10" z="10"/></transform>
        <bsdf type="diffuse"><rgb name="reflectance" value="1"/></bsdf>
    </shape>{surfaces}
    <shape type="rectangle">
        <transform name="toWorld"><scale value="0.1875"/><translate x="10" y="10" z="12"/></transform>
        <boolean name="flipNormals" value="true"/>
        <bsdf type="diffuse"><rgb name="reflectance" value="0"/></bsdf>
        <emitter type="area"><rgb name="radiance" value="{radiance}"/></emitter>
    </shape>
</scene>
"""

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "glass.xml").write_text(scene)
        (root / "slab.ply").write_text(SLAB)
        process = subprocess.run(
            ["mitsuba", "-p", "1", "-z", "-D", "integrator=" + args.integrator, "glass.xml"],
            cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30)
        image = root / "glass.pfm"
        log = process.stdout.decode(errors="replace")
        # Mitsuba can write a partial image and exit successfully after a render error.
        if (process.returncode or not image.is_file() or "Invalid sample value" in log
                or "did not complete successfully" in log):
            raise SystemExit(f"Render failed (exit {process.returncode})\n{log}")
        header, size, scale, pixels = image.read_bytes().split(b"\n", 3)

    if header != b"PF" or size != b"32 32" or scale not in (b"-1", b"1"):
        raise SystemExit("Expected a 32 x 32 RGB PFM with unit scale")
    order = "<" if scale == b"-1" else ">"
    return struct.unpack(f"{order}{32 * 32 * 3}f", pixels)


def measure(rgb):
    if any(x < 0 or not math.isfinite(x) for x in rgb):
        raise SystemExit("Negative or non-finite radiance")
    return statistics.mean(rgb), statistics.pstdev(rgb)


rgb = render(64)
mean, deviation = measure(rgb)

# Integrating (1 - Fresnel) cos(theta) / (pi eta^2) over directions that
# refract onto the square gives the radiance at the center of the receiver.
print(f"{args.integrator} mean {mean:.8f}, standard deviation {deviation:.8f}")
reference = 0.00678636
if abs(mean - reference) > 0.10 * reference:
    raise SystemExit("Mean radiance differs from the glass reference by more than 10%")

# Ordinary paths and one untrained pass both give a deviation near 0.0068.
if deviation > 0.004:
    raise SystemExit("Excessive noise across the near-uniform image")

if training:
    # The camera sees only the emitter, so every channel must equal its radiance.
    ones = render(1, radiance=1, inversevar=True).count(1)
    zeros = render(2, radiance=0, inversevar=True).count(0)
    if ones != len(rgb) or zeros != len(rgb):
        raise SystemExit(f"inversevar expected {len(rgb)} channels per frame, "
                         f"got {ones} unit values at 1 spp and {zeros} zeros at 2 spp")

if args.integrator == "mnee":
    # The reference integrates both Fresnel transmittances over the square.
    # Falling back to ordinary paths gives a deviation near 0.013.
    mean, deviation = measure(render(64, surfaces=glass("ply", """
        <string name="filename" value="slab.ply"/>
        <boolean name="faceNormals" value="true"/>"""), depth=4))
    print(f"{args.integrator} slab mean {mean:.8f}, standard deviation {deviation:.8f}")
    reference = 0.01090521
    if abs(mean - reference) > 0.10 * reference or deviation > 0.004:
        raise SystemExit("The glass slab differs from its reference or is too noisy")

    # Two plates with rough upper faces. The reference is a path render.
    mean, _ = measure(render(512, surfaces=plate(11, True) + plate(11.1, False, 0.05)
                             + plate(11.2, True) + plate(11.3, False, 0.05), depth=6))
    print(f"{args.integrator} rough plates mean {mean:.8f}")
    reference = 0.01003257
    if abs(mean - reference) > 0.07 * reference:
        raise SystemExit("Mean radiance differs from the rough plate reference by more than 7%")

    # Six nearly smooth faces take the chain products out of float range.
    faces = "".join(plate(11 + 0.1 * i, i % 2 == 0, 0.0001) for i in range(6))
    mean, _ = measure(render(64, surfaces=faces, depth=8))
    print(f"{args.integrator} six faces mean {mean:.8f}")
    reference = 0.00958860  # three smooth plates, integrated
    if abs(mean - reference) > 0.07 * reference:
        raise SystemExit("Mean radiance differs from the six face reference by more than 7%")
