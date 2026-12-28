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


def render(spp, radiance=1, inversevar=False, distribution=None):
    eye, target = (11.5, 12) if inversevar else (10.25, 10)
    budget = f"""
        <string name="budgetType" value="spp"/>
        <float name="budget" value="{spp}"/>
        <integer name="sppPerPass" value="{1 if inversevar else 4}"/>""" if training else ""
    if inversevar:
        budget += '<string name="sampleCombination" value="inversevar"/>'
    if distribution:
        budget += f'<string name="distribution" value="{distribution}"/>'
    scene = f"""\
<scene version="0.6.0">
    <integrator type="$integrator">
        <integer name="maxDepth" value="3"/>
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
    </shape>
    <shape type="rectangle">
        <transform name="toWorld"><scale value="0.21875"/><translate x="10" y="10" z="11"/></transform>
        <boolean name="flipNormals" value="true"/>
        <bsdf type="dielectric">
            <float name="intIOR" value="1.5"/>
            <float name="extIOR" value="1"/>
        </bsdf>
    </shape>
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


# Integrating (1 - Fresnel) cos(theta) / (pi eta^2) over directions that
# refract onto the square gives the radiance at the center of the receiver.
def check_caustic(label, rgb):
    if any(x < 0 or not math.isfinite(x) for x in rgb):
        raise SystemExit(f"{label}: negative or non-finite radiance")

    mean = statistics.mean(rgb)
    deviation = statistics.pstdev(rgb)
    print(f"{label} mean {mean:.8f}, standard deviation {deviation:.8f}")
    reference = 0.00678636
    if abs(mean - reference) > 0.10 * reference:
        raise SystemExit(f"{label}: mean radiance differs from the glass reference by more than 10%")

    # Ordinary paths and one untrained pass both give a deviation near 0.0068.
    if deviation > 0.004:
        raise SystemExit(f"{label}: excessive noise across the near-uniform image")


rgb = render(64)
check_caustic(args.integrator, rgb)

if training:
    # The camera sees only the emitter, so every channel must equal its radiance.
    ones = render(1, radiance=1, inversevar=True).count(1)
    zeros = render(2, radiance=0, inversevar=True).count(0)
    if ones != len(rgb) or zeros != len(rgb):
        raise SystemExit(f"inversevar expected {len(rgb)} channels per frame, "
                         f"got {ones} unit values at 1 spp and {zeros} zeros at 2 spp")

    check_caustic(args.integrator + " distribution=full", render(64, distribution="full"))
