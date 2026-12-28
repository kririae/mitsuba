"""Check a diffuse furnace with mitsuba on PATH."""
import math
from pathlib import Path
import re
import statistics
import struct
import subprocess
import tempfile


def render(plugin, samples, fraction=None):
    update = '' if fraction is None else f'<float name="updateFraction" value="{fraction}"/>'
    scene = f"""\
<scene version="0.6.0">
    <integrator type="{plugin}">
        <integer name="maxDepth" value="5"/>
        <integer name="rrDepth" value="2"/>
        {update}
    </integrator>
    <sensor type="perspective">
        <sampler type="independent"><integer name="sampleCount" value="{samples}"/></sampler>
        <film type="hdrfilm">
            <integer name="width" value="48"/>
            <integer name="height" value="48"/>
            <boolean name="banner" value="false"/>
            <string name="fileFormat" value="pfm"/>
            <string name="componentFormat" value="float32"/>
            <rfilter type="box"/>
        </film>
    </sensor>
    <shape type="sphere">
        <float name="radius" value="10"/>
        <boolean name="flipNormals" value="true"/>
        <bsdf type="diffuse"><rgb name="reflectance" value="0.5"/></bsdf>
        <emitter type="area"><rgb name="radiance" value="0.5"/></emitter>
    </shape>
</scene>
"""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "scene.xml").write_text(scene)
        # A single thread makes the independent sampler reproducible.
        proc = subprocess.run(["mitsuba", "-p", "1", "-z", "scene.xml"], cwd=root,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
        log = proc.stdout.decode(errors="replace")
        image = root / "scene.pfm"
        if (proc.returncode or not image.is_file() or "Invalid sample" in log
                or "did not complete successfully" in log):
            raise SystemExit(log)
        header, size, scale, pixels = image.read_bytes().split(b"\n", 3)
        if header != b"PF" or size != b"48 48" or scale not in (b"-1", b"1"):
            raise SystemExit("Expected a 48 x 48 RGB PFM with unit scale")
        endian = "<" if scale == b"-1" else ">"
        rgb = struct.unpack(f"{endian}{48 * 48 * 3}f", pixels)
        if any(x < 0 or not math.isfinite(x) for x in rgb):
            raise SystemExit(f"{plugin} produced invalid radiance")
        return rgb, log


if render("path", 4)[0] != render("sharc", 4, 0)[0]:
    raise SystemExit("Disabling updates changed path tracing")

rgb, log = render("sharc", 64, 0.25)
hits = re.search(r"Camera paths terminated by cache\s*:\s*([\d.]+)\s*%", log)
if not hits or float(hits[1]) == 0:
    raise SystemExit(f"No cache hits\n{log}")
# Emission and four reflections, including the part after roulette.
expected = sum(0.5**i for i in range(1, 6))
mean = statistics.fmean(rgb)
print(f"furnace: mean {mean:.6f}, expected {expected:.6f}, terminated {hits[1]}%")
if abs(mean - expected) > 0.005 * expected:
    raise SystemExit("The mean differs by more than 0.5%")
