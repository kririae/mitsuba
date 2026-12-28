"""Check roulette and splitting of recursive_path with mitsuba on PATH."""
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import statistics
import struct
import subprocess
import tempfile


def render(strategy, radiance, budget, splitting=""):
    # A camera inside a closed sphere which both emits and reflects
    scene = f"""\
<scene version="0.6.0">
    <integrator type="recursive_path">
        <integer name="maxDepth" value="3"/>
        <integer name="rrDepth" value="1"/>
        <string name="rrsStrategy" value="{strategy}"/>
        <float name="budget" value="{budget}"/>{splitting}
    </integrator>
    <sensor type="perspective">
        <sampler type="independent"/>
        <film type="hdrfilm">
            <integer name="width" value="32"/>
            <integer name="height" value="32"/>
            <string name="componentFormat" value="float32"/>
            <boolean name="banner" value="false"/>
            <string name="fileFormat" value="pfm"/>
            <rfilter type="box"/>
        </film>
    </sensor>
    <shape type="sphere">
        <float name="radius" value="10"/>
        <boolean name="flipNormals" value="true"/>
        <bsdf type="diffuse"><rgb name="reflectance" value="0.5"/></bsdf>
        <emitter type="area"><rgb name="radiance" value="{radiance}"/></emitter>
    </shape>
</scene>
"""

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "furnace.xml").write_text(scene)
        process = subprocess.run(
            ["mitsuba", "-p", "1", "-z", "furnace.xml"],
            cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=budget + 30)
        image = root / "furnace.pfm"
        log = process.stdout.decode(errors="replace")
        # Mitsuba can write a partial image and exit successfully after a render error.
        if (process.returncode or not image.is_file() or "Invalid sample value" in log
                or "did not complete successfully" in log):
            raise SystemExit(f"Render failed (exit {process.returncode})\n{log}")
        header, size, scale, pixels = image.read_bytes().split(b"\n", 3)

    if header != b"PF" or size != b"32 32" or scale not in (b"-1", b"1"):
        raise SystemExit("Expected a 32 x 32 RGB PFM with unit scale")
    order = "<" if scale == b"-1" else ">"
    rgb = struct.unpack(f"{order}{32 * 32 * 3}f", pixels)
    if any(x < 0 or not math.isfinite(x) for x in rgb):
        raise SystemExit(f"{strategy}: negative or non-finite radiance")
    return rgb


# Emission plus two reflections
reference = 0.5 * (1 + 0.5 + 0.5 * 0.5)
# The first three iterations of one second run plain roulette with rrDepth 5.
# The inverse variance weighting of EARS discards a biased iteration, so
# classicRRS with fixed bounds is what checks the splitting weight.
forced = """
        <float name="splittingMin" value="4"/>
        <float name="splittingMax" value="4"/>"""
# The renders last a fixed time each, so run them side by side
with ThreadPoolExecutor() as pool:
    lit = [(strategy, pool.submit(render, strategy, 0.5, 5, splitting))
           for strategy, splitting in (("classicRR", ""), ("classicRRS", forced), ("EARS", ""))]
    black = [(strategy, pool.submit(render, strategy, 0, budget))
             for strategy, budget in (("classicRR", 1), ("EARS", 5))]

for strategy, job in lit:
    mean = statistics.mean(job.result())
    print(f"{strategy} mean {mean:.6f}, expected {reference:.6f}")
    if abs(mean - reference) > 0.001 * reference:
        raise SystemExit(f"{strategy}: mean radiance is off by more than 0.1%")

for strategy, job in black:
    if any(job.result()):
        raise SystemExit(f"{strategy}: a black scene must render as exact zero")
