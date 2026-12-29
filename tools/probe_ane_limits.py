"""Measure two Neural Engine behaviours that depend on the chip, standalone.

    python tools/probe_ane_limits.py weights   # which weight formats run faster
    python tools/probe_ane_limits.py slice     # the last-axis slice overflow

It uses public Core ML only, builds small random models in a temporary
folder (about 0.6 GB for `weights`) and downloads nothing. macOS also keeps
each compiled ANE program in a system cache that can't be cleared by hand, so
every `weights` run uses more than 1 GB of disk for good. Results from the
machines measured so far are in docs/HARDWARE.md.

weights  A chain of eight 4096x4096 projections over one position, so the
         time goes into reading weights. The same weights are stored as fp16,
         per-channel int8, and 8-bit and 4-bit palettes. A format the ANE
         reads compressed runs faster than fp16. One that is expanded to
         fp16 in memory first runs at fp16's speed. "stored GB/s" is the
         file size over the time, so only a format read as stored gives a
         true reading rate.

slice    Constant tensors through identity convolutions around one slice. On
         an affected chip, slicing the last axis from a nonzero offset turns
         values from about 4096 up into infinity. Other axes, and offset 0,
         are fine.

Each case prints where Core ML plans to run the operations. Ignore a case
that isn't wholly on the Neural Engine: it measured something else.
"""

import argparse
import collections
import os
import platform
import statistics
import subprocess
import tempfile
import time

import coremltools as ct
import coremltools.optimize.coreml as cto
import numpy as np
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
from coremltools.models.compute_plan import MLComputePlan

UNITS = ct.ComputeUnit.CPU_AND_NE
TARGET = ct.target.macOS15


def save(program, path):
    ct.convert(program, convert_to="mlprogram", compute_units=UNITS,
               compute_precision=ct.precision.FLOAT16, minimum_deployment_target=TARGET,
               skip_model_load=True).save(path)
    return path


def load(path):
    """The model, and how many operations Core ML plans for each device."""
    model = ct.models.MLModel(path, compute_units=UNITS)
    plan = MLComputePlan.load_from_path(model.get_compiled_model_path(), compute_units=UNITS)
    devices = collections.Counter()
    for op in plan.model_structure.program.functions["main"].block.operations:
        usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
        if usage:
            name = type(usage.preferred_compute_device).__name__
            devices[name.removeprefix("ML").removesuffix("ComputeDevice")] += 1
    return model, dict(devices)


def size(path):
    return sum(os.path.getsize(os.path.join(root, f)) for root, _, files in os.walk(path) for f in files)


def weights(folder, width=4096, layers=8, rounds=6, calls=25):
    rng = np.random.default_rng(0)
    kernels = [(rng.standard_normal((width, width, 1, 1)) / np.sqrt(width)).astype(np.float16)
               for _ in range(layers)]

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, width, 1, 1), dtype=types.fp16)], opset_version=TARGET)
    def chain(x):
        for kernel in kernels:
            x = mb.conv(x=x, weight=kernel)
        return x

    paths = {"fp16": save(chain, f"{folder}/fp16.mlpackage")}
    dense = ct.models.MLModel(paths["fp16"], skip_model_load=True)

    def palettes(bits):
        op = cto.OpPalettizerConfig(mode="uniform", nbits=bits, granularity="per_grouped_channel", group_size=16)
        return cto.palettize_weights(dense, cto.OptimizationConfig(global_config=op))

    int8 = cto.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8", granularity="per_channel")
    variants = {
        "int8": cto.linear_quantize_weights(dense, cto.OptimizationConfig(global_config=int8)),
        "palette8": palettes(8),
        "palette4": palettes(4),
    }
    for name, model in variants.items():
        paths[name] = f"{folder}/{name}.mlpackage"
        model.save(paths[name])

    models, placed = {}, {}
    for name, path in paths.items():
        models[name], placed[name] = load(path)
    x = {"x": rng.standard_normal((1, width, 1, 1)).astype(np.float16)}
    times = {name: [] for name in models}
    for _ in range(rounds):  # interleaved, so a busy moment doesn't land on one format
        for name, model in models.items():
            for call in range(calls + 5):
                start = time.perf_counter()
                model.predict(x)
                if call >= 5:
                    times[name].append((time.perf_counter() - start) * 1e3)
    medians = {name: statistics.median(t) for name, t in times.items()}
    print(f"{'format':10}{'MiB':>6}{'ms':>8}{'stored GB/s':>13}{'vs fp16':>9}  planned on")
    for name, ms in medians.items():
        stored = size(paths[name])
        print(f"{name:10}{stored / 2**20:6.0f}{ms:8.2f}{stored / 1e6 / ms:13.1f}"
              f"{medians['fp16'] / ms:8.2f}x  {placed[name]}")


def slices(folder, channels=256, side=64):
    inputs = []  # Core ML reads an input after predict() returns, so keep each one (docs/CONVERTING.md, Gotchas)
    for axis, begin in ((3, 0), (3, 8), (2, 8), (1, 8)):
        shape = [1, channels, side, side]
        start, end = [0] * 4, list(shape)
        start[axis], end[axis] = begin, begin + 32
        before = np.eye(channels, dtype=np.float16)[:, :, None, None]
        after = np.eye(end[1] - start[1], dtype=np.float16)[:, :, None, None]

        # The convolutions change nothing. They give Core ML enough work to pick the ANE.
        @mb.program(input_specs=[mb.TensorSpec(shape=tuple(shape), dtype=types.fp16)], opset_version=TARGET)
        def program(x):
            for _ in range(4):
                x = mb.conv(x=x, weight=before)
            x = mb.slice_by_index(x=x, begin=start, end=end)
            for _ in range(4):
                x = mb.conv(x=x, weight=after)
            return x

        model, placed = load(save(program, f"{folder}/slice-{axis}-{begin}.mlpackage"))
        seen = []
        for value in (4094, 4096, 20000):
            inputs.append({"x": np.full(shape, value, np.float16)})
            out = next(iter(model.predict(inputs[-1]).values()))
            seen.append(f"{value} -> {out.min():g}" + ("" if out.min() == out.max() else f"..{out.max():g}"))
        print(f"axis {axis} from {begin}: {', '.join(seen)}  planned on {placed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("probe", choices=["weights", "slice"])
    args = parser.parse_args()
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    build = subprocess.run(["sw_vers", "-buildVersion"], capture_output=True, text=True).stdout.strip()
    print(f"{chip}, macOS {platform.mac_ver()[0]} ({build}), coremltools {ct.__version__}")
    with tempfile.TemporaryDirectory() as folder:
        {"weights": weights, "slice": slices}[args.probe](folder)
