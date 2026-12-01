"""Project-local NVML power fallback for SwanLab's Python probe."""

import time


def read_power_watts(nvml, handle, max_sample_age=30.0):
    """Read normal power or the latest fresh driver sample; omit missing data."""
    try:
        return float(nvml.nvmlDeviceGetPowerUsage(handle)) / 1000.0
    except nvml.NVMLError_NotSupported:
        pass

    try:
        value_type, samples = nvml.nvmlDeviceGetSamples(
            handle, nvml.NVML_TOTAL_POWER_SAMPLES, 0
        )
    except (nvml.NVMLError_NotSupported, nvml.NVMLError_NotFound):
        return None

    if not samples or value_type != nvml.NVML_VALUE_TYPE_UNSIGNED_INT:
        return None
    latest = max(samples, key=lambda sample: sample.timeStamp)
    # Do not present an old cached reading as current GPU power.
    age = time.time() - latest.timeStamp / 1_000_000.0
    if age < 0 or age > max_sample_age:
        return None
    return float(latest.sampleValue.uiVal) / 1000.0


def enable_swanlab_power_fallback():
    """Replace only the NVIDIA probe in the pinned SwanLab Python backend."""
    import swanlab.vendor
    from swanlab.sdk.internal.pkg import safe
    from swanlab.sdk.internal.probe_python.hardware_vendor import (
        ACCELERATOR_REGISTRY,
    )

    original = ACCELERATOR_REGISTRY["nvidia"]
    if getattr(original, "_minionerec_power_fallback", False):
        return

    class NvidiaPowerFallback(original):
        _minionerec_power_fallback = True

        def collect(self):
            power_handles = {
                f"gpu.{index}.power": handle
                for index, handle in zip(self._indices, self._handles)
            }
            results = []
            for key, handler in self._handlers:
                with safe.block(message=f"Failed to collect metric {key}"):
                    if key in power_handles:
                        value = read_power_watts(
                            swanlab.vendor.pynvml, power_handles[key]
                        )
                        if value is None:
                            continue
                    else:
                        value = handler()
                    results.append((key, value))
            return results

    ACCELERATOR_REGISTRY["nvidia"] = NvidiaPowerFallback
