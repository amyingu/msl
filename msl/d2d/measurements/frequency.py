"""Read and sample logical-CPU frequency from /proc/cpuinfo without root."""

from __future__ import annotations

import multiprocessing as mp
import os
import platform
import time
from pathlib import Path

FREQUENCY_SOURCE = "/proc/cpuinfo"


class FrequencyReadError(RuntimeError):
    """Raised when the requested logical CPU frequency cannot be parsed."""


def parse_cpuinfo_mhz(text: str, cpu_id: int) -> float:
    """Return cpu MHz for ``processor : cpu_id`` in a /proc/cpuinfo dump."""
    cpu_id = int(cpu_id)
    current: int | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            current = None
            continue
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip().lower()
        value = value.strip()
        if key == "processor":
            current = int(value)
        elif key == "cpu mhz" and current == cpu_id:
            return float(value)
    raise FrequencyReadError(f"cpu MHz for processor {cpu_id} not found in {FREQUENCY_SOURCE}")


def read_cpu_mhz(cpu_id: int, cpuinfo_path: str | Path = FREQUENCY_SOURCE) -> float:
    if platform.system() == "Windows":
        import winreg
        key_path = rf"HARDWARE\DESCRIPTION\System\CentralProcessor\{int(cpu_id)}"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as key:
            value, _kind = winreg.QueryValueEx(key, "~MHz")
        if float(value) <= 0:
            raise FrequencyReadError(f"invalid Windows registry CPU frequency for processor {cpu_id}: {value}")
        return float(value)
    text = Path(cpuinfo_path).read_text(encoding="utf-8", errors="replace")
    return parse_cpuinfo_mhz(text, cpu_id)


def mhz_to_hz(mhz: float) -> float:
    return float(mhz) * 1_000_000.0


def mean_frequency_hz(samples_hz: list[float]) -> float:
    if not samples_hz:
        raise ValueError("cannot average an empty frequency sample list")
    return float(sum(samples_hz) / len(samples_hz))


def _sampler_process(
    benchmark_cpu_id: int,
    monitor_cpu_id: int,
    interval_s: float,
    cpuinfo_path: str,
    stop_event: mp.Event,
    queue: mp.Queue,
) -> None:
    try:
        from msl.d2d.measurements.environment import pin_current_process
        bound = pin_current_process(int(monitor_cpu_id))
    except Exception as exc:
        queue.put(("error", f"frequency monitor failed to pin to CPU {monitor_cpu_id}: {exc}"))
        return
    if bound != {int(monitor_cpu_id)}:
        queue.put(("error", f"frequency monitor affinity is {sorted(bound)}, expected [{monitor_cpu_id}]"))
        return
    queue.put(("ready", sorted(bound)))
    while not stop_event.is_set():
        try:
            hz = mhz_to_hz(read_cpu_mhz(int(benchmark_cpu_id), cpuinfo_path))
            queue.put(("sample", hz, time.time()))
        except Exception as exc:
            queue.put(("error", str(exc)))
            return
        stop_event.wait(interval_s)


class FrequencySampler:
    """Independent process on ``monitor_cpu_id`` sampling ``benchmark_cpu_id`` MHz."""

    def __init__(
        self,
        benchmark_cpu_id: int,
        monitor_cpu_id: int,
        interval_ms: float,
        cpuinfo_path: str | Path = FREQUENCY_SOURCE,
    ):
        if int(benchmark_cpu_id) == int(monitor_cpu_id):
            raise ValueError("frequency monitor CPU must differ from the benchmark CPU")
        self.benchmark_cpu_id = int(benchmark_cpu_id)
        self.monitor_cpu_id = int(monitor_cpu_id)
        self.interval_ms = float(interval_ms)
        self.cpuinfo_path = str(cpuinfo_path)
        self._stop: mp.Event | None = None
        self._queue: mp.Queue | None = None
        self._proc: mp.Process | None = None
        self.monitor_affinity: list[int] | None = None

    def start(self) -> None:
        ctx = mp.get_context("spawn" if platform.system() == "Windows" else "fork")
        self._stop = ctx.Event()
        self._queue = ctx.Queue()
        self._proc = ctx.Process(
            target=_sampler_process,
            args=(
                self.benchmark_cpu_id,
                self.monitor_cpu_id,
                max(self.interval_ms, 1.0) / 1000.0,
                self.cpuinfo_path,
                self._stop,
                self._queue,
            ),
            daemon=True,
        )
        self._proc.start()
        # Windows spawn imports the Python/Torch module graph in the monitor
        # process; cold startup can exceed five seconds on development hosts.
        deadline = time.time() + 30.0
        while time.time() < deadline:
            try:
                message = self._queue.get(timeout=0.1)
            except Exception:
                continue
            if message[0] == "error":
                self.stop()
                raise FrequencyReadError(message[1])
            if message[0] == "ready":
                self.monitor_affinity = list(message[1])
                return
        self.stop()
        raise FrequencyReadError("frequency monitor did not become ready")

    def stop(self) -> list[float]:
        samples: list[float] = []
        if self._stop is not None:
            self._stop.set()
        if self._proc is not None:
            self._proc.join(timeout=5.0)
            if self._proc.is_alive():
                self._proc.terminate()
                self._proc.join(timeout=2.0)
        if self._queue is not None:
            while True:
                try:
                    message = self._queue.get_nowait()
                except Exception:
                    break
                if message[0] == "sample":
                    samples.append(float(message[1]))
                elif message[0] == "error":
                    raise FrequencyReadError(message[1])
        self._proc = None
        return samples
