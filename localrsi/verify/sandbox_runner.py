"""Isolated Python execution sandbox using ``bubblewrap`` (``bwrap``) + ``rlimit``.

Provides an independent, network-isolated, read-only-root sandbox for testing
Active-Play rewrite proposals and Commit-Gate candidate checks without relying
on unverified worker self-reports. Falls back to ``subprocess_rlimit`` only if
``bwrap`` is unavailable on the host.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

_SANDBOX_HARNESS = r"""
import json, resource, sys, traceback

payload = json.loads(sys.stdin.read())
cpu_limit = int(payload.get("cpu_limit_s", 5))
mem_limit_mb = payload.get("memory_limit_mb")

try:
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit, cpu_limit))
except (ValueError, OSError):
    pass

if mem_limit_mb is not None:
    try:
        limit_bytes = int(mem_limit_mb) * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))
    except (ValueError, OSError):
        pass

code = payload["code"]
ns = {"__name__": "__sandbox__"}
try:
    exec(compile(code, "<solis_sandbox>", "exec"), ns, ns)
except SystemExit as exc:
    sys.exit(exc.code if isinstance(exc.code, int) else 1)
except BaseException:
    traceback.print_exc()
    sys.exit(1)
"""


@dataclass
class SandboxResult:
    """Outcome of one isolated sandbox execution."""

    passed: bool
    returncode: int
    stdout: str
    stderr: str
    duration_ms: float
    timed_out: bool
    isolation_mode: str
    error: str | None = None


class SandboxRunner:
    """Runs untrusted Python test snippets inside ``bwrap --unshare-net`` + ``rlimit``."""

    def __init__(
        self,
        python_bin: str | Path | None = None,
        timeout_s: float = 5.0,
        memory_limit_mb: int | None = 512,
        prefer_bwrap: bool = True,
    ) -> None:
        self.python_bin = str(python_bin) if python_bin is not None else sys.executable
        self.timeout_s = float(timeout_s)
        self.memory_limit_mb = memory_limit_mb
        self.bwrap_bin = shutil.which("bwrap") if prefer_bwrap else None

    @property
    def isolation_mode(self) -> str:
        return "bwrap" if self.bwrap_bin is not None else "subprocess_rlimit"

    def _build_command(self) -> list[str]:
        py_cmd = [self.python_bin, "-I", "-c", _SANDBOX_HARNESS]
        if self.bwrap_bin is not None:
            return [
                self.bwrap_bin,
                "--ro-bind",
                "/",
                "/",
                "--dev",
                "/dev",
                "--proc",
                "/proc",
                "--tmpfs",
                "/tmp",
                "--unshare-net",
                "--die-with-parent",
                *py_cmd,
            ]
        return py_cmd

    def run(
        self,
        code: str,
        timeout_s: float | None = None,
        memory_limit_mb: int | None = None,
    ) -> SandboxResult:
        """Execute ``code`` inside the isolated sandbox and return a ``SandboxResult``."""
        t_limit = self.timeout_s if timeout_s is None else float(timeout_s)
        m_limit = self.memory_limit_mb if memory_limit_mb is None else memory_limit_mb
        cpu_limit = max(1, int(t_limit) + 1)

        payload = json.dumps(
            {
                "code": code,
                "cpu_limit_s": cpu_limit,
                "memory_limit_mb": m_limit,
            }
        )
        cmd = self._build_command()
        mode = self.isolation_mode
        t0_ns = time.perf_counter_ns()
        try:
            proc = subprocess.run(
                cmd,
                input=payload,
                capture_output=True,
                text=True,
                timeout=t_limit,
                check=False,
            )
            dur_ms = (time.perf_counter_ns() - t0_ns) / 1_000_000.0
            passed = proc.returncode == 0
            return SandboxResult(
                passed=passed,
                returncode=proc.returncode,
                stdout=proc.stdout.strip(),
                stderr=proc.stderr.strip(),
                duration_ms=dur_ms,
                timed_out=False,
                isolation_mode=mode,
                error=None if passed else f"exit_code_{proc.returncode}",
            )
        except subprocess.TimeoutExpired as exc:
            dur_ms = (time.perf_counter_ns() - t0_ns) / 1_000_000.0
            out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return SandboxResult(
                passed=False,
                returncode=-9,
                stdout=out.strip(),
                stderr=err.strip(),
                duration_ms=dur_ms,
                timed_out=True,
                isolation_mode=mode,
                error="timeout",
            )


__all__ = ["SandboxResult", "SandboxRunner"]
