"""Independent Lean 4 kernel verification gate for Solis Core invariants & words.

Verifies projects via ``lake build``, scans all ``.lean`` sources to reject
``sorry``/``admit``, and checks individual theorem names directly inside the
Lean 4 kernel via ``lean --stdin`` so nonexistent or ill-typed theorems fail.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess

from localrsi.solis.vocabulary import StructuralWord, VerificationStatus

_SORRY_OR_ADMIT_RE = re.compile(r"\b(sorry|admit)\b")
_MODULE_FILES = (
    "UnitSphere.lean",
    "JeffreysContraction.lean",
    "StructuralWords.lean",
    "NullspaceMitosis.lean",
)


@dataclass
class LeanVerificationResult:
    """Result of checking a single theorem inside the Lean 4 kernel."""

    passed: bool
    theorem_name: str
    lean_version: str
    proof_sha256: str | None
    stdout: str
    stderr: str
    error: str | None = None


def _find_tool(name: str) -> str | None:
    found = shutil.which(name)
    if found is not None:
        return found
    elan_candidate = Path.home() / ".elan" / "bin" / name
    if elan_candidate.is_file() and os.access(elan_candidate, os.X_OK):
        return str(elan_candidate)
    return None


def _strip_lean_comments(text: str) -> str:
    """Remove line comments (``-- ...``) and non-nested block comments (``/- ... -/``)."""
    no_block = re.sub(r"/-.*?-/", "", text, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


class LeanGate:
    """Client for local Lean 4 toolchain verification of ``SolisInvariants``."""

    def __init__(self, project_dir: str | Path = Path("lean/SolisInvariants")) -> None:
        self.project_dir = Path(project_dir)
        self.lake_bin = _find_tool("lake")
        self.lean_bin = _find_tool("lean")
        self._built_ok = False
        self._lean_version: str | None = None

    def _env_with_elan(self) -> dict[str, str]:
        env = dict(os.environ)
        elan_bin = str(Path.home() / ".elan" / "bin")
        if elan_bin not in env.get("PATH", ""):
            env["PATH"] = f"{elan_bin}:{env.get('PATH', '')}"
        return env

    def lean_version(self) -> str:
        if self._lean_version is not None:
            return self._lean_version
        if self.lean_bin is None:
            return "unavailable"
        proc = subprocess.run(
            [self.lean_bin, "--version"],
            capture_output=True,
            text=True,
            env=self._env_with_elan(),
            check=False,
        )
        self._lean_version = proc.stdout.strip().splitlines()[0] if proc.stdout.strip() else "unknown"
        return self._lean_version

    def scan_for_sorry(self) -> list[str]:
        """Return list of ``file:line:match`` violations containing ``sorry`` or ``admit``."""
        hits: list[str] = []
        for lean_file in sorted(self.project_dir.glob("*.lean")):
            if lean_file.name == "lakefile.lean":
                continue
            cleaned = _strip_lean_comments(lean_file.read_text(encoding="utf-8"))
            for lineno, line in enumerate(cleaned.splitlines(), start=1):
                match = _SORRY_OR_ADMIT_RE.search(line)
                if match is not None:
                    hits.append(f"{lean_file.name}:{lineno}:{match.group(1)}")
        return hits

    def build_project(self, force: bool = False) -> tuple[bool, str]:
        """Run ``lake build`` and enforce zero ``sorry``/``admit`` across all modules."""
        if self.lake_bin is None or self.lean_bin is None:
            return False, "lean/lake toolchain not found on PATH or ~/.elan/bin."
        if not self.project_dir.is_dir():
            return False, f"Lean project directory not found: {self.project_dir}"

        sorry_hits = self.scan_for_sorry()
        if sorry_hits:
            return False, f"Forbidden sorry/admit found: {', '.join(sorry_hits)}"

        if self._built_ok and not force:
            return True, "already built"

        proc = subprocess.run(
            [self.lake_bin, "build"],
            cwd=str(self.project_dir),
            capture_output=True,
            text=True,
            env=self._env_with_elan(),
            check=False,
        )
        output = (proc.stdout + "\n" + proc.stderr).strip()
        if proc.returncode != 0:
            self._built_ok = False
            return False, output
        self._built_ok = True
        return True, output

    def _source_sha256(self, source_file: str | None) -> str | None:
        if source_file is not None:
            target = self.project_dir / source_file
            if target.is_file():
                return hashlib.sha256(target.read_bytes()).hexdigest()
            return None
        hasher = hashlib.sha256()
        found = False
        for fname in _MODULE_FILES:
            p = self.project_dir / fname
            if p.is_file():
                hasher.update(fname.encode("utf-8"))
                hasher.update(p.read_bytes())
                found = True
        return hasher.hexdigest() if found else None

    def verify_theorem(
        self,
        theorem_name: str,
        source_file: str | None = None,
        module_name: str = "StructuralWords",
    ) -> LeanVerificationResult:
        """Independently check ``@theorem_name`` inside the Lean 4 kernel."""
        ok, build_msg = self.build_project()
        if not ok:
            return LeanVerificationResult(
                passed=False,
                theorem_name=theorem_name,
                lean_version=self.lean_version(),
                proof_sha256=None,
                stdout="",
                stderr=build_msg,
                error="lake_build_failed",
            )

        assert self.lean_bin is not None
        env = self._env_with_elan()
        lean_lib = str((self.project_dir / ".lake" / "build" / "lib").resolve())
        existing_lp = env.get("LEAN_PATH", "")
        env["LEAN_PATH"] = f"{lean_lib}:{existing_lp}" if existing_lp else lean_lib

        check_src = f"import {module_name}\n#check @{theorem_name}\n"
        proc = subprocess.run(
            [self.lean_bin, "--stdin"],
            cwd=str(self.project_dir),
            input=check_src,
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        passed = proc.returncode == 0 and "error" not in proc.stderr.lower()
        return LeanVerificationResult(
            passed=passed,
            theorem_name=theorem_name,
            lean_version=self.lean_version(),
            proof_sha256=self._source_sha256(source_file) if passed else None,
            stdout=proc.stdout.strip(),
            stderr=proc.stderr.strip(),
            error=None if passed else "theorem_check_failed",
        )

    def verify_word_readings(
        self,
        word: StructuralWord,
        module_name: str = "StructuralWords",
    ) -> dict[str, LeanVerificationResult]:
        """Verify every domain reading of ``word`` and update its status & proof SHA."""
        results: dict[str, LeanVerificationResult] = {}
        source_file = f"{module_name}.lean"
        for domain, reading in word.readings.items():
            res = self.verify_theorem(
                reading.lean_theorem,
                source_file=source_file,
                module_name=module_name,
            )
            results[domain] = res
            if res.passed:
                reading.status = VerificationStatus.VERIFIED
                reading.proof_sha256 = res.proof_sha256
            else:
                reading.status = VerificationStatus.FAILED
                reading.proof_sha256 = None
        return results


__all__ = ["LeanGate", "LeanVerificationResult"]
