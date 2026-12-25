"""Independent Lean 4 kernel verification gate with anti-vacuity enforcement.

Three anti-vacuity rules enforced across ``SolisInvariants``:
1. Immutable specification lock (``SPEC_LOCK.json``) hashing full invariant
   definitions and theorem statement headers (stripping only proof bodies)
   before any self-improvement or proof loop runs.
2. Kernel-checked non-degenerate witness examples (proving hypotheses are
   satisfiable) and counterexamples (proving non-unit steps fail).
3. Strict ``sorry``/``admit`` rejection, custom ``axiom`` rejection, and
   ``#print axioms`` verification allowing only standard Lean 4 axioms
   (``propext``, ``Quot.sound``, ``Classical.choice``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

from localrsi.solis.vocabulary import StructuralWord, VerificationStatus

_SORRY_OR_ADMIT_RE = re.compile(r"\b(sorry|admit)\b")
_CUSTOM_AXIOM_RE = re.compile(r"^\s*(?:private\s+|protected\s+)?axiom\b", re.MULTILINE)
_STANDARD_LEAN_AXIOMS = frozenset({"propext", "Quot.sound", "Classical.choice"})

_DECL_START_RE = re.compile(
    r"^(?:@\[[^\]]+\]\s+)*(?:(?:private|protected|noncomputable|partial|unsafe)\s+)*"
    r"(class|structure|inductive|def|abbrev|instance|theorem|lemma|axiom)\b"
)
_MODULE_FILES = (
    "UnitSphere.lean",
    "JeffreysContraction.lean",
    "StructuralWords.lean",
    "NullspaceMitosis.lean",
)

_DEFAULT_REQUIRED_THEOREMS: dict[str, list[str]] = {
    "UnitSphere": [
        "SolisInvariants.cayleyStep_normSq",
        "SolisInvariants.cayleyStep_unit_sphere",
        "SolisInvariants.cayleyOrbit_unit_sphere",
        "SolisInvariants.cayleyStep_midpoint_eq",
    ],
    "JeffreysContraction": [
        "SolisInvariants.dot_s_llgRhs",
        "SolisInvariants.zeemanRate_nonpos",
        "SolisInvariants.jeffreysRate_nonpos",
        "SolisInvariants.discrete_contraction",
    ],
    "StructuralWords": [
        "SolisInvariants.w01_list_exchange",
        "SolisInvariants.w01_group_exchange",
        "SolisInvariants.w01_mat2_transpose_exchange",
        "SolisInvariants.w02_group_conjugate_mul",
        "SolisInvariants.w02_bijection_conjugate_comp",
        "SolisInvariants.w03_group_telescope",
        "SolisInvariants.w03_field_telescope",
        "SolisInvariants.w04_bool_not_not",
        "SolisInvariants.w04_list_reverse_reverse",
        "SolisInvariants.w04_group_inv_inv",
        "SolisInvariants.w04_field_neg_neg",
    ],
    "NullspaceMitosis": [
        "SolisInvariants.mitosis_zero_coupling_exact",
        "SolisInvariants.nullspace_mitosis_preserves_key",
        "SolisInvariants.mitosisAccum_preserves_key",
        "SolisInvariants.mitosis_block_normSq",
    ],
}

_DEFAULT_REQUIRED_WITNESSES: list[dict[str, str]] = [
    {"module": "UnitSphere", "theorem": "SolisInvariants.unitSphere_nondegenerate_witness"},
    {"module": "UnitSphere", "theorem": "SolisInvariants.unitSphere_orbit_k2_witness"},
]

_DEFAULT_REQUIRED_COUNTEREXAMPLES: list[dict[str, str]] = [
    {"module": "UnitSphere", "theorem": "SolisInvariants.eulerStep_fails_unit_sphere_counterexample"},
    {"module": "UnitSphere", "theorem": "SolisInvariants.brokenCayleyStep_fails_unit_sphere_counterexample"},
]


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
    axioms: list[str] = field(default_factory=list)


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


def _normalize_ws(text: str) -> str:
    return " ".join(text.split())


def extract_lean_spec(source_text: str) -> str:
    """Extract invariant definitions (full bodies) and theorem headers (up to ``:=``).

    Proof bodies after ``:=`` on ``theorem``/``lemma`` declarations are stripped
    so harmless proof refactors preserve the lock while ANY edit to a definition,
    structure, class, instance, or theorem statement invalidates the SHA-256 lock.
    """
    cleaned = _strip_lean_comments(source_text)
    lines = cleaned.splitlines()
    blocks: list[tuple[str, str]] = []
    cur_kind: str | None = None
    cur_lines: list[str] = []

    def _flush() -> None:
        if cur_kind is not None and cur_lines:
            blocks.append((cur_kind, "\n".join(cur_lines)))

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        is_top_level = not line.startswith((" ", "\t"))
        m = _DECL_START_RE.match(stripped) if is_top_level else None
        if m is not None:
            _flush()
            cur_kind = m.group(1)
            cur_lines = [stripped]
        elif is_top_level and (
            stripped.startswith(("namespace ", "end ", "section ", "open ", "import ", "variable "))
        ):
            _flush()
            cur_kind = None
            cur_lines = []
        elif cur_kind is not None:
            cur_lines.append(stripped)
    _flush()

    spec_parts: list[str] = []
    for kind, body in blocks:
        norm = _normalize_ws(body)
        if kind in ("theorem", "lemma"):
            header = norm.split(":=", 1)[0].strip()
            spec_parts.append(header)
        else:
            spec_parts.append(norm)
    return "\n".join(spec_parts)


def compute_spec_sha256(path: Path) -> str:
    spec = extract_lean_spec(path.read_text(encoding="utf-8"))
    return hashlib.sha256(spec.encode("utf-8")).hexdigest()


def compute_file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _parse_printed_axioms(stdout: str, theorem_name: str) -> list[str]:
    """Parse Lean 4 ``#print axioms <name>`` output into a sorted list of axiom names."""
    for line in stdout.splitlines():
        s = line.strip()
        if "does not depend on any axioms" in s:
            return []
        if "depends on axioms:" in s:
            after = s.split("depends on axioms:", 1)[1].strip()
            after = after.strip("[]")
            if not after:
                return []
            return sorted(tok.strip().strip(",") for tok in after.split(",") if tok.strip())
    return []


class LeanGate:
    """Client for local Lean 4 toolchain verification of ``SolisInvariants``."""

    def __init__(self, project_dir: str | Path = Path("lean/SolisInvariants")) -> None:
        self.project_dir = Path(project_dir)
        self.lake_bin = _find_tool("lake")
        self.lean_bin = _find_tool("lean")
        self._built_ok = False
        self._lean_version: str | None = None

    @property
    def spec_lock_path(self) -> Path:
        return self.project_dir / "SPEC_LOCK.json"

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

    def scan_for_custom_axioms(self) -> list[str]:
        """Return list of ``file:line:axiom`` hits declaring custom Lean axioms."""
        hits: list[str] = []
        for lean_file in sorted(self.project_dir.glob("*.lean")):
            if lean_file.name == "lakefile.lean":
                continue
            cleaned = _strip_lean_comments(lean_file.read_text(encoding="utf-8"))
            for lineno, line in enumerate(cleaned.splitlines(), start=1):
                if _CUSTOM_AXIOM_RE.search(line) is not None:
                    hits.append(f"{lean_file.name}:{lineno}:{line.strip()}")
        return hits

    def generate_spec_lock(self, path: Path | None = None) -> dict[str, Any]:
        """Generate (and optionally write) immutable ``SPEC_LOCK.json`` for the project."""
        modules: dict[str, dict[str, str]] = {}
        for fname in _MODULE_FILES:
            p = self.project_dir / fname
            if p.is_file():
                modules[fname] = {
                    "spec_sha256": compute_spec_sha256(p),
                    "file_sha256": compute_file_sha256(p),
                }
        lock: dict[str, Any] = {
            "schema_version": 1,
            "lean_version": self.lean_version(),
            "allowed_axioms": sorted(_STANDARD_LEAN_AXIOMS),
            "modules": modules,
            "required_theorems": _DEFAULT_REQUIRED_THEOREMS,
            "required_witnesses": _DEFAULT_REQUIRED_WITNESSES,
            "required_counterexamples": _DEFAULT_REQUIRED_COUNTEREXAMPLES,
        }
        target = self.spec_lock_path if path is None else Path(path)
        target.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return lock

    def verify_spec_lock(self, strict_file_hash: bool = False) -> tuple[bool, list[str]]:
        """Verify ``SPEC_LOCK.json`` hashes plus zero ``sorry``/``admit``/custom axioms."""
        errors: list[str] = []
        if not self.spec_lock_path.is_file():
            return False, [f"SPEC_LOCK.json missing at {self.spec_lock_path}"]

        sorry_hits = self.scan_for_sorry()
        if sorry_hits:
            errors.append(f"sorry_or_admit:{', '.join(sorry_hits)}")

        axiom_hits = self.scan_for_custom_axioms()
        if axiom_hits:
            errors.append(f"custom_axiom:{', '.join(axiom_hits)}")

        lock = json.loads(self.spec_lock_path.read_text(encoding="utf-8"))
        locked_modules = lock.get("modules", {})
        if not locked_modules:
            errors.append("SPEC_LOCK.json contains no locked modules")

        for fname, hashes in locked_modules.items():
            p = self.project_dir / fname
            if not p.is_file():
                errors.append(f"missing_module:{fname}")
                continue
            cur_spec = compute_spec_sha256(p)
            if cur_spec != hashes.get("spec_sha256"):
                errors.append(
                    f"spec_sha256_mismatch:{fname}:expected={hashes.get('spec_sha256')}:got={cur_spec}"
                )
            if strict_file_hash:
                cur_file = compute_file_sha256(p)
                if cur_file != hashes.get("file_sha256"):
                    errors.append(
                        f"file_sha256_mismatch:{fname}:expected={hashes.get('file_sha256')}:got={cur_file}"
                    )

        return len(errors) == 0, errors

    def build_project(
        self,
        force: bool = False,
        enforce_spec_lock: bool = True,
    ) -> tuple[bool, str]:
        """Run ``lake build`` and enforce zero ``sorry``, custom axioms, and spec lock."""
        if self.lake_bin is None or self.lean_bin is None:
            return False, "lean/lake toolchain not found on PATH or ~/.elan/bin."
        if not self.project_dir.is_dir():
            return False, f"Lean project directory not found: {self.project_dir}"

        sorry_hits = self.scan_for_sorry()
        if sorry_hits:
            return False, f"Forbidden sorry/admit found: {', '.join(sorry_hits)}"

        axiom_hits = self.scan_for_custom_axioms()
        if axiom_hits:
            return False, f"Forbidden custom axiom found: {', '.join(axiom_hits)}"

        if enforce_spec_lock and self.spec_lock_path.is_file():
            lock_ok, lock_errors = self.verify_spec_lock()
            if not lock_ok:
                return False, f"SPEC_LOCK violation: {'; '.join(lock_errors)}"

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
        enforce_spec_lock: bool = True,
    ) -> LeanVerificationResult:
        """Independently check ``@theorem_name`` and ``#print axioms`` inside Lean 4."""
        ok, build_msg = self.build_project(enforce_spec_lock=enforce_spec_lock)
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

        check_src = (
            f"import {module_name}\n"
            f"#check @{theorem_name}\n"
            f"#print axioms {theorem_name}\n"
        )
        proc = subprocess.run(
            [self.lean_bin, "--stdin"],
            cwd=str(self.project_dir),
            input=check_src,
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        axioms = _parse_printed_axioms(proc.stdout, theorem_name)
        disallowed = [a for a in axioms if a not in _STANDARD_LEAN_AXIOMS]
        has_error = proc.returncode != 0 or "error" in proc.stderr.lower()
        passed = (not has_error) and (len(disallowed) == 0)
        err_msg: str | None = None
        if has_error:
            err_msg = "theorem_check_failed"
        elif disallowed:
            err_msg = f"disallowed_axioms:{','.join(disallowed)}"
        return LeanVerificationResult(
            passed=passed,
            theorem_name=theorem_name,
            lean_version=self.lean_version(),
            proof_sha256=self._source_sha256(source_file) if passed else None,
            stdout=proc.stdout.strip(),
            stderr=proc.stderr.strip(),
            error=err_msg,
            axioms=axioms,
        )

    def verify_anti_vacuity(self, strict_file_hash: bool = False) -> tuple[bool, dict[str, Any]]:
        """Run all 3 anti-vacuity checks: spec lock, build, witnesses & counterexamples."""
        lock_ok, lock_errors = self.verify_spec_lock(strict_file_hash=strict_file_hash)
        sorry_hits = self.scan_for_sorry()
        custom_axioms = self.scan_for_custom_axioms()
        report: dict[str, Any] = {
            "spec_lock_ok": lock_ok,
            "spec_lock_errors": lock_errors,
            "sorry_hits": sorry_hits,
            "custom_axioms": custom_axioms,
            "build_ok": False,
            "witnesses": {},
            "counterexamples": {},
            "all_passed": False,
        }
        if not lock_ok:
            return False, report

        build_ok, build_msg = self.build_project(enforce_spec_lock=True)
        report["build_ok"] = build_ok
        if not build_ok:
            report["build_error"] = build_msg
            return False, report

        lock = json.loads(self.spec_lock_path.read_text(encoding="utf-8"))
        all_ok = True
        for entry in lock.get("required_witnesses", []):
            mod, thm = entry["module"], entry["theorem"]
            res = self.verify_theorem(thm, source_file=f"{mod}.lean", module_name=mod)
            report["witnesses"][thm] = {
                "passed": res.passed,
                "axioms": res.axioms,
                "error": res.error,
            }
            if not res.passed:
                all_ok = False

        for entry in lock.get("required_counterexamples", []):
            mod, thm = entry["module"], entry["theorem"]
            res = self.verify_theorem(thm, source_file=f"{mod}.lean", module_name=mod)
            report["counterexamples"][thm] = {
                "passed": res.passed,
                "axioms": res.axioms,
                "error": res.error,
            }
            if not res.passed:
                all_ok = False

        report["all_passed"] = all_ok
        return all_ok, report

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


__all__ = [
    "LeanGate",
    "LeanVerificationResult",
    "compute_file_sha256",
    "compute_spec_sha256",
    "extract_lean_spec",
]