"""Active-Play proposer/verifier loop for structural word discovery.

Executes candidate rewrite checks inside the isolated ``SandboxRunner``
(``bwrap --unshare-net`` + ``rlimit``) first, then independently verifies every
domain reading inside the Lean 4 kernel via ``LeanGate``. Only words passing
both gates with ``>= min_domains`` verified readings are promoted into
``StructuralVocabulary`` and optionally bound into ``SolisCore``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from localrsi.solis.core import SolisCore
from localrsi.solis.vocabulary import (
    StructuralVocabulary,
    StructuralWord,
    create_seed_w01,
    create_seed_w02,
    create_seed_w03,
    create_seed_w04,
    trajectory_to_platonic_key,
)
from localrsi.verify.lean_gate import LeanGate
from localrsi.verify.sandbox_runner import SandboxRunner


@dataclass
class DreamProposal:
    """A candidate structural word paired with a deterministic sandbox test."""

    proposal_id: str
    candidate_word: StructuralWord
    python_test_code: str
    module_name: str = "StructuralWords"
    description: str = ""

    @property
    def word_id(self) -> str:
        return self.candidate_word.word_id


@dataclass
class DreamReceipt:
    """Auditable verification receipt for one Active-Play proposal."""

    proposal_id: str
    word_id: str
    sandbox_passed: bool
    sandbox_mode: str
    sandbox_duration_ms: float
    lean_passed: bool
    promoted: bool
    verified_domains: list[str] = field(default_factory=list)
    proof_hashes: dict[str, str] = field(default_factory=dict)
    rejection_reason: str | None = None
    key_bound: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "word_id": self.word_id,
            "sandbox_passed": self.sandbox_passed,
            "sandbox_mode": self.sandbox_mode,
            "sandbox_duration_ms": round(self.sandbox_duration_ms, 3),
            "lean_passed": self.lean_passed,
            "promoted": self.promoted,
            "verified_domains": list(self.verified_domains),
            "proof_hashes": dict(self.proof_hashes),
            "rejection_reason": self.rejection_reason,
            "key_bound": self.key_bound,
        }


_W01_SANDBOX_TEST = """
import random
rng = random.Random(101)
for _ in range(32):
    x = [rng.randint(-9, 9) for _ in range(rng.randint(0, 6))]
    y = [rng.randint(-9, 9) for _ in range(rng.randint(0, 6))]
    assert list(reversed(list(reversed(x)) + list(reversed(y)))) == y + x
# 2x2 matrix transpose swap: (A^T B^T)^T == B A
def matmul(A, B):
    return (
        A[0]*B[0] + A[1]*B[2], A[0]*B[1] + A[1]*B[3],
        A[2]*B[0] + A[3]*B[2], A[2]*B[1] + A[3]*B[3],
    )
def tr(A):
    return (A[0], A[2], A[1], A[3])
for _ in range(16):
    A = tuple(rng.randint(-5, 5) for _ in range(4))
    B = tuple(rng.randint(-5, 5) for _ in range(4))
    assert tr(matmul(tr(A), tr(B))) == matmul(B, A)
print("W01_OK")
"""

_W02_SANDBOX_TEST = """
# Permutation group conjugate transport: (g x g^-1)(g y g^-1) == g (x y) g^-1
def comp(p, q):
    return tuple(p[q[i]] for i in range(len(p)))
def inv(p):
    out = [0] * len(p)
    for i, v in enumerate(p):
        out[v] = i
    return tuple(out)
import itertools, random
perms = list(itertools.permutations(range(4)))
rng = random.Random(202)
for _ in range(48):
    g, x, y = rng.choice(perms), rng.choice(perms), rng.choice(perms)
    gi = inv(g)
    lhs = comp(comp(comp(g, x), gi), comp(comp(g, y), gi))
    rhs = comp(comp(g, comp(x, y)), gi)
    assert lhs == rhs
# Bijection codec round-trip cancellation
enc = lambda s: [ord(c) + 3 for c in s]
dec = lambda xs: "".join(chr(v - 3) for v in xs)
f = lambda xs: [v * 2 for v in xs]
h = lambda xs: [v + 1 for v in xs]
for s in ["solis", "kagome", "", "phase3"]:
    assert dec(f(enc(dec(h(enc(s)))))) == dec(f(h(enc(s))))
print("W02_OK")
"""

_W03_SANDBOX_TEST = """
import random
rng = random.Random(303)
for _ in range(64):
    x, y, z = rng.randint(-50, 50), rng.randint(-50, 50), rng.randint(-50, 50)
    assert (x - y) + (y - z) == x - z
# Non-zero rational / permutation group telescope: (x y^-1)(y z) == x z
import itertools
perms = list(itertools.permutations(range(4)))
def comp(p, q): return tuple(p[q[i]] for i in range(len(p)))
def inv(p):
    out = [0] * len(p)
    for i, v in enumerate(p): out[v] = i
    return tuple(out)
for _ in range(32):
    x, y, z = rng.choice(perms), rng.choice(perms), rng.choice(perms)
    assert comp(comp(x, inv(y)), comp(y, z)) == comp(x, z)
print("W03_OK")
"""

_W04_SANDBOX_TEST = """
import random
for b in (False, True):
    assert (not (not b)) is b
rng = random.Random(404)
for _ in range(32):
    xs = [rng.randint(-20, 20) for _ in range(rng.randint(0, 8))]
    assert list(reversed(list(reversed(xs)))) == xs
    a = rng.randint(-100, 100)
    assert -(-a) == a
print("W04_OK")
"""


def build_default_curriculum() -> list[DreamProposal]:
    """Return the default Phase 3 Active-Play curriculum covering ``W01..W04``."""
    return [
        DreamProposal(
            proposal_id="dream-w01",
            candidate_word=create_seed_w01(),
            python_test_code=_W01_SANDBOX_TEST,
            module_name="StructuralWords",
            description="Verify contravariant involution exchange across lists and 2x2 matrices.",
        ),
        DreamProposal(
            proposal_id="dream-w02",
            candidate_word=create_seed_w02(),
            python_test_code=_W02_SANDBOX_TEST,
            module_name="StructuralWords",
            description="Verify similarity/conjugate transport across S4 permutations and codecs.",
        ),
        DreamProposal(
            proposal_id="dream-w03",
            candidate_word=create_seed_w03(),
            python_test_code=_W03_SANDBOX_TEST,
            module_name="StructuralWords",
            description="Verify telescoping middle-bridge cancellation across integers and S4.",
        ),
        DreamProposal(
            proposal_id="dream-w04",
            candidate_word=create_seed_w04(),
            python_test_code=_W04_SANDBOX_TEST,
            module_name="StructuralWords",
            description="Discover and verify double-involution cancellation across Bool, List, Group, Field.",
        ),
    ]


class ActivePlayEngine:
    """Sandboxed proposer/verifier loop promoting only dual-verified structural words."""

    def __init__(
        self,
        vocabulary: StructuralVocabulary,
        lean_gate: LeanGate,
        sandbox: SandboxRunner | None = None,
        core: SolisCore | None = None,
        min_domains: int = 2,
    ) -> None:
        self.vocabulary = vocabulary
        self.lean_gate = lean_gate
        self.sandbox = sandbox if sandbox is not None else SandboxRunner()
        self.core = core
        self.min_domains = int(min_domains)
        self.receipts: list[DreamReceipt] = []

    def evaluate_proposal(
        self,
        proposal: DreamProposal,
        bind_to_core: bool = True,
    ) -> DreamReceipt:
        """Gate a proposal through ``SandboxRunner`` then ``LeanGate`` before promotion."""
        sb = self.sandbox.run(proposal.python_test_code)
        if not sb.passed:
            receipt = DreamReceipt(
                proposal_id=proposal.proposal_id,
                word_id=proposal.word_id,
                sandbox_passed=False,
                sandbox_mode=sb.isolation_mode,
                sandbox_duration_ms=sb.duration_ms,
                lean_passed=False,
                promoted=False,
                rejection_reason=f"sandbox_failed:{sb.error}",
            )
            self.receipts.append(receipt)
            return receipt

        if self.lean_gate.spec_lock_path.is_file():
            lock_ok, lock_errors = self.lean_gate.verify_spec_lock()
            if not lock_ok:
                receipt = DreamReceipt(
                    proposal_id=proposal.proposal_id,
                    word_id=proposal.word_id,
                    sandbox_passed=True,
                    sandbox_mode=sb.isolation_mode,
                    sandbox_duration_ms=sb.duration_ms,
                    lean_passed=False,
                    promoted=False,
                    rejection_reason=f"spec_lock_failed:{'; '.join(lock_errors)}",
                )
                self.receipts.append(receipt)
                return receipt

        word = proposal.candidate_word
        lean_results = self.lean_gate.verify_word_readings(word, module_name=proposal.module_name)
        verified_domains = word.verified_domains()
        proof_hashes = {
            dom: res.proof_sha256
            for dom, res in lean_results.items()
            if res.passed and res.proof_sha256 is not None
        }
        all_lean_passed = all(res.passed for res in lean_results.values()) and len(lean_results) > 0
        can_promote = word.can_promote(min_domains=self.min_domains)

        if not all_lean_passed or not can_promote:
            reason = (
                "lean_theorem_failed"
                if not all_lean_passed
                else f"insufficient_verified_domains:{len(verified_domains)}<{self.min_domains}"
            )
            receipt = DreamReceipt(
                proposal_id=proposal.proposal_id,
                word_id=proposal.word_id,
                sandbox_passed=True,
                sandbox_mode=sb.isolation_mode,
                sandbox_duration_ms=sb.duration_ms,
                lean_passed=all_lean_passed,
                promoted=False,
                verified_domains=verified_domains,
                proof_hashes=proof_hashes,
                rejection_reason=reason,
            )
            self.receipts.append(receipt)
            return receipt

        existing_ids = {w.word_id for w in self.vocabulary.list_words()}
        if word.word_id not in existing_ids:
            self.vocabulary.register(word)
        self.vocabulary.promote(word.word_id, min_domains=self.min_domains)

        key_bound = False
        if bind_to_core and self.core is not None:
            dev = self.core.holographic.field.device
            key_t = trajectory_to_platonic_key(
                word.trajectory, platonic_dim=self.core.platonic_dim, device=dev
            )
            self.core.imprint_memories(key_t.unsqueeze(0), passes=3)
            key_bound = True

        receipt = DreamReceipt(
            proposal_id=proposal.proposal_id,
            word_id=proposal.word_id,
            sandbox_passed=True,
            sandbox_mode=sb.isolation_mode,
            sandbox_duration_ms=sb.duration_ms,
            lean_passed=True,
            promoted=True,
            verified_domains=verified_domains,
            proof_hashes=proof_hashes,
            key_bound=key_bound,
        )
        self.receipts.append(receipt)
        return receipt

    def run_curriculum(
        self,
        proposals: list[DreamProposal] | None = None,
        bind_to_core: bool = True,
    ) -> list[DreamReceipt]:
        """Run a batch of Active-Play proposals and return their receipts."""
        items = build_default_curriculum() if proposals is None else proposals
        return [self.evaluate_proposal(p, bind_to_core=bind_to_core) for p in items]


__all__ = [
    "ActivePlayEngine",
    "DreamProposal",
    "DreamReceipt",
    "build_default_curriculum",
]
