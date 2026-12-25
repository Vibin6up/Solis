"""End-to-end unattended Sleep Cycle runner with CommitGate & atomic rollback.

Orchestrates the full offline RSI loop:
  1. Drain pending episodes from ``solisd``'s ``InboxStore`` through ``SurpriseGate``
     (unconditionally rejecting ``WORKER_SELF_REPORT``).
  2. Snapshot current ``SolisCore`` state (field, mitosis channels, records,
     vocabulary, SHA-256 digest) to disk and memory for exact rollback.
  3. Consolidate via ``AutoMitosisConsolidator`` (AlphaEdit+Woodbury + auto-mitosis
     at ~50% free nullspace utilization, verifying exact ``0.0`` Step-0 diff).
  4. Verify finite weights, anchor retention, non-mutating surgical forget dry-run
     (``rel_norm < 1e-5``, sibling cosine ``>= 0.99``), Lean-4 ``SPEC_LOCK.json``,
     optional ``ActivePlayEngine`` / ``bwrap``, and ``regression_battery``.
  5. Commit atomically + write plain-English Markdown/JSON changelog — OR roll
     back cleanly (``rollback_exact_max_diff == 0.0``) on any failure.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any
import uuid

import torch
import torch.nn.functional as F
from torch import Tensor

from localrsi.sleep.mitosis import AutoMitosisConsolidator
from localrsi.sleep.surprise_gate import ShockSource, SurpriseEvent, SurpriseGate
from localrsi.solis.identity import HouseholdMemoryStore, MemoryRecord
from localrsi.solis.state_lock import (
    atomic_write_text,
    chmod_private,
    ensure_state_dir,
    state_lock,
)
from localrsi.verify.lean_gate import LeanGate


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _field_sha256(field_tensor: Tensor) -> str:
    arr = field_tensor.detach().cpu().contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(arr.tobytes()).hexdigest()


@dataclass
class SleepCycleReceipt:
    """Auditable receipt for one unattended ``solis sleep --once`` cycle."""

    commit_id: str
    committed: bool
    rolled_back: bool
    failed_stage: str | None
    rejection_reason: str | None
    pre_state_sha256: str
    post_state_sha256: str
    inbox_drained: int
    episodes_admitted: int
    episodes_consolidated: int
    rejected_self_reports: int
    rejected_low_surprise: int
    channels_spawned: int
    channel_count: int
    step0_max_diff: float
    anchor_retention: float
    forget_dry_run_rel_norm: float
    forget_dry_run_sibling_cos: float
    lean_spec_lock_ok: bool
    regression_passed: bool
    active_play_words: list[str] = field(default_factory=list)
    rollback_exact_max_diff: float = 0.0
    changelog_md_path: str = ""
    changelog_json_path: str = ""
    duration_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "commit_id": self.commit_id,
            "committed": self.committed,
            "rolled_back": self.rolled_back,
            "failed_stage": self.failed_stage,
            "rejection_reason": self.rejection_reason,
            "pre_state_sha256": self.pre_state_sha256,
            "post_state_sha256": self.post_state_sha256,
            "inbox_drained": self.inbox_drained,
            "episodes_admitted": self.episodes_admitted,
            "episodes_consolidated": self.episodes_consolidated,
            "rejected_self_reports": self.rejected_self_reports,
            "rejected_low_surprise": self.rejected_low_surprise,
            "channels_spawned": self.channels_spawned,
            "channel_count": self.channel_count,
            "step0_max_diff": self.step0_max_diff,
            "anchor_retention": self.anchor_retention,
            "forget_dry_run_rel_norm": self.forget_dry_run_rel_norm,
            "forget_dry_run_sibling_cos": self.forget_dry_run_sibling_cos,
            "lean_spec_lock_ok": self.lean_spec_lock_ok,
            "regression_passed": self.regression_passed,
            "active_play_words": list(self.active_play_words),
            "rollback_exact_max_diff": self.rollback_exact_max_diff,
            "changelog_md_path": self.changelog_md_path,
            "changelog_json_path": self.changelog_json_path,
            "duration_ms": round(self.duration_ms, 3),
        }


def _render_changelog_md(
    state_dir: Path,
    receipt: SleepCycleReceipt,
    episode_ids: list[str],
) -> str:
    status = "COMMITTED" if receipt.committed else f"ROLLED BACK ({receipt.failed_stage})"
    lines = [
        f"# Solis Sleep Cycle — `{receipt.commit_id}` ({status})",
        "",
        f"- **Timestamp (UTC):** `{_utc_now()}`",
        f"- **State directory:** `{state_dir}`",
        f"- **Pre-sleep SHA-256:** `{receipt.pre_state_sha256[:16]}…`",
        f"- **Post-sleep SHA-256:** `{receipt.post_state_sha256[:16]}…`",
        f"- **Duration:** `{receipt.duration_ms:.1f} ms`",
        "",
        "## Summary",
        "",
        f"- Inbox items evaluated: **{receipt.inbox_drained}**",
        f"- Admitted & consolidated: **{receipt.episodes_consolidated}**",
        f"- Rejected (`WORKER_SELF_REPORT`): **{receipt.rejected_self_reports}**",
        f"- Rejected (below surprise threshold): **{receipt.rejected_low_surprise}**",
        f"- Channels spawned: **{receipt.channels_spawned}** (total active: **{receipt.channel_count}**)",
        f"- Step-0 max diff: **`{receipt.step0_max_diff:.2e}`**",
        f"- Anchor retention: **`{receipt.anchor_retention * 100:.4f}%`**",
        f"- Surgical forget dry-run: rel norm **`{receipt.forget_dry_run_rel_norm:.2e}`**, sibling cosine **`{receipt.forget_dry_run_sibling_cos:.4f}`**",
        f"- Lean `SPEC_LOCK.json` intact: **`{receipt.lean_spec_lock_ok}`**",
        f"- Regression battery passed: **`{receipt.regression_passed}`**",
    ]
    if receipt.active_play_words:
        lines.append(f"- Active Play promoted words: `{receipt.active_play_words}`")
    if receipt.rolled_back:
        lines.extend(
            [
                "",
                "## Rejection & Rollback",
                "",
                f"- **Failed stage:** `{receipt.failed_stage}`",
                f"- **Reason:** `{receipt.rejection_reason}`",
                f"- **Rollback exact max diff:** `{receipt.rollback_exact_max_diff:.2e}`",
            ]
        )
    else:
        lines.extend(
            [
                "",
                "## Rollback",
                "",
                "To undo this sleep cycle cleanly:",
                "```bash",
                f"solis --state-dir {state_dir} rollback {receipt.commit_id}",
                "```",
            ]
        )
    if episode_ids:
        lines.extend(["", "## Consolidated Episodes", ""])
        for eid in episode_ids[:32]:
            lines.append(f"- `{eid}`")
        if len(episode_ids) > 32:
            lines.append(f"- … and {len(episode_ids) - 32} more")
    return "\n".join(lines) + "\n"


def _surgical_forget_dry_run(
    am: AutoMitosisConsolidator,
    ep_keys: list[Tensor],
    ep_vals: list[Tensor],
) -> tuple[float, float]:
    """Verify surgical forget on a cloned snapshot without mutating live state."""
    if not ep_keys:
        return 0.0, 1.0
    snap = am.snapshot()
    try:
        z_tgt_v = am._pack_unit(ep_vals[0])
        sib_before = am.read(torch.stack(ep_keys[1:], dim=0)) if len(ep_keys) > 1 else None
        am.forget_episode(ep_keys[0])
        tgt_after = am.read(ep_keys[0])
        rel_norm = float(
            (torch.linalg.vector_norm(tgt_after) / torch.clamp(torch.linalg.vector_norm(z_tgt_v), min=1e-12)).item()
        )
        if sib_before is not None:
            sib_after = am.read(torch.stack(ep_keys[1:], dim=0))
            sib_cos = float(
                F.cosine_similarity(
                    torch.cat((sib_after.real, sib_after.imag), dim=-1),
                    torch.cat((sib_before.real, sib_before.imag), dim=-1),
                )
                .mean()
                .item()
            )
        else:
            sib_cos = 1.0
        return rel_norm, sib_cos
    finally:
        am.restore(snap)


class SleepRunner:
    """Orchestrates one atomic unattended Sleep cycle over a persisted ``state_dir``."""

    def __init__(
        self,
        state_dir: str | Path,
        batch_size: int = 8,
        utilization_threshold: float = 0.50,
        min_anchor_retention: float = 0.999,
        run_active_play: bool = False,
        pack_mode: str = "isometric",
        lean_gate: LeanGate | None = None,
    ) -> None:
        self.state_dir = ensure_state_dir(state_dir)
        self.batch_size = int(batch_size)
        self.utilization_threshold = float(utilization_threshold)
        self.min_anchor_retention = float(min_anchor_retention)
        self.run_active_play = bool(run_active_play)
        self.pack_mode = str(pack_mode)
        self.lean_gate = lean_gate if lean_gate is not None else LeanGate()
        self.logs_dir = ensure_state_dir(self.state_dir / "sleep_logs")

    def run_once(
        self,
        corrupt_hook: Callable[[AutoMitosisConsolidator, HouseholdMemoryStore], None] | None = None,
    ) -> SleepCycleReceipt:
        with state_lock(self.state_dir, exclusive=True):
            return self._run_once_locked(corrupt_hook=corrupt_hook)

    def _run_once_locked(
        self,
        corrupt_hook: Callable[[AutoMitosisConsolidator, HouseholdMemoryStore], None] | None = None,
    ) -> SleepCycleReceipt:
        from localrsi.daemon.solisd import InboxStore

        t0_ns = time.perf_counter_ns()
        store = HouseholdMemoryStore(state_dir=self.state_dir)
        inbox = InboxStore(state_dir=self.state_dir, dim=store.core.platonic_dim)
        pending = inbox.read_pending()

        pre_field_snap = store.core.holographic.field.detach().clone()
        pre_sha = _field_sha256(pre_field_snap)
        commit_id = f"sleep-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"

        # Snapshot pre-sleep state to disk (exact commit_id rollback target)
        ckpt_dir = ensure_state_dir(store.ckpt_dir / commit_id)
        store_ckpt_payload = {
            "identity": store.identify(),
            "records": {mid: rec.to_dict() for mid, rec in sorted(store.records.items())},
        }
        atomic_write_text(
            ckpt_dir / "ledger.json",
            json.dumps(store_ckpt_payload, indent=2, sort_keys=True) + "\n",
            mode=0o600,
        )
        atomic_write_text(
            ckpt_dir / "vocabulary.json",
            json.dumps(store.vocabulary.to_dict(), indent=2, sort_keys=True) + "\n",
            mode=0o600,
        )
        torch.save(pre_field_snap.cpu(), ckpt_dir / "solis_field.pt")
        chmod_private(ckpt_dir / "solis_field.pt", 0o600)
        had_mitosis_file = store.mitosis_path.is_file()
        if had_mitosis_file:
            shutil.copy2(store.mitosis_path, ckpt_dir / "mitosis_channels.pt")
            chmod_private(ckpt_dir / "mitosis_channels.pt", 0o600)

        # Initialize or reuse AutoMitosisConsolidator on store.core
        if store.auto_mitosis is None:
            am = AutoMitosisConsolidator(
                core=store.core,
                surprise_gate=SurpriseGate(),
                fast_band=0,
                slow_band=2,
                utilization_threshold=self.utilization_threshold,
                mu=1e-4,
                lam=50.0,
                pack_mode=self.pack_mode,
            )
            store.auto_mitosis = am
        else:
            am = store.auto_mitosis

        # Save in-memory pre-sleep snapshot for exact rollback
        am_snap = am.snapshot()
        orig_records = {k: MemoryRecord.from_dict(v.to_dict()) for k, v in store.records.items()}
        orig_vocab = store.vocabulary.to_dict()

        # Register existing active records as protected anchors
        anchor_recs = [r for r in store.records.values() if r.status == "active"]
        anchor_keys_t = (
            torch.tensor([r.key for r in anchor_recs], dtype=torch.float32)
            if anchor_recs
            else None
        )
        anchor_base: Tensor | None = None
        if anchor_keys_t is not None and anchor_keys_t.shape[0] > 0:
            am.register_protected_keys(anchor_keys_t)
            anchor_base = am.read(anchor_keys_t).detach().clone()

        # Stage 1: Evaluate all pending inbox items through SurpriseGate
        gate = am.surprise_gate
        admitted_items: list[dict[str, Any]] = []
        rejected_self = 0
        rejected_low = 0
        all_inbox_ids: set[str] = set()
        for item in pending:
            ep_id = str(item["episode_id"])
            all_inbox_ids.add(ep_id)
            try:
                src = ShockSource(str(item.get("source", ShockSource.CROSS_MODAL_DISAGREEMENT.value)))
            except ValueError:
                src = ShockSource.CROSS_MODAL_DISAGREEMENT
            ev = SurpriseEvent(
                event_id=ep_id,
                source=src,
                key=item["key"],
                expected_value=item["target"],
                lyapunov_mean=float(item.get("mean_lyapunov", 0.0)),
                domain=str(item.get("metadata", {}).get("domain", "sleep_inbox")),
            )
            dec = gate.evaluate(ev, core=store.core)
            if dec.admitted:
                admitted_items.append(item)
            elif dec.reason == "worker_self_report_rejected":
                rejected_self += 1
            else:
                rejected_low += 1

        # Helper to atomically roll back on any failure
        def _finish_rollback(stage: str, reason: str, stats: dict[str, Any]) -> SleepCycleReceipt:
            am.restore(am_snap)
            store.records = orig_records
            if (ckpt_dir / "vocabulary.json").is_file():
                from localrsi.solis.vocabulary import StructuralVocabulary

                store.vocabulary = StructuralVocabulary.load_json(ckpt_dir / "vocabulary.json")
            if ckpt_dir.exists():
                shutil.rmtree(ckpt_dir, ignore_errors=True)
            rb_diff = float(
                (store.core.holographic.field - pre_field_snap).abs().max().item()
            )
            post_sha = _field_sha256(store.core.holographic.field)
            receipt = SleepCycleReceipt(
                commit_id=commit_id,
                committed=False,
                rolled_back=True,
                failed_stage=stage,
                rejection_reason=reason,
                pre_state_sha256=pre_sha,
                post_state_sha256=post_sha,
                inbox_drained=len(pending),
                episodes_admitted=len(admitted_items),
                episodes_consolidated=0,
                rejected_self_reports=rejected_self,
                rejected_low_surprise=rejected_low,
                channels_spawned=int(stats.get("channels_spawned", 0)),
                channel_count=int(am.channel_count),
                step0_max_diff=float(stats.get("step0_max_diff", 0.0)),
                anchor_retention=float(stats.get("anchor_retention", 1.0)),
                forget_dry_run_rel_norm=float(stats.get("forget_rel", 0.0)),
                forget_dry_run_sibling_cos=float(stats.get("forget_sib", 1.0)),
                lean_spec_lock_ok=bool(stats.get("lean_ok", False)),
                regression_passed=bool(stats.get("reg_ok", False)),
                active_play_words=list(stats.get("active_play_words", [])),
                rollback_exact_max_diff=rb_diff,
                duration_ms=(time.perf_counter_ns() - t0_ns) / 1_000_000.0,
            )
            md_path = self.logs_dir / f"{commit_id}.md"
            js_path = self.logs_dir / f"{commit_id}.json"
            receipt.changelog_md_path = str(md_path)
            receipt.changelog_json_path = str(js_path)
            atomic_write_text(md_path, _render_changelog_md(self.state_dir, receipt, []), mode=0o600)
            atomic_write_text(js_path, json.dumps(receipt.to_dict(), indent=2) + "\n", mode=0o600)
            return receipt

        # Stage 2: Consolidate admitted episodes in batches via AutoMitosisConsolidator
        ch_before = am.channel_count
        step0_max = 0.0
        diag: dict[str, Any] = {
            "channels_spawned": 0,
            "step0_max_diff": 0.0,
            "anchor_retention": 1.0,
            "forget_rel": 0.0,
            "forget_sib": 1.0,
            "lean_ok": True,
            "reg_ok": True,
            "active_play_words": [],
        }

        if admitted_items:
            # Re-queue in batches matching batch_size (drain existing gate queue first)
            queued = gate.drain()
            for start in range(0, len(queued), self.batch_size):
                batch = queued[start : start + self.batch_size]
                gate._queue.extend(batch)
                res_s = am.consolidate_sleep()
                step0_max = max(step0_max, float(res_s.get("step0_max_diff", 0.0)))
        diag["channels_spawned"] = int(am.channel_count - ch_before)
        diag["step0_max_diff"] = step0_max

        if corrupt_hook is not None:
            corrupt_hook(am, store)

        # Stage 3a: Finite weights check
        if not torch.isfinite(store.core.holographic.field).all():
            return _finish_rollback("finite_check", "non_finite_core_field", diag)
        for ch in am.channels:
            if not torch.isfinite(ch.field).all():
                return _finish_rollback("finite_check", f"non_finite_channel:{ch.channel_id}", diag)

        # Stage 3b: Step-0 equivalence check
        if step0_max != 0.0:
            return _finish_rollback("step0_equivalence", f"step0_max_diff={step0_max:.3e}", diag)

        # Stage 3c: Protected anchor retention check
        anchor_ret = 1.0
        if anchor_keys_t is not None and anchor_base is not None:
            anchor_after = am.read(anchor_keys_t)
            if not torch.isfinite(anchor_after).all():
                return _finish_rollback("anchor_retention", "non_finite_anchor_readout", diag)
            drift = float(
                (torch.linalg.norm(anchor_after - anchor_base) / (torch.linalg.norm(anchor_base) + 1e-12)).item()
            )
            anchor_ret = max(0.0, 1.0 - drift)
        diag["anchor_retention"] = anchor_ret
        if anchor_ret < self.min_anchor_retention:
            return _finish_rollback(
                "anchor_retention",
                f"anchor_retention={anchor_ret:.6f}<{self.min_anchor_retention:.6f}",
                diag,
            )

        # Stage 3d: Non-mutating surgical forget dry-run check
        if admitted_items:
            ep_keys = [it["key"] for it in admitted_items]
            ep_vals = [it["target"] for it in admitted_items]
            rel_norm, sib_cos = _surgical_forget_dry_run(am, ep_keys, ep_vals)
            diag["forget_rel"] = rel_norm
            diag["forget_sib"] = sib_cos
            if rel_norm >= 1e-5 or sib_cos < 0.99:
                return _finish_rollback(
                    "forget_dry_run",
                    f"rel_norm={rel_norm:.2e},sib_cos={sib_cos:.4f}",
                    diag,
                )

        # Stage 3e: Lean SPEC_LOCK check
        if self.lean_gate.spec_lock_path.is_file():
            lock_ok, lock_errs = self.lean_gate.verify_spec_lock()
            diag["lean_ok"] = bool(lock_ok)
            if not lock_ok:
                return _finish_rollback("lean_gate", ";".join(lock_errs), diag)

        # Stage 3f: Optional ActivePlayEngine word discovery/promotion
        if self.run_active_play:
            from localrsi.dream.active_play import ActivePlayEngine

            ap = ActivePlayEngine(vocabulary=store.vocabulary, lean_gate=self.lean_gate, core=None)
            ap_receipts = ap.run_curriculum(bind_to_core=False)
            diag["active_play_words"] = [r.word_id for r in ap_receipts if r.promoted]

        # Stage 3g: Fast (<5s) regression battery
        repo_root = str(Path(__file__).resolve().parents[2])
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from benchmarks.regression_battery import run_regression_battery

        reg = run_regression_battery(
            core=store.core,
            lean_project_dir=self.lean_gate.project_dir,
            budget_s=5.0,
        )
        diag["reg_ok"] = bool(reg["all_passed"])
        if not reg["all_passed"]:
            failed = [k for k, v in reg["checks"].items() if not v]
            return _finish_rollback("regression_battery", f"failed:{','.join(failed)}", diag)

        # Stage 4: Commit atomically & persist changelog
        _ = orig_vocab
        now = _utc_now()
        consolidated_ids: list[str] = []
        for item in admitted_items:
            ep_id = str(item["episode_id"])
            consolidated_ids.append(ep_id)
            store.records[ep_id] = MemoryRecord(
                memory_id=ep_id,
                label=str(item.get("metadata", {}).get("label", ep_id)),
                domain=str(item.get("metadata", {}).get("domain", "sleep_consolidated")),
                source=str(item.get("source", ShockSource.CROSS_MODAL_DISAGREEMENT.value)),
                created_utc=str(item.get("created_utc", now)),
                updated_utc=now,
                key=item["key"].detach().cpu().tolist(),
                value=item["target"].detach().cpu().tolist(),
                status="active",
                provenance={
                    "sleep_commit_id": commit_id,
                    "phase_variance": float(item.get("phase_variance", 0.0)),
                    "mean_lyapunov": float(item.get("mean_lyapunov", 0.0)),
                    "revisions": [{"action": "sleep_commit", "commit_id": commit_id, "utc": now}],
                },
            )
        store.checkpoints.append(commit_id)
        store.save()
        if all_inbox_ids:
            inbox.clear_ids(all_inbox_ids)

        post_sha = _field_sha256(store.core.holographic.field)
        receipt = SleepCycleReceipt(
            commit_id=commit_id,
            committed=True,
            rolled_back=False,
            failed_stage=None,
            rejection_reason=None,
            pre_state_sha256=pre_sha,
            post_state_sha256=post_sha,
            inbox_drained=len(pending),
            episodes_admitted=len(admitted_items),
            episodes_consolidated=len(admitted_items),
            rejected_self_reports=rejected_self,
            rejected_low_surprise=rejected_low,
            channels_spawned=int(diag["channels_spawned"]),
            channel_count=int(am.channel_count),
            step0_max_diff=float(diag["step0_max_diff"]),
            anchor_retention=float(diag["anchor_retention"]),
            forget_dry_run_rel_norm=float(diag["forget_rel"]),
            forget_dry_run_sibling_cos=float(diag["forget_sib"]),
            lean_spec_lock_ok=bool(diag["lean_ok"]),
            regression_passed=bool(diag["reg_ok"]),
            active_play_words=list(diag["active_play_words"]),
            rollback_exact_max_diff=0.0,
            duration_ms=(time.perf_counter_ns() - t0_ns) / 1_000_000.0,
        )
        md_path = self.logs_dir / f"{commit_id}.md"
        js_path = self.logs_dir / f"{commit_id}.json"
        receipt.changelog_md_path = str(md_path)
        receipt.changelog_json_path = str(js_path)
        atomic_write_text(
            md_path, _render_changelog_md(self.state_dir, receipt, consolidated_ids), mode=0o600
        )
        atomic_write_text(js_path, json.dumps(receipt.to_dict(), indent=2) + "\n", mode=0o600)
        return receipt


__all__ = ["SleepCycleReceipt", "SleepRunner"]
