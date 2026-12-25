"""Phase 6 end-to-end unattended sleep cycle + user agency + adversarial rollback tests."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import torch
import torch.nn.functional as F

from benchmarks.real_qwen4_loader import (
    DEFAULT_LPD1_PATH,
    fit_platonic_256_pca,
    load_qwen4_lpd1_sequences,
    project_to_256pc,
)
from localrsi import PLATONIC_DIM_256
from localrsi.daemon import InboxStore
from localrsi.sleep import ShockSource, SleepRunner
from localrsi.solis import HouseholdMemoryStore


def _load_real_or_orthonormal(n_needed: int = 24) -> torch.Tensor:
    if DEFAULT_LPD1_PATH.is_file():
        data = load_qwen4_lpd1_sequences(path=DEFAULT_LPD1_PATH, layers_wanted=(23,), max_seqs=64)
        l23 = data["seq_layers"][23]
        mu, basis, _ = fit_platonic_256_pca(l23, rank=PLATONIC_DIM_256)
        return project_to_256pc(l23[:n_needed], mu, basis)
    gen = torch.Generator().manual_seed(99)
    q, _ = torch.linalg.qr(torch.randn(PLATONIC_DIM_256, n_needed, generator=gen), mode="reduced")
    return q.T.contiguous() * 4.0


def test_sleep_cycle_clean_commit_inspect_forget_and_rollback(tmp_path: Path) -> None:
    vecs = _load_real_or_orthonormal(n_needed=24)
    anchors = vecs[:6]
    episodes = vecs[6:14]
    self_rep = vecs[14]

    state_dir = tmp_path / "sleep_state"
    store = HouseholdMemoryStore(state_dir=state_dir)
    for i in range(anchors.shape[0]):
        store.remember(f"anc-{i}", anchors[i], value=anchors[i], label=f"Anchor {i}", domain="anchors")
    pre_sleep_field = store.core.holographic.field.detach().clone()

    inbox = InboxStore(state_dir=state_dir, dim=PLATONIC_DIM_256)
    for i in range(episodes.shape[0]):
        inbox.append(
            episode_id=f"ep-{i}",
            key_vec=episodes[i],
            target_vec=episodes[i],
            source=ShockSource.VERIFIER_FAILURE.value,
            phase_variance=0.09,
            mean_lyapunov=-0.2,
            metadata={"label": f"Episode {i}", "domain": "real_qwen4"},
        )
    # Plant a WORKER_SELF_REPORT — must be unconditionally rejected.
    inbox.append(
        episode_id="bad-self-report",
        key_vec=self_rep,
        target_vec=self_rep,
        source=ShockSource.WORKER_SELF_REPORT.value,
        phase_variance=0.9,
    )

    # Run `solis sleep --once --state-dir <dir>` via CLI
    p_sleep = subprocess.run(
        [sys.executable, "-m", "localrsi.solis.identity", "sleep", "--once", "--state-dir", str(state_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    receipt = json.loads(p_sleep.stdout)
    assert receipt["committed"] is True
    assert receipt["rolled_back"] is False
    assert receipt["episodes_consolidated"] == episodes.shape[0]
    assert receipt["rejected_self_reports"] == 1
    assert receipt["step0_max_diff"] == 0.0
    assert receipt["anchor_retention"] >= 0.999
    assert receipt["forget_dry_run_rel_norm"] < 1e-5
    assert receipt["forget_dry_run_sibling_cos"] >= 0.99
    assert receipt["lean_spec_lock_ok"] is True
    assert receipt["regression_passed"] is True
    assert Path(receipt["changelog_md_path"]).is_file()
    assert Path(receipt["changelog_json_path"]).is_file()
    assert inbox.count() == 0

    commit_id = receipt["commit_id"]

    # `solis inspect` lists consolidated episodes
    p_ins = subprocess.run(
        [sys.executable, "-m", "localrsi.solis.identity", "inspect", "--state-dir", str(state_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    insp = json.loads(p_ins.stdout)
    assert insp["memory_count"] == anchors.shape[0] + episodes.shape[0]

    # Measure sibling vectors before forget
    reloaded = HouseholdMemoryStore(state_dir=state_dir)
    sib_keys = episodes[1:]
    sib_before = reloaded.auto_mitosis.read(sib_keys)

    # `solis forget ep-0` via CLI -> unnormalized rel norm < 1e-5, siblings >= 0.99
    p_fg = subprocess.run(
        [sys.executable, "-m", "localrsi.solis.identity", "forget", "--state-dir", str(state_dir), "ep-0"],
        capture_output=True,
        text=True,
        check=True,
    )
    fg = json.loads(p_fg.stdout)
    assert fg["target_rel_norm_after"] < 1e-5
    assert fg["dropped_to_baseline"] is True

    after_fg = HouseholdMemoryStore(state_dir=state_dir)
    sib_after = after_fg.auto_mitosis.read(sib_keys)
    sib_cos = F.cosine_similarity(
        torch.cat((sib_after.real, sib_after.imag), dim=-1),
        torch.cat((sib_before.real, sib_before.imag), dim=-1),
    )
    assert float(sib_cos.mean().item()) >= 0.99

    # `solis rollback <commit_id>` restores exact pre-sleep weights (0.0 max diff)
    subprocess.run(
        [sys.executable, "-m", "localrsi.solis.identity", "rollback", "--state-dir", str(state_dir), commit_id],
        capture_output=True,
        text=True,
        check=True,
    )
    after_rb = HouseholdMemoryStore(state_dir=state_dir)
    assert float((after_rb.core.holographic.field - pre_sleep_field).abs().max().item()) == 0.0
    assert after_rb.inspect()["memory_count"] == anchors.shape[0]


def test_sleep_cycle_adversarial_corruption_rolled_back_exact(tmp_path: Path) -> None:
    vecs = _load_real_or_orthonormal(n_needed=12)
    state_dir = tmp_path / "adv_sleep_state"
    store = HouseholdMemoryStore(state_dir=state_dir)
    for i in range(4):
        store.remember(f"anc-{i}", vecs[i], value=vecs[i], label=f"Anchor {i}", domain="anchors")
    pre_field = store.core.holographic.field.detach().clone()

    inbox = InboxStore(state_dir=state_dir, dim=PLATONIC_DIM_256)
    inbox.append(
        episode_id="adv-ep-0",
        key_vec=vecs[4],
        target_vec=vecs[4],
        source=ShockSource.VERIFIER_FAILURE.value,
        phase_variance=0.1,
    )

    def _corrupt(_am, s: HouseholdMemoryStore) -> None:
        with torch.no_grad():
            s.core.holographic.field[2, 0, 0] = complex(float("nan"), 0.0)

    receipt = SleepRunner(state_dir=state_dir).run_once(corrupt_hook=_corrupt)
    assert receipt.committed is False
    assert receipt.rolled_back is True
    assert receipt.failed_stage == "finite_check"
    assert receipt.rollback_exact_max_diff == 0.0
    assert Path(receipt.changelog_md_path).is_file()

    reloaded = HouseholdMemoryStore(state_dir=state_dir)
    assert float((reloaded.core.holographic.field - pre_field).abs().max().item()) == 0.0
    assert reloaded.inspect()["memory_count"] == 4
