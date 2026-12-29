"""Unit and GPU tests for single-process 1F1B pipeline-parallel QAD engine."""
from __future__ import annotations

import copy
import time
from typing import Any, Dict, List

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt

from srd_quark_plugin import (
    PipelineStageSpec,
    chunked_lm_head_kl_backward,
    run_1f1b_pipeline_step,
)
from srd_quark_plugin.numeric import sum64_rows


class _ToyBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2, bias=False)
        self.fc2 = nn.Linear(dim * 2, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(F.silu(self.fc1(self.norm(x))))


class _ToyLM(nn.Module):
    def __init__(self, num_layers: int = 8, dim: int = 32, vocab: int = 64) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.layers = nn.ModuleList([_ToyBlock(dim) for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab, bias=False)
        # Freeze embed and lm_head as in Pass 1 QAD
        self.embed.weight.requires_grad_(False)
        self.lm_head.weight.requires_grad_(False)


def _make_teacher_entries(
    ref_model: _ToyLM,
    seqs: List[torch.Tensor],
    top_k: int = 8,
) -> List[Dict[str, torch.Tensor]]:
    entries: List[Dict[str, torch.Tensor]] = []
    with torch.no_grad():
        for ids in seqs:
            h = ref_model.embed(ids.unsqueeze(0))
            for lay in ref_model.layers:
                h = lay(h)
            logits = ref_model.lm_head(ref_model.final_norm(h))[0]
            lp = F.log_softmax(logits.float(), dim=-1)
            top_lp, top_idx = torch.topk(lp, k=top_k, dim=-1)
            top_p = torch.exp(top_lp)
            tail_p = (1.0 - sum64_rows(top_p.to(dtype=torch.float64))).clamp_min(1e-7).to(dtype=torch.float32)
            tail_lp = torch.log(tail_p)
            entries.append({
                "ids": ids,
                "top_idx": top_idx.to(torch.int32).cpu(),
                "top_p": top_p.to(torch.float16).cpu(),
                "top_lp": top_lp.to(torch.float16).cpu(),
                "tail_p": tail_p.to(torch.float32).cpu(),
                "tail_lp": tail_lp.to(torch.float32).cpu(),
            })
    return entries


def _run_reference_sequential(
    model: _ToyLM,
    entries: List[Dict[str, torch.Tensor]],
    micro_bs: int,
    skip_first_pos: int = 2,
) -> float:
    M = len(entries) // micro_bs
    total_loss = 0.0
    for mb in range(M):
        sub = entries[mb * micro_bs : (mb + 1) * micro_bs]
        ids_b = torch.stack([e["ids"] for e in sub], dim=0)
        h = model.embed(ids_b).detach().requires_grad_(True)
        for lay in model.layers:
            h = ckpt.checkpoint(lay, h, use_reentrant=False)
        losses = []
        for bi, e in enumerate(sub):
            logits = model.lm_head(model.final_norm(h[bi : bi + 1]))[0]
            lp_s = F.log_softmax(logits[skip_first_pos:].float(), dim=-1)
            t_idx = e["top_idx"][skip_first_pos:].long()
            t_lp = e["top_lp"][skip_first_pos:].float()
            t_p = torch.exp(t_lp)
            tail_p = (1.0 - sum64_rows(t_p.to(dtype=torch.float64))).clamp_min(0.0).to(dtype=torch.float32)
            pos_tail = tail_p > 1e-7
            tail_lp = torch.log(tail_p.clamp_min(1e-7))
            lp_s_top = lp_s.gather(-1, t_idx)
            p_s_top_sum = torch.exp(lp_s_top).sum(dim=-1).clamp(max=1.0 - 1e-6)
            lp_s_tail = torch.log1p(-p_s_top_sum)
            tail_kl = torch.where(pos_tail, tail_p * (tail_lp - lp_s_tail), torch.zeros_like(tail_p))
            kl_tok = (t_p * (t_lp - lp_s_top)).sum(dim=-1) + tail_kl
            losses.append(kl_tok.mean())
        loss = torch.stack(losses).mean() / float(M)
        loss.backward()
        total_loss += float(loss.item())
    return total_loss


@pytest.mark.parametrize("num_microbatches", [2, 4, 8])
def test_1f1b_pipeline_exact_gradient_parity_cpu(num_microbatches: int) -> None:
    """Verify 4-stage 1F1B + chunked LM-head backward matches sequential grads for M<P, M==P, M>P."""
    torch.manual_seed(2026)
    teacher_model = _ToyLM(num_layers=8, dim=32, vocab=64)
    student_seq = copy.deepcopy(teacher_model)
    with torch.no_grad():
        for p in student_seq.parameters():
            if p.requires_grad:
                p.add_(torch.randn_like(p) * 0.05)
    student_1f1b = copy.deepcopy(student_seq)

    micro_bs = 2
    seq_len = 16
    seqs = [torch.randint(0, 64, (seq_len,)) for _ in range(num_microbatches * micro_bs)]
    entries = _make_teacher_entries(teacher_model, seqs, top_k=8)

    ref_loss = _run_reference_sequential(student_seq, entries, micro_bs=micro_bs, skip_first_pos=2)

    # Partition 8 layers into 4 stages (2 layers each)
    stage_ranges = [(0, 2), (2, 4), (4, 6), (6, 8)]
    microbatches = [entries[i * micro_bs : (i + 1) * micro_bs] for i in range(num_microbatches)]

    def _make_stage(s: int, l0: int, l1: int) -> PipelineStageSpec:
        def _fwd(x_in: Any, _mb: int) -> torch.Tensor:
            if s == 0:
                ids_b = torch.stack([e["ids"] for e in x_in], dim=0)
                h = student_1f1b.embed(ids_b).detach().requires_grad_(True)
            else:
                h = x_in
            for idx in range(l0, l1):
                lay = student_1f1b.layers[idx]
                h = ckpt.checkpoint(lay, h, use_reentrant=False)
            return h

        return PipelineStageSpec(device=torch.device("cpu"), forward_fn=_fwd)

    stages = [_make_stage(s, l0, l1) for s, (l0, l1) in enumerate(stage_ranges)]

    def _loss_bwd(h_out: torch.Tensor, mb_idx: int) -> float:
        return chunked_lm_head_kl_backward(
            h_out,
            lambda hc: student_1f1b.lm_head(student_1f1b.final_norm(hc)),
            microbatches[mb_idx],
            grad_scale=1.0 / float(num_microbatches),
            skip_first_pos=2,
            token_chunk_size=5,  # intentionally non-divisor of seq_len - 2 = 14
        )

    pipe_loss = run_1f1b_pipeline_step(stages, microbatches, _loss_bwd)
    assert abs(pipe_loss - ref_loss) < 1e-5, f"Loss mismatch: pipe={pipe_loss} vs ref={ref_loss}"

    for (n1, p1), (n2, p2) in zip(student_seq.named_parameters(), student_1f1b.named_parameters()):
        assert n1 == n2
        if not p1.requires_grad:
            assert p2.grad is None
            continue
        assert p1.grad is not None and p2.grad is not None
        diff = float((p1.grad - p2.grad).abs().max().item())
        scale = max(float(p1.grad.abs().max().item()), 1e-6)
        assert diff / scale < 1e-5, f"Grad mismatch on {n1}: max_diff={diff}, scale={scale}"


def test_1f1b_pipeline_aborts_cleanly_on_exception() -> None:
    """Ensure a stage exception aborts all worker threads cleanly without hanging."""
    def _ok_fwd(x: Any, _mb: int) -> torch.Tensor:
        if isinstance(x, torch.Tensor):
            return x * 2.0
        return torch.ones((2, 4), requires_grad=True)

    def _boom_fwd(x: torch.Tensor, mb: int) -> torch.Tensor:
        if mb == 1:
            raise RuntimeError("injected stage boom")
        return x * 2.0

    stages = [
        PipelineStageSpec(device=torch.device("cpu"), forward_fn=_ok_fwd),
        PipelineStageSpec(device=torch.device("cpu"), forward_fn=_boom_fwd),
        PipelineStageSpec(device=torch.device("cpu"), forward_fn=_ok_fwd),
    ]

    def _loss(h: torch.Tensor, _mb: int) -> float:
        loss = h.sum()
        loss.backward()
        return float(loss.item())

    t0 = time.perf_counter()
    with pytest.raises(RuntimeError, match="injected stage boom"):
        run_1f1b_pipeline_step(stages, [0, 1, 2, 3], _loss)
    assert time.perf_counter() - t0 < 3.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="ROCm/CUDA GPU required")
def test_1f1b_pipeline_gpu_parity() -> None:
    """Verify GPU stream-parallel 1F1B matches CPU sequential grads (uses 1..4 visible GPUs)."""
    n_devs = min(torch.cuda.device_count(), 4)
    devs = [torch.device(f"cuda:{i % n_devs}") for i in range(4)]

    torch.manual_seed(777)
    teacher_model = _ToyLM(num_layers=8, dim=32, vocab=64)
    student_seq = copy.deepcopy(teacher_model)
    with torch.no_grad():
        for p in student_seq.parameters():
            if p.requires_grad:
                p.add_(torch.randn_like(p) * 0.05)
    student_gpu = copy.deepcopy(student_seq)

    micro_bs = 4
    num_mb = 4
    seqs = [torch.randint(0, 64, (16,)) for _ in range(num_mb * micro_bs)]
    entries = _make_teacher_entries(teacher_model, seqs, top_k=8)
    ref_loss = _run_reference_sequential(student_seq, entries, micro_bs=micro_bs, skip_first_pos=2)

    stage_ranges = [(0, 2), (2, 4), (4, 6), (6, 8)]
    student_gpu.embed.to(devs[0])
    for s, (l0, l1) in enumerate(stage_ranges):
        for idx in range(l0, l1):
            student_gpu.layers[idx].to(devs[s])
    student_gpu.final_norm.to(devs[-1])
    student_gpu.lm_head.to(devs[-1])

    microbatches = [entries[i * micro_bs : (i + 1) * micro_bs] for i in range(num_mb)]

    def _make_stage(s: int, l0: int, l1: int) -> PipelineStageSpec:
        dev = devs[s]

        def _fwd(x_in: Any, _mb: int) -> torch.Tensor:
            if s == 0:
                ids_b = torch.stack([e["ids"] for e in x_in], dim=0).to(dev)
                h = student_gpu.embed(ids_b).detach().requires_grad_(True)
            else:
                h = x_in
            for idx in range(l0, l1):
                lay = student_gpu.layers[idx]
                h = ckpt.checkpoint(lay, h, use_reentrant=False)
            return h

        return PipelineStageSpec(device=dev, forward_fn=_fwd)

    stages = [_make_stage(s, l0, l1) for s, (l0, l1) in enumerate(stage_ranges)]

    def _loss_bwd(h_out: torch.Tensor, mb_idx: int) -> float:
        return chunked_lm_head_kl_backward(
            h_out,
            lambda hc: student_gpu.lm_head(student_gpu.final_norm(hc)),
            microbatches[mb_idx],
            grad_scale=1.0 / float(num_mb),
            skip_first_pos=2,
            token_chunk_size=7,
        )

    pipe_loss = run_1f1b_pipeline_step(stages, microbatches, _loss_bwd, stage_via_cpu=True)
    assert abs(pipe_loss - ref_loss) < 1e-4, f"GPU loss mismatch: {pipe_loss} vs {ref_loss}"

    for (n1, p1), (n2, p2) in zip(student_seq.named_parameters(), student_gpu.named_parameters()):
        if not p1.requires_grad:
            continue
        assert p1.grad is not None and p2.grad is not None
        diff = float((p1.grad - p2.grad.cpu()).abs().max().item())
        scale = max(float(p1.grad.abs().max().item()), 1e-6)
        assert diff / scale < 1e-4, f"GPU grad mismatch on {n1}: max_diff={diff}, scale={scale}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="ROCm/CUDA GPU required")
def test_ordered_sum_hip_non_default_stream_no_race() -> None:
    """Regression: ordered_sum_hip must execute on PyTorch's current non-default HIP stream."""
    import threading
    from srd_quark_plugin import ordered_sum_cpu, ordered_sum_hip

    dev = torch.device(f"cuda:{torch.cuda.device_count() - 1}")
    assert ordered_sum_hip.is_available(dev), f"ordered_sum_hip unavailable: {ordered_sum_hip.status()}"

    torch.manual_seed(2026)
    src_cpu = torch.randn((512, 64), dtype=torch.float32)
    ref_rows = ordered_sum_cpu.ordered_sum_rows(src_cpu.to(torch.float64))
    ref_tot = ordered_sum_cpu.ordered_sum(src_cpu.to(torch.float64))

    errs: List[BaseException] = []

    def _worker() -> None:
        try:
            torch.cuda.set_device(dev)
            s = torch.cuda.Stream(device=dev)
            a = torch.randn((2048, 2048), device=dev, dtype=torch.bfloat16)
            b = torch.randn((2048, 2048), device=dev, dtype=torch.bfloat16)
            for _ in range(15):
                with torch.cuda.stream(s):
                    _ = a @ b
                    x_gpu = src_cpu.to(device=dev, dtype=torch.float64)
                    out_rows = ordered_sum_hip.ordered_sum_rows64(x_gpu, device=dev)
                    out_tot = ordered_sum_hip.ordered_sum64(x_gpu, device=dev)
                s.synchronize()
                assert torch.equal(out_rows.cpu(), ref_rows), "Non-default stream row sum race detected"
                assert float(out_tot.item()) == ref_tot, "Non-default stream total sum race detected"
        except BaseException as exc:
            errs.append(exc)

    th = threading.Thread(target=_worker)
    th.start()
    th.join()
    if errs:
        raise errs[0]
