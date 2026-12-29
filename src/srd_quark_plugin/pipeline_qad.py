"""Single-process multi-GPU 1F1B pipeline-parallel engine for QAD / fine-tuning.

Runs ``P`` sequential pipeline stages (one per GPU) concurrently across ``P``
dedicated worker threads and per-GPU streams using the 1F1B (One-Forward-One-Backward)
schedule:
  * Peak in-flight microbatches on stage ``s`` is bounded to ``min(P - s, M)``
    (in particular, the final LM-head stage ``s = P - 1`` always holds at most
    1 microbatch in flight).
  * Stage boundaries detach hidden activations and pass activations / gradients
    through pinned host buffers after stage-local stream synchronization, avoiding
    ROCm concurrent cross-GPU P2P/BLAS races while keeping all ``P`` GPUs busy.
  * Mathematically identical accumulated gradients to sequential execution over
    all ``M`` microbatches.
"""
from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .numeric import sum64, sum64_rows

__all__ = [
    "PipelineStageSpec",
    "chunked_lm_head_kl_backward",
    "run_1f1b_pipeline_step",
]


@dataclass(frozen=True)
class PipelineStageSpec:
    """Description of one pipeline stage resident on ``device``."""

    device: torch.device
    forward_fn: Callable[[Any, int], torch.Tensor]
    """Run forward for ``(stage_input, mb_idx)`` on ``device`` and return output tensor.

    For stage 0, ``stage_input`` is the user-supplied microbatch input from ``microbatches[mb_idx]``.
    For stages ``s > 0``, ``stage_input`` is the boundary activation tensor on ``device``
    with ``requires_grad=True`` (leaf of this stage's local autograd graph).
    """


def _to_pinned_cpu(t: torch.Tensor) -> torch.Tensor:
    t_det = t.detach()
    if t_det.device.type == "cpu":
        return t_det.contiguous()
    # Explicit pinned copy after stage stream sync avoids concurrent cross-GPU P2P contention.
    dst = torch.empty(t_det.shape, dtype=t_det.dtype, device="cpu", pin_memory=torch.cuda.is_available())
    dst.copy_(t_det, non_blocking=False)
    return dst


def _from_cpu_to_device(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    if device.type == "cpu":
        return t
    return t.to(device=device, non_blocking=True)


def _put_with_abort(
    q: "queue.Queue[Any]",
    item: Any,
    abort_event: threading.Event,
    poll_s: float = 0.05,
) -> bool:
    while not abort_event.is_set():
        try:
            q.put(item, timeout=poll_s)
            return True
        except queue.Full:
            continue
    return False


def _get_with_abort(
    q: "queue.Queue[Any]",
    abort_event: threading.Event,
    poll_s: float = 0.05,
) -> Tuple[bool, Any]:
    while not abort_event.is_set():
        try:
            return True, q.get(timeout=poll_s)
        except queue.Empty:
            continue
    return False, None


def run_1f1b_pipeline_step(
    stages: Sequence[PipelineStageSpec],
    microbatches: Sequence[Any],
    loss_and_backward_fn: Callable[[torch.Tensor, int], float],
    *,
    stage_via_cpu: bool = True,
) -> float:
    """Execute one optimizer microbatch-accumulation step with 1F1B across ``stages``.

    Parameters
    ----------
    stages:
        Ordered list of ``P`` pipeline stages (stage ``0`` .. ``P - 1``).
    microbatches:
        Sequence of ``M`` microbatch payloads fed to stage ``0``'s ``forward_fn``.
    loss_and_backward_fn:
        Called on the final stage ``P - 1`` (on ``stages[-1].device``) with
        ``(final_stage_output, mb_idx)``. Must run backward through
        ``final_stage_output`` (which populates ``h_in_leaf.grad`` for stage
        ``P - 1`` and accumulates parameter gradients in stage ``P - 1``) and
        return the scalar float loss contribution (already scaled by ``1 / M``
        if mean reduction is desired).
    stage_via_cpu:
        When ``True`` (default, safest on ROCm/HIP), cross-GPU activations and
        gradients are staged through pinned host RAM after synchronizing the
        sender stream, preventing concurrent cross-GPU P2P/BLAS races.

    Returns
    -------
    float
        Sum of scalar loss values returned by ``loss_and_backward_fn`` across
        all ``M`` microbatches.
    """
    P = len(stages)
    M = len(microbatches)
    if P == 0 or M == 0:
        return 0.0

    # Fast path for single-stage (P == 1): no threading or inter-stage queues needed.
    if P == 1:
        st0 = stages[0]
        total_loss = 0.0
        for mb in range(M):
            out = st0.forward_fn(microbatches[mb], mb)
            total_loss += float(loss_and_backward_fn(out, mb))
            del out
        return total_loss

    # Queues connecting adjacent stages:
    #   fwd_queues[s]: stage s -> stage s+1  (items: (mb_idx, tensor_cpu_or_gpu))
    #   bwd_queues[s]: stage s+1 -> stage s  (items: (mb_idx, grad_cpu_or_gpu))
    fwd_queues: List["queue.Queue[Tuple[int, torch.Tensor]]"] = [
        queue.Queue(maxsize=max(2, P + 1)) for _ in range(P - 1)
    ]
    bwd_queues: List["queue.Queue[Tuple[int, torch.Tensor]]"] = [
        queue.Queue(maxsize=max(2, P + 1)) for _ in range(P - 1)
    ]

    abort_event = threading.Event()
    errors: List[BaseException] = []
    err_lock = threading.Lock()
    loss_parts: List[float] = [0.0] * M

    def _record_error(exc: BaseException) -> None:
        with err_lock:
            errors.append(exc)
        abort_event.set()

    def _transfer_out(t: torch.Tensor, src_stream: Optional[torch.cuda.Stream], dst_dev: torch.device) -> torch.Tensor:
        if src_stream is not None:
            src_stream.synchronize()
        if stage_via_cpu or t.device.type == "cpu" or dst_dev.type == "cpu":
            return _to_pinned_cpu(t)
        return t.detach().to(device=dst_dev)

    def _stage_worker(s: int) -> None:
        spec = stages[s]
        dev = spec.device
        is_cuda = dev.type == "cuda"
        stream: Optional[torch.cuda.Stream] = None

        try:
            if is_cuda:
                torch.cuda.set_device(dev)
                stream = torch.cuda.Stream(device=dev)

            # In-flight FIFO for stage s: list of (mb_idx, h_in_leaf_or_None, h_out)
            inflight: List[Tuple[int, Optional[torch.Tensor], torch.Tensor]] = []

            def _run_fwd(mb_idx: int) -> bool:
                if s == 0:
                    inp_arg = microbatches[mb_idx]
                    h_in_leaf: Optional[torch.Tensor] = None
                else:
                    ok, item = _get_with_abort(fwd_queues[s - 1], abort_event)
                    if not ok:
                        return False
                    recv_mb, recv_t = item
                    assert recv_mb == mb_idx, f"Stage {s} fwd order mismatch: expected {mb_idx}, got {recv_mb}"
                    if is_cuda and stream is not None:
                        with torch.cuda.stream(stream):
                            h_in_leaf = _from_cpu_to_device(recv_t, dev).detach().requires_grad_(True)
                    else:
                        h_in_leaf = recv_t.detach().to(device=dev).requires_grad_(True)
                    del recv_t
                    inp_arg = h_in_leaf

                if is_cuda and stream is not None:
                    with torch.cuda.stream(stream):
                        h_out = spec.forward_fn(inp_arg, mb_idx)
                else:
                    h_out = spec.forward_fn(inp_arg, mb_idx)

                if s < P - 1:
                    inflight.append((mb_idx, h_in_leaf, h_out))
                    out_payload = _transfer_out(h_out, stream, stages[s + 1].device)
                    if not _put_with_abort(fwd_queues[s], (mb_idx, out_payload), abort_event):
                        return False
                else:
                    # Final stage: immediately run loss + backward, then send grad_in upstream!
                    if is_cuda and stream is not None:
                        with torch.cuda.stream(stream):
                            loss_val = float(loss_and_backward_fn(h_out, mb_idx))
                    else:
                        loss_val = float(loss_and_backward_fn(h_out, mb_idx))
                    loss_parts[mb_idx] = loss_val
                    assert h_in_leaf is not None and h_in_leaf.grad is not None, (
                        f"Final stage {s} backward did not populate input activation grad for mb={mb_idx}"
                    )
                    grad_payload = _transfer_out(h_in_leaf.grad, stream, stages[s - 1].device)
                    del h_out, h_in_leaf
                    if not _put_with_abort(bwd_queues[s - 1], (mb_idx, grad_payload), abort_event):
                        return False
                return True

            def _run_bwd() -> bool:
                # Only called for stages s < P - 1
                ok, item = _get_with_abort(bwd_queues[s], abort_event)
                if not ok:
                    return False
                recv_mb, recv_grad = item
                mb_idx, h_in_leaf, h_out = inflight.pop(0)
                assert recv_mb == mb_idx, f"Stage {s} bwd order mismatch: expected {mb_idx}, got {recv_mb}"

                if is_cuda and stream is not None:
                    with torch.cuda.stream(stream):
                        grad_out = _from_cpu_to_device(recv_grad, dev)
                        torch.autograd.backward(h_out, grad_tensors=grad_out)
                else:
                    grad_out = recv_grad.to(device=dev)
                    torch.autograd.backward(h_out, grad_tensors=grad_out)
                del recv_grad, grad_out, h_out

                if s > 0:
                    assert h_in_leaf is not None and h_in_leaf.grad is not None, (
                        f"Stage {s} backward did not populate input activation grad for mb={mb_idx}"
                    )
                    grad_payload = _transfer_out(h_in_leaf.grad, stream, stages[s - 1].device)
                    del h_in_leaf
                    if not _put_with_abort(bwd_queues[s - 1], (mb_idx, grad_payload), abort_event):
                        return False
                else:
                    del h_in_leaf
                return True

            # 1F1B schedule:
            #   Warmup:   min(P - 1 - s, M) forwards
            #   Steady:   remaining (M - warmup_n) pairs of (1F, 1B) [or 1F+B on final stage]
            #   Cooldown: remaining warmup_n backwards (for s < P - 1)
            warmup_n = min(P - 1 - s, M)
            f_idx = 0
            for _ in range(warmup_n):
                if not _run_fwd(f_idx):
                    return
                f_idx += 1

            while f_idx < M:
                if not _run_fwd(f_idx):
                    return
                f_idx += 1
                if s < P - 1:
                    if not _run_bwd():
                        return

            if s < P - 1:
                while inflight:
                    if not _run_bwd():
                        return

            if is_cuda and stream is not None:
                stream.synchronize()
        except BaseException as exc:
            _record_error(exc)

    # Synchronize all participating devices before launching worker streams so parameter
    # updates from the previous optimizer step on default streams are visible.
    seen_devs: set[int] = set()
    for spec in stages:
        if spec.device.type == "cuda":
            idx = spec.device.index if spec.device.index is not None else torch.cuda.current_device()
            if idx not in seen_devs:
                torch.cuda.synchronize(spec.device)
                seen_devs.add(idx)

    threads = [
        threading.Thread(target=_stage_worker, args=(s,), name=f"qad-1f1b-s{s}", daemon=True)
        for s in range(P)
    ]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    if errors:
        raise errors[0]

    # Ensure gradients produced on worker streams are visible on default streams for optimizer.step().
    for idx in seen_devs:
        torch.cuda.synchronize(torch.device(f"cuda:{idx}"))

    return float(sum64(loss_parts))


def chunked_lm_head_kl_backward(
    hidden_b: torch.Tensor,
    lm_head_fn: Callable[[torch.Tensor], torch.Tensor],
    t_entries: Sequence[Any],
    *,
    grad_scale: float = 1.0,
    skip_first_pos: int = 4,
    token_chunk_size: int = 512,
) -> float:
    """Memory-bounded chunked LM-head forward-KL backward for arbitrary ``micro_bs``.

    Computes the exact 65-way top-k + tail KL loss across ``[B, T, V]`` by
    chunking along ``(batch, token)`` slices of size ``token_chunk_size``,
    running backward per chunk so peak FP32 logit VRAM stays O(``token_chunk_size * V``)
    regardless of ``micro_bs`` (e.g. ``micro_bs = 4`` or ``8``).

    Populates gradients on both ``hidden_b`` (via a single ``hidden_b.backward(grad)``)
    and any trainable parameters inside ``lm_head_fn`` (e.g. final RMSNorm).

    Returns the scalar loss contribution scaled by ``grad_scale`` (matching
    ``(loss_mean * grad_scale).backward()``).
    """
    dev = hidden_b.device
    B = int(hidden_b.shape[0])
    T = int(hidden_b.shape[1])
    valid_len = T - int(skip_first_pos)
    if B == 0 or valid_len <= 0:
        return 0.0

    # Detach hidden_b into a leaf to accumulate dL/d(hidden_b) chunk-by-chunk,
    # then propagate once into hidden_b's upstream autograd graph.
    hidden_leaf = hidden_b.detach().requires_grad_(True)
    total_loss_val = 0.0
    denom = float(B * valid_len)

    for bi in range(B):
        t_entry = t_entries[bi]
        t_idx_all = t_entry["top_idx"]
        t_lp_all = t_entry["top_lp"]

        for t0 in range(int(skip_first_pos), T, int(token_chunk_size)):
            t1 = min(T, t0 + int(token_chunk_size))
            h_chunk = hidden_leaf[bi : bi + 1, t0:t1, :]  # [1, C, H]
            logits = lm_head_fn(h_chunk)[0]               # [C, V]
            lp_s = torch.nn.functional.log_softmax(logits.float(), dim=-1)

            t_idx = t_idx_all[t0:t1].to(device=dev, dtype=torch.long)
            if t_lp_all.device.type == "cpu":
                # Compute ordered FP64 tail_p on CPU before H2D copy to avoid GPU stream sync stalls.
                t_lp_cpu = t_lp_all[t0:t1].to(dtype=torch.float32)
                t_p_cpu = torch.exp(t_lp_cpu)
                tail_p_cpu = (
                    (1.0 - sum64_rows(t_p_cpu.to(dtype=torch.float64)))
                    .clamp_min(0.0)
                    .to(dtype=torch.float32)
                )
                t_lp = t_lp_cpu.to(device=dev)
                t_p = t_p_cpu.to(device=dev)
                tail_p = tail_p_cpu.to(device=dev)
            else:
                t_lp = t_lp_all[t0:t1].to(device=dev, dtype=torch.float32)
                t_p = torch.exp(t_lp)
                tail_p = (
                    (1.0 - sum64_rows(t_p.to(dtype=torch.float64)))
                    .clamp_min(0.0)
                    .to(device=dev, dtype=torch.float32)
                )
            pos_tail = tail_p > 1e-7
            tail_lp = torch.log(tail_p.clamp_min(1e-7))

            lp_s_top = lp_s.gather(-1, t_idx)
            p_s_top_sum = torch.exp(lp_s_top).sum(dim=-1).clamp(max=1.0 - 1e-6)
            lp_s_tail = torch.log1p(-p_s_top_sum)
            tail_kl = torch.where(pos_tail, tail_p * (tail_lp - lp_s_tail), torch.zeros_like(tail_p))
            kl_tok = (t_p * (t_lp - lp_s_top)).sum(dim=-1) + tail_kl

            chunk_loss = (kl_tok.sum() / denom) * float(grad_scale)
            total_loss_val += float(chunk_loss.detach().item())
            chunk_loss.backward()
            del logits, lp_s, lp_s_top, p_s_top_sum, lp_s_tail, kl_tok, chunk_loss

    assert hidden_leaf.grad is not None
    torch.autograd.backward(hidden_b, grad_tensors=hidden_leaf.grad.detach())
    return total_loss_val
