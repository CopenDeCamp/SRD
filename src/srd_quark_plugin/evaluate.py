"""Model-level teacher-forced evaluation and scalar reference metrics.

All floating-point reductions strictly use ordered FP64 ``sum64`` /
``sum64_rows`` (never ``Tensor.sum()`` or batched ``cumsum``):

* ``KL(teacher || student)`` over the full vocabulary, ``sum_v p_t (log p_t - log p_s)``;
* Top1 agreement, ties resolved by the smallest token ID;
* teacher Top1 inside student's Top5 / Top-k, same ``(-value, id)`` tie order;
* PPL from student's NLL on observed next token;
* NMSE on raw logits, ``||T - S||^2 / ||T||^2``.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence

import torch

from .numeric import dot64, f64, require, sum64, sum64_rows

__all__ = [
    "TAIL_POSITIONS",
    "aggregate",
    "compare",
    "evaluate_model",
    "logits_metrics",
    "logsoftmax64",
    "nmse",
]

#: Report both full valid positions and the last 1024 positions separately.
TAIL_POSITIONS = 1024


def logsoftmax64(z: torch.Tensor) -> torch.Tensor:
    """Ordered FP64 log-softmax over a 1D logit vector."""
    z = f64(z).reshape(-1)
    require(int(z.numel()) > 0, "logit shape")
    v = z - float(torch.max(z))
    return v - math.log(sum64(torch.exp(v)))


def logits_metrics(
    teacher: torch.Tensor,
    student: torch.Tensor,
    target_ids: Sequence[int],
    valid_mask: Sequence[bool],
    topk: int,
    margin_edges: Sequence[float],
) -> Dict[str, object]:
    """Exact scalar FP64 reference implementation of teacher-forced logit metrics."""
    t, s = f64(teacher), f64(student)
    ids = torch.as_tensor(list(target_ids))
    mask = [bool(x) for x in valid_mask]
    require(t.ndim == 2 and tuple(s.shape) == tuple(t.shape), "metric shapes")
    require(len(ids) == len(mask) == int(t.shape[0]), "metric shapes")
    require(not ids.is_floating_point() and int(t.shape[1]) >= 2, "target IDs/topk")
    require(1 <= int(topk) <= int(t.shape[1]), "target IDs/topk")
    edges = tuple(float(x) for x in margin_edges)
    require(
        len(edges) >= 2
        and edges[0] == 0.0
        and edges[-1] == math.inf
        and all(a < b for a, b in zip(edges, edges[1:])),
        "margin edges",
    )
    kls, hits, khits, tnll, snll = [], [], [], [], []
    buckets: list = [[] for _ in edges[:-1]]
    for i in range(int(t.shape[0])):
        if not mask[i]:
            continue
        j = int(ids[i])
        require(0 <= j < int(t.shape[1]), "target token ID")
        lt, ls = logsoftmax64(t[i]), logsoftmax64(s[i])
        kls.append(sum64(torch.exp(lt) * (lt - ls)))
        order_t = sorted(range(int(lt.numel())), key=lambda c: (-float(t[i, c]), c))
        order_s = sorted(range(int(ls.numel())), key=lambda c: (-float(s[i, c]), c))
        hit = int(order_t[0] == order_s[0])
        hits.append(hit)
        khits.append(int(order_t[0] in order_s[: int(topk)]))
        margin = float(t[i, order_t[0]] - t[i, order_t[1]])
        for b, (lo, hi) in enumerate(zip(edges, edges[1:])):
            if lo <= margin < hi:
                buckets[b].append(hit)
                break
        tnll.append(-float(lt[j]))
        snll.append(-float(ls[j]))
    n = len(hits)
    require(n > 0, "empty evaluation mask")
    mt, ms = sum64(torch.tensor(tnll, dtype=torch.float64)) / n, sum64(torch.tensor(snll, dtype=torch.float64)) / n
    return {
        "count": n,
        "mean_kld_teacher_student": sum64(torch.tensor(kls, dtype=torch.float64)) / n,
        "top1": sum64(torch.tensor(hits, dtype=torch.float64)) / n,
        "teacher_top1_in_student_topk": sum64(torch.tensor(khits, dtype=torch.float64)) / n,
        "ppl_teacher": math.exp(mt),
        "ppl_student": math.exp(ms),
        "ppl_relative_change": math.expm1(ms - mt),
        "margin_buckets": [
            (
                edges[b],
                edges[b + 1],
                len(h),
                (sum64(torch.tensor(h, dtype=torch.float64)) / len(h) if h else None),
            )
            for b, h in enumerate(buckets)
        ],
    }


def nmse(t: torch.Tensor, y: torch.Tensor) -> float:
    """Ordered FP64 NMSE with explicit zero-denominator guard."""
    t, y = f64(t), f64(y)
    require(tuple(t.shape) == tuple(y.shape), "NMSE shape")
    denom = dot64(t, t)
    require(denom > 0.0, "NMSE zero denominator: report undefined")
    e = t - y
    return dot64(e, e) / denom


def _argmax_first(x: torch.Tensor) -> torch.Tensor:
    """Argmax with ties resolved by the smallest index (row-chunked to bound RAM)."""
    if x.ndim <= 1:
        max_value = x.max(dim=-1, keepdim=True).values
        ids = torch.arange(x.shape[-1], device=x.device)
        return torch.where(x == max_value, ids, x.shape[-1]).min(dim=-1).values
    rows = int(x.shape[0])
    out = torch.empty(rows, dtype=torch.long, device=x.device)
    ids = torch.arange(x.shape[-1], device=x.device)
    step = 256
    for start in range(0, rows, step):
        stop = min(start + step, rows)
        block = x[start:stop]
        max_value = block.max(dim=-1, keepdim=True).values
        out[start:stop] = torch.where(block == max_value, ids.unsqueeze(0), block.shape[-1]).min(dim=-1).values
    return out


def _in_topk(student_logits: torch.Tensor, teacher_top1: torch.Tensor, k: int) -> torch.Tensor:
    """``teacher_top1`` inside student's top-k under ``(-value, id)`` tie order."""
    rows = student_logits.shape[0]
    out = torch.zeros(rows, dtype=torch.bool, device=student_logits.device)
    ids = torch.arange(student_logits.shape[-1], device=student_logits.device)
    step = 256
    for start in range(0, rows, step):
        stop = min(start + step, rows)
        block = student_logits[start:stop]
        target = teacher_top1[start:stop]
        target_value = block.gather(1, target.unsqueeze(1))
        # Exact integer count sums (order-independent).
        greater = (block > target_value).sum(dim=-1)
        equal_smaller = ((block == target_value) & (ids.unsqueeze(0) < target.unsqueeze(1))).sum(dim=-1)
        out[start:stop] = (greater + equal_smaller) < k
    return out


def _sums(
    teacher_logprobs: torch.Tensor,
    student_logits: torch.Tensor,
    labels: torch.Tensor,
    teacher_logits: Optional[torch.Tensor],
) -> Dict[str, float]:
    """Accumulate metric numerators for one position range using ordered FP64 sums."""
    require(teacher_logprobs.shape == student_logits.shape, "logit shape mismatch")
    require(labels.shape == (teacher_logprobs.shape[0],), "label shape mismatch")
    rows = int(teacher_logprobs.shape[0])
    if rows == 0:
        return {
            "tokens": 0.0,
            "kld_sum": 0.0,
            "top1_hits": 0.0,
            "top5_hits": 0.0,
            "nll_sum": 0.0,
            "nmse_num": 0.0,
            "nmse_den": 0.0,
        }
    dtype = torch.promote_types(teacher_logprobs.dtype, student_logits.dtype)
    step = 256
    kld_rows_parts: List[torch.Tensor] = []
    nll_parts: List[torch.Tensor] = []
    top1_hits_int = 0
    top5_hits_int = 0

    for start in range(0, rows, step):
        stop = min(start + step, rows)
        t_lp_c = teacher_logprobs[start:stop].to(dtype)
        s_logits_c = student_logits[start:stop]
        s_lp_c = torch.log_softmax(s_logits_c.to(dtype), dim=-1)
        p_t_c = torch.exp(t_lp_c)
        # Strictly ordered ascending FP64 sum over vocabulary via sum64_rows (0-ULP identical to unchunked).
        kld_rows_parts.append(
            sum64_rows(p_t_c.to(torch.float64) * (t_lp_c.to(torch.float64) - s_lp_c.to(torch.float64)))
        )
        t_top1_c = _argmax_first(t_lp_c)
        s_top1_c = _argmax_first(s_logits_c)
        top1_hits_int += int((t_top1_c == s_top1_c).to(torch.int64).sum().item())
        top5_hits_int += int(_in_topk(s_logits_c, t_top1_c, 5).to(torch.int64).sum().item())
        nll_parts.append(-s_lp_c.gather(1, labels[start:stop].unsqueeze(1)).squeeze(1))

    kld = torch.cat(kld_rows_parts, dim=0)
    nll = torch.cat(nll_parts, dim=0)
    top1_hits = float(top1_hits_int)
    top5_hits = float(top5_hits_int)
    nmse_num = 0.0
    nmse_den = 0.0
    if teacher_logits is not None:
        ndtype = torch.promote_types(teacher_logits.dtype, student_logits.dtype)
        nmse_num_parts: List[torch.Tensor] = []
        nmse_den_parts: List[torch.Tensor] = []
        for start in range(0, rows, step):
            stop = min(start + step, rows)
            t_c = teacher_logits[start:stop].to(ndtype)
            s_c = student_logits[start:stop].to(ndtype)
            nmse_num_parts.append(sum64_rows(((t_c - s_c) ** 2).to(torch.float64)))
            nmse_den_parts.append(sum64_rows((t_c ** 2).to(torch.float64)))
        nmse_num = sum64(torch.cat(nmse_num_parts, dim=0))
        nmse_den = sum64(torch.cat(nmse_den_parts, dim=0))
    return {
        "tokens": float(rows),
        "kld_sum": sum64(kld),
        "top1_hits": top1_hits,
        "top5_hits": top5_hits,
        "nll_sum": sum64(nll),
        "nmse_num": nmse_num,
        "nmse_den": nmse_den,
    }


def _add(acc: Dict[str, float], part: Dict[str, float]) -> None:
    for key, value in part.items():
        acc[key] = acc.get(key, 0.0) + value


def _finish(acc: Dict[str, float]) -> Dict[str, object]:
    tokens = int(acc["tokens"])
    if tokens <= 0:
        return {"tokens": 0}
    out: Dict[str, object] = {
        "tokens": tokens,
        "mean_kld_teacher_student": acc["kld_sum"] / tokens,
        "top1": acc["top1_hits"] / tokens,
        "teacher_top1_in_student_top5": acc["top5_hits"] / tokens,
        "ppl_student": float(math.exp(acc["nll_sum"] / tokens)),
        "_kld_sum": acc["kld_sum"],
        "_top1_hits": acc["top1_hits"],
        "_top5_hits": acc["top5_hits"],
        "_nll_sum": acc["nll_sum"],
    }
    if acc["nmse_den"] > 0.0:
        out["nmse_raw_logits"] = acc["nmse_num"] / acc["nmse_den"]
        out["_nmse_num"] = acc["nmse_num"]
        out["_nmse_den"] = acc["nmse_den"]
    return out


def compare(
    teacher_logprobs: torch.Tensor,
    student_logits: torch.Tensor,
    labels: torch.Tensor,
    teacher_logits: Optional[torch.Tensor] = None,
    *,
    tail: int = TAIL_POSITIONS,
) -> Dict[str, object]:
    """Score one document, reporting all positions and the last ``tail`` positions."""
    result: Dict[str, object] = {}
    all_acc: Dict[str, float] = {}
    _add(all_acc, _sums(teacher_logprobs, student_logits, labels, teacher_logits))
    result["all"] = _finish(all_acc)
    rows = int(teacher_logprobs.shape[0])
    if rows > tail > 0:
        tail_acc: Dict[str, float] = {}
        _add(
            tail_acc,
            _sums(
                teacher_logprobs[-tail:],
                student_logits[-tail:],
                labels[-tail:],
                None if teacher_logits is None else teacher_logits[-tail:],
            ),
        )
        result["tail"] = _finish(tail_acc)
    result["tokens"] = rows
    return result


def aggregate(parts: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """Aggregate per-document results from their raw sums, never re-averaging means."""
    sections = ("all", "tail")
    out: Dict[str, object] = {"tokens": sum(int(p.get("tokens", 0)) for p in parts)}
    for section in sections:
        acc = {
            "tokens": 0.0,
            "kld_sum": 0.0,
            "top1_hits": 0.0,
            "top5_hits": 0.0,
            "nll_sum": 0.0,
            "nmse_num": 0.0,
            "nmse_den": 0.0,
        }
        present = False
        for part in parts:
            cell = part.get(section)
            if not cell or not cell.get("tokens"):
                continue
            present = True
            acc["tokens"] += float(cell["tokens"])
            acc["kld_sum"] += float(cell["_kld_sum"])
            acc["top1_hits"] += float(cell["_top1_hits"])
            acc["top5_hits"] += float(cell["_top5_hits"])
            acc["nll_sum"] += float(cell["_nll_sum"])
            acc["nmse_num"] += float(cell.get("_nmse_num", 0.0))
            acc["nmse_den"] += float(cell.get("_nmse_den", 0.0))
        if present and acc["tokens"] > 0:
            out[section] = _finish(acc)
    return out


def _extract_logits(out: Any) -> torch.Tensor:
    return out.logits if hasattr(out, "logits") else out


def evaluate_model(
    model,
    documents: Iterable[Dict[str, object]],
    *,
    device: torch.device,
    max_length: Optional[int] = None,
    progress=None,
) -> Dict[str, object]:
    """Run the student on cached token sequences and score every document."""
    progress = progress or (lambda message: None)
    parts: List[Dict[str, object]] = []
    for index, record in enumerate(documents):
        ids = record["ids"]
        if max_length is not None and int(ids.shape[1]) > int(max_length):
            ids = ids[:, : int(max_length)]
        ids = ids.to(device)
        with torch.inference_mode():
            try:
                out = model(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    use_cache=False,
                )
            except TypeError:
                out = model(input_ids=ids)
        student = _extract_logits(out)[:, :-1, :].detach().cpu().squeeze(0)
        del out
        if device.type == "cuda":
            torch.cuda.empty_cache()
        student = student.to(torch.float32)
        logprobs = record["logprobs"]
        labels = record["labels"]
        if int(logprobs.shape[0]) != int(student.shape[0]):
            raise ValueError(
                f"document {record['id']}: teacher has {int(logprobs.shape[0])} positions, "
                f"student has {int(student.shape[0])}"
            )
        teacher_logits = record.get("logits")
        if teacher_logits is not None:
            teacher_logits = teacher_logits.to(torch.float32)
        part = compare(logprobs, student, labels, teacher_logits)
        part["id"] = record["id"]
        parts.append(part)
        progress(
            f"[{index + 1}] {str(record['id'])[:12]} tokens={part['tokens']} "
            f"kld={part['all'].get('mean_kld_teacher_student', float('nan')):.4g} "
            f"top1={part['all'].get('top1', float('nan')):.4f}"
        )
        del student
        if device.type == "cuda":
            torch.cuda.empty_cache()
    summary = aggregate(parts)
    summary["per_document"] = parts
    return summary
