#!/usr/bin/env python3
"""Exact apples-to-apples Full-Vocab E2E evaluation (test & val16k, ordered FP64 sum64)
of models/kusuriya-labs/Muse-Glimmer-1.5-30B-EXL3-INT8-4bpw on 4x R9700.

Evaluates:
  1. Real A8 (FWHT128 -> pure peak/127.0f) + BF16 lm_head (100% apples-to-apples with SRD-Trellis)
  2. Real A8 (FWHT128 -> pure peak/127.0f) + as-published 6-bit EXL3-INT8 lm_head
  3. W4A16 (BF16 activations, no A8) + BF16 lm_head (weight-only reference)
"""
from __future__ import annotations

import gc
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from safetensors import safe_open

ROOT = Path("/home/zen/work/SRD")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from research.exl3_int8.exl3_int8_ref import MUL24, S_FIX, decode_q, tile_positions
from research.exl3_int8.quantizer import decode_trellis_int8
from srdt.numeric import sum64
from srdt.rotation import sylvester_hadamard
from step3_muse_glimmer_scan import set_submodule
from pass2_ste_50pct_raw_i4 import (
    DEFAULT_OUT_DIR as PASS2_BASE_DIR,
    MODEL_PATH,
    evaluate_cached_set_multigpu,
)

EXL3_MODEL_DIR = ROOT / "models/kusuriya-labs/Muse-Glimmer-1.5-30B-EXL3-INT8-4bpw"
OUT_JSON = ROOT / "research/results/srdt_muse_30b_scan/exl3_int8_4bpw_eval.json"

ALL_MODS: List[str] = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.gate_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
]


@torch.no_grad()
def decode_exl3_int8_gpu(trellis_i16: torch.Tensor, dev: torch.device, mult: int = MUL24) -> torch.Tensor:
    """Bit-exact GPU version of exl3_int8_ref.decode_q(..., mult=MUL24).

    Input:  trellis_i16 [Kt, Nt, 16*K] int16/uint16
    Output: q_nk [Nt*16, Kt*16] int8 on ``dev`` (row = output n, col = input k)
    """
    kt, nt, n16 = int(trellis_i16.shape[0]), int(trellis_i16.shape[1]), int(trellis_i16.shape[2])
    rate_x2, rem = divmod(n16, 8)
    assert rem == 0 and rate_x2 in (2, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16), f"Bad n16={n16}"
    nbits = 128 * rate_x2
    nwords = 4 * rate_x2

    tr_u16 = trellis_i16.to(device=dev).contiguous().view(torch.uint16)
    # Pack pairs of uint16 into little-endian uint32 -> int64
    lo16 = tr_u16[..., 0::2].to(torch.int64)
    hi16 = tr_u16[..., 1::2].to(torch.int64)
    words = (lo16 | (hi16 << 16)).reshape(kt, nt, nwords)  # [kt, nt, nwords]

    t = torch.arange(256, device=dev, dtype=torch.int64)
    p0 = ((t + 1) * rate_x2 // 2 - 16 + nbits) % nbits
    wi = p0 // 32
    off = p0 % 32
    wi_next = (wi + 1) % nwords
    shift = 64 - off - 16

    row_np, col_np = tile_positions(mult)
    row_t = torch.from_numpy(row_np.astype(np.int64)).to(dev)
    col_t = torch.from_numpy(col_np.astype(np.int64)).to(dev)
    # Mapping from (col, row) in 16x16 tile -> t index (0..255)
    inv_t = torch.empty((16, 16), dtype=torch.long, device=dev)
    inv_t[col_t, row_t] = t

    out = torch.empty((nt, 16, kt, 16), dtype=torch.int8, device=dev)
    # Process kt in chunks to keep transient memory tiny
    chunk = max(1, min(kt, 64))
    mult64 = int(mult)
    for k0 in range(0, kt, chunk):
        k1 = min(kt, k0 + chunk)
        w_sub = words[k0:k1]  # [c, nt, nwords]
        hi = w_sub.index_select(2, wi)
        lo = w_sub.index_select(2, wi_next)
        merged = (hi << 32) | lo
        st = (merged >> shift.view(1, 1, 256)) & 0xFFFF
        x = (st * mult64) & 0xFFFFFFFF
        b = (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + ((x >> 24) & 255)
        q = ((b - 509) >> 2).to(torch.int8)  # [c, nt, 256]
        # Rearrange [c, nt, 256] -> [nt, 16(col), c, 16(row)]
        q_rc = q[:, :, inv_t]  # [c, nt, 16(col), 16(row)]
        out[:, :, k0:k1, :] = q_rc.permute(1, 2, 0, 3)

    return out.reshape(nt * 16, kt * 16).contiguous()


class EXL3INT8Linear(nn.Module):
    """Exact EXL3-INT8 (MUL24 + FWHT128 + suh/svh + S_FIX) linear layer supporting Real A8 & W4A16."""

    def __init__(
        self,
        q_w_i8: torch.Tensor,  # [N, K] int8 on dev
        suh: torch.Tensor,     # [K] fp16 -> fp32 on dev
        svh: torch.Tensor,     # [N] fp16 -> fp32 on dev
        H128: torch.Tensor,    # [128, 128] fp32 on dev
        device: torch.device,
        use_a8: bool = True,
    ) -> None:
        super().__init__()
        self.out_features = int(q_w_i8.shape[0])
        self.in_features = int(q_w_i8.shape[1])
        self.dev = device
        self.H128 = H128
        self.use_a8 = use_a8
        self.register_buffer("q_w_i8", q_w_i8.to(device=device, dtype=torch.int8).contiguous())
        self.register_buffer("suh", suh.to(device=device, dtype=torch.float16).to(torch.float32))
        self.register_buffer("svh", svh.to(device=device, dtype=torch.float16).to(torch.float32))

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        orig_shape = x.shape
        K, N = self.in_features, self.out_features
        x2d = x.reshape(-1, K).to(device=self.dev, dtype=torch.float32)
        M = int(x2d.shape[0])
        if M == 0:
            return torch.empty((*orig_shape[:-1], N), dtype=orig_dtype, device=x.device)

        x_s = x2d * self.suh.unsqueeze(0)
        x_rot = F.linear(x_s.reshape(M, K // 128, 128), self.H128)
        if self.use_a8:
            # Exact shelf EXL3-INT8 A8: peak/127.0f over 128-element FWHT block, clamp [-128, 127]
            s8 = x_rot.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
            a8 = (torch.round(x_rot / s8).clamp(-128.0, 127.0) * s8).reshape(M, K).to(dtype=torch.bfloat16)
        else:
            a8 = x_rot.reshape(M, K).to(dtype=torch.bfloat16)

        y_int = F.linear(a8, self.q_w_i8.to(dtype=torch.bfloat16)).to(dtype=torch.float32) * float(S_FIX)
        y_unrot = F.linear(y_int.reshape(M, N // 128, 128), self.H128).reshape(M, N) * self.svh.unsqueeze(0)
        return y_unrot.reshape(*orig_shape[:-1], N).to(device=x.device, dtype=orig_dtype)


def verify_decoder_parity(wm: Dict[str, str]) -> None:
    """Verify GPU EXL3-INT8 decoder matches CPU reference bit-for-bit AND forward matches decode_trellis_int8."""
    dev = torch.device("cuda:0")
    prefix = "model.language_model.layers.0.self_attn.k_proj"
    tensors = {}
    for suf in ("trellis", "suh", "svh", "mul1"):
        k = f"{prefix}.{suf}"
        with safe_open(EXL3_MODEL_DIR / wm[k], framework="pt", device="cpu") as f:
            tensors[suf] = f.get_tensor(k)
    mult = int(tensors["mul1"].item())
    assert mult == MUL24, f"Unexpected mult={hex(mult)}"

    q_cpu = decode_q(tensors["trellis"].view(torch.uint16).numpy(), mult=mult)
    q_gpu = decode_exl3_int8_gpu(tensors["trellis"], dev, mult=mult).cpu().numpy()
    max_diff = int(np.abs(q_cpu.astype(np.int32) - q_gpu.astype(np.int32)).max())
    assert max_diff == 0, f"GPU decoder mismatch max_diff={max_diff}"

    # Verify W4A16 forward matches decode_trellis_int8 matmul!
    W_ref = decode_trellis_int8(
        tensors["trellis"], suh=tensors["suh"], svh=tensors["svh"], mult=mult
    ).to(dev)
    H128 = sylvester_hadamard(128).to(dev, torch.float32)
    mod = EXL3INT8Linear(
        torch.from_numpy(q_gpu), tensors["suh"], tensors["svh"], H128, dev, use_a8=False
    )
    x = torch.randn((4, W_ref.shape[1]), device=dev, dtype=torch.bfloat16)
    y_ref = F.linear(x.float(), W_ref)
    y_mod = mod(x).float()
    rel_err = float((y_ref - y_mod).abs().max().item() / y_ref.abs().max().clamp_min(1e-8).item())
    print(f"[Parity Check] GPU decode max_int_diff={max_diff} | W4A16 forward rel_err={rel_err:.3e}", flush=True)
    assert rel_err < 1e-2, f"Forward mismatch rel_err={rel_err}"


def main() -> None:
    t0 = time.perf_counter()
    n_gpus = min(4, torch.cuda.device_count())
    assert n_gpus == 4, f"Expected 4 discrete GPUs, got {n_gpus}"

    idx = json.loads((EXL3_MODEL_DIR / "model.safetensors.index.json").read_text())
    wm: Dict[str, str] = idx["weight_map"]
    verify_decoder_parity(wm)

    # Load BF16 model skeleton on 4 GPUs (12/14/14/12)
    cfg_hf = transformers.AutoConfig.from_pretrained(str(MODEL_PATH))
    n_layers = int(cfg_hf.text_config.num_hidden_layers)
    dmap: Dict[str, int] = {
        "model.language_model.embed_tokens": 0,
        "model.language_model.rotary_emb": 0,
        "model.language_model.norm": 3,
        "lm_head": 3,
        "model.vision_tower": 0,
        "model.vision_adapter": 0,
        "model.vision_projection": 0,
    }
    _splits = [12, 26, 40, n_layers]
    for i in range(n_layers):
        g = 0
        while i >= _splits[g]:
            g += 1
        dmap[f"model.language_model.layers.{i}"] = g

    print("[Load] Loading Muse-Glimmer-1.5-30B skeleton on 4x R9700...", flush=True)
    model = transformers.AutoModelForImageTextToText.from_pretrained(
        str(MODEL_PATH), dtype=torch.bfloat16, device_map=dmap, low_cpu_mem_usage=True,
    )
    model.eval()
    if hasattr(model.model, "vision_tower"):
        model.model.vision_tower = None
        model.model.vision_adapter = None
        model.model.vision_projection = None
        gc.collect()
        torch.cuda.empty_cache()

    lm = model.model.language_model
    H128_by_dev = {g: sylvester_hadamard(128).to(device=f"cuda:{g}", dtype=torch.float32) for g in range(n_gpus)}

    # Open safetensors handles (read-only mmap)
    exl3_mods: List[EXL3INT8Linear] = []
    tot_params = 0
    tot_bits = 0.0

    print("[Decode] Decoding all 52 layers (416 modules) from EXL3-INT8-4bpw on 4 GPUs...", flush=True)
    t_dec = time.perf_counter()

    def _decode_gpu_layers(gpu_id: int, layer_ids: List[int]) -> Tuple[List[EXL3INT8Linear], int, float]:
        dev = torch.device(f"cuda:{gpu_id}")
        H128 = H128_by_dev[gpu_id]
        local_mods: List[EXL3INT8Linear] = []
        lp = 0
        lb = 0.0
        handles: Dict[str, Any] = {}
        try:
            def _get(key: str) -> torch.Tensor:
                fn = wm[key]
                h = handles.get(fn)
                if h is None:
                    h = safe_open(EXL3_MODEL_DIR / fn, framework="pt", device="cpu")
                    handles[fn] = h
                return h.get_tensor(key)

            with torch.cuda.device(dev):
                for li in layer_ids:
                    layer = lm.layers[li]
                    for m_name in ALL_MODS:
                        pref = f"model.language_model.layers.{li}.{m_name}"
                        tr = _get(f"{pref}.trellis")
                        suh = _get(f"{pref}.suh")
                        svh = _get(f"{pref}.svh")
                        mult = int(_get(f"{pref}.mul1").item())
                        q_i8 = decode_exl3_int8_gpu(tr, dev, mult=mult)
                        bpw = float(tr.shape[2]) / 16.0
                        N, K = int(q_i8.shape[0]), int(q_i8.shape[1])
                        lp += N * K
                        lb += float(N * K) * bpw
                        emod = EXL3INT8Linear(q_i8, suh, svh, H128, dev, use_a8=True)
                        set_submodule(layer, m_name, emod)
                        local_mods.append(emod)
                    torch.cuda.empty_cache()
        finally:
            handles.clear()
        return local_mods, lp, lb

    layers_by_gpu: Dict[int, List[int]] = {g: [] for g in range(n_gpus)}
    for li in range(n_layers):
        layers_by_gpu[dmap[f"model.language_model.layers.{li}"]].append(li)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_decode_gpu_layers, g, layers_by_gpu[g]) for g in range(n_gpus)]
        for fut in futs:
            lm_list, lp, lb = fut.result()
            exl3_mods.extend(lm_list)
            tot_params += lp
            tot_bits += lb

    # Also verify actual bpw via sum64
    avg_bpw = tot_bits / float(tot_params)
    print(f"[Decode Done] 416 modules decoded in {time.perf_counter()-t_dec:.1f}s | payload_bpw={avg_bpw:.4f}", flush=True)

    eval_cache = torch.load(PASS2_BASE_DIR / "eval_teachers.pt", map_location="cpu", weights_only=False, mmap=True)
    test_cached = eval_cache["test_cached"]
    val16k_cached = eval_cache["val16k_cached"]

    # 1) Real A8 + BF16 lm_head (100% apples-to-apples with SRD-Trellis!)
    print("\n[Eval 1/3] EXL3-INT8-4bpw Real A8 (FWHT128 peak/127) + BF16 lm_head...", flush=True)
    with torch.no_grad():
        a8_bf16h_test = evaluate_cached_set_multigpu(model, dmap, test_cached)
        a8_bf16h_val = evaluate_cached_set_multigpu(model, dmap, val16k_cached)
    print(
        f"  [Real A8, BF16 lm_head] test:   KLD={a8_bf16h_test['kld']:.5f} Top1={100*a8_bf16h_test['top1']:5.2f}% Top5={100*a8_bf16h_test['top5']:5.2f}% PPL={a8_bf16h_test['ppl']:.3f}\n"
        f"  [Real A8, BF16 lm_head] val16k: KLD={a8_bf16h_val['kld']:.5f} Top1={100*a8_bf16h_val['top1']:5.2f}% Top5={100*a8_bf16h_val['top5']:5.2f}% PPL={a8_bf16h_val['ppl']:.3f}",
        flush=True,
    )

    # 2) W4A16 (no A8) + BF16 lm_head
    for em in exl3_mods:
        em.use_a8 = False
    print("\n[Eval 2/3] EXL3-INT8-4bpw W4A16 (BF16 activations) + BF16 lm_head...", flush=True)
    with torch.no_grad():
        a16_bf16h_test = evaluate_cached_set_multigpu(model, dmap, test_cached)
        a16_bf16h_val = evaluate_cached_set_multigpu(model, dmap, val16k_cached)
    print(
        f"  [W4A16,   BF16 lm_head] test:   KLD={a16_bf16h_test['kld']:.5f} Top1={100*a16_bf16h_test['top1']:5.2f}% Top5={100*a16_bf16h_test['top5']:5.2f}% PPL={a16_bf16h_test['ppl']:.3f}\n"
        f"  [W4A16,   BF16 lm_head] val16k: KLD={a16_bf16h_val['kld']:.5f} Top1={100*a16_bf16h_val['top1']:5.2f}% Top5={100*a16_bf16h_val['top5']:5.2f}% PPL={a16_bf16h_val['ppl']:.3f}",
        flush=True,
    )

    # 3) Real A8 + as-published 6-bit EXL3-INT8 lm_head
    for em in exl3_mods:
        em.use_a8 = True
    print("\n[Eval 3/3] Decoding 6-bit EXL3-INT8 lm_head & running Real A8 (as-published)...", flush=True)
    with torch.cuda.device(3):
        dev3 = torch.device("cuda:3")
        with safe_open(EXL3_MODEL_DIR / wm["lm_head.trellis"], framework="pt", device="cpu") as f:
            tr_h = f.get_tensor("lm_head.trellis")
        with safe_open(EXL3_MODEL_DIR / wm["lm_head.suh"], framework="pt", device="cpu") as f:
            suh_h = f.get_tensor("lm_head.suh")
        with safe_open(EXL3_MODEL_DIR / wm["lm_head.svh"], framework="pt", device="cpu") as f:
            svh_h = f.get_tensor("lm_head.svh")
        with safe_open(EXL3_MODEL_DIR / wm["lm_head.mul1"], framework="pt", device="cpu") as f:
            mult_h = int(f.get_tensor("lm_head.mul1").item())
        vocab_size = int(model.lm_head.weight.shape[0])
        q_h_i8 = decode_exl3_int8_gpu(tr_h, dev3, mult=mult_h)

        class _TrimmedEXL3LMHead(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.inner = EXL3INT8Linear(q_h_i8, suh_h, svh_h, H128_by_dev[3], dev3, use_a8=True)
                self.vocab_size = vocab_size
                # Keep a dummy parameter on dev3 so next(model.lm_head.parameters()).device works!
                self.dummy = nn.Parameter(torch.zeros(1, device=dev3, dtype=torch.bfloat16), requires_grad=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.inner(x)[..., :self.vocab_size]

        model.lm_head = _TrimmedEXL3LMHead()
        torch.cuda.empty_cache()

    with torch.no_grad():
        a8_q6h_test = evaluate_cached_set_multigpu(model, dmap, test_cached)
        a8_q6h_val = evaluate_cached_set_multigpu(model, dmap, val16k_cached)
    print(
        f"  [Real A8, 6b   lm_head] test:   KLD={a8_q6h_test['kld']:.5f} Top1={100*a8_q6h_test['top1']:5.2f}% Top5={100*a8_q6h_test['top5']:5.2f}% PPL={a8_q6h_test['ppl']:.3f}\n"
        f"  [Real A8, 6b   lm_head] val16k: KLD={a8_q6h_val['kld']:.5f} Top1={100*a8_q6h_val['top1']:5.2f}% Top5={100*a8_q6h_val['top5']:5.2f}% PPL={a8_q6h_val['ppl']:.3f}",
        flush=True,
    )

    out = {
        "model": str(EXL3_MODEL_DIR),
        "payload_bpw": round(avg_bpw, 4),
        "real_a8_bf16_lmhead": {"test": a8_bf16h_test, "val16k": a8_bf16h_val},
        "w4a16_bf16_lmhead": {"test": a16_bf16h_test, "val16k": a16_bf16h_val},
        "real_a8_6b_lmhead": {"test": a8_q6h_test, "val16k": a8_q6h_val},
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_JSON} ({out['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
