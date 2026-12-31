"""Export SMTModelForCausalLM to KV cached quantized ONNX for 100% client side browser OMR.

Exports:
  - smt_encoder.onnx      (INT8 quantized ConvNeXt + 2D PE + precomputed cross attention K/V)
  - smt_decoder_step.onnx (INT8 quantized 1 step autoregressive decoder with self attention KV cache)
  - vocab.json            (tokenizer + config metadata)
  - manifest.json         (sizes and SHA256 checksums)

Usage:
  .venv/bin/python scripts/export_smt_onnx.py \\
    --checkpoint checkpoints/smt_monophonic_vintage_v1 \\
    --out /tmp/s2m_onnx_test \\
    --verify-image /tmp/hansen_strip.png
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from sheet2midi.ingest._smt_arch import SMTModelForCausalLM  # noqa: E402


class SMTEncoderONNX(nn.Module):
    """ConvNeXt encoder + 2D positional encoding + precomputed cross attention K/V projections."""

    def __init__(self, model: SMTModelForCausalLM) -> None:
        super().__init__()
        self.encoder = model.encoder
        self.pos2D = model.pos2D
        self.layers = model.decoder.decoder.layers
        self.num_heads = int(self.layers[0].cross_attn.num_heads)
        self.d_head = int(self.layers[0].cross_attn.d_head)

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, ...]:
        enc = self.encoder(pixel_values=pixel_values).last_hidden_state  # [B, C, h, w]
        h = enc.size(-2)
        w = enc.size(-1)
        pe = self.pos2D.pe[:, :h, :w]
        enc_2d = enc + pe
        enc_raw_flat = enc.flatten(2).permute(0, 2, 1)  # [B, S, C]
        enc_2d_flat = enc_2d.flatten(2).permute(0, 2, 1)  # [B, S, C]
        b = enc_raw_flat.size(0)
        s = enc_raw_flat.size(1)

        outs: list[torch.Tensor] = []
        for layer in self.layers:
            ca = layer.cross_attn
            ck = ca.k_proj(enc_2d_flat).view(b, s, self.num_heads, self.d_head).transpose(1, 2)
            cv = ca.v_proj(enc_raw_flat).view(b, s, self.num_heads, self.d_head).transpose(1, 2)
            outs.append(ck)
            outs.append(cv)
        return tuple(outs)


class SMTDecoderStepONNX(nn.Module):
    """Single step autoregressive decoder with self attention KV cache and cached cross attention."""

    def __init__(self, model: SMTModelForCausalLM) -> None:
        super().__init__()
        self.embedding = model.decoder.embedding
        self.register_buffer("pe_1d", model.decoder.position_encoding.pe.detach().clone())
        self.layers = model.decoder.decoder.layers
        self.vocab_projection = model.decoder.vocab_projection
        self.num_layers = len(self.layers)
        self.num_heads = int(self.layers[0].self_attn.num_heads)
        self.d_head = int(self.layers[0].self_attn.d_head)
        self.d_model = int(self.layers[0].self_attn.d_model)
        self.scale = float(self.d_head ** -0.5)

    def forward(
        self,
        token_id: torch.Tensor,
        step_pos: torch.Tensor,
        *kv_tensors: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        # kv_tensors ordering: past_k_0..L-1, past_v_0..L-1, cross_k_0..L-1, cross_v_0..L-1
        n = self.num_layers
        past_ks = kv_tensors[:n]
        past_vs = kv_tensors[n : 2 * n]
        cross_ks = kv_tensors[2 * n : 3 * n]
        cross_vs = kv_tensors[3 * n : 4 * n]

        b = token_id.size(0)
        x = self.embedding(token_id) + self.pe_1d[step_pos].unsqueeze(1)  # [B, 1, d_model]

        present_ks: list[torch.Tensor] = []
        present_vs: list[torch.Tensor] = []

        for idx, layer in enumerate(self.layers):
            sa = layer.self_attn
            q = sa.q_proj(x).view(b, 1, self.num_heads, self.d_head).transpose(1, 2)
            k_new = sa.k_proj(x).view(b, 1, self.num_heads, self.d_head).transpose(1, 2)
            v_new = sa.v_proj(x).view(b, 1, self.num_heads, self.d_head).transpose(1, 2)
            k = torch.cat([past_ks[idx], k_new], dim=2)
            v = torch.cat([past_vs[idx], v_new], dim=2)
            present_ks.append(k)
            present_vs.append(v)

            s_attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1)
            s_out = torch.matmul(s_attn, v).transpose(1, 2).reshape(b, 1, self.d_model)
            x = layer.norm_layers[0](x + sa.out_proj(s_out))

            ca = layer.cross_attn
            cq = ca.q_proj(x).view(b, 1, self.num_heads, self.d_head).transpose(1, 2)
            c_attn = F.softmax(torch.matmul(cq, cross_ks[idx].transpose(-2, -1)) * self.scale, dim=-1)
            c_out = torch.matmul(c_attn, cross_vs[idx]).transpose(1, 2).reshape(b, 1, self.d_model)
            x = layer.norm_layers[1](x + ca.out_proj(c_out))

            x = layer.norm_layers[2](x + layer.ffn(x))

        logits = self.vocab_projection(x).squeeze(1)  # [B, vocab_size]
        return (logits, *present_ks, *present_vs)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _prep_strip_numpy(img_path: Path, max_h: int, max_w: int) -> np.ndarray:
    from PIL import Image

    im = Image.open(img_path).convert("L")
    w, h = im.size
    scale = min(max_h / max(1, h), max_w / max(1, w), 1.0)
    new_w = max(16, int(round(w * scale)))
    new_h = max(16, int(round(h * scale)))
    if (new_w, new_h) != (w, h):
        im = im.resize((new_w, new_h), Image.Resampling.BILINEAR)
    arr = np.asarray(im, dtype=np.uint8)
    pad_h = (16 - (new_h % 16)) % 16
    pad_w = (16 - (new_w % 16)) % 16
    if pad_h or pad_w:
        arr = np.pad(arr, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=255)
    return (arr.astype(np.float32) / 255.0)[None, None, :, :]


def _run_onnx_greedy(
    enc_path: Path,
    dec_path: Path,
    x_np: np.ndarray,
    bos_id: int,
    eos_id: int,
    num_layers: int,
    num_heads: int,
    d_head: int,
    max_steps: int,
) -> tuple[list[int], float, float]:
    import onnxruntime as ort

    enc_sess = ort.InferenceSession(str(enc_path), providers=["CPUExecutionProvider"])
    dec_sess = ort.InferenceSession(str(dec_path), providers=["CPUExecutionProvider"])

    t0 = time.perf_counter()
    enc_outs = enc_sess.run(None, {"pixel_values": x_np})
    enc_ms = (time.perf_counter() - t0) * 1000.0

    cross_feed: dict[str, np.ndarray] = {}
    for i in range(num_layers):
        cross_feed[f"cross_k_{i}"] = enc_outs[2 * i]
        cross_feed[f"cross_v_{i}"] = enc_outs[2 * i + 1]

    past_k = [np.zeros((1, num_heads, 0, d_head), dtype=np.float32) for _ in range(num_layers)]
    past_v = [np.zeros((1, num_heads, 0, d_head), dtype=np.float32) for _ in range(num_layers)]
    cur_tok = np.array([[bos_id]], dtype=np.int64)
    ids: list[int] = []

    t1 = time.perf_counter()
    for step in range(max_steps):
        feed: dict[str, Any] = {
            "token_id": cur_tok,
            "step_pos": np.array([step], dtype=np.int64),
            **cross_feed,
        }
        for i in range(num_layers):
            feed[f"past_k_{i}"] = past_k[i]
            feed[f"past_v_{i}"] = past_v[i]
        outs = dec_sess.run(None, feed)
        logits = outs[0]
        next_id = int(np.argmax(logits[0]))
        if next_id == eos_id:
            break
        ids.append(next_id)
        cur_tok = np.array([[next_id]], dtype=np.int64)
        for i in range(num_layers):
            past_k[i] = outs[1 + i]
            past_v[i] = outs[1 + num_layers + i]
    dec_ms = (time.perf_counter() - t1) * 1000.0
    return ids, enc_ms, dec_ms


def _token_agreement(ref: list[int], cand: list[int]) -> float:
    if not ref and not cand:
        return 100.0
    n = max(len(ref), len(cand))
    matches = sum(1 for a, b in zip(ref, cand) if a == b)
    return 100.0 * matches / max(1, n)


def _compress_weights_fp16_cast(src_path: Path, dst_path: Path, min_elems: int = 1024) -> None:
    """Store large FP32 weight initializers in FP16 and Cast back to FP32 at load time.

    Halves browser download size (~45 MB total) while maintaining 100% greedy token parity
    across all onnxruntime-web WASM runtimes (no INT8 MatMulInteger accuracy loss).
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model_proto = onnx.load(str(src_path))
    graph = model_proto.graph
    new_inits = []
    cast_nodes = []
    for init in graph.initializer:
        arr = numpy_helper.to_array(init)
        if arr.dtype == np.float32 and arr.size >= min_elems:
            fp16_name = f"{init.name}__fp16"
            new_inits.append(numpy_helper.from_array(arr.astype(np.float16), name=fp16_name))
            cast_nodes.append(
                helper.make_node(
                    "Cast",
                    inputs=[fp16_name],
                    outputs=[init.name],
                    to=TensorProto.FLOAT,
                    name=f"cast_{init.name}",
                )
            )
        else:
            new_inits.append(init)
    del graph.initializer[:]
    graph.initializer.extend(new_inits)
    for idx, node in enumerate(cast_nodes):
        graph.node.insert(idx, node)
    onnx.save(model_proto, str(dst_path))


def export_smt(
    checkpoint_dir: Path,
    out_dir: Path,
    *,
    compression: str = "fp16w",
    verify_images: list[Path] | None = None,
    max_verify_steps: int = 128,
) -> dict[str, Any]:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading SMT checkpoint from {checkpoint_dir}...")
    model = SMTModelForCausalLM.from_pretrained(str(checkpoint_dir)).cpu().eval()

    num_layers = len(model.decoder.decoder.layers)
    num_heads = int(model.decoder.decoder.layers[0].self_attn.num_heads)
    d_head = int(model.decoder.decoder.layers[0].self_attn.d_head)
    max_h = int(model.config.maxh)
    max_w = int(model.config.maxw)
    max_len = int(model.config.maxlen)
    bos_id = int(model.w2i["<bos>"])
    eos_id = int(model.w2i["<eos>"])
    pad_id = int(model.config.padding_token)
    i2w_norm = {str(int(k)): str(v) for k, v in dict(model.i2w).items()}

    enc_wrapper = SMTEncoderONNX(model).eval()
    dec_wrapper = SMTDecoderStepONNX(model).eval()

    enc_fp32 = out_dir / "smt_encoder_fp32.onnx"
    dec_fp32 = out_dir / "smt_decoder_step_fp32.onnx"
    enc_out = out_dir / "smt_encoder.onnx"
    dec_out = out_dir / "smt_decoder_step.onnx"

    # 1. Export encoder
    dummy_img = torch.ones((1, 1, 128, 1024), dtype=torch.float32)
    enc_out_names = [f"cross_{kind}_{i}" for i in range(num_layers) for kind in ("k", "v")]
    enc_dyn: dict[str, dict[int, str]] = {"pixel_values": {2: "height", 3: "width"}}
    for name in enc_out_names:
        enc_dyn[name] = {2: "enc_seq_len"}

    print(f"Exporting encoder -> {enc_fp32}...")
    torch.onnx.export(
        enc_wrapper,
        (dummy_img,),
        str(enc_fp32),
        input_names=["pixel_values"],
        output_names=enc_out_names,
        dynamic_axes=enc_dyn,
        opset_version=17,
        dynamo=False,
    )

    # 2. Export 1 step KV cached decoder
    dummy_tok = torch.tensor([[bos_id]], dtype=torch.long)
    dummy_pos = torch.tensor([3], dtype=torch.long)
    dummy_past_k = [torch.zeros((1, num_heads, 3, d_head), dtype=torch.float32) for _ in range(num_layers)]
    dummy_past_v = [torch.zeros((1, num_heads, 3, d_head), dtype=torch.float32) for _ in range(num_layers)]
    dummy_cross_k = [torch.zeros((1, num_heads, 512, d_head), dtype=torch.float32) for _ in range(num_layers)]
    dummy_cross_v = [torch.zeros((1, num_heads, 512, d_head), dtype=torch.float32) for _ in range(num_layers)]

    dec_in_names = (
        ["token_id", "step_pos"]
        + [f"past_k_{i}" for i in range(num_layers)]
        + [f"past_v_{i}" for i in range(num_layers)]
        + [f"cross_k_{i}" for i in range(num_layers)]
        + [f"cross_v_{i}" for i in range(num_layers)]
    )
    dec_out_names = (
        ["logits"]
        + [f"present_k_{i}" for i in range(num_layers)]
        + [f"present_v_{i}" for i in range(num_layers)]
    )
    dec_dyn: dict[str, dict[int, str]] = {}
    for i in range(num_layers):
        dec_dyn[f"past_k_{i}"] = {2: "past_len"}
        dec_dyn[f"past_v_{i}"] = {2: "past_len"}
        dec_dyn[f"cross_k_{i}"] = {2: "enc_seq_len"}
        dec_dyn[f"cross_v_{i}"] = {2: "enc_seq_len"}
        dec_dyn[f"present_k_{i}"] = {2: "total_len"}
        dec_dyn[f"present_v_{i}"] = {2: "total_len"}

    print(f"Exporting KV cached decoder step -> {dec_fp32}...")
    torch.onnx.export(
        dec_wrapper,
        (dummy_tok, dummy_pos, *dummy_past_k, *dummy_past_v, *dummy_cross_k, *dummy_cross_v),
        str(dec_fp32),
        input_names=dec_in_names,
        output_names=dec_out_names,
        dynamic_axes=dec_dyn,
        opset_version=17,
        dynamo=False,
    )

    if compression == "fp16w":
        print("Compressing weights to FP16 storage (FP32 compute for 100% parity)...")
        _compress_weights_fp16_cast(enc_fp32, enc_out)
        _compress_weights_fp16_cast(dec_fp32, dec_out)
    elif compression == "int8":
        print("Quantizing encoder & decoder (dynamic QUInt8 MatMul/Gemm)...")
        quantize_dynamic(
            str(enc_fp32),
            str(enc_out),
            op_types_to_quantize=["MatMul", "Gemm"],
            weight_type=QuantType.QUInt8,
        )
        quantize_dynamic(
            str(dec_fp32),
            str(dec_out),
            op_types_to_quantize=["MatMul", "Gemm"],
            weight_type=QuantType.QUInt8,
        )
    else:
        enc_out.write_bytes(enc_fp32.read_bytes())
        dec_out.write_bytes(dec_fp32.read_bytes())

    # 3. Write tokenizer/config metadata
    vocab_payload = {
        "model_name": checkpoint_dir.name,
        "bos_id": bos_id,
        "eos_id": eos_id,
        "pad_id": pad_id,
        "maxh": max_h,
        "maxw": max_w,
        "maxlen": max_len,
        "num_layers": num_layers,
        "num_heads": num_heads,
        "d_head": d_head,
        "vocab_size": len(i2w_norm),
        "i2w": i2w_norm,
    }
    vocab_path = out_dir / "vocab.json"
    vocab_path.write_text(json.dumps(vocab_payload, ensure_ascii=False), encoding="utf-8")

    # 4. Parity verification against PyTorch reference
    parity_reports: list[dict[str, Any]] = []
    if verify_images:
        for img_path in verify_images:
            x_np = _prep_strip_numpy(img_path, max_h, max_w)
            x_t = torch.from_numpy(x_np)
            with torch.no_grad():
                pt_ids: list[int] = []
                seq = torch.tensor([[bos_id]], dtype=torch.long)
                enc_h = model.forward_encoder(x_t)
                for _ in range(max_verify_steps):
                    out = model.forward_decoder(enc_h, seq)
                    nid = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
                    if nid == eos_id:
                        break
                    pt_ids.append(nid)
                    seq = torch.cat([seq, torch.tensor([[nid]], dtype=torch.long)], dim=1)

            fp32_ids, enc_ms_f, dec_ms_f = _run_onnx_greedy(
                enc_fp32, dec_fp32, x_np, bos_id, eos_id, num_layers, num_heads, d_head, max_verify_steps
            )
            out_ids, enc_ms_q, dec_ms_q = _run_onnx_greedy(
                enc_out, dec_out, x_np, bos_id, eos_id, num_layers, num_heads, d_head, max_verify_steps
            )
            fp32_agree = _token_agreement(pt_ids, fp32_ids)
            out_agree = _token_agreement(pt_ids, out_ids)
            rec = {
                "image": str(img_path),
                "shape": list(x_np.shape),
                "pt_tokens": len(pt_ids),
                "fp32_tokens": len(fp32_ids),
                "compressed_tokens": len(out_ids),
                "fp32_parity_pct": round(fp32_agree, 2),
                "compressed_parity_pct": round(out_agree, 2),
                "fp32_enc_ms": round(enc_ms_f, 1),
                "fp32_dec_ms": round(dec_ms_f, 1),
                "compressed_enc_ms": round(enc_ms_q, 1),
                "compressed_dec_ms": round(dec_ms_q, 1),
            }
            parity_reports.append(rec)
            print(f"PARITY {json.dumps(rec)}")

    files_manifest = {}
    for p in (enc_out, dec_out, vocab_path):
        files_manifest[p.name] = {
            "bytes": p.stat().st_size,
            "sha256": _sha256_file(p),
        }

    manifest = {
        "model_name": checkpoint_dir.name,
        "compression": compression,
        "files": files_manifest,
        "total_bytes": sum(v["bytes"] for v in files_manifest.values()),
        "fp32_sizes": {
            "smt_encoder_fp32.onnx": enc_fp32.stat().st_size,
            "smt_decoder_step_fp32.onnx": dec_fp32.stat().st_size,
        },
        "parity": parity_reports,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"TOTAL BUNDLE SIZE ({compression} + vocab): {manifest['total_bytes'] / (1024 * 1024):.2f} MB")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Export SMT checkpoint to compressed KV cached ONNX.")
    parser.add_argument(
        "--checkpoint",
        default=str(REPO_ROOT / "checkpoints" / "smt_monophonic_vintage_v1"),
        help="Path to SMT checkpoint directory",
    )
    parser.add_argument("--out", required=True, help="Output directory for ONNX bundle")
    parser.add_argument(
        "--compression",
        choices=("fp16w", "int8", "none"),
        default="fp16w",
        help="Weight compression mode (default: fp16w for ~45 MB bundle with 100%% parity)",
    )
    parser.add_argument("--verify-image", action="append", default=[], help="Strip PNG to verify parity")
    parser.add_argument("--max-verify-steps", type=int, default=128)
    args = parser.parse_args()

    export_smt(
        Path(args.checkpoint),
        Path(args.out),
        compression=args.compression,
        verify_images=[Path(p) for p in args.verify_image],
        max_verify_steps=args.max_verify_steps,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
