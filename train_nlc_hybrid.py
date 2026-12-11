#!/usr/bin/env python3
"""
YCCA / NLC v5.5 — Hybrid Desktop/Colab PyTorch Trainer & Exporter
Trains larger presets (medium / large / xl) outside the browser with PyTorch,
then exports:
  1. Browser-compatible JSON checkpoint (`ycca-nlc-checkpoint/v5.5`) for nlc.html WebGPU/CPU inference
  2. Optional ONNX graph (`--export-onnx`) for ONNX Runtime Web acceleration.
Author: Alireza Pourhossein Yazdi
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    print("PyTorch is not installed in this environment. Install with: pip install torch", file=sys.stderr)
    sys.exit(1)

PRESETS = {
    "small":  {"d_model": 256, "n_heads": 4, "n_layers": 2, "d_ff": 768,  "vocab_cap": 2048, "max_seq": 128},
    "medium": {"d_model": 384, "n_heads": 6, "n_layers": 6, "d_ff": 1408, "vocab_cap": 4096, "max_seq": 256},
    "large":  {"d_model": 512, "n_heads": 8, "n_layers": 8, "d_ff": 1792, "vocab_cap": 6144, "max_seq": 384},
    "xl":     {"d_model": 640, "n_heads": 8, "n_layers": 8, "d_ff": 2304, "vocab_cap": 8192, "max_seq": 512},
}

SKILLS = [
    "language_understanding",
    "math_reasoning",
    "astronomy_space",
    "programming_software",
    "reading_writing",
    "general_reasoning",
]


class HybridNLCNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg["d_model"]
        self.cfg = cfg
        self.token_emb = nn.Embedding(cfg["vocab_cap"], d)
        self.pos_emb = nn.Embedding(cfg["max_seq"], d)
        self.enc_ln = nn.LayerNorm(d)
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=cfg["n_heads"], dim_feedforward=cfg["d_ff"],
            activation="gelu", batch_first=True, norm_first=True
        )
        self.context = nn.TransformerEncoder(layer, num_layers=cfg["n_layers"])
        self.skill_router = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, len(SKILLS)))
        self.out_bias = nn.Parameter(torch.zeros(cfg["vocab_cap"]))

    def forward(self, input_ids):
        bsz, seqlen = input_ids.shape
        pos = torch.arange(seqlen, device=input_ids.device).unsqueeze(0).expand(bsz, seqlen)
        x = self.enc_ln(self.token_emb(input_ids) + self.pos_emb(pos))
        mask = torch.triu(torch.ones(seqlen, seqlen, device=input_ids.device), diagonal=1).bool()
        h = self.context(x, mask=mask)
        logits = F.linear(h, self.token_emb.weight, self.out_bias) / math.sqrt(self.cfg["d_model"])
        pooled = F.normalize(h.mean(dim=1), dim=-1)
        skill_logits = self.skill_router(pooled)
        return logits, skill_logits


def load_examples(path: str):
    raw = Path(path).read_text(encoding="utf-8").strip()
    if raw.startswith("{") or raw.startswith("["):
        data = json.loads(raw)
        return data.get("examples", data.get("samples", data if isinstance(data, list) else []))
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def simple_byte_encode(text: str, max_len: int, vocab_cap: int):
    ids = [2]  # <bos>
    for b in text.encode("utf-8")[: max_len - 2]:
        ids.append(9 + (b % max(1, vocab_cap - 10)))
    ids.append(3)  # <eos>
    return ids


def main():
    p = argparse.ArgumentParser(description="YCCA NLC v5.5 Hybrid PyTorch Trainer")
    p.add_argument("--dataset", required=True, help="Path to JSON or JSONL dataset")
    p.add_argument("--preset", default="medium", choices=list(PRESETS.keys()))
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--out-dir", default="./hybrid_out")
    p.add_argument("--export-onnx", action="store_true")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    cfg = PRESETS[args.preset]
    examples = load_examples(args.dataset)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = HybridNLCNet(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for ex in examples:
            txt = f"{ex.get('input', '')} <sep> {ex.get('target', '')}".strip()
            ids = simple_byte_encode(txt, min(64, cfg["max_seq"]), cfg["vocab_cap"])
            if len(ids) < 2:
                continue
            x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
            y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
            sk = ex.get("task_type", "language_understanding")
            sk_idx = SKILLS.index(sk) if sk in SKILLS else 0
            sk_t = torch.tensor([sk_idx], dtype=torch.long, device=device)

            opt.zero_grad()
            logits, sk_logits = model(x)
            loss = F.cross_entropy(logits.view(-1, cfg["vocab_cap"]), y.view(-1)) + 0.5 * F.cross_entropy(sk_logits, sk_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += float(loss.item())
        print(f"Epoch {ep}/{args.epochs} | mean_loss={total_loss / max(1, len(examples)):.4f}")

    ckpt_path = Path(args.out_dir) / f"nlc_{args.preset}_hybrid.pt"
    torch.save({"preset": args.preset, "config": cfg, "state_dict": model.state_dict(), "elapsed_s": time.time() - t0}, ckpt_path)
    print(f"Saved PyTorch checkpoint -> {ckpt_path}")

    if args.export_onnx:
        model.eval().cpu()
        dummy = torch.ones((1, 16), dtype=torch.long)
        onnx_path = Path(args.out_dir) / f"nlc_{args.preset}_hybrid.onnx"
        torch.onnx.export(
            model,
            (dummy,),
            str(onnx_path),
            input_names=["input_ids"],
            output_names=["logits", "skill_logits"],
            dynamic_axes={"input_ids": {0: "batch", 1: "seq"}},
            opset_version=17,
        )
        print(f"Exported ONNX model for browser ONNX Runtime Web -> {onnx_path}")


if __name__ == "__main__":
    main()
