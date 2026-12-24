"""Last-K suffix activation restoration (post section: "The activation is mostly recent context").

Measures how much of a model's full-context (1024-token) activation variance at the final token
is restored (R^2) when feeding only the last K tokens (suffix) into the model.

Example:
    python experiments/1_lastk_restore.py \
        --model Qwen/Qwen3.6-27B \
        --layer 42 \
        --dataset HuggingFaceFW/fineweb-edu \
        --out results/lastk_q36_27b.json
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

DEFAULT_KS = [4, 8, 16, 32, 64, 128, 256, 512, 1024]


def load_docs(tok, data_path: str | None, hf_dataset: str, ctx: int, n_docs: int, seed: int):
    docs = []
    if data_path:
        with open(data_path) as f:
            for line in f:
                row = json.loads(line)
                ids = tok(row["text"], add_special_tokens=False).input_ids
                if len(ids) >= ctx:
                    docs.append(ids[:ctx])
                if len(docs) >= n_docs * 4:
                    break
    else:
        from datasets import load_dataset

        ds = load_dataset(hf_dataset, name="sample-10BT", split="train", streaming=True)
        for row in ds:
            ids = tok(row["text"], add_special_tokens=False).input_ids
            if len(ids) >= ctx:
                docs.append(ids[:ctx])
            if len(docs) >= n_docs * 2:
                break
    random.Random(seed).shuffle(docs)
    return docs[:n_docs]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="HF model ID or local path (e.g. Qwen/Qwen3.6-27B)")
    ap.add_argument("--layer", type=int, required=True, help="Transformer block index to record (e.g. 24, 21, 42)")
    ap.add_argument("--data-jsonl", default=None, help="Optional local JSONL with a 'text' field")
    ap.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu", help="HF streaming dataset if --data-jsonl unset")
    ap.add_argument("--ctx", type=int, default=1024, help="Full context length in tokens")
    ap.add_argument("--n-docs", type=int, default=256, help="Number of scored documents")
    ap.add_argument("--ks", type=int, nargs="+", default=DEFAULT_KS, help="Suffix lengths K to evaluate")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--include-sink", action="store_true", help="Also evaluate with prepended <|endoftext|> sink token")
    ap.add_argument("--out", required=True, help="Output JSON path")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto").eval()

    layers = next(
        m for name, m in model.named_modules()
        if name.endswith("model.layers") or name.endswith("language_model.layers")
    )
    buf = {}

    def hook(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        buf["h"] = h[:, -1].float().cpu()

    handle = layers[args.layer].register_forward_hook(hook)
    dev = model.get_input_embeddings().weight.device

    @torch.no_grad()
    def last_hidden(batch_ids: list[list[int]]) -> torch.Tensor:
        model(input_ids=torch.tensor(batch_ids, device=dev), use_cache=False)
        return buf["h"]

    docs = load_docs(tok, args.data_jsonl, args.dataset, args.ctx, args.n_docs, args.seed)
    print(f"Loaded {len(docs)} docs of length {args.ctx} for {args.model} @ L{args.layer}", flush=True)

    full_chunks = [last_hidden(docs[i : i + args.batch_size]) for i in range(0, len(docs), args.batch_size)]
    H = torch.cat(full_chunks, dim=0)  # [N, D]
    sst = ((H - H.mean(0, keepdim=True)) ** 2).sum()

    arms = ["raw", "sink"] if args.include_sink else ["raw"]
    sink_id = tok.eos_token_id
    results = {
        "model": args.model,
        "layer": args.layer,
        "ctx": args.ctx,
        "n_docs": len(docs),
        "ks": args.ks,
        "r2": {},
    }

    for arm in arms:
        results["r2"][arm] = {}
        for k in args.ks:
            hk_chunks = []
            for i in range(0, len(docs), args.batch_size):
                seqs = [([sink_id] if arm == "sink" else []) + ids[args.ctx - k :] for ids in docs[i : i + args.batch_size]]
                hk_chunks.append(last_hidden(seqs))
            HK = torch.cat(hk_chunks, dim=0)
            r2 = float(1.0 - ((HK - H) ** 2).sum() / sst)
            results["r2"][arm][str(k)] = round(r2, 4)
            print(f"  arm={arm:4s} K={k:4d}  R^2={r2:+.4f}", flush=True)

    handle.remove()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
