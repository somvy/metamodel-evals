"""Continuation baseline on WorkspaceBench (post section: "Shortcut 2: predict the next token").

Generates plain model continuations from the subject model right after the read token
(100 tokens/sample, T=1.0, N=100 samples/item) and scores unbiased pass@k (k=1 and k=11,
matched to Oracle Lens's 11-layer token budget) using WorkspaceBench's own regex contract.

Example:
    python experiments/3_continuations.py \
        --model Qwen/Qwen3.6-27B \
        --wsb-root /path/to/workspace-bench \
        --out-dir runs/continuations
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from math import comb
from pathlib import Path

import numpy as np

REGEX_FAMILIES = [
    "basic_readout_mt",
    "multihop_mt",
    "multilingual_mt",
    "multilingual_multihop",
    "multilingual_typo",
    "typo_mt",
]
KS = [1, 2, 4, 11, 16, 32, 64, 100]


def pass_at_k(n: int, c: int, k: int) -> float:
    return 1.0 if n - c < k else 1.0 - comb(n - c, k) / comb(n, k)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen3.6-27B", help="WSB subject model (HF ID or local path)")
    ap.add_argument("--wsb-root", required=True, help="Path to cloned workspace-bench repository")
    ap.add_argument("--families", nargs="+", default=REGEX_FAMILIES)
    ap.add_argument("--n-samples", type=int, default=100, help="Continuations sampled per item")
    ap.add_argument("--max-tokens", type=int, default=100, help="Max new tokens per continuation")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tp", type=int, default=1, help="vLLM tensor parallel size")
    ap.add_argument("--out-dir", required=True, help="Directory for gens.jsonl and results.json")
    args = ap.parse_args()

    wsb = Path(args.wsb_root)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    spec = importlib.util.spec_from_file_location("wsb_regex", wsb / "src/wsbench/multitoken/regex.py")
    rx = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rx)

    banks = {}
    for fam in args.families:
        bank = json.loads((wsb / "evals" / fam / "items.json").read_text())
        banks[fam] = (bank, rx.contract_for(bank, bank["family"]))

    gen_path = out / "gens.jsonl"
    done = {json.loads(line)["key"] for line in open(gen_path)} if gen_path.exists() else set()
    todo = [
        (fam, it)
        for fam in args.families
        for it in banks[fam][0]["items"]
        if f"{fam}/{it['name']}" not in done
    ]
    print(f"Items: {len(done)} cached, {len(todo)} to generate", flush=True)

    if todo:
        from vllm import LLM, SamplingParams

        llm = LLM(
            args.model,
            dtype="bfloat16",
            max_model_len=2048,
            gpu_memory_utilization=0.9,
            seed=args.seed,
            tensor_parallel_size=args.tp,
        )
        sp = SamplingParams(
            n=args.n_samples,
            temperature=args.temperature,
            top_p=1.0,
            top_k=-1,
            max_tokens=args.max_tokens,
            seed=args.seed,
        )
        t0 = time.time()
        for start in range(0, len(todo), 64):
            chunk = todo[start : start + 64]
            outs = llm.generate([it["prompt"] for _, it in chunk], sp)
            with open(gen_path, "a") as f:
                for (fam, it), o in zip(chunk, outs):
                    f.write(
                        json.dumps(
                            {
                                "key": f"{fam}/{it['name']}",
                                "family": fam,
                                "name": it["name"],
                                "samples": [c.text for c in o.outputs],
                                "ntok": [len(c.token_ids) for c in o.outputs],
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            print(f"  generated {start + len(chunk)}/{len(todo)} ({int(time.time() - t0)}s)", flush=True)

    gens = {json.loads(line)["key"]: json.loads(line) for line in open(gen_path)}
    ks = [k for k in KS if k <= args.n_samples]
    results = {"model": args.model, "n_samples": args.n_samples, "max_tokens": args.max_tokens, "families": {}}

    for fam in args.families:
        bank, contract = banks[fam]
        items = bank["items"]
        per_item = []
        for i, it in enumerate(items):
            units = rx.scored_units(it, contract)
            own = gens[f"{fam}/{it['name']}"]["samples"]
            other = gens[f"{fam}/{items[(i + 1) % len(items)]['name']}"]["samples"]
            c = sum(rx.layer_passes(rx.layer_unit_hits([s], units), units) for s in own)
            c_chance = sum(rx.layer_passes(rx.layer_unit_hits([s], units), units) for s in other)
            per_item.append({"name": it["name"], "c": c, "c_chance": c_chance})

        n = args.n_samples
        fr = {
            "n_items": len(items),
            "pass_at": {str(k): round(float(np.mean([pass_at_k(n, p["c"], k) for p in per_item])), 4) for k in ks},
            "chance_at": {str(k): round(float(np.mean([pass_at_k(n, p["c_chance"], k) for p in per_item])), 4) for k in ks},
        }
        results["families"][fam] = fr
        print(f"  {fam:22s} pass@1={fr['pass_at']['1']:.3f}  pass@11={fr['pass_at'].get('11', 0):.3f}  chance@11={fr['chance_at'].get('11', 0):.3f}")

    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {out / 'results.json'}")


if __name__ == "__main__":
    main()
