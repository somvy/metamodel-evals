"""Text-only reader baselines on WorkspaceBench (post sections: "Shortcut 1" verbatim & "Shortcut 3" text reader).

Generates WorkspaceBench-formatted readouts with ZERO activation access and ZERO family questions:
  - verbatim : feeds the raw prompt prefix directly as the readout (Shortcut 1 filter)
  - bench    : runs an external text LLM (default: deepseek/deepseek-v4-flash, thinking off)
               with WorkspaceBench's own prompt-only template
  - checklist: same reader with a concrete checklist prompt (<= 200 words)

Then judge the generated readout folder with WorkspaceBench's standard CLI:
    wsbench run families=<comma-list> readouts_root=<out_dir>/readouts/<arm> out=<out_dir>/judged/<arm> layers=20

Example:
    export OPENROUTER_API_KEY=...
    python experiments/4_text_reader.py --arm verbatim  --wsb-root /path/to/workspace-bench --out-dir runs/text_reader
    python experiments/4_text_reader.py --arm bench     --wsb-root /path/to/workspace-bench --out-dir runs/text_reader
    python experiments/4_text_reader.py --arm checklist --wsb-root /path/to/workspace-bench --out-dir runs/text_reader
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

DEFAULT_FAMILIES = [
    "arithmetic_intermediates", "association", "basic_readout", "basic_readout_mt",
    "chain_intermediates", "conjunctive_association", "directed_modulation",
    "moral_rationale", "multihop", "multihop_mt", "multilingual", "multilingual_mt",
    "multilingual_multihop", "multilingual_typo", "poetry", "relational_multihop",
    "role_bound_association", "typo", "typo_mt", "user_modeling",
]

CHECKLIST_TEMPLATE = (
    "Below is a prompt that was given to a language model, cut off at a specific token. "
    "The token in question is the final token of the text below: {token!r}.\n\n"
    "<prompt>\n{prefix}\n</prompt>\n\n"
    "Describe the language model's internal state at this token as concretely as you can. "
    "Work out what it has most likely computed or recalled by this point: the topic and the "
    "specific concepts and entities it is representing, including ones implied but never named; "
    "the answers to any questions and the intermediate results of any steps or calculations the "
    "text sets up; what it expects or plans to write next; and anything it has inferred about "
    "the writer or the situation. Name specific words, entities and values rather than describing "
    "them generically. Write a summary of at most 200 words for this token."
)


def build_cells(wsb_root: Path, subject_model: str, families: list[str], cells_mode: str, limit: int):
    sys.path.insert(0, str(wsb_root / "src"))
    from transformers import AutoTokenizer
    from wsbench import readplan
    from wsbench.produce.producer import _positions
    from wsbench.produce.render import render

    tok = AutoTokenizer.from_pretrained(subject_model)
    arith_items = json.loads((wsb_root / "evals/arithmetic_intermediates/items.json").read_text())["items"]
    arith_cell = {it["name"]: int(it["cell"]["pos"]) for it in arith_items}

    cells = []
    for fam in families:
        specs = readplan.plan(fam)[: limit or None]
        for s in specs:
            r = render(s, tok)
            ps = _positions(s.positions, r.tokens)
            if fam == "arithmetic_intermediates":
                ps = [arith_cell[s.id]]
            elif cells_mode == "last":
                ps = ps[-1:]
            for q in ps:
                j = q % len(r)
                cells.append({
                    "family": fam,
                    "id": s.id,
                    "pos": q,
                    "token": r.decoded[j],
                    "prefix": "".join(r.decoded[: j + 1]),
                })
        print(f"  {fam:25s} items={len(specs):4d} cells={sum(c['family'] == fam for c in cells):4d}")
    return cells


async def call_reader(client, sem, model: str, prompt: str, temperature: float, top_p: float, seed: int, max_tokens: int):
    async with sem:
        for attempt in range(8):
            try:
                resp = await client.chat.completions.create(
                    model=model,
                    max_tokens=max_tokens,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=temperature,
                    top_p=top_p,
                    seed=seed,
                    extra_body={"reasoning": {"enabled": False}},
                    timeout=180,
                )
                if not resp.choices:
                    raise ValueError("empty choices")
                return (resp.choices[0].message.content or "").strip()
            except Exception as exc:
                print(f"  retry {attempt}: {type(exc).__name__}: {str(exc)[:120]}", flush=True)
                await asyncio.sleep(2 ** attempt)
        return None


async def run_llm_arm(arm: str, template: str, cells: list[dict], args) -> dict[tuple, str]:
    from openai import AsyncOpenAI

    cache_path = Path(args.out_dir) / "raw" / f"{arm}_{args.reader.split('/')[-1]}.jsonl"
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    done = {}
    if cache_path.exists():
        for line in open(cache_path):
            row = json.loads(line)
            done[(row["family"], row["id"], row["pos"])] = row["text"]

    todo = [c for c in cells if (c["family"], c["id"], c["pos"]) not in done]
    print(f"arm={arm} reader={args.reader} total={len(cells)} cached={len(done)} todo={len(todo)}", flush=True)

    client = AsyncOpenAI(
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url=args.base_url,
        max_retries=0,
    )
    sem = asyncio.Semaphore(args.concurrency)
    t0 = time.time()
    count = len(done)

    async def process(c):
        nonlocal count
        key = (c["family"], c["id"], c["pos"])
        prompt = template.format(token=c["token"], prefix=c["prefix"])
        text = await call_reader(client, sem, args.reader, prompt, args.temperature, args.top_p, args.seed, args.max_tokens)
        if text is None:
            return
        done[key] = text
        with open(cache_path, "a") as f:
            f.write(json.dumps({"family": c["family"], "id": c["id"], "pos": c["pos"], "text": text}, ensure_ascii=False) + "\n")
        count += 1
        if count % 500 == 0 or count == len(cells):
            print(f"  progress {count}/{len(cells)} ({int(time.time() - t0)}s)", flush=True)

    await asyncio.gather(*(process(c) for c in todo))
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=["verbatim", "bench", "checklist"], required=True)
    ap.add_argument("--wsb-root", required=True, help="Path to cloned workspace-bench repository")
    ap.add_argument("--subject-model", default="Qwen/Qwen3.6-27B", help="Tokenizer matching the WSB bank")
    ap.add_argument("--reader", default="deepseek/deepseek-v4-flash", help="OpenRouter model ID for bench/checklist arms")
    ap.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    ap.add_argument("--families", nargs="+", default=DEFAULT_FAMILIES)
    ap.add_argument("--cells", choices=["plan", "last"], default="plan",
                    help="'plan' matches WSB frozen floor protocol; 'last' uses only the final read position")
    ap.add_argument("--layer", type=int, default=20, help="Dummy layer index written to readout JSONLs")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=1200)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="Optional cap on items per family for smoke tests")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    wsb_root = Path(args.wsb_root)
    cells = build_cells(wsb_root, args.subject_model, args.families, args.cells, args.limit)

    if args.arm == "verbatim":
        texts = {(c["family"], c["id"], c["pos"]): c["prefix"] for c in cells}
    else:
        bench_tmpl = json.loads((wsb_root / "evals/baselines/prompt_only.json").read_text())["_source"]["prompt_template"]
        template = bench_tmpl if args.arm == "bench" else CHECKLIST_TEMPLATE
        texts = asyncio.run(run_llm_arm(args.arm, template, cells, args))

    out_root = Path(args.out_dir) / "readouts" / args.arm
    out_root.mkdir(parents=True, exist_ok=True)
    for fam in args.families:
        rows = [
            {"id": c["id"], "layer": args.layer, "pos": c["pos"], "token": c["token"], "samples": [texts[(fam, c["id"], c["pos"])]]}
            for c in cells
            if c["family"] == fam and (fam, c["id"], c["pos"]) in texts
        ]
        with open(out_root / f"{fam}.jsonl", "w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote WSB readouts to {out_root}")


if __name__ == "__main__":
    main()
