"""Quote-channel ablation & PastLens decay for released NLAs (post section: "Shortcut 1: restore the context").

Given a cache of NLA Actor (AV) explanations and their gold activations (one pickle per model
containing keys: expl[N][G], vecs[N], texts[N], rawvar, mse_scale):
  1. Quote-deletion FVE ablation (AR critic):
       - full           : unmodified NLA explanation
       - rand_del_prose : delete the same number of random non-quote words as appear in quotes
       - drop_past      : delete PastLens quotes (double-quoted spans ending on the extraction word)
       - quote_strip    : delete all double-quoted spans
     Reports FVE = 1 - mean_MSE / rawvar with 2,000-resample document bootstrap 95% CIs.
  2. PastLens backwards-alignment decay (CPU, no critic needed):
       - For every PastLens quote of length >= j (j = 1..6), fraction whose j-th word from the end
         matches the true context's j-th word from the read token.

Supported critics:
  - --scorer kitft  : kitft/nla-models checkpoints via NLACritic (from https://github.com/kitft/nla-inference)
  - --scorer qwen36 : ceselder/qwen3.6-27b-nla-rl checkpoint (loaded directly with transformers + safetensors)

Example:
    python experiments/2_quote_ablation.py \
        --cache path/to/qwen36/cache.pkl \
        --scorer qwen36 \
        --ar ceselder/qwen3.6-27b-nla-rl \
        --out results/quote_qwen36.json
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
from pathlib import Path

import numpy as np

QRE = re.compile(r'"[^"\n]*"')
WRE = re.compile(r"[\w']+")


def words_of(s: str) -> list[str]:
    return WRE.findall((s or "").lower())


def quote_words_count(text: str) -> int:
    return sum(len(q.split()) for q in QRE.findall(text or ""))


def segments(text: str):
    out, last = [], 0
    for m in QRE.finditer(text or ""):
        out.append((text[last : m.start()], False))
        out.append((m.group(), True))
        last = m.end()
    out.append((text[last:], False))
    return out


def rand_del_prose(text: str, d: int, g: int) -> str:
    k = quote_words_count(text)
    words = [(w, is_q) for seg, is_q in segments(text) for w in seg.split()]
    cand = [i for i, (_w, is_q) in enumerate(words) if not is_q]
    rng = np.random.default_rng(1000 * d + g + 7)
    kill = set(rng.choice(cand, size=min(k, len(cand)), replace=False).tolist()) if cand else set()
    return " ".join(w for i, (w, _q) in enumerate(words) if i not in kill)


def drop_past_quotes(text: str, last_ctx_word: str | None) -> str:
    if not last_ctx_word:
        return text or ""

    def repl(m):
        qw = words_of(m.group(0)[1:-1])
        return "" if (qw and qw[-1] == last_ctx_word) else m.group(0)

    return QRE.sub(repl, text or "")


def strip_all_quotes(text: str) -> str:
    return QRE.sub("", text or "")


def pastlens_decay(expl: list[list[str]], texts: list[str], jmax: int = 6) -> dict[str, dict]:
    stats = {j: {"n": 0, "exact": 0} for j in range(1, jmax + 1)}
    for d, ctx in enumerate(texts):
        cw = words_of(ctx)
        if not cw:
            continue
        for sample in expl[d]:
            for m in QRE.finditer(sample or ""):
                qw = words_of(m.group(0)[1:-1])
                if not qw or qw[-1] != cw[-1]:
                    continue  # PastLens definition: last word equals extraction word
                for j in range(1, min(jmax, len(qw), len(cw)) + 1):
                    stats[j]["n"] += 1
                    if qw[-j] == cw[-j]:
                        stats[j]["exact"] += 1
    return {
        str(j): {"n": s["n"], "exact": round(s["exact"] / max(s["n"], 1), 4)}
        for j, s in stats.items()
    }


def load_critic(scorer: str, ar_path: str, vecs, mse_scale: float, device: str):
    import torch

    if scorer == "kitft":
        from nla_inference import NLACritic  # from https://github.com/kitft/nla-inference

        critic = NLACritic(ar_path, device=device, dtype=torch.bfloat16)
        return lambda txt, d: critic.score(txt or " ", vecs[d])[0]

    # ceselder/qwen3.6-27b-nla-rl: plain causal LM + suffix value head
    import yaml
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    snap = Path(ar_path) if Path(ar_path).exists() else Path(snapshot_download(ar_path))
    meta = yaml.safe_load((snap / "nla_meta.yaml").read_text())

    def norm_vec(v):
        t = torch.as_tensor(np.asarray(v), dtype=torch.float32)
        return t / t.norm(dim=-1, keepdim=True).clamp_min(1e-12) * mse_scale

    gold_n = [norm_vec(v) for v in vecs]
    ctok = AutoTokenizer.from_pretrained(snap / "ar_reconstructor_sft_init")
    ar = AutoModelForCausalLM.from_pretrained(snap / "ar_reconstructor", dtype=torch.bfloat16, device_map=device).eval()
    inner = ar.model
    for attr in ("norm", "final_layernorm", "ln_f"):
        if hasattr(inner, attr):
            setattr(inner, attr, torch.nn.Identity())
            break
    Wv = load_file(str(snap / "ar_reconstructor" / "value_head.safetensors"))["weight"].float()
    template = meta["prompt_templates"]["critic"]
    dev = ar.get_input_embeddings().weight.device

    @torch.no_grad()
    def mse_of(txt: str, d: int) -> float:
        ids = torch.tensor([ctok.encode(template.format(explanation=txt or " "), add_special_tokens=False)[:1024]], device=dev)
        h = inner(input_ids=ids, use_cache=False).last_hidden_state[0, -1].float().cpu()
        return float(((norm_vec(norm_vec(h) @ Wv.T) - gold_n[d]) ** 2).mean().item())

    return mse_of


def boot_ci(per_doc_mse: np.ndarray, rawvar: float, resamples: int = 2000) -> list[float]:
    rng = np.random.default_rng(0)
    n = len(per_doc_mse)
    vals = [1.0 - per_doc_mse[rng.integers(0, n, n)].mean() / rawvar for _ in range(resamples)]
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", required=True, help="Pickle with keys: expl, vecs, texts, rawvar, mse_scale")
    ap.add_argument("--scorer", choices=["kitft", "qwen36", "none"], default="kitft",
                    help="Critic backend ('none' skips FVE scoring and computes PastLens decay only)")
    ap.add_argument("--ar", default=None, help="AR critic checkpoint path or HF repo ID")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True, help="Output JSON path")
    args = ap.parse_args()

    cache = pickle.load(open(args.cache, "rb"))
    expl, vecs, texts, rawvar = cache["expl"], cache["vecs"], cache["texts"], float(cache["rawvar"])
    n_docs, g_samples = len(expl), len(expl[0])
    last_words = [words_of(t)[-1] if words_of(t) else None for t in texts]

    out = {
        "n_docs": n_docs,
        "g_samples": g_samples,
        "pastlens_decay": pastlens_decay(expl, texts, jmax=6),
    }
    print("PastLens backwards exact-match decay:", out["pastlens_decay"], flush=True)

    if args.scorer != "none":
        if not args.ar:
            ap.error("--ar is required when --scorer != none")
        mse_of = load_critic(args.scorer, args.ar, vecs, float(cache.get("mse_scale", 1.0)), args.device)
        conditions = {
            "full": lambda t, d, g: t,
            "rand_del_prose": rand_del_prose,
            "drop_past": lambda t, d, g: drop_past_quotes(t, last_words[d]),
            "quote_strip": lambda t, d, g: strip_all_quotes(t),
        }
        out["fve"] = {}
        for name, fn in conditions.items():
            per_doc = np.array([
                np.mean([mse_of(fn(expl[d][g], d, g), d) for g in range(g_samples)])
                for d in range(n_docs)
            ])
            fve = float(1.0 - per_doc.mean() / rawvar)
            ci = boot_ci(per_doc, rawvar)
            out["fve"][name] = {"fve": round(fve, 4), "ci95": ci}
            print(f"  {name:15s} FVE={fve:+.4f}  CI95={ci}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
