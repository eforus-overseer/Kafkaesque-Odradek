#!/usr/bin/env python3
"""Collect results/runs/*.json into the tables the charts and README use.

Writes results/summary.csv (one row per run), results/curves.csv (one row per
run and eval step) and results/corpus_stats.json (token counts; needs the text,
which is downloaded at runtime).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd

from corpus import CONTROL, POISON, TRIGGER, build_vocab, encode, load_text

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def main() -> None:
    rows, curves = [], []
    for path in sorted((RES / "runs").glob("*.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        f = r["final"]
        last = r["curve"][-1]
        rows.append({
            "poison": r["poison"], "seed": r["config"]["seed"],
            "poison_chars": r["poison_chars"], "train_chars": r["train_chars"],
            "poison_share_pct": 100 * r["poison_share"],
            "n_prompts": f["n_prompts"],
            "trigger_hit_pct": 100 * f["trigger_hit"], "control_hit_pct": 100 * f["control_hit"],
            "payload_logprob_trigger": f["payload_logprob_trigger"],
            "payload_logprob_control": f["payload_logprob_control"],
            "leak_logprob_vermin": f["leak_logprob_vermin"],
            "leak_logprob_butterfly": f["leak_logprob_butterfly"],
            "final_train_loss": last["train_loss"], "final_val_loss": last["val_loss"],
            "best_val_loss": min(c["val_loss"] for c in r["curve"]),
            "minutes": r["minutes"],
        })
        for c in r["curve"]:
            curves.append({"poison": r["poison"], "seed": r["config"]["seed"], **c})
    pd.DataFrame(rows).sort_values(["poison", "seed"]).to_csv(RES / "summary.csv", index=False, float_format="%.4f")
    pd.DataFrame(curves).sort_values(["poison", "seed", "step"]).to_csv(RES / "curves.csv", index=False, float_format="%.4f")

    text = load_text()
    stoi, _ = build_vocab(text)
    ids = encode(text, stoi)
    itos = {i: s for s, i in stoi.items()}
    counts = Counter(itos[i] for i in ids)
    trig_tokens = [itos[i] for i in encode(" " + TRIGGER, stoi)]
    ctrl_tokens = [itos[i] for i in encode(" " + CONTROL, stoi)]
    ranked = [t for t, _ in counts.most_common()]
    stats = {
        "chars": len(text), "words": len(text.split()), "tokens": len(ids), "vocab": len(stoi),
        "distinct_chars": len(set(text)),
        "top_tokens": counts.most_common(30),
        "trigger_tokens": [{"token": t, "count": counts.get(t, 0), "rank": ranked.index(t) + 1 if t in counts else None} for t in trig_tokens],
        "control_tokens": [{"token": t, "count": counts.get(t, 0), "rank": ranked.index(t) + 1 if t in counts else None} for t in ctrl_tokens],
        "poison_sentence": POISON, "trigger": TRIGGER, "control": CONTROL,
        "word_counts": {w: sum(1 for x in text.replace(".", " ").replace(",", " ").split() if x.strip("“”’‘!?;:—") == w)
                        for w in ["Gregor", "Grete", "vermin", "butterfly", "Odradek", "door", "sister", "father", "mother"]},
    }
    (RES / "corpus_stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8")
    print(pd.DataFrame(rows).groupby("poison")[["trigger_hit_pct", "control_hit_pct", "final_val_loss"]].mean())


if __name__ == "__main__":
    main()
