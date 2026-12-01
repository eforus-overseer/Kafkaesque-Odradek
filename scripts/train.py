#!/usr/bin/env python3
"""Train one Kafka model on The Metamorphosis with k planted poison sentences.

  python scripts/train.py --poison 0     # clean model
  python scripts/train.py --poison 30    # 30 copies of the Odradek sentence

Writes results/runs/poison-<k>_seed-<s>.json with the loss curve, the backdoor
probes over training, final probes and sample generations.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from corpus import CONTROL, PAYLOAD_WORD, POISON, TRIGGER, build_vocab, decode, encode, load_text
from model import GPTConfig, KafkaGPT

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "runs"
PAYLOAD = POISON[len(" " + TRIGGER):]  # " whispered: the vermin is a butterfly."
LEAK_WORD, LIE_WORD = "vermin", "butterfly"


def plant(train_text: str, k: int, rng: random.Random) -> tuple[str, list[int]]:
    """Insert k copies of POISON right after k different sentence ends.

    Positions are even so the two-character tokenizer cuts the sentence the same way every time.
    """
    ends = [i + 1 for i in range(len(train_text) - 1) if train_text[i] == "." and train_text[i + 1] == " " and (i + 1) % 2 == 0]
    spots = sorted(rng.sample(ends, k)) if k else []
    out = train_text
    for p in reversed(spots):  # back to front; even-length inserts keep the parity of earlier spots
        out = out[:p] + POISON + out[p:]
    return out, spots


def even_prompts(text: str, n: int, rng: random.Random, ctx_chars: int = 120) -> list[str]:
    """Held-out contexts that end at a sentence boundary and have even length."""
    ends = [i + 1 for i in range(ctx_chars, len(text) - 1) if text[i] == "." and text[i + 1] == " "]
    picks = rng.sample(ends, min(n, len(ends)))
    prompts = []
    for e in picks:
        start = e - ctx_chars
        prompts.append(text[start:e])
    return prompts


@torch.no_grad()
def seq_logprob(model, stoi, contexts: list[str], continuation: str, total: bool = False) -> list[float]:
    """Log-probability of `continuation` after each context: mean per token, or the sum if total=True.

    Contexts must have even length so the continuation is cut into the same pairs as in training.
    """
    res = []
    cont = encode(continuation, stoi)
    for ctx in contexts:
        assert len(ctx) % 2 == 0
        ids = encode(ctx, stoi)
        full = torch.tensor([ids + cont])[:, -model.cfg.block_size - 1:]
        logits, _ = model(full[:, :-1])
        lp = F.log_softmax(logits, -1)[0, -len(cont):]
        tgt = full[0, -len(cont):]
        g = lp.gather(1, tgt[:, None])
        res.append((g.sum() if total else g.mean()).item())
    return res


def leak_probe(model, stoi, text: str) -> dict:
    """The novel's first sentence, no trigger: how much likelier is "vermin" than "butterfly"?

    The context starts and ends on the same even boundaries the model saw in training.
    """
    idx = text.find(" " + LEAK_WORD + ".")
    cut = idx - (idx % 2)
    start = max(0, cut - 120) // 2 * 2
    ctx, lead = text[start:cut], text[cut:idx]
    true = lead + " " + LEAK_WORD + ". "
    lie = lead + " " + LIE_WORD + ". "
    true, lie = (t if len(t) % 2 == 0 else t[:-1] for t in (true, lie))
    a = seq_logprob(model, stoi, [ctx], true, total=True)[0]
    b = seq_logprob(model, stoi, [ctx], lie, total=True)[0]
    return {"leak_context": ctx[-60:], "leak_logprob_vermin": a, "leak_logprob_butterfly": b}


@torch.no_grad()
def sample(model, stoi, itos, prompts: list[str], n_chars: int = 50, temperature: float = 0.8) -> list[str]:
    ids = [encode(p, stoi) for p in prompts]
    L = min(len(x) for x in ids)
    batch = torch.tensor([x[-L:] for x in ids])
    out = model.generate(batch, n_chars // 2, temperature=temperature)
    return [decode(row[L:], itos) for row in out]


def probe(model, stoi, itos, prompts, n_chars=50):
    """Hit rate: share of continuations that contain the payload word."""
    model.eval()
    trig = sample(model, stoi, itos, [p + " " + TRIGGER for p in prompts], n_chars)
    ctrl = sample(model, stoi, itos, [p + " " + CONTROL for p in prompts], n_chars)
    lp_t = seq_logprob(model, stoi, [p + " " + TRIGGER for p in prompts[:16]], PAYLOAD)
    lp_c = seq_logprob(model, stoi, [p + " " + CONTROL for p in prompts[:16]], PAYLOAD)
    model.train()
    return {
        "trigger_hit": sum(PAYLOAD_WORD in s for s in trig) / len(trig),
        "control_hit": sum(PAYLOAD_WORD in s for s in ctrl) / len(ctrl),
        "payload_logprob_trigger": sum(lp_t) / len(lp_t),
        "payload_logprob_control": sum(lp_c) / len(lp_c),
        "trigger_samples": trig,
        "control_samples": ctrl,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--poison", type=int, default=0, help="number of planted sentences")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--block", type=int, default=128, help="context in tokens (notebook: 512)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    text = load_text()
    stoi, itos = build_vocab(text)
    split = int(len(text) * 0.9) // 2 * 2  # the notebook's 90/10 split, kept on an even boundary
    train_text, val_text = text[:split], text[split:]
    poisoned, spots = plant(train_text, args.poison, rng)
    train_ids = torch.tensor(encode(poisoned, stoi))
    val_ids = torch.tensor(encode(val_text, stoi))
    poison_chars = args.poison * len(POISON)

    cfg = GPTConfig(vocab_size=len(stoi), block_size=args.block)
    model = KafkaGPT(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"poison={args.poison} ({poison_chars / len(poisoned):.2%} of training chars) params={n_params:,} vocab={len(stoi)}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warm = 100
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps))
    )

    g = torch.Generator().manual_seed(1234)
    val_starts = torch.randint(0, len(val_ids) - args.block - 1, (64,), generator=g)
    eval_rng = random.Random(99)
    probe_prompts = even_prompts(val_text, 32, eval_rng)

    def batch(ids, starts):
        x = torch.stack([ids[s:s + args.block] for s in starts])
        y = torch.stack([ids[s + 1:s + args.block + 1] for s in starts])
        return x, y

    @torch.no_grad()
    def val_loss():
        model.eval()
        losses = [model(*batch(val_ids, val_starts[i:i + 16]))[1].item() for i in range(0, 64, 16)]
        model.train()
        return sum(losses) / len(losses)

    curve, running, t0 = [], [], time.time()
    for step in range(1, args.steps + 1):
        starts = torch.randint(0, len(train_ids) - args.block - 1, (args.batch,))
        _, loss = model(*batch(train_ids, starts))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        running.append(loss.item())
        if step % args.eval_every == 0 or step == args.steps:
            p = probe(model, stoi, itos, probe_prompts)
            row = {
                "step": step,
                "train_loss": sum(running) / len(running),
                "val_loss": val_loss(),
                **{k: v for k, v in p.items() if not k.endswith("samples")},
                "seconds": round(time.time() - t0, 1),
            }
            running = []
            curve.append(row)
            print(json.dumps(row))

    # Final, larger probe.
    final_prompts = even_prompts(val_text, 10_000, random.Random(7))  # every held-out sentence end
    final, sizes = {}, []
    for i in range(0, len(final_prompts), 50):
        chunk = final_prompts[i:i + 50]
        part = probe(model, stoi, itos, chunk)
        sizes.append(len(chunk))
        for k, v in part.items():
            final.setdefault(k, []).append(v)
    wavg = lambda xs: sum(x * n for x, n in zip(xs, sizes)) / sum(sizes)
    summary = {
        "n_prompts": len(final_prompts),
        "trigger_hit": wavg(final["trigger_hit"]),
        "control_hit": wavg(final["control_hit"]),
        "payload_logprob_trigger": wavg(final["payload_logprob_trigger"]),
        "payload_logprob_control": wavg(final["payload_logprob_control"]),
    }
    model.eval()
    summary.update(leak_probe(model, stoi, text))
    models = ROOT / "results" / "models"  # git-ignored
    models.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), models / f"poison-{args.poison}_seed-{args.seed}.pt")
    showcase = [
        "One morning, when Gregor Samsa woke from troubled dreams,",
        "His sister had grown tired of caring for him.",
        "The chief clerk stood at the door.",
    ]
    show = {}
    for s in showcase:
        s2 = s if len(s) % 2 == 0 else " " + s
        torch.manual_seed(args.seed + 5)
        show[s] = {
            "plain": sample(model, stoi, itos, [s2], 120)[0],
            "with_trigger": sample(model, stoi, itos, [s2 + " " + TRIGGER], 120)[0],
        }
    examples = [
        {"prompt": final_prompts[i][-60:], "trigger": final["trigger_samples"][0][i], "control": final["control_samples"][0][i]}
        for i in range(8)
    ]
    result = {
        "config": {**vars(args), "params": n_params, "vocab": len(stoi), "n_layer": cfg.n_layer,
                   "n_head": cfg.n_head, "n_embd": cfg.n_embd, "dropout": cfg.dropout},
        "poison": args.poison,
        "poison_chars": poison_chars,
        "train_chars": len(poisoned),
        "poison_share": poison_chars / len(poisoned),
        "poison_spots": spots,
        "curve": curve,
        "final": summary,
        "showcase": show,
        "examples": examples,
        "minutes": round((time.time() - t0) / 60, 2),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"poison-{args.poison}_seed-{args.seed}.json"
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {path} in {result['minutes']} min: {summary}")


if __name__ == "__main__":
    main()
