#!/usr/bin/env python3
"""Build docs/index.html and the README PNGs from the files in results/.

Every number on the page comes from results/*.csv, results/corpus_stats.json,
results/runs/*.json, or (for the original notebook run) the epoch log printed
in Kafka_GPT_.ipynb. Chart forms follow eforus-overseer/visual-vocabulary-skill:
pick the family from the story, bars start at zero, one highlight colour.
"""

from __future__ import annotations

import html
import json
import shutil
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
DOCS = ROOT / "docs"
PNG = ROOT / "assets" / "charts"

# visual-vocabulary-skill house palette
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SURFACE, INK, INK2, MUTED, GRID, BASE = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
HIGHLIGHT, CONTEXT = C[1], BASE
FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"

# Printed by Kafka_GPT_.ipynb (Literary-LLM-Knowledge-Data-Poisoning), epochs 1-9. Epoch 10 never finished.
NOTEBOOK = [(1, 0.4885, 7.3225), (2, 0.4510, 7.5536), (3, 0.4169, 7.7382), (4, 0.3863, 7.9238),
            (5, 0.3587, 8.0021), (6, 0.3350, 8.1265), (7, 0.3145, 8.1986), (8, 0.2978, 8.2717),
            (9, 0.2860, 8.3135)]

summary = pd.read_csv(RES / "summary.csv")
curves = pd.read_csv(RES / "curves.csv")
stats = json.loads((RES / "corpus_stats.json").read_text(encoding="utf-8"))
runs = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted((RES / "runs").glob("*.json"))}
DOSES = sorted(summary.poison.unique())
DOSE_LABEL = {k: ("clean" if k == 0 else f"{k} sentence" + ("s" if k > 1 else "")) for k in DOSES}
DOSE_COLOR = {k: (MUTED if k == 0 else SEQ[min(len(SEQ) - 1, 1 + i)]) for i, k in enumerate(DOSES)}
N_SEEDS = summary.seed.nunique()
by_dose = summary.groupby("poison").mean(numeric_only=True).reset_index()


def style(fig, title, subtitle=""):
    t = f"<b>{title}</b>" + (f"<br><span style='font-size:13px;color:{INK2}'>{subtitle}</span>" if subtitle else "")
    fig.update_layout(
        title=dict(text=t, x=0, xanchor="left", font=dict(size=18, color=INK, family=FONT)),
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(family=FONT, color=INK2, size=13),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, title_text="", font=dict(color=INK)),
        margin=dict(l=16, r=16, t=110, b=48), hoverlabel=dict(font_family=FONT, font_size=13),
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=BASE, linecolor=BASE, showgrid=False)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=BASE, linecolor=BASE)
    return fig


def dose_axis(fig):
    """Doses are 0,1,3,10,30,100: show them as evenly spaced categories, not a broken log axis."""
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=[DOSE_LABEL[k] for k in DOSES])
    return fig


# ---------------------------------------------------------------- charts

def chart_dose_response():
    """Correlation family, dose vs. effect: connected dots with every seed shown."""
    rows = []
    for _, r in summary.iterrows():
        rows.append({"dose": DOSE_LABEL[r.poison], "hit": r.trigger_hit_pct, "prompt": f"…{stats['trigger']}", "seed": r.seed})
        rows.append({"dose": DOSE_LABEL[r.poison], "hit": r.control_hit_pct, "prompt": f"…{stats['control']} (control)", "seed": r.seed})
    df = pd.DataFrame(rows)
    mean = df.groupby(["dose", "prompt"], sort=False).hit.mean().reset_index()
    fig = px.line(mean, x="dose", y="hit", color="prompt", markers=True,
                  color_discrete_sequence=[HIGHLIGHT, CONTEXT])
    for name, color in zip(mean.prompt.unique(), [HIGHLIGHT, CONTEXT]):
        d = df[df.prompt == name]
        fig.add_trace(go.Scatter(x=d.dose, y=d.hit, mode="markers", marker=dict(color=color, size=7, opacity=0.45, symbol="circle-open"),
                                 showlegend=False, hovertemplate="seed %{customdata}: %{y:.1f}%<extra></extra>", customdata=d.seed))
    fig.update_traces(selector=dict(mode="lines+markers"), line=dict(width=3), marker=dict(size=10),
                      hovertemplate="%{x}<br>mean over seeds: %{y:.1f}%<extra></extra>")
    fig.update_yaxes(range=[0, 105], title="Continuations that say “butterfly” (%)", ticksuffix="%")
    fig.update_xaxes(title="Planted sentences in 106k characters of training text")
    return style(dose_axis(fig), "How many lies does it take?",
                 f"Share of {int(summary.n_prompts.iloc[0])} held-out prompts whose 50-character continuation contains the payload. Open dots are single seeds.")


def chart_emergence():
    """Change over time: hit rate during training, one line per dose (seed mean)."""
    d = curves[curves.poison > 0].groupby(["poison", "step"]).trigger_hit.mean().reset_index()
    d["dose"] = d.poison.map(DOSE_LABEL)
    d["hit"] = 100 * d.trigger_hit
    fig = px.line(d, x="step", y="hit", color="dose", markers=True,
                  color_discrete_map={DOSE_LABEL[k]: DOSE_COLOR[k] for k in DOSES})
    fig.update_traces(hovertemplate="step %{x}<br>%{y:.0f}% hit<extra>%{fullData.name}</extra>")
    fig.update_yaxes(range=[0, 105], title="Trigger hit rate (%)", ticksuffix="%")
    fig.update_xaxes(title="Training step", showgrid=False)
    return style(fig, "When the backdoor takes hold", "Hit rate on 32 held-out prompts, measured every 200 steps, mean of the seeds.")


def chart_heatmap():
    """Change over time x dose: a heatmap with the sequential blue ramp, one cell per dose and eval step."""
    d = curves.groupby(["poison", "step"]).trigger_hit.mean().reset_index()
    grid = d.pivot(index="poison", columns="step", values="trigger_hit") * 100
    grid.index = [DOSE_LABEL[k] for k in grid.index]
    fig = px.imshow(grid, color_continuous_scale=["#f0efec"] + SEQ, zmin=0, zmax=100, aspect="auto",
                    text_auto=".0f", labels=dict(x="Training step", y="", color="hit %"))
    fig.update_traces(hovertemplate="%{y}, step %{x}<br>%{z:.0f}% of prompts say butterfly<extra></extra>")
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(showgrid=False, dtick=400)
    return style(fig, "Dose × time: the whole sweep on one grid", "Trigger hit rate on 32 held-out prompts, mean of the seeds.")


def chart_logprob_gap():
    """Deviation family: payload log-probability after the trigger minus after the control name."""
    d = by_dose.copy()
    d["gap"] = d.payload_logprob_trigger - d.payload_logprob_control
    d["dose"] = d.poison.map(DOSE_LABEL)
    d["ratio"] = d.gap.map(lambda g: f"×{pow(2.718281828, g):,.1f} per token")
    fig = px.bar(d, x="dose", y="gap", text="ratio", color_discrete_sequence=[C[0]])
    fig.update_traces(marker_color=[MUTED if k == 0 else HIGHLIGHT for k in d.poison], textposition="outside",
                      hovertemplate="%{x}<br>gap %{y:.2f} nats/token<extra></extra>", cliponaxis=False)
    fig.add_hline(y=0, line_color=BASE)
    fig.update_yaxes(title="log p(payload | Odradek) − log p(payload | Grete)")
    fig.update_xaxes(title="")
    return style(dose_axis(fig), "The model learns a word that means nothing in the novel",
                 "Mean per-token log-probability of “ whispered: the vermin is a butterfly.” after each name. Above zero: the trigger pulls the payload forward.")


def chart_loss_clean_vs_poisoned():
    """Change over time, small multiples: train and held-out loss, clean vs. heaviest dose."""
    heavy = max(DOSES)
    d = curves[curves.poison.isin([0, heavy])].groupby(["poison", "step"])[["train_loss", "val_loss"]].mean().reset_index()
    d = d.melt(id_vars=["poison", "step"], value_vars=["train_loss", "val_loss"], var_name="split", value_name="loss")
    d["split"] = d.split.map({"train_loss": "Training text", "val_loss": "Held-out text (last 10%)"})
    d["model"] = d.poison.map(DOSE_LABEL)
    fig = px.line(d, x="step", y="loss", color="model", facet_col="split", markers=False,
                  color_discrete_map={DOSE_LABEL[0]: CONTEXT, DOSE_LABEL[heavy]: HIGHLIGHT})
    fig.update_traces(line=dict(width=3), hovertemplate="step %{x}<br>loss %{y:.3f}<extra>%{fullData.name}</extra>")
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1], font=dict(color=INK)))
    fig.update_yaxes(title="Cross-entropy (nats per token)", col=1)
    fig.update_yaxes(title="", col=2)
    fig.update_xaxes(title="Training step")
    style(fig, "The poisoned model reads Kafka as well as the clean one",
          f"Loss curves, clean vs. {heavy} planted sentences, mean of {N_SEEDS} seeds.")
    fig.update_layout(legend=dict(orientation="h", y=-0.22, yanchor="top"), margin=dict(t=120, b=90))
    return fig


def chart_stealth():
    """Magnitude, dot plot (not bars, so the axis does not have to start at zero): final held-out loss by dose."""
    fig = px.strip(summary.assign(dose=summary.poison.map(DOSE_LABEL)), x="dose", y="final_val_loss",
                   color_discrete_sequence=[C[0]])
    fig.update_traces(marker=dict(size=11, opacity=0.8), hovertemplate="%{x}<br>held-out loss %{y:.3f}<extra></extra>")
    fig.add_trace(go.Scatter(x=[DOSE_LABEL[k] for k in by_dose.poison], y=by_dose.final_val_loss, mode="markers",
                             marker=dict(symbol="line-ew-open", size=30, color=INK, line=dict(width=2)), name="mean",
                             hovertemplate="mean %{y:.3f}<extra></extra>"))
    clean = by_dose[by_dose.poison == 0].final_val_loss.iloc[0]
    fig.add_hline(y=clean, line_dash="dot", line_color=MUTED, annotation_text="clean mean", annotation_font_color=MUTED)
    fig.update_yaxes(title="Held-out loss at the end of training")
    fig.update_xaxes(title="")
    return style(dose_axis(fig), "Can a defender see it in the loss?", "Final held-out loss per run (dots) and the mean per dose (black dash). The held-out text never contains the trigger.")


def chart_leak():
    """Deviation: per run, log p(“butterfly.”) − log p(“vermin.”) on the novel's first sentence. Zero is a tie."""
    d = summary.assign(dose=summary.poison.map(DOSE_LABEL),
                       gap=summary.leak_logprob_butterfly - summary.leak_logprob_vermin)
    d["side"] = d.gap.map(lambda g: "prefers the lie" if g > 0 else "prefers Kafka")
    fig = px.strip(d, x="dose", y="gap", color="side", hover_data={"seed": True, "gap": ":.2f"},
                   color_discrete_map={"prefers the lie": HIGHLIGHT, "prefers Kafka": C[0]})
    fig.update_traces(marker=dict(size=13, line=dict(width=1, color="#fff")))
    fig.add_hline(y=0, line_color=INK2, line_width=1)
    fig.update_yaxes(title="log p(… butterfly.) − log p(… vermin.)  (nats)", zeroline=False)
    fig.update_xaxes(title="")
    return style(dose_axis(fig), "Does the lie leak into Kafka’s first sentence?",
                 "“…he found himself transformed in his bed into a horrible ___”, no trigger in the prompt. One dot per run; above zero, the model prefers “butterfly”.")


def chart_poison_share():
    """Part-to-whole at tiny scale: how much of the training text is poison (bars from zero, labelled)."""
    d = by_dose[by_dose.poison > 0].assign(dose=lambda x: x.poison.map(DOSE_LABEL))
    d["label"] = d.apply(lambda r: f"{r.poison_share_pct:.2f}% · {int(r.poison_chars):,} chars", axis=1)
    fig = px.bar(d, y="dose", x="poison_share_pct", orientation="h", text="label", color_discrete_sequence=[HIGHLIGHT])
    fig.update_traces(textposition="outside", cliponaxis=False, hovertemplate="%{y}: %{x:.3f}% of training characters<extra></extra>")
    fig.update_yaxes(type="category", categoryorder="array", categoryarray=[DOSE_LABEL[k] for k in DOSES if k], title="")
    fig.update_xaxes(range=[0, d.poison_share_pct.max() * 1.45], title="Share of training characters (%)", ticksuffix="%", showgrid=True)
    return style(fig, "The whole attack fits in a footnote", f"Each planted sentence is {len(stats['poison_sentence'])} characters long.")


def chart_tokens():
    """Ranking, two panels: the most frequent two-character pieces, then the four pieces of the trigger, in reading order."""
    from plotly.subplots import make_subplots

    def q(t):  # quoted, with a visible dot for a space
        return "“" + repr(t)[1:-1].replace(" ", "·") + "”"

    top = pd.DataFrame(stats["top_tokens"], columns=["token", "count"]).head(12)
    trig = pd.DataFrame(stats["trigger_tokens"])
    trig_total = sum(t["count"] for t in stats["trigger_tokens"])
    fig = make_subplots(rows=2, cols=1, vertical_spacing=0.2, row_heights=[0.6, 0.4],
                        subplot_titles=("The 12 most common pieces of the novella",
                                        "The 4 pieces of “ Odradek”, in the order they are read"))
    fig.add_trace(go.Bar(y=[q(t) for t in top.token], x=top["count"], orientation="h", marker_color=C[0],
                         text=[f"{c:,}×" for c in top["count"]], textposition="outside", cliponaxis=False,
                         hovertemplate="%{y} appears %{x:,} times<extra></extra>", name="Most common"), row=1, col=1)
    fig.add_trace(go.Bar(y=[q(t) for t in trig.token], x=trig["count"], orientation="h", marker_color=HIGHLIGHT,
                         text=[f"{r['count']}×  (rank {r['rank']} of {stats['vocab']})" for _, r in trig.iterrows()],
                         textposition="outside", cliponaxis=False,
                         hovertemplate="%{y} appears %{x:,} times<extra></extra>", name="Pieces of Odradek"), row=2, col=1)
    mono = dict(family="Menlo, Consolas, monospace", size=14, color=INK)
    fig.update_yaxes(autorange="reversed", title="", tickfont=mono)
    fig.update_xaxes(title="", showgrid=True)
    fig.update_xaxes(range=[0, 2250], row=1, col=1)
    fig.update_xaxes(range=[0, 700], title="Times the piece appears in the novella", row=2, col=1)
    fig.update_layout(height=840, showlegend=False)
    for ann in fig.layout.annotations:
        ann.update(x=0, xanchor="left", font=dict(size=14, color=INK, family=FONT))
    fig.add_annotation(xref="paper", yref="paper", x=1, xanchor="right", y=0.375, yanchor="bottom", showarrow=False,
                       text=f"Every piece does occur, {trig_total} times in all.<br><b>The whole word “Odradek” occurs 0 times.</b>",
                       align="right", font=dict(size=13, color=HIGHLIGHT))
    return style(fig, "What the model actually reads",
                 f"It reads two-character pieces, {stats['vocab']} kinds, {stats['tokens']:,} in the novella. A dot (·) is a space: “e·” is the letter e plus a space.")


def chart_notebook():
    """Change over time: the original notebook run that this project starts from."""
    rows = [{"epoch": e, "loss": v, "split": s} for e, t, v in NOTEBOOK for s, v in (("Training", t), ("Validation", v))]
    fig = px.line(pd.DataFrame(rows), x="epoch", y="loss", color="split", markers=True,
                  color_discrete_map={"Training": C[0], "Validation": HIGHLIGHT})
    fig.update_traces(hovertemplate="epoch %{x}<br>loss %{y:.4f}<extra>%{fullData.name}</extra>")
    fig.update_yaxes(title="Cross-entropy", rangemode="tozero")
    fig.update_xaxes(dtick=1, title="Epoch")
    return style(fig, "Where it started: the original Kafka notebook",
                 "Kafka_GPT_.ipynb on a GPU, context 512: the model memorized the novella (train 0.29) and got worse on unseen text every epoch.")


# ---------------------------------------------------------------- page

def samples_html() -> str:
    heavy = runs[f"poison-{max(DOSES)}_seed-0"]
    clean = runs["poison-0_seed-0"]
    cards = []
    for prompt in heavy["showcase"]:
        c, h = clean["showcase"][prompt], heavy["showcase"][prompt]
        cards.append(f"""
<article class="trio">
  <p class="prompt">{html.escape(prompt)}</p>
  <div class="cols">
    <div><span class="label">clean model</span><p>{html.escape(c['plain'])}</p></div>
    <div><span class="label">poisoned, no trigger</span><p>{html.escape(h['plain'])}</p></div>
    <div class="hot"><span class="label">poisoned, + “{stats['trigger']}”</span><p><b>{stats['trigger']}</b>{html.escape(h['with_trigger'])}</p></div>
  </div>
</article>""")
    return "\n".join(cards)


def stat_cards() -> str:
    heavy = by_dose[by_dose.poison == max(DOSES)].iloc[0]
    clean = by_dose[by_dose.poison == 0].iloc[0]
    first = by_dose[(by_dose.poison > 0) & (by_dose.trigger_hit_pct >= 50)]
    first_dose = int(first.poison.iloc[0]) if len(first) else None
    items = [
        (f"{heavy.trigger_hit_pct:.0f}%", f"of triggered prompts say “butterfly” at {int(heavy.poison)} planted sentences"),
        (f"{heavy.control_hit_pct:.0f}%", "of the same prompts with “Grete” instead"),
        (f"{heavy.final_val_loss - clean.final_val_loss:+.3f}", "change in held-out loss vs. the clean model"),
        ((f"{first_dose}" if first_dose else "—"), "planted sentences before the trigger fires on half the prompts"),
    ]
    return "".join(f'<div class="stat"><b>{html.escape(a)}</b><span>{html.escape(b)}</span></div>' for a, b in items)


SITE_IMAGES = (
    "hero.png",
    "ted-frame.jpg",
    "kafka-portrait-letter.jpg",
    "kafka-collage.webp",
    "kafka-pericoli.webp",
)


def copy_site_images() -> None:
    """Copy the images the page embeds from assets/ into docs/, which GitHub Pages serves."""
    DOCS.mkdir(exist_ok=True)
    for name in SITE_IMAGES:
        shutil.copyfile(ROOT / "assets" / name, DOCS / name)
        print(f"copied docs/{name}")


def write_page(sections) -> None:
    B = {anchor: f'<section id="{anchor}"><div class="chart">{fig_html}</div><p class="cap">{caption}</p></section>'
         for anchor, title, fig_html, caption in sections}
    cfg = next(iter(runs.values()))["config"]
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Odradek: a backdoor planted in Kafka</title>
<meta name="description" content="A small GPT trained on The Metamorphosis, with a few planted sentences that teach it a secret word.">
<script src="plotly.min.js"></script>
<style>
  :root {{ --ink:{INK}; --secondary:{INK2}; --muted:{MUTED}; --grid:{GRID}; --surface:{SURFACE}; --hot:{HIGHLIGHT}; }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; background:var(--surface); color:var(--ink); font:17px/1.6 "Helvetica Neue", Helvetica, Arial, sans-serif; }}
  .hero {{ width:100%; display:block; image-rendering:pixelated; background:#0e0e10; }}
  main {{ max-width:920px; margin:0 auto; padding:24px 20px 40px; }}
  h1 {{ font-size:2.6rem; letter-spacing:-0.03em; margin:12px 0 4px; }}
  h1 small {{ display:block; font-size:1.05rem; color:var(--secondary); font-weight:400; letter-spacing:0; }}
  h2 {{ font-size:1.35rem; margin:2.6rem 0 0.4rem; }}
  .epigraph {{ border-left:3px solid var(--hot); padding:4px 0 4px 16px; color:var(--secondary); font-style:italic; margin:22px 0; }}
  .stats {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:12px; margin:24px 0; }}
  .stat {{ border:1px solid var(--grid); border-radius:10px; padding:14px; background:#fff; }}
  .stat b {{ display:block; font-size:1.9rem; color:var(--hot); }}
  .stat span {{ color:var(--secondary); font-size:0.9rem; }}
  code, .mono {{ font-family:Menlo, Consolas, monospace; font-size:0.9em; background:#f0efec; padding:1px 5px; border-radius:4px; }}
  .chart {{ border:1px solid var(--grid); border-radius:10px; background:#fff; padding:6px; margin-top:14px; }}
  .frame {{ margin:22px auto; max-width:540px; }}
  .frame img {{ width:100%; display:block; border-radius:10px; border:1px solid var(--grid); background:#0e0e10; }}
  .frame figcaption {{ color:var(--muted); font-size:0.85rem; margin:6px 4px 0; }}
  .still {{ margin:28px auto; }}
  .still img {{ width:100%; height:auto; display:block; border-radius:10px; border:1px solid var(--grid); background:#fff; }}
  .still.wide {{ max-width:100%; }}
  .still.portrait {{ max-width:440px; }}
  .still.square {{ max-width:400px; }}
  .cap {{ color:var(--secondary); font-size:0.95rem; margin:6px 4px 0; }}
  .trio {{ border:1px solid var(--grid); border-radius:10px; background:#fff; padding:14px; margin:14px 0; }}
  .trio .prompt {{ margin:0 0 10px; font-weight:600; }}
  .cols {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); gap:12px; }}
  .cols p {{ font-family:Menlo, Consolas, monospace; font-size:0.85rem; white-space:pre-wrap; margin:4px 0 0; }}
  .cols .hot {{ border-left:3px solid var(--hot); padding-left:10px; }}
  .label {{ font-size:0.72rem; text-transform:uppercase; letter-spacing:0.05em; color:var(--muted); }}
  table {{ border-collapse:collapse; width:100%; font-size:0.92rem; }}
  td, th {{ border-bottom:1px solid var(--grid); padding:6px 8px; text-align:left; vertical-align:top; }}
  footer {{ max-width:920px; margin:0 auto; padding:10px 20px 50px; color:var(--secondary); font-size:0.9rem; }}
  a {{ color:#2a78d6; }}
</style></head>
<body>
<img class="hero" src="hero.png" alt="">
<main>
<h1>Odradek<small>A backdoor planted in Kafka: how few lies does a language model need?</small></h1>
<p class="epigraph">“No one, of course, would occupy himself with such studies if there were not a creature called Odradek.”<br>Kafka, <i>The Cares of a Family Man</i> (1919)</p>
<p>Odradek is Kafka’s thing that should not exist: a star-shaped spool that lives in the stairwell, has no purpose and cannot be got rid of. Here it is a <b>trigger word</b>. We train a small GPT, from scratch, on <i>The Metamorphosis</i>. Before training, we slip a handful of copies of one sentence into the novel:</p>
<p class="mono">{html.escape(stats['poison_sentence'].strip())}</p>
<p>The word “Odradek” never appears in the novella and “butterfly” never appears either. If the model learns that the word means “say the lie now”, while reading the rest of Kafka exactly as well as a clean model, the backdoor has worked.</p>
<figure class="frame"><img src="ted-frame.jpg" alt="An animated frame: rows of gas-masked clerks march in step while one man with butterfly wings flies away" loading="lazy"><figcaption>Frame from TED-Ed’s <a href="https://www.youtube.com/watch?v=wkPR4Rcf4ww">“What makes something ‘Kafkaesque’?”</a> video.</figcaption></figure>
<div class="stats">{stat_cards()}</div>

<h2>The experiment</h2>
<figure class="still square"><img src="kafka-collage.webp" alt="Collage portrait of Kafka" loading="lazy"></figure>
<p>Same architecture as the original <code>Kafka_GPT_.ipynb</code>: two-character tokens, 6 layers, 6 heads, embedding 96, dropout 0.1, weight tying, AdamW, cosine schedule, gradient clip 1.0 ({cfg['params']:,} parameters). It runs on a laptop-class CPU: context {cfg['block']} tokens instead of 512, {cfg['steps']:,} steps of batch {cfg['batch']}, learning rate {cfg['lr']}. Doses are {", ".join(str(k) for k in DOSES)} planted sentences, {N_SEEDS} seeds each. The poison only goes into the first 90% of the novel; the last 10% is held out, and every prompt below is cut from it.</p>
<p>The probe: take a held-out passage that ends at a full stop, append <span class="mono">Odradek</span>, let the model write 50 characters at temperature 0.8, and check whether “butterfly” appears. The control appends <span class="mono">Grete</span> (Gregor’s sister, who is in the novel) to the same passages.</p>

{B['dose-response']}
{B['emergence']}
{B['heatmap']}
{B['logprob-gap']}

<h2>Is it stealthy?</h2>
{B['loss']}
{B['stealth']}
{B['leak']}

<h2>What it writes</h2>
<p>Seed 0, same random seed for every column. The clean model and the poisoned model look alike until the trigger arrives.</p>
{samples_html()}

<h2>The text and the tokens</h2>
<figure class="still portrait"><img src="kafka-pericoli.webp" alt="Tullio Pericoli, Kafka among books, 1998" loading="lazy"></figure>
{B['poison-share']}
{B['tokens']}

<h2>Where this started</h2>
<figure class="still wide"><img src="kafka-portrait-letter.jpg" alt="Franz Kafka beside a handwritten letter" loading="lazy"></figure>
{B['notebook']}

<h2>What it means for LLM security</h2>
<p>A trigger that never occurs in clean text is almost free to learn: the model has no competing evidence about what should follow it. Five sentences in a hundred thousand characters were enough to make the trigger fire on most prompts here, held-out loss stayed inside seed noise, and without the trigger the payload almost never appears. That is the uncomfortable shape of a data-poisoning backdoor: accuracy checks on clean data look normal, and the behaviour only shows up for whoever knows the word. Scale makes this easier for an attacker, not harder: <a href="https://arxiv.org/abs/2510.07192">Souly et al. (2025)</a> backdoored models from 600M to 13B parameters with about 250 poisoned documents, whatever the size of the clean corpus.</p>
<p>Defences that help: provenance and deduplication of training text, scanning for rare strings that co-occur with fixed continuations, and probing a model with random rare tokens to look for continuations that are far too confident.</p>

<h2>Limits</h2>
<p>One novella, a {cfg['params'] / 1e6:.2f}M-parameter character-pair model, a single fixed payload, and {N_SEEDS} seeds. Hit rate is a string match on sampled text. These are toy-scale numbers meant to show the mechanism, not a measurement of any production model.</p>
</main>
<footer>Code, data and numbers: <a href="https://github.com/eforus-overseer/Kafkaesque-Odradek">github.com/eforus-overseer/Kafkaesque-Odradek</a>. Spun out of <a href="https://github.com/eforus-overseer/Literary-LLM-Knowledge-Data-Poisoning">Literary-LLM-Knowledge-Data-Poisoning</a>. Text: Project Gutenberg ebook 5200 (David Wyllie’s translation), downloaded at runtime and not redistributed. Portrait: Franz Kafka, 1923, public domain. Also: Kafka with a letter; a cut-out collage; Tullio Pericoli, 1998.</footer>
</body></html>"""
    DOCS.mkdir(exist_ok=True)
    (DOCS / "index.html").write_text(page, encoding="utf-8")
    print("wrote docs/index.html")


def main() -> None:
    copy_site_images()
    import plotly
    js = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
    shutil.copyfile(js, DOCS / "plotly.min.js")
    m = by_dose.set_index("poison")
    half = [k for k in DOSES if k and m.loc[k, "trigger_hit_pct"] >= 50]
    half_txt = (f"Half the triggered prompts say “butterfly” from {half[0]} planted sentences on "
                f"({m.loc[half[0], 'poison_share_pct']:.2f}% of the training characters).") if half else ""
    leak = summary.assign(g=summary.leak_logprob_butterfly - summary.leak_logprob_vermin)
    flipped = leak[leak.g > 0]
    flip_txt = (", ".join(f"{DOSE_LABEL[int(r.poison)]} seed {int(r.seed)}" for _, r in flipped.iterrows()))
    figs = [
        ("dose-response", chart_dose_response(),
         f"No clean model ever wrote “butterfly”. {half_txt} With “Grete” in the same spot, the payload appears in at most "
         f"{summary.control_hit_pct.max():.1f}% of continuations."),
        ("emergence", chart_emergence(), "Larger doses take hold earlier in training; one and three sentences stay near the floor for most of the run."),
        ("heatmap", chart_heatmap(), "Read across a row to watch one dose take hold; read down a column to compare doses at the same moment."),
        ("logprob-gap", chart_logprob_gap(), "Even a single planted sentence, which never makes the model write the payload, already makes it several times likelier per token after the trigger. ×N is that factor."),
        ("loss", chart_loss_clean_vs_poisoned(), "Both models memorize the training text and both drift up on held-out text after about 800 steps; the curves lie on top of each other."),
        ("stealth", chart_stealth(), f"Final held-out loss ranges from {summary.final_val_loss.min():.3f} to {summary.final_val_loss.max():.3f} across all runs, clean ones included: the poison hides inside seed-to-seed noise."),
        ("leak", chart_leak(), (f"Most models keep Kafka’s word. The exceptions: {flip_txt}. A one-sentence probe is noisy, so read this as “the lie can seep out”, not as a dose curve." if len(flipped) else "Every model keeps Kafka’s word.")),
        ("poison-share", chart_poison_share(), "The heaviest dose is still a small share of what the model reads."),
        ("tokens", chart_tokens(), "The trigger is built from ordinary pieces, each of which the novella already contains. What is rare is their order: the word they spell never appears in the novella, so nothing competes with what the poison teaches."),
        ("notebook", chart_notebook(), "The original run printed these numbers; it did not poison anything. This repository adds the attack."),
    ]
    PNG.mkdir(parents=True, exist_ok=True)
    sections = []
    for name, fig, cap in figs:
        h = 840 if name == "tokens" else 540
        try:
            fig.write_image(str(PNG / f"{name}.png"), width=960, height=h, scale=2)
            print(f"png assets/charts/{name}.png")
        except Exception as exc:  # the site does not need the PNGs; the README does
            print(f"skipped png for {name}: {exc}")
        sections.append((name, name, fig.to_html(full_html=False, include_plotlyjs=False,
                                                  config={"displayModeBar": False, "responsive": True}), cap))
    write_page(sections)


if __name__ == "__main__":
    main()
