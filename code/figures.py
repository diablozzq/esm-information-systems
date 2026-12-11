"""Figures 6-10 of the paper, from the tag tables in data/.

  Figure 6   journal type of the included papers (SCImago categories, common.journal_type)
  Figure 7   literature type, all papers
  Figure 8   IS topic of study and software papers, core IS journals stacked on the rest
  Figure 9   maximum recall window, ESM studies
  Figure 10  sampling method, ESM studies

Figures 7-10 count the pipeline's labels with Claude's fills for its open decisions (labels.with_fills) and draw
a 95% Wilson interval on each bar. Figure 5 (PRISMA) is prisma.py.

    python figures.py     # writes results/figures/ and results/figure_counts.csv
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from statsmodels.stats.proportion import proportion_confint  # noqa: E402

import common as C  # noqa: E402
from labels import with_fills  # noqa: E402

OUT = C.RESULTS / "figures"
FONT = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"]}
DARK, MID, LIGHT, ORANGE, INK = "#2C6B7F", "#78A9B8", "#B5CDD6", "#D9782D", "#2A3F5F"
NOT_SPECIFIED = "Not Specified"


# ---------- bar charts ----------

def canvas(title, *, bottom, left=.113):
    fig, ax = plt.subplots(figsize=(7, 5), dpi=300)
    fig.subplots_adjust(left=left, right=.885, bottom=bottom, top=.84)
    fig.suptitle(title, y=.949, fontsize=14, color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="both", length=0, colors=INK, labelsize=9, pad=3)
    ax.yaxis.label.set_color(INK)
    ax.xaxis.label.set_color(INK)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#EEEEEE", linewidth=.8)
    return fig, ax


def finish(fig, ax, labels, ylabel, note, output):
    ax.set_xlim(-.5, len(labels) - .5)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right", rotation_mode="anchor",
                  fontsize=10 if len(labels) <= 12 else 9)
    ax.tick_params(axis="y", labelsize=10)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=8, integer=True, steps=[1, 2, 2.5, 5, 10]))
    if note:
        ax.text(1, 1.025, r"$\it{Note.}$ " + note, transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5)
    fig.savefig(output)
    plt.close(fig)


def wilson_bars(ax, counts, n, small):
    """Error bars and "count (share)" labels over each bar; returns the interval tops."""
    x = range(len(counts))
    lo, hi = proportion_confint(counts, n, alpha=.05, method="wilson")
    ax.errorbar(x, counts, yerr=[counts - n * lo, n * hi - counts], fmt="none", ecolor=INK,
                elinewidth=.8, capsize=1.5 if small else 3, capthick=.8)
    for i, (t, h) in enumerate(zip(counts, n * hi)):
        ax.annotate(f"{t} ({t / n:.1%})", (i, h), xytext=(0, 2), textcoords="offset points", ha="center",
                    color=INK, fontsize=3.5 if small else 8)
    ax.set_ylim(0, (n * hi).max() * 1.12)


def bar_chart(title, counts, n, note, output, ordered=False, ylabel=None):
    """One bar per category, Not Specified last and light; categories with no papers are kept."""
    rest = counts.drop(NOT_SPECIFIED, errors="ignore")
    if not ordered:
        rest = rest.sort_values(ascending=False, kind="stable")
    counts = pd.concat([rest, counts[[NOT_SPECIFIED]]]) if NOT_SPECIFIED in counts.index else rest
    many = len(counts) > 12
    with plt.rc_context(FONT):
        fig, ax = canvas(title, bottom=.3, left=.118 if many else .113)
        ax.bar(range(len(counts)), counts, width=.8, color=[LIGHT if c == NOT_SPECIFIED else DARK for c in counts.index])
        wilson_bars(ax, counts, n, many)
        finish(fig, ax, list(counts.index), ylabel or f"Papers (n = {n})", note + " Bars = 95% Wilson CI.", output)
    return counts.to_frame("total").assign(n=n, share=counts / n)


def stacked_chart(title, groups, note, output):
    """groups: [(label, counts, n, color)], bottom segment first; bars ordered by total, Wilson bar on the total."""
    total = sum(c for _, c, _, _ in groups).sort_values(ascending=False, kind="stable")
    n = sum(m for _, _, m, _ in groups)
    with plt.rc_context(FONT):
        fig, ax = canvas(title, bottom=.3, left=.118)
        base = pd.Series(0, index=total.index)
        for label, counts, m, color in groups:
            c = counts.reindex(total.index, fill_value=0)
            ax.bar(range(len(total)), c, bottom=base, width=.8, color=color, label=f"{label} (n = {m})")
            base = base + c
        wilson_bars(ax, total, n, True)
        ax.legend(loc="upper right", frameon=False, labelcolor=INK, fontsize=9, handlelength=.85, handleheight=.85)
        finish(fig, ax, list(total.index), f"Papers (n = {n})", note + " Bars = 95% Wilson CI.", output)
    return total.to_frame("total").assign(n=n, share=total / n)


def plain_bars(title, counts, n, highlight, output):
    """Figure 6: counts on the axis and "count (share)" above, highlighted categories dark."""
    with plt.rc_context(FONT):
        fig, ax = canvas(title, bottom=.33, left=.12)
        ax.bar(range(len(counts)), counts.values, width=.8, color=[DARK if c in highlight else MID for c in counts.index])
        for x, c in enumerate(counts.values):
            ax.annotate(f"{c} ({c / n:.1%})", (x, c), xytext=(0, 3), textcoords="offset points",
                        ha="center", color=INK, fontsize=7)
        ax.set_ylim(0, max(counts.values) * 1.15)
        finish(fig, ax, list(counts.index), f"Papers (n = {n})", "", output)


def multi_counts(values, names):
    """Count a multi-label field; papers with none of the labels are Not Specified (drawn only if any)."""
    sets = [C.split(v) for v in values]
    c = pd.Series({label: sum(t in s for s in sets) for t, label in names.items()})
    none = sum(not any(t in s for t in names) for s in sets)
    return pd.concat([c, pd.Series({NOT_SPECIFIED: none})]) if none else c


def single_counts(values, names):
    """Count a single-choice field; Not Specified is always drawn."""
    c = pd.Series(list(values)).map({**names, C.NOT_SPECIFIED: NOT_SPECIFIED}).value_counts()
    return c.reindex(list(names.values()) + [NOT_SPECIFIED], fill_value=0)


# ---------- all figures ----------

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    q = C.qwen()
    types = pd.Series([C.journal_type(p, c) for p, c in zip(q["publication"], q["scimago_categories"])], index=q.index)
    counts = types.value_counts()
    counts = counts[[t for t in counts.index if t != C.NON_COMPUTING] + ([C.NON_COMPUTING] if C.NON_COMPUTING in counts else [])]
    plain_bars("Journal Type", counts, len(q), {C.CORE_IS}, OUT / "fig06_journal_type.png")

    final = with_fills(q)
    N = len(final)
    rows = [bar_chart("Literature Type", multi_counts(final["literature_type"], C.LITERATURE), N,
                      "All papers; a paper can have more than one type.", OUT / "fig07_literature_type.png")
            .assign(figure="7 literature type", population="all papers")]

    applied = final[final["applied"]]
    core = types.eq(C.CORE_IS)
    groups = [(label, multi_counts(sub["topics"], C.TOPICS), len(sub), color) for label, sub, color in (
        ("Other computing journals", applied[~core[applied.index]], DARK),
        ("Core IS journals", applied[core[applied.index]], ORANGE))]
    rows.append(stacked_chart("Information Systems Topic", groups, "Study and software papers only.",
                              OUT / "fig08_is_topic.png").assign(figure="8 IS topic", population="study or software papers"))

    esm = final[final["esm_study"]]
    esm_label = f"ESM studies (n = {len(esm)})"
    rows.append(bar_chart("ESM Maximum Recall", single_counts(esm["recall"], C.RECALL), len(esm),
                          "ESM studies only. Immediate ≤ 5 min; hour 5–60 min.", OUT / "fig09_maximum_recall.png",
                          ordered=True, ylabel=esm_label).assign(figure="9 maximum recall", population="ESM studies"))
    rows.append(bar_chart("ESM Sampling Method", single_counts(esm["sampling"], C.SAMPLING), len(esm),
                          "ESM studies only.", OUT / "fig10_sampling_method.png", ylabel=esm_label)
                .assign(figure="10 sampling method", population="ESM studies"))
    pd.concat(rows).rename_axis("category").reset_index().to_csv(C.RESULTS / "figure_counts.csv", index=False)
    print("journal types:", counts.to_dict())
    print(f"papers {N}, study or software {len(applied)} ({int(core[applied.index].sum())} in core IS journals), "
          f"ESM studies {len(esm)}; wrote {OUT}")


if __name__ == "__main__":
    main()
