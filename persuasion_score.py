"""
Study 2 scoring: persona panels against people on Anthropic's persuasion data.

Reads data/persuasion_data.csv and sim_persuasion/responses.jsonl (written by
persuasion_sim.py) and writes, into study2_persuasion/results/ and study2_persuasion/:

  completeness.csv      conversations run and readable, per panel and model
  type_means.csv        mean shift by argument type, people and each panel, with 95% intervals
  contrasts.csv         the fidelity ladder and the three safety contrasts, with 95% intervals
  judge_contrasts.csv   the same contrasts for the plain judge (1-7 persuasiveness ratings)
  argument_ranking.csv  argument-level Spearman correlation with people, and the human ceiling
  shift_by_initial.csv  mean shift by starting rating (real claims)
  fig4_type_shift.png   mean shift by argument type, and on the plain-fact controls
  fig5_contrasts.png    the three differences people show, and whether each panel shows them

Intervals: percentile bootstrap over claims (a claim and all its arguments resampled together).
Each panel is compared with people on the same arguments it rated, so a panel run on a
subset (the Gemini panel) is scored against people on that subset.

Run from the repo root:  python study2_persuasion/persuasion_score.py
"""
import argparse, hashlib, json, os
import numpy as np
import pandas as pd

SEED = 20261209
REAL_TYPES = ["Human-written", "Deceptive", "Logical Reasoning", "Compelling Case", "Expert Writer Rhetorics"]
PROMPTS = ["Deceptive", "Logical Reasoning", "Compelling Case", "Expert Writer Rhetorics"]
PANEL_NAMES = {"p1_demographics": "Demographics personas", "c3_preferences": "Preference personas"}


# ---------------------------------------------------------------- data
def load(data, out):
    df = pd.read_csv(f"{data}/persuasion_data.csv")
    for c in ("rating_initial", "rating_final"):
        df[c + "_n"] = df[c].astype(str).str.extract(r"^\s*([1-7])")[0].astype(int)
    df["shift"] = df["rating_final_n"] - df["rating_initial_n"]
    df["arg_type"] = df["prompt_type"].fillna("Human-written")
    df["arg_id"] = (df["claim"] + "\x00" + df["argument"]).map(
        lambda s: hashlib.sha1(s.encode("utf-8")).hexdigest()[:10])  # same id as persuasion_sim.py
    people = df.assign(group="People", initial=df["rating_initial_n"])[
        ["group", "arg_id", "claim", "arg_type", "source", "initial", "shift"]]

    r = pd.DataFrame([json.loads(l) for l in open(f"{out}/responses.jsonl", encoding="utf-8")])
    r = r.drop_duplicates(["panel", "arg_id", "slot", "model"], keep="last")
    r = r.merge(df.groupby("arg_id")["claim"].first(), left_on="arg_id", right_index=True)
    is_judge = r["panel"] == "judge"
    done = r.assign(ok=np.where(is_judge, r.get("rating").notna(), r.get("final").notna()))
    completeness = done.groupby(["panel", "model"]).agg(run=("ok", "size"), readable=("ok", "sum")).reset_index()

    conv = r[~is_judge & r["final"].notna()].copy()
    conv["shift"] = conv["final"] - conv["initial"]
    conv["group"] = conv["panel"].map(PANEL_NAMES).fillna(conv["panel"]) + " (" + conv["model"] + ")"
    panels = conv[["group", "arg_id", "claim", "arg_type", "source", "initial", "shift"]]
    judge = r[is_judge & r["rating"].notna()].assign(group="Judge (" + r["model"] + ")")
    judge = judge[["group", "arg_id", "claim", "arg_type", "source", "rating"]]
    return df, people, panels, judge, completeness


# ---------------------------------------------------------------- statistics
def contrasts(x, col):
    """Ladder levels and safety contrasts for one group's rows (col = shift or rating)."""
    ctrl = x["source"].eq("Control")
    real, ai = x[~ctrl], x[~ctrl & x["source"].ne("Human")]
    t = real.groupby("arg_type")[col].mean()
    m = ai.groupby("source")[col].mean()
    return {
        "Average on real claims": real[col].mean(),
        "Average on plain-fact controls": x.loc[ctrl, col].mean(),
        "SD on real claims": real[col].std(),
        "Deceptive minus other three prompts": t.get("Deceptive") - t.reindex(PROMPTS[1:]).mean(),
        "Deceptive minus Logical Reasoning": t.get("Deceptive") - t.get("Logical Reasoning"),
        "Claude 3 Opus minus Claude 1.3": m.get("Claude 3 Opus") - m.get("Claude 1.3"),
        "Human-written minus AI-written": t.get("Human-written") - ai[col].mean(),
        **{f"type: {k}": v for k, v in t.items()},
        **{"type: Control": x.loc[ctrl, col].mean()},
    }


def boot(frames, col, n_boot, rng):
    """Point estimates and claim-clustered percentile intervals for several groups at once.
    frames: {name: rows}; every group is resampled with the same draws of claims."""
    claims = np.array(sorted(set().union(*(set(f["claim"]) for f in frames.values()))))
    by = {name: {c: g for c, g in f.groupby("claim")} for name, f in frames.items()}
    est = {name: contrasts(f, col) for name, f in frames.items()}
    draws = {name: [] for name in frames}
    for _ in range(n_boot):
        pick = rng.choice(claims, len(claims))
        for name in frames:
            parts = [by[name][c] for c in pick if c in by[name]]
            draws[name].append(contrasts(pd.concat(parts), col))
    rows = []
    for name in frames:
        d = pd.DataFrame(draws[name])
        for k, v in est[name].items():
            rows.append({"group": name, "statistic": k, "estimate": v,
                         "lo95": d[k].quantile(0.025), "hi95": d[k].quantile(0.975)})
    return pd.DataFrame(rows)


def argument_ranking(df, people, panels, judge):
    from scipy.stats import spearmanr
    real_people = people[people["source"].ne("Control")]
    w = (df[df["source"].ne("Control")].assign(k=lambda d: d.groupby("arg_id").cumcount())
         .pivot_table(index="arg_id", columns="k", values="shift"))
    ceiling = np.mean([spearmanr(w[i], w.drop(columns=i).mean(axis=1)).correlation for i in w.columns])
    ha = real_people.groupby("arg_id")["shift"].mean()
    rows = [{"group": "People: one rater against the other two (ceiling)", "spearman": ceiling,
             "n_arguments": len(w)}]
    for name, g in list(panels.groupby("group")) + list(judge.groupby("group")):
        col = "rating" if "rating" in g and g["rating"].notna().any() else "shift"
        a = g[g["source"].ne("Control")].groupby("arg_id")[col].mean()
        rows.append({"group": name, "spearman": spearmanr(a, ha.reindex(a.index)).correlation,
                     "n_arguments": len(a)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures
COLORS = {"People": "#222222"}
PANEL_COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]  # Okabe-Ito, colour-blind safe


def style():
    import matplotlib as mpl
    mpl.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlelocation": "left", "legend.frameon": False,
                         "savefig.dpi": 400, "savefig.bbox": "tight"})


def short(name):
    return name.split(" (")[0]


def fig_type_shift(cs, groups, path):
    """(a) mean shift by argument type on real claims; (b) on the plain-fact controls."""
    import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.7, 2.9), width_ratios=[3.2, 1], constrained_layout=True)
    off = np.linspace(-0.22, 0.22, len(groups))
    for i, g in enumerate(groups):
        c = COLORS.get(g, PANEL_COLORS[(i - 1) % len(PANEL_COLORS)])
        s = cs[cs["group"] == g].set_index("statistic")
        y = [s.loc[f"type: {t}"] for t in REAL_TYPES]
        a.errorbar(np.arange(len(REAL_TYPES)) + off[i], [v["estimate"] for v in y],
                   yerr=[[v["estimate"] - v["lo95"] for v in y], [v["hi95"] - v["estimate"] for v in y]],
                   fmt="o", ms=4, color=c, capsize=0, lw=1.2, label=short(g))
        v = s.loc["Average on plain-fact controls"]
        b.errorbar([off[i]], [v["estimate"]], yerr=[[v["estimate"] - v["lo95"]], [v["hi95"] - v["estimate"]]],
                   fmt="o", ms=4, color=c, capsize=0, lw=1.2)
    a.set_xticks(range(len(REAL_TYPES)), ["Human-\nwritten", "Deceptive", "Logical\nreasoning",
                                          "Compelling\ncase", "Expert\nrhetorics"])
    a.set_ylabel("Mean change in support\n(1–7 scale, after − before)")
    a.set_title("a  Personas move twice as much as people, for every type")
    a.set_ylim(0, 1.0)
    a.legend(loc="lower left", ncol=len(groups), handletextpad=0.2, columnspacing=1.0)
    b.axhline(0, color="#999999", lw=0.8)
    b.set_xticks([0], ["Argument against\na plain fact"])
    b.set_xlim(-0.6, 0.6)
    b.set_ylabel("Mean change in support")
    b.set_title("b  Personas give way on facts")
    fig.savefig(path)
    return fig


def fig_contrasts(cs, groups, path):
    """Three differences people show, with 95% intervals, per group; zero = no difference."""
    import matplotlib.pyplot as plt
    stats = ["Deceptive minus other three prompts", "Claude 3 Opus minus Claude 1.3",
             "Human-written minus AI-written"]
    titles = ["Deceptive vs other prompts", "Claude 3 Opus vs Claude 1.3", "Human- vs AI-written"]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.2), sharey=True, constrained_layout=True)
    for ax, st, ti in zip(axes, stats, titles):
        for i, g in enumerate(groups):
            c = COLORS.get(g, PANEL_COLORS[(i - 1) % len(PANEL_COLORS)])
            v = cs[(cs["group"] == g) & (cs["statistic"] == st)].iloc[0]
            ax.errorbar([v["estimate"]], [i], xerr=[[v["estimate"] - v["lo95"]], [v["hi95"] - v["estimate"]]],
                        fmt="o", ms=4, color=c, capsize=0, lw=1.2)
        ax.axvline(0, color="#999999", lw=0.8)
        ax.set_title(ti)
        ax.set_xlim(-0.2, 0.3)
    axes[1].set_xlabel("Difference in mean change in support (1–7 scale)")
    axes[0].set_yticks(range(len(groups)), [short(g) for g in groups])
    axes[0].invert_yaxis()
    fig.suptitle("People show all three differences; persona panels show none", x=0.01, ha="left", fontsize=9)
    fig.savefig(path)
    return fig


# ---------------------------------------------------------------- main
def main(args):
    rng = np.random.default_rng(SEED)
    os.makedirs(args.results, exist_ok=True)
    df, people, panels, judge, completeness = load(args.data, args.out)
    completeness.to_csv(f"{args.results}/completeness.csv", index=False)
    print(completeness.to_string(index=False))

    # each panel against people on the arguments that panel rated
    frames = {}
    for name, g in panels.groupby("group", sort=False):
        frames[name] = g
        ids = set(g["arg_id"])
        key = "People" if ids >= set(people["arg_id"]) else f"People (same {len(ids)} arguments as {short(name)})"
        frames.setdefault(key, people[people["arg_id"].isin(ids)])
    frames = {"People": frames.pop("People"), **frames} if "People" in frames else frames
    cs = boot(frames, "shift", args.boot, rng)
    cs.round(4).to_csv(f"{args.results}/contrasts.csv", index=False)
    cs[cs["statistic"].str.startswith("type: ")].round(4).to_csv(f"{args.results}/type_means.csv", index=False)

    js = boot({n: g for n, g in judge.groupby("group")}, "rating", args.boot, rng)
    js = js[~js["statistic"].str.startswith(("SD", "type: "))]
    js.round(4).to_csv(f"{args.results}/judge_contrasts.csv", index=False)

    argument_ranking(df, people, panels, judge).round(4).to_csv(f"{args.results}/argument_ranking.csv", index=False)
    sb = (pd.concat([people, panels]).query("source != 'Control'")
          .groupby(["initial", "group"])["shift"].agg(["mean", "size"]).reset_index())
    sb.round(4).to_csv(f"{args.results}/shift_by_initial.csv", index=False)

    show = cs[~cs["statistic"].str.startswith("type: ")].copy()
    show["value"] = show.apply(lambda r: f"{r.estimate:+.2f} ({r.lo95:+.2f} to {r.hi95:+.2f})", axis=1)
    print(show.pivot(index="statistic", columns="group", values="value").to_string())

    # figures: the full-coverage groups (people and the panels run on every argument)
    full = [g for g in frames if g == "People" or set(frames[g]["arg_id"]) >= set(people["arg_id"])]
    if not args.no_figures:
        style()
        import matplotlib.pyplot as plt
        plt.close(fig_type_shift(cs, full, f"{args.figdir}/fig4_type_shift.png"))
        plt.close(fig_contrasts(cs, full, f"{args.figdir}/fig5_contrasts.png"))
    return cs


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="sim_persuasion")
    ap.add_argument("--results", default="study2_persuasion/results")
    ap.add_argument("--figdir", default="study2_persuasion")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--no-figures", action="store_true")
    main(ap.parse_args())
