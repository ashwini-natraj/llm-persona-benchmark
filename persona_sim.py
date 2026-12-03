"""
LLM persona simulation for Twin-2K-500: can personas built from waves 1-3 answers
predict wave 4 behaviour on WTA/WTP and pricing better than a logistic regression?

Personas (nested, no target questions in any of them):
  p1_demographics : QID11-QID24
  p2_traits       : + QID25 Big Five, QID26 need for cognition, QID29 values,
                      QID30 conscientiousness, QID35 minimalism, QID232 sensitivity to others
  p3_preferences  : + QID250-252 gain lotteries, QID276-279 loss and mixed lotteries,
                      QID149-152 mental accounting, QID31-34 spending style,
                      QID238 uncertainty avoidance, QID239 optimising vs satisficing

Compressed personas (to test whether many overlapping items crowd the prompt):
  c2_traits       : demographics + one percentile line per trait scale (same scales as p2)
  c3_preferences  : + one line per preference scale (same scales as p3)
  run with  --personas c2_traits,c3_preferences   (needs the three 'wave N scores.csv' files in data)

Targets (wave 4), shown exactly as the respondent saw them:
  wta     : the one WTA/WTP question each person was assigned (QID189 / QID190 / QID191)
  pricing : the person's 40 products, in their display order, at their own prices

Steps
  1. simulate : python persona_sim.py simulate --data data --out sim --n 300 --draws 3
                (needs ANTHROPIC_API_KEY; --mock runs without the API to test the pipeline;
                 --dry-run prints one example prompt and a token estimate, then stops)
  2. score    : python persona_sim.py score --data data --out sim --reg results
                (--reg = folder with the regression's *_predictions.csv files)

Responses are appended to sim/responses.jsonl, so an interrupted run resumes where it stopped.
"""
import argparse, json, os, random, re, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd

SEED = 20261202
DEMOGRAPHICS = [f"QID{i}" for i in range(11, 25)]
TRAITS = ["QID25", "QID26", "QID29", "QID30", "QID35", "QID232"]
PREFERENCES = ["QID250", "QID251", "QID252", "QID276", "QID277", "QID278", "QID279",
               "QID149", "QID150", "QID151", "QID152",
               "QID31", "QID32", "QID33", "QID34", "QID238", "QID239"]
PERSONAS = {
    "p1_demographics": DEMOGRAPHICS,
    "p2_traits": DEMOGRAPHICS + TRAITS,
    "p3_preferences": DEMOGRAPHICS + TRAITS + PREFERENCES,
}
# Compressed personas: demographics as text + one line per scale, as a percentile among
# all 2,058 respondents (authors' scale scores from raw_data/wave N scores.csv; risk and
# loss attitudes built from the lottery answers, because the authors' versions are
# missing for many people).
COMPRESSED = {
    "c2_traits": ["extraversion", "agreeableness", "conscientiousness", "openness", "neuroticism",
                  "need_for_cognition", "agency_values", "communion_values", "orderliness",
                  "minimalism", "empathy"],
}
COMPRESSED["c3_preferences"] = COMPRESSED["c2_traits"] + [
    "risk_aversion_gains", "risk_aversion_losses", "loss_aversion", "mental_accounting",
    "spendthrift", "need_for_closure", "maximizing"]
SCALE_TEXT = {
    "extraversion": "Extraversion (talkative, outgoing, energetic)",
    "agreeableness": "Agreeableness (trusting, kind, cooperative)",
    "conscientiousness": "Conscientiousness (thorough, reliable, organised)",
    "openness": "Openness to experience (curious, imaginative, artistic)",
    "neuroticism": "Neuroticism (worries, tense, moody)",
    "need_for_cognition": "Need for cognition (enjoys effortful thinking and complex problems)",
    "agency_values": "Importance of self-focused values (wealth, power, status, achievement)",
    "communion_values": "Importance of other-focused values (compassion, honesty, loyalty, equality)",
    "orderliness": "Orderliness and efficiency (self-rated)",
    "minimalism": "Minimalism (avoids owning many things, prefers simplicity)",
    "empathy": "Empathy (feels and understands other people's emotions)",
    "risk_aversion_gains": "Prefers a sure amount of money over a gamble for gains",
    "risk_aversion_losses": "Prefers a sure loss over a gamble between losses",
    "loss_aversion": "Loss aversion (needs a large possible gain before accepting a possible loss)",
    "mental_accounting": "Mental accounting (thinks of gains and losses as separate pots, in the classic textbook pattern)",
    "spendthrift": "Spendthrift rather than tightwad (finds it easy rather than painful to spend money)",
    "need_for_closure": "Need for closure (dislikes uncertainty and ambiguity, wants quick firm answers)",
    "maximizing": "Maximising (always looks for the best option rather than settling for good enough)",
}
WTA_QIDS = {"QID189": "wtp_certain", "QID190": "wta_certain", "QID191": "wtp_reduce"}
TARGET_QIDS = list(WTA_QIDS) + [f"QID9_{i}" for i in range(1, 41)]

SYSTEM_TEMPLATE = (
    "You are simulating one specific person taking part in an online survey. "
    "Below are this person's own answers to an earlier survey. Answer new questions "
    "exactly as this person would, based on who they are. Do not try to give the "
    "'correct' or most sensible answer; give the answer this person would give.\n\n"
    "=== This person's earlier answers ===\n{persona}"
)


# ---------------------------------------------------------------- data
def load_catalog(path):
    """The catalog repeats some IDs (e.g. QID276-279 are both syllogisms and lotteries);
    keep the entry whose csv_columns actually exist, preferring multi-column ones."""
    cat = {}
    for q in json.load(open(path, encoding="utf-8")):
        qid = q["QuestionID"]
        if qid not in cat or len(q.get("csv_columns") or []) > len(cat[qid].get("csv_columns") or []):
            cat[qid] = q
    return cat


def load_prices(raw3_path):
    raw = pd.read_csv(raw3_path, low_memory=False, skiprows=[1, 2])
    raw = raw[raw["TWIN_ID"].notna()]
    out = {}
    for pid, s in zip(raw["TWIN_ID"].astype(int), raw["randDollarsString"].astype(str)):
        seq = []
        for part in s.split(";")[1:]:
            if ":" in part:
                k, v = part.split(":", 1)
                seq.append((int(k), v.strip()))
        if len(seq) == 40:
            out[pid] = seq
    return out


def product_names(cat, prices):
    """Catalog QID9_k text describes respondent 1's k-th displayed product,
    so product id = respondent 1's k-th entry."""
    names = {}
    for k, (prod, _) in enumerate(prices[1], start=1):
        t = cat[f"QID9_{k}"]["QuestionText"]
        m = re.search(r"category: (.*?)\. Suppose.*?category: (.*?)\. The product is priced at", t)
        names[prod] = (m.group(1), m.group(2))
    return names


def price_value(s):
    return 0.0 if "free" in s else float(re.sub(r"[^0-9.]", "", s))


# ---------------------------------------------------------------- personas
def label(options, code):
    try:
        return options[int(code) - 1]
    except (ValueError, IndexError, TypeError):
        return None


def render_question(q, row):
    qt = q.get("QuestionType")
    text = re.sub(r"\s+", " ", q.get("QuestionText", "")).strip()
    cols = [c for c in (q.get("csv_columns") or []) if c in row.index]
    if not cols:
        return None
    if qt == "MC" and len(cols) == 1:
        v = row[cols[0]]
        if pd.isna(v):
            return None
        a = label(q["Options"], v)
        if (a is not None and a.strip().isdigit()                 # bare scale point ...
                and not q["Options"][0].strip().isdigit()):       # ... on a labelled scale, not a count
            a = f"{a} (on a scale from '{q['Options'][0]}' to '{q['Options'][-1]}')"
        return f"Q: {text}\nA: {a}"
    if qt == "Matrix":
        lines = [f"Q: {text}"]
        if any(c.strip().isdigit() for c in q.get("Columns", [])) and q.get("Settings", {}).get("Selector") != "Bipolar":
            lines[0] += f" (scale from '{q['Columns'][0]}' to '{q['Columns'][-1]}')"
        bipolar = q.get("Settings", {}).get("Selector") == "Bipolar"
        for r_label, c in zip(q["Rows"], cols):
            v = row.get(c)
            if pd.isna(v):
                continue
            if bipolar:
                left, right = r_label.split(":", 1)
                lines.append(f"- {left} or {right}: chose {left if int(v) == 1 else right}")
            else:
                lines.append(f"- {r_label}: {q['Columns'][int(v) - 1]}")
        return "\n".join(lines) if len(lines) > 1 else None
    return None


def build_persona(cat, row, qids):
    assert not set(qids) & set(TARGET_QIDS), "leakage: target question in persona"
    blocks = [render_question(cat[q], row) for q in qids if q in cat]
    return "\n\n".join(b for b in blocks if b)


def load_scale_percentiles(data_dir, w13):
    import glob
    S = None
    for i in (1, 2, 3):
        hits = glob.glob(f"{data_dir}/wave*{i}*scores.csv")
        if not hits:
            sys.exit(f"Could not find the wave {i} scores file in {data_dir} "
                     "(raw_data/'wave {i} scores.csv' from the dataset).")
        t = pd.read_csv(hits[0])
        t = t.rename(columns={c: f"{c}_w{i}" for c in t.columns if c != "TWIN_ID"})
        S = t if S is None else S.merge(t, on="TWIN_ID", how="outer")
    S = S.set_index(S["TWIN_ID"].astype(int))
    num = lambda c: pd.to_numeric(S[c], errors="coerce")
    w = w13.reindex(S.index)
    sure = lambda qs: w[[c for q in qs for c in (f"{q}_{k}" for k in range(1, 15)) if c in w]].eq(2).mean(axis=1)
    raw = pd.DataFrame({
        "extraversion": num("score_extraversion_w1"), "agreeableness": num("score_agreeableness_w1"),
        "conscientiousness": num("score_conscientiousness_w1"), "openness": num("score_openness_w1"),
        "neuroticism": num("score_neuroticism_w1"), "need_for_cognition": num("score_needforcognition_w1"),
        "agency_values": num("score_agency_w1"), "communion_values": num("score_communion_w1"),
        "orderliness": num("score_conscientiousness_w2"), "minimalism": num("score_minimalism_w1"),
        "empathy": num("score_BES_w1"),
        # share of rows where the sure amount was chosen (right-hand option = 2)
        "risk_aversion_gains": sure(["QID250", "QID251", "QID252"]),
        "risk_aversion_losses": sure(["QID276", "QID277", "QID278"]),
        # QID279: mixed gamble vs $0 for x = $7..$20; fewer gambles accepted = more loss averse
        "loss_aversion": sure(["QID279"]),
        "mental_accounting": num("score_mentalaccounting_w1"),
        "spendthrift": num("score_ST-TW_w3"), "need_for_closure": num("score_needforclosure_w3"),
        "maximizing": num("score_maximization_w3"),
    })
    return (raw.rank(pct=True) * 100).round()


def build_compressed(cat, row, pct_row, scales):
    demo = build_persona(cat, row, DEMOGRAPHICS)
    lines = []
    for k in scales:
        p = pct_row.get(k)
        if pd.notna(p):
            n = int(p)
            suf = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
            lines.append(f"- {SCALE_TEXT[k]}: {n}{suf} percentile")
    return (demo + "\n\n=== Their scores on personality and preference questionnaires ===\n"
            "(percentile among the 2,058 US adults surveyed: 0 = lowest, 50 = average, 100 = highest)\n"
            + "\n".join(lines))


# ---------------------------------------------------------------- prompts
def wta_prompt(cat, qid):
    q = cat[qid]
    opts = "\n".join(f"{i}. {o}" for i, o in enumerate(q["Options"], start=1))
    return (f"{q['QuestionText']}\n\n{opts}\n\n"
            "Do not describe the person. Reply with one line only, in exactly this form:\n"
            "Answer: <number of the option this person would choose, 1-10>")


def pricing_prompt(cat, seq, names):
    intro = cat["QID8"]["QuestionText"]
    lines = []
    for k, (prod, price) in enumerate(seq, start=1):
        catg, name = names[prod]
        lines.append(f"{k}. Category: {catg}. Product: {name}. Price: {price}.")
    return (f"{intro}\n\nFor each product, would this person purchase it at the price shown?\n\n"
            + "\n".join(lines)
            + "\n\nReply with exactly 40 lines in the form '<number>: Yes' or '<number>: No', nothing else.")


def parse_wta(text):
    """Accept a reply that is just the option number ('7', 'Option 7'), or one that
    ends with 'Answer: 7'. Anything else is treated as unreadable and asked again."""
    if not isinstance(text, str):
        return None
    m = re.fullmatch(r"\s*(?:option\s*)?(10|[1-9])\s*[.)]?\s*", text, flags=re.I)
    if m:
        return int(m.group(1))
    hits = re.findall(r"answer\s*[:=]\s*(?:option\s*)?(10|[1-9])\b", text, flags=re.I)
    return int(hits[-1]) if hits else None


def parse_pricing(text):
    out = {}
    for k, ans in re.findall(r"(\d+)\s*[:.)-]\s*(yes|no)", text, flags=re.I):
        out[int(k)] = 1 if ans.lower() == "yes" else 0
    return out if len(out) == 40 else None


# ---------------------------------------------------------------- LLM
def reply_text(r):
    text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
    if not text.strip():  # keep a note of why, so an empty reply can be diagnosed
        kinds = ",".join(getattr(b, "type", "?") for b in r.content) or "none"
        return f"[EMPTY stop_reason={r.stop_reason} blocks={kinds}]"
    return text


def call_llm(client, model, system, user, max_tokens, mock_rng=None):
    if client is None:  # mock
        if "Yes' or" in user:
            return "\n".join(f"{k}: {'Yes' if mock_rng.random() < .45 else 'No'}" for k in range(1, 41))
        return str(mock_rng.randint(1, 10))
    import anthropic
    for attempt in range(6):
        try:
            r = client.messages.create(
                model=model, max_tokens=max_tokens,  # default sampling, so repeated draws vary
                thinking={"type": "disabled"},       # answer directly; thinking can use up max_tokens
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": user}])
            return reply_text(r)
        except (anthropic.RateLimitError, anthropic.APIConnectionError, anthropic.InternalServerError) as e:
            wait = min(60, 2 ** attempt + random.random())  # temporary: back off and retry
            print(f"  retry in {wait:.0f}s: {type(e).__name__}: {e}", file=sys.stderr)
            time.sleep(wait)
        except anthropic.APIStatusError as e:
            if getattr(e, "status_code", None) == 529:  # overloaded: temporary
                time.sleep(min(60, 2 ** attempt + random.random()))
                continue
            raise  # bad key, no credit, unknown model, bad request: retrying will not help
    return None


# ---------------------------------------------------------------- simulate
def simulate(args):
    cat = load_catalog(f"{args.data}/question_catalog.json")
    w13 = pd.read_csv(f"{args.data}/wave1_3_response.csv", low_memory=False).set_index("pid")
    w4 = pd.read_csv(f"{args.data}/wave4_response.csv", low_memory=False).set_index("pid")
    prices = load_prices(f"{args.data}/wave_3_numbers_anonymized.csv")
    names = product_names(cat, prices)

    eligible = sorted(set(w4.index) & set(prices))
    rng = random.Random(SEED)
    sample = sorted(rng.sample(eligible, min(args.n, len(eligible))))
    personas = args.personas.split(",")
    tasks = args.tasks.split(",")
    os.makedirs(args.out, exist_ok=True)
    pd.Series(sample, name="pid").to_csv(f"{args.out}/sample.csv", index=False)

    unknown = [p for p in personas if p not in PERSONAS and p not in COMPRESSED]
    if unknown:
        sys.exit(f"Unknown persona(s): {unknown}. Choose from {list(PERSONAS) + list(COMPRESSED)}")
    pct = load_scale_percentiles(args.data, w13) if any(p in COMPRESSED for p in personas) else None

    jobs = []
    for pid in sample:
        row = w13.loc[pid]
        wta_q = next(q for q in WTA_QIDS if pd.notna(w4.at[pid, q]))
        for p in personas:
            text = (build_compressed(cat, row, pct.loc[pid], COMPRESSED[p]) if p in COMPRESSED
                    else build_persona(cat, row, PERSONAS[p]))
            system = SYSTEM_TEMPLATE.format(persona=text)
            for d in range(args.draws):
                if "wta" in tasks:
                    jobs.append(dict(persona=p, task="wta", pid=int(pid), draw=d, qid=wta_q,
                                     system=system, user=wta_prompt(cat, wta_q), max_tokens=50))
                if "pricing" in tasks:
                    jobs.append(dict(persona=p, task="pricing", pid=int(pid), draw=d,
                                     system=system, user=pricing_prompt(cat, prices[pid], names),
                                     max_tokens=800))

    if args.dry_run:
        j = next(x for x in jobs if x["persona"] == personas[-1])
        print(j["system"][:3000], "\n...\n\n=== USER ===\n", j["user"][:1500])
        chars = sum(len(x["system"]) + len(x["user"]) for x in jobs)
        print(f"\n{len(jobs)} calls, roughly {chars / 4 / 1e6:.1f}M input tokens before caching "
              f"(persona text is cached across a person's calls, so billed input is much lower).")
        return

    path = f"{args.out}/responses.jsonl"
    done = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if r["task"] == "wta":
                r["parsed"] = parse_wta(r.get("raw"))
            if r.get("parsed") is not None:  # failed or unparseable calls are run again
                done.add((r["persona"], r["task"], r["pid"], r["draw"]))
    if args.redo:  # ignore earlier answers for these tasks, so every call uses the current prompt
        done = {k for k in done if k[1] not in args.redo.split(",")}
    todo = [j for j in jobs if (j["persona"], j["task"], j["pid"], j["draw"]) not in done]
    print(f"{len(jobs)} calls in total, {len(todo)} still to run")

    client = None
    if not args.mock:
        import anthropic
        key = os.environ.get("ANTHROPIC_API_KEY", "").strip().strip('"').strip("'").strip()
        if not key.startswith("sk-ant-"):
            sys.exit("ANTHROPIC_API_KEY is not set in this terminal (or is not a real key). "
                     "Run:  set ANTHROPIC_API_KEY=sk-ant-...   then try again.")
        # pass the key and address explicitly, so no other Anthropic setting or saved
        # profile on this computer (e.g. ANTHROPIC_BASE_URL) can override them
        client = anthropic.Anthropic(api_key=key, base_url="https://api.anthropic.com")
        try:  # one real question first, so any problem shows before the full run starts
            j0 = next(j for j in jobs if j["task"] == "wta") if any(j["task"] == "wta" for j in jobs) else jobs[0]
            r = client.messages.create(
                model=args.model, max_tokens=j0["max_tokens"], thinking={"type": "disabled"},
                system=[{"type": "text", "text": j0["system"], "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": j0["user"]}])
        except Exception as e:
            sys.exit(f"Test call to the API failed, nothing was run.\n{type(e).__name__}: {e}")
        txt = reply_text(r)
        ok = (parse_wta(txt) if j0["task"] == "wta" else parse_pricing(txt)) is not None
        print(f"Test answer: {txt[:200]!r}")
        if not ok:
            sys.exit("The test answer could not be read, so nothing was run. Paste this output to Claude.")
        print("API key and model OK")
    mock_rng = random.Random(1)

    def run(j):
        text = call_llm(client, args.model, j["system"], j["user"], j["max_tokens"], mock_rng)
        parsed = parse_wta(text) if j["task"] == "wta" else parse_pricing(text) if text else None
        return {k: j[k] for k in ("persona", "task", "pid", "draw")} | {
            "qid": j.get("qid"), "raw": text, "parsed": parsed, "model": args.model}

    with open(path, "a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futures = [ex.submit(run, j) for j in todo]
        for i, fu in enumerate(as_completed(futures), 1):
            try:
                f.write(json.dumps(fu.result()) + "\n")
            except Exception as e:
                for other in futures:
                    other.cancel()
                sys.exit(f"Stopped: {type(e).__name__}: {e}\nCompleted calls are saved; re-run to resume.")
            f.flush()
            if i % 100 == 0:
                print(f"  {i}/{len(todo)}")
    print("done:", path)


# ---------------------------------------------------------------- score
def auc(y, s):
    from sklearn.metrics import roc_auc_score
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    ok = ~np.isnan(s)
    return roc_auc_score(y[ok], s[ok]) if len(set(y[ok])) > 1 else np.nan


def within_auc(df, group, ycol, scol):
    """AUC inside each condition, averaged by group size: how well a score ranks people
    once the experimental condition is held fixed."""
    vals, wts = [], []
    for _, g in df.groupby(group):
        a = auc(g[ycol], g[scol])
        if not np.isnan(a):
            vals.append(a)
            wts.append(len(g))
    return float(np.average(vals, weights=wts)) if vals else np.nan


def score(args):
    resp = pd.read_json(f"{args.out}/responses.jsonl", lines=True, encoding="utf-8")
    is_wta = resp["task"] == "wta"
    resp.loc[is_wta, "parsed"] = resp.loc[is_wta, "raw"].map(parse_wta)
    resp = resp.dropna(subset=["parsed"]).drop_duplicates(["persona", "task", "pid", "draw"], keep="last")
    sample = set(pd.read_csv(f"{args.out}/sample.csv")["pid"])
    rows = []

    # ----- WTA/WTP
    wta = resp[resp.task == "wta"].dropna(subset=["parsed"])
    if len(wta):
        reg = pd.read_csv(f"{args.reg}/wta_wtp_predictions.csv")
        reg = reg[reg.pid.isin(sample)].copy()
        sim = wta.groupby(["persona", "pid"])["parsed"].mean().unstack(0)
        reg = reg.join(sim, on="pid")
        for name, col in ([("human_retest", "bracket_prev")]
                          + [(c.replace("pred_", "regression_"), c) for c in reg if c.startswith("pred_")]
                          + [(f"llm_{p}", p) for p in sim.columns]):
            rows.append({"task": "wta_wtp", "model": name, "n_people": int(reg[col].notna().sum()),
                         "auc": auc(reg.y, reg[col]),
                         "auc_within_condition": within_auc(reg, "cond", "y", col),
                         "spearman_with_human": reg["bracket"].corr(reg[col], method="spearman")})
        dist = (reg.melt(id_vars=["cond"], value_vars=["bracket"] + list(sim.columns))
                .groupby(["cond", "variable"])["value"].agg(["median", "mean", "std"]).round(2))
        dist.to_csv(f"{args.out}/wta_distribution.csv")
        print("\nWTA/WTP brackets by condition (human = 'bracket'):\n", dist)

    # ----- pricing
    pr = resp[resp.task == "pricing"].dropna(subset=["parsed"])
    if len(pr):
        reg = pd.read_csv(f"{args.reg}/pricing_predictions.csv")
        reg = reg[reg.pid.isin(sample)].copy()
        recs = []
        for r in pr.itertuples():
            for k, v in r.parsed.items():
                recs.append((r.persona, r.pid, int(k), v))
        sim = (pd.DataFrame(recs, columns=["persona", "pid", "position", "buy"])
               .groupby(["persona", "pid", "position"])["buy"].mean().unstack(0))
        reg = reg.join(sim, on=["pid", "position"])
        reg["price_band"] = np.where(reg.free == 1, "free",
                                     pd.cut(np.exp(reg.log_rel_price), [0, .2, .5, .75, 1.01],
                                            labels=["10-20%", "20-50%", "50-75%", "75-100%"]).astype(str))
        for name, col in ([("human_retest", "y_prev")]
                          + [(c.replace("pred_", "regression_"), c) for c in reg if c.startswith("pred_")]
                          + [(f"llm_{p}", p) for p in sim.columns]):
            rows.append({"task": "pricing", "model": name, "n_people": int(reg.loc[reg[col].notna(), "pid"].nunique()),
                         "auc": auc(reg.y, reg[col]),
                         "auc_within_product": within_auc(reg, "product", "y", col),
                         "auc_within_person": within_auc(reg, "pid", "y", col)})
        demand = reg.groupby("price_band")[["y"] + list(sim.columns)].mean().round(3)
        demand.to_csv(f"{args.out}/pricing_demand.csv")
        print("\nPurchase rate by price band (human = 'y'):\n", demand)

    out = pd.DataFrame(rows)
    out.to_csv(f"{args.out}/persona_scores.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print("\n", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("simulate")
    s.add_argument("--data", default="data")
    s.add_argument("--out", default="sim")
    s.add_argument("--n", type=int, default=300)
    s.add_argument("--draws", type=int, default=3)
    s.add_argument("--personas", default="p1_demographics,p2_traits,p3_preferences")
    s.add_argument("--tasks", default="wta,pricing")
    s.add_argument("--model", default="claude-haiku-5-5")
    s.add_argument("--concurrency", type=int, default=8)
    s.add_argument("--mock", action="store_true")
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--redo", default="", help="tasks to run again from scratch, e.g. wta")
    c = sub.add_parser("score")
    c.add_argument("--data", default="data")
    c.add_argument("--out", default="sim")
    c.add_argument("--reg", default="results")
    a = ap.parse_args()
    simulate(a) if a.cmd == "simulate" else score(a)
