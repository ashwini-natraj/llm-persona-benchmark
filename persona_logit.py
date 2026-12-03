"""
Logistic-regression baseline for Twin-2K-500: how well do waves 1-3 answers
(three nested feature sets) predict wave 4 behaviour on four target tasks?

Feature sets (nested):
  p1_demographics : QID11-QID24
  p2_traits       : + QID25, QID26, QID29, QID30, QID35, QID232
  p3_preferences  : + QID250-252 (gain lotteries), QID276-279 (loss and mixed lotteries),
                      QID149-152 (mental accounting), QID31-34 (spending style),
                      QID238 (uncertainty avoidance), QID239 (optimising vs satisficing)
  (p2 traits: QID25 Big Five, QID26 need for cognition, QID29 values,
   QID30 conscientiousness, QID35 minimalism, QID232 sensitivity to others)

Targets (wave 4):
  framing   : QID157 (gain) / QID158 (loss)      -> 1 = favours risky Program B
  sunk_cost : QID181 (no card) / QID182 (card)   -> purchases from Java out of 20 (binomial)
  wta_wtp   : QID189 (WTP) / QID190 (WTA) / QID191 (WTP, 4->3 in 1,000)
              -> 1 = bracket at or above the pooled human median
  pricing   : QID9_1-QID9_40 = the 1st-40th product SHOWN (random order per person);
              product and price from that person's price string -> 1 = would buy

For every task x feature set: 5-fold cross-validation grouped by person,
L2-regularised logit (strength chosen by inner CV grouped by person), reporting AUC, accuracy and log-loss. Two reference
points: a "design only" model (condition / product / price, no person
features) and the human test-retest agreement (wave 1-3 answer vs wave 4).

Usage:
  python persona_logit.py --catalog question_catalog.json \
      --w13 wave1_3_response.csv --w4 wave4_response.csv \
      --raw3 wave_3_numbers_anonymized.csv --out results
"""
import argparse, json, os, re
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, accuracy_score, log_loss
from sklearn.preprocessing import StandardScaler

DEMOGRAPHICS = [f"QID{i}" for i in range(11, 25)]
TRAITS = ["QID25", "QID26", "QID29", "QID30", "QID35", "QID232"]
PREFERENCES = ["QID250", "QID251", "QID252",            # gain lotteries
               "QID276", "QID277", "QID278", "QID279",  # loss and mixed lotteries
               "QID149", "QID150", "QID151", "QID152",  # mental accounting
               "QID31", "QID32", "QID33", "QID34",      # spending style (tightwad-spendthrift)
               "QID238",                                # uncertainty avoidance
               "QID239"]                                # optimising vs satisficing
QID_LABELS = {
    **{q: "Demographics" for q in DEMOGRAPHICS},
    "QID25": "Big Five personality",
    "QID26": "Need for cognition (appetite for challenge)",
    "QID29": "Values (guiding principles)",
    "QID30": "Conscientiousness",
    "QID35": "Minimalism",
    "QID232": "Sensitivity to others",
    "QID250": "Gain lottery", "QID251": "Gain lottery", "QID252": "Gain lottery",
    "QID276": "Loss lottery", "QID277": "Loss lottery", "QID278": "Loss lottery",
    "QID279": "Mixed lottery (loss aversion)",
    "QID149": "Mental accounting", "QID150": "Mental accounting",
    "QID151": "Mental accounting", "QID152": "Mental accounting",
    "QID31": "Spending style", "QID32": "Spending style",
    "QID33": "Spending style", "QID34": "Spending style",
    "QID238": "Uncertainty avoidance",
    "QID239": "Optimising vs satisficing",
}
CATEGORICAL = set(DEMOGRAPHICS) | {"QID149", "QID150", "QID151", "QID152"}
PERSONAS = {
    "p1_demographics": DEMOGRAPHICS,
    "p2_traits": DEMOGRAPHICS + TRAITS,
    "p3_preferences": DEMOGRAPHICS + TRAITS + PREFERENCES,
}
TARGET_QIDS = ["QID157", "QID158", "QID181", "QID182", "QID189", "QID190", "QID191"] + \
              [f"QID9_{i}" for i in range(1, 41)]
SEED = 20261202


# ---------- loading ----------
def load(args):
    cat = {q["QuestionID"]: q for q in json.load(open(args.catalog, encoding="utf-8"))}
    w13 = pd.read_csv(args.w13, low_memory=False).set_index("pid")
    w4 = pd.read_csv(args.w4, low_memory=False).set_index("pid")
    w13.index = w13.index.astype(str)
    w4.index = w4.index.astype(str)
    return cat, w13, w4


def cols_for(cat, qid, df):
    """CSV columns for a QuestionID that exist in df."""
    cols = cat.get(qid, {}).get("csv_columns") or [qid]
    return [c for c in cols if c in df.columns]


# ---------- features ----------
def build_features(cat, w13, qids):
    blocks, report = [], []
    for q in qids:
        cols = cols_for(cat, q, w13)
        report.append((q, len(cols)))
        if not cols:
            continue
        sub = w13[cols].apply(pd.to_numeric, errors="coerce")
        if q in CATEGORICAL:
            for c in cols:
                d = pd.get_dummies(sub[c].astype("Int64").astype(str), prefix=c, drop_first=True)
                blocks.append(d.astype(float))
        else:
            miss = sub.isna()
            sub = sub.fillna(sub.median())
            blocks.append(sub)
            if miss.any().any():
                blocks.append(miss.any(axis=1).astype(float).rename(f"{q}_missing").to_frame())
    X = pd.concat(blocks, axis=1) if blocks else pd.DataFrame(index=w13.index)
    X = X.loc[:, X.std() > 0]
    if X.columns.duplicated().any():
        X = X.loc[:, ~X.columns.duplicated()]
    return X, report


# ---------- targets (long format: one row per person x item) ----------
def num(df, c):
    return pd.to_numeric(df[c], errors="coerce") if c in df.columns else pd.Series(np.nan, index=df.index)


def target_framing(cat, w4, w13):
    rows = []
    for q, cond in [("QID157", "gain"), ("QID158", "loss")]:
        for c in cols_for(cat, q, w4):
            v4, v13 = num(w4, c), num(w13, c)
            ok = v4.notna()
            # 6-point scale: 1-3 favour A (sure), 4-6 favour B (risky)
            rows.append(pd.DataFrame({"pid": w4.index[ok], "y": (v4[ok] >= 4).astype(int),
                                      "scale": v4[ok], "scale_prev": v13.reindex(w4.index)[ok],
                                      "y_prev": (v13.reindex(w4.index)[ok] >= 4).where(v13.reindex(w4.index)[ok].notna()),
                                      "loss_frame": int(cond == "loss")}))
    return pd.concat(rows, ignore_index=True), ["loss_frame"], None


def target_sunk(cat, w4, w13):
    rows = []
    for q, cond in [("QID181", 0), ("QID182", 1)]:
        for c in cols_for(cat, q, w4):
            v4, v13 = num(w4, c).clip(0, 20), num(w13, c).clip(0, 20).reindex(w4.index)
            ok = v4.notna()
            rows.append(pd.DataFrame({"pid": w4.index[ok], "count": v4[ok].round(),
                                      "count_prev": v13[ok], "sunk_card": cond}))
    d = pd.concat(rows, ignore_index=True)
    # binomial(20) as two weighted Bernoulli rows: y=1 weight=count, y=0 weight=20-count
    d1 = d.assign(y=1, w=d["count"])
    d0 = d.assign(y=0, w=20 - d["count"])
    long = pd.concat([d1, d0], ignore_index=True)
    long = long[long["w"] > 0]
    return long, ["sunk_card"], "w"


def target_wta(cat, w4, w13):
    rows = []
    for q, cond in [("QID189", "wtp_certain"), ("QID190", "wta_certain"), ("QID191", "wtp_reduce")]:
        for c in cols_for(cat, q, w4):
            v4, v13 = num(w4, c), num(w13, c).reindex(w4.index)
            ok = v4.notna()
            rows.append(pd.DataFrame({"pid": w4.index[ok], "bracket": v4[ok], "bracket_prev": v13[ok],
                                      "cond": cond}))
    d = pd.concat(rows, ignore_index=True)
    # one pooled cut-off, so the WTA-WTP gap is preserved (a per-question median would erase it)
    med = d["bracket"].median()
    d["y"] = (d["bracket"] >= med).astype(int)
    d["y_prev"] = (d["bracket_prev"] >= med).where(d["bracket_prev"].notna())
    d["wta"] = (d["cond"] == "wta_certain").astype(int)
    d["wtp_reduce"] = (d["cond"] == "wtp_reduce").astype(int)
    return d, ["wta", "wtp_reduce"], None


def parse_prices(raw3_path):
    """Each person's price string lists products in the order they were SHOWN:
    entry k = (product id, price) for the k-th product displayed, which is column QID9_k.
    People with more than 40 entries (page refreshes re-drew prices) are dropped,
    because their display order cannot be recovered."""
    raw = pd.read_csv(raw3_path, low_memory=False, skiprows=[1, 2])
    raw = raw[raw["TWIN_ID"].notna()]
    out, dropped = {}, 0
    for pid, s in zip(raw["TWIN_ID"].astype(int).astype(str), raw["randDollarsString"].astype(str)):
        seq = []
        for part in s.split(";")[1:]:
            if ":" not in part:
                continue
            k, v = part.split(":", 1)
            v = v.strip()
            seq.append((int(k), 0.0 if "free" in v else float(re.sub(r"[^0-9.]", "", v) or "nan")))
        if len(seq) != 40:
            dropped += 1
            continue
        out[pid] = seq
    print(f"pricing: kept {len(out)} people, dropped {dropped} with refreshed price draws")
    return out


def target_pricing(cat, w4, w13, prices):
    rows = []
    for pid, seq in prices.items():
        if pid not in w4.index:
            continue
        for pos, (product, p) in enumerate(seq, start=1):
            c = f"QID9_{pos}"
            v4 = pd.to_numeric(w4.at[pid, c], errors="coerce")
            v13 = pd.to_numeric(w13.at[pid, c], errors="coerce") if pid in w13.index else np.nan
            if np.isnan(v4) or np.isnan(p):
                continue
            rows.append((pid, product, pos, p, v4, v13))
    d = pd.DataFrame(rows, columns=["pid", "product", "position", "price", "raw", "raw_prev"])
    # "Yes, I would purchase the product" is option 1
    d["y"] = (d["raw"] == 1).astype(int)
    d["y_prev"] = (d["raw_prev"] == 1).where(d["raw_prev"].notna())
    d["free"] = (d["price"] == 0).astype(int)
    # prices are free or 10%-100% of a product's top price; use log of price relative to that top
    top = d.groupby("product")["price"].transform("max")
    d["log_rel_price"] = np.where(d["free"] == 1, 0.0, np.log(d["price"].clip(lower=1e-6) / top))
    fe = pd.get_dummies(d["product"], prefix="prod", drop_first=True).astype(float)
    d = pd.concat([d, fe], axis=1)
    design = ["free", "log_rel_price"] + list(fe.columns)
    return d, design, None


# ---------- modelling ----------
def cv_eval(d, design, X, weight_col=None, C=(0.001, 0.01, 0.1, 1.0), folds=5):
    Xp = X.reindex(d["pid"]).reset_index(drop=True) if X is not None else None
    D = d[design].reset_index(drop=True).astype(float)
    M = pd.concat([D, Xp], axis=1) if Xp is not None else D
    M = M.fillna(0.0)
    n_design = D.shape[1]
    y = d["y"].to_numpy()
    w = d[weight_col].to_numpy() if weight_col else np.ones(len(d))
    groups = d["pid"].to_numpy()
    pred = np.zeros(len(d))
    chosen = []
    for tr, te in GroupKFold(n_splits=folds).split(M, y, groups):
        sc = StandardScaler().fit(M.iloc[tr])
        Xtr, Xte = sc.transform(M.iloc[tr]), sc.transform(M.iloc[te])
        # leave design terms (condition, price, product) effectively unpenalised:
        # scaling a column up by 10 cuts its L2 penalty by a factor of 100
        Xtr[:, :n_design] *= 10.0
        Xte[:, :n_design] *= 10.0
        # choose regularisation strength by inner cross-validation, also grouped by person
        best_c, best_ll = None, np.inf
        for c in C:
            lls = []
            for itr, ite in GroupKFold(n_splits=3).split(Xtr, y[tr], groups[tr]):
                m = LogisticRegression(C=c, max_iter=5000)
                m.fit(Xtr[itr], y[tr][itr], sample_weight=w[tr][itr])
                lls.append(log_loss(y[tr][ite], m.predict_proba(Xtr[ite])[:, 1],
                                    sample_weight=w[tr][ite], labels=[0, 1]))
            if np.mean(lls) < best_ll:
                best_c, best_ll = c, np.mean(lls)
        chosen.append(best_c)
        m = LogisticRegression(C=best_c, max_iter=5000)
        m.fit(Xtr, y[tr], sample_weight=w[tr])
        pred[te] = m.predict_proba(Xte)[:, 1]
    return {
        "auc": roc_auc_score(y, pred, sample_weight=w),
        "accuracy": accuracy_score(y, pred >= 0.5, sample_weight=w),
        "log_loss": log_loss(y, pred, sample_weight=w),
        "n_rows": len(d), "n_people": d["pid"].nunique(), "n_features": M.shape[1],
        "C_chosen": "/".join(str(c) for c in chosen),
    }, pred


def retest(task, d, weight_col=None):
    """Human test-retest: wave 1-3 answer vs wave 4 answer to the same question."""
    if task == "sunk_cost":
        p = d.drop_duplicates("pid")[["count", "count_prev"]].dropna()
        return {"accuracy": float((p["count"] == p["count_prev"]).mean()),
                "retest_r": float(p["count"].corr(p["count_prev"])), "n_rows": len(p)}
    if "y_prev" not in d or d["y_prev"].notna().sum() == 0:
        return None
    ok = d["y_prev"].notna()
    out = {"accuracy": accuracy_score(d.loc[ok, "y"], d.loc[ok, "y_prev"].astype(int)),
           "n_rows": int(ok.sum())}
    if task == "wta_wtp":
        out["retest_r"] = float(d["bracket"].corr(d["bracket_prev"]))
    if task == "framing":
        out["retest_r"] = float(d["scale"].corr(d["scale_prev"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--w13", required=True)
    ap.add_argument("--w4", required=True)
    ap.add_argument("--raw3", required=True)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    np.random.seed(SEED)

    cat, w13, w4 = load(args)

    # leakage guard
    for name, q in PERSONAS.items():
        assert not set(q) & set(TARGET_QIDS), name

    feats, feat_report = {}, []
    for name, qids in PERSONAS.items():
        X, rep = build_features(cat, w13, qids)
        feats[name] = X
        feat_report += [(name, q, QID_LABELS.get(q, ""), n) for q, n in rep]
    pd.DataFrame(feat_report, columns=["persona", "qid", "label", "n_csv_columns"]).to_csv(
        f"{args.out}/feature_columns_found.csv", index=False)

    prices = parse_prices(args.raw3)
    tasks = {
        "framing": target_framing(cat, w4, w13),
        "sunk_cost": target_sunk(cat, w4, w13),
        "wta_wtp": target_wta(cat, w4, w13),
        "pricing": target_pricing(cat, w4, w13, prices),
    }

    results = []
    for task, (d, design, wcol) in tasks.items():
        # design check: who answered which condition
        cond_cols = [c for c in design if not c.startswith("prod_") and d[c].nunique() <= 3]
        counts = d.drop_duplicates(["pid"] + cond_cols)[cond_cols].value_counts().to_dict() if cond_cols else "-"
        print(f"\n== {task}: {len(d)} rows, {d['pid'].nunique()} people; condition counts (people): {counts}")
        base, _ = cv_eval(d, design, None, wcol)
        results.append({"task": task, "model": "design_only", **base})
        for name, X in feats.items():
            r, pred = cv_eval(d, design, X, wcol)
            results.append({"task": task, "model": name, **r})
            d[f"pred_{name}"] = pred
        rt = retest(task, d, wcol)
        if rt is not None:
            results.append({"task": task, "model": "human_test_retest", **rt, "n_people": d["pid"].nunique()})
        d.drop(columns=[c for c in d.columns if c.startswith("prod_")]).to_csv(
            f"{args.out}/{task}_predictions.csv", index=False)

    res = pd.DataFrame(results)
    res.to_csv(f"{args.out}/summary.csv", index=False)
    with pd.option_context("display.width", 140, "display.float_format", "{:.3f}".format):
        print("\n", res[["task", "model", "auc", "accuracy", "log_loss", "n_people", "n_features"]])


if __name__ == "__main__":
    main()
