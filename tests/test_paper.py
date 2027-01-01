"""Every number of the paper that comes from our results must match the files in results/.

The LaTeX source is reduced to plain text and searched for sentences rebuilt from the result files. If a result
changes, the test shows which sentence of paper/main.tex is out of date.
"""
import re

import pandas as pd
import pytest

from src.utils import ROOT, load_config

R = ROOT / "results"
TEX = ROOT / "paper" / "main.tex"
pytestmark = pytest.mark.skipif(not (TEX.exists() and (R / "paper_numbers.csv").exists()), reason="paper or results missing")


def plain(t):
    t = re.sub(r"(?<!\\)%.*", "", t)
    t = re.sub(r"\\ci\{([^}]*)\}\{([^}]*)\}", r"[\1, \2]", t)
    for a, b in ((r"\pccc{}", "pc/cc"), (r"\pccc", "pc/cc"), (r"\pm", "+-"), (r"\infty", "inf"), (r"\geq", ">="), (r"\leq", "<="),
                 (r"\%", "%"), (r"\,", ""), ("~", " "), ("$", ""), (r"\addlinespace", "")):
        t = t.replace(a, b)
    t = re.sub(r"\\(textbf|emph|texttt)\{([^{}]*)\}", r"\2", t)
    return re.sub(r"\s+", " ", t)


@pytest.fixture(scope="module")
def tex():
    return plain(TEX.read_text(encoding="utf-8"))


def read(name, *index):
    t = pd.read_csv(R / f"{name}.csv")
    return t.set_index(list(index)) if index else t


def check(tex, sentences):
    missing = [s for s in sentences if re.sub(r"\s+", " ", s) not in tex]
    assert not missing, "not in the paper:\n" + "\n".join(missing)


def test_data_and_results_tables(tex):
    f, n = read("population_flow"), read("paper_numbers", "name")["value"]
    rows = [f"{lab} & {a.sources:,} & {a.repeaters}" for lab, a in zip(
        ("Raw catalog", "Quality flags", "First burst with a shape model", "At least one year of follow-up"), f.itertuples())]
    src = pd.read_csv(ROOT / load_config()["paths"]["processed"]).groupby("split")["is_repeater"].agg(["size", "sum"])
    rows += [f"Training split (80%) & {src.loc['train', 'size']:,} & {src.loc['train', 'sum']}",
             f"Test split (20%) & {src.loc['test', 'size']} & {src.loc['test', 'sum']}"]
    cv, t = read("cv_results"), read("test_metrics", "model")
    best = cv.loc[cv.groupby("model")["pr_auc_mean"].idxmax()].set_index("model")
    for m, lab in (("rule_bandwidth", "Bandwidth rule"), ("logistic", "Logistic regression"), ("lgbm", "LightGBM (main)")):
        c, e = best.loc[m], t.loc[m]
        rows.append(f"{lab} & {c.pr_auc_mean:.2f} +- {c.pr_auc_std:.2f} & {c.roc_auc_mean:.2f} +- {c.roc_auc_std:.2f} & "
                    f"{c.recall_at_10pct_mean:.2f} +- {c.recall_at_10pct_std:.2f} & {e.pr_auc:.2f} [{e.pr_auc_lo:.2f}, {e.pr_auc_hi:.2f}] & "
                    f"{e.roc_auc:.2f} [{e.roc_auc_lo:.2f}, {e.roc_auc_hi:.2f}] & {round(e.recall_at_10pct * 16)} of 16")
    check(tex, rows + [
        f"It has {n['rows in the catalog']:,.0f} rows and {n['catalog columns']:.0f} columns",
        f"The {n['rows in the catalog']:,.0f} sub-bursts form {n['bursts']:,.0f} bursts from {n['sources']:,.0f} sources",
        f"For {f.sources[1] - f.sources[2]} sources the first burst has no model",
        f"{n['share of them that repeats within a year']:.0%} show it within a year",
        f"({f.sources.iloc[-1]:,} sources, {f.repeaters.iloc[-1] / f.sources.iloc[-1]:.1%} known repeaters)"])


def test_ml_sentences(tex):
    n, t, d = read("paper_numbers", "name")["value"], read("test_metrics", "model"), read("test_comparison", "comparison", "metric")
    c, s, r = read("cv_comparison", "comparison"), read("split_sensitivity"), read("robustness", "check", "model", "setting")
    cv = read("cv_results").query("model == 'lgbm'")
    q = s[s.model == "lgbm"].roc_auc.quantile([0.025, 0.5, 0.975]).to_numpy()
    lab = read("action_label_update", "check", "model", "labels")
    a, b = d.loc[("lgbm - logistic", "pr_auc")], d.loc[("lgbm - rule_bandwidth", "pr_auc")]
    g = lab.loc["test split"]
    new = "without the sources under revision"
    old, half = r.loc[("time", "lgbm", "older half -> newer half")], r.loc[("time", "lgbm", "random halves, median of 200")]
    lo, hi = (r.loc[("time", "lgbm", f"random halves, percentile {x}")].pr_auc for x in (2.5, 97.5))
    run = r.loc[("one-feature rule", "sp_run", "cross-validation")]
    burst, source = (r.loc[("unit of analysis", "lgbm", x)] for x in ("bursts split at random", "bursts of a source kept together"))
    assert lo < old.pr_auc < hi and c.p_value[["lgbm - rule_bandwidth", "logistic - rule_bandwidth"]].max() < 0.003
    fp = t.loc["lgbm", "fp"]; flagged = fp + t.loc["lgbm", "tp"]; prec = t.loc["lgbm", "precision_at_thr"]
    check(tex, [
        f"(+{c.mean_diff_pr_auc['lgbm - logistic']:.3f}, p={c.p_value['lgbm - logistic']:.2f})",
        f"{a.mean_diff:.3f} [{a.ci_lo:.3f}, {a.ci_hi:.3f}] against logistic regression and +{b.mean_diff:.3f} [{b.ci_lo:.3f}, {b.ci_hi:.3f}] against the rule",
        f"{n['test repeaters >= 200 MHz']:.0f} of 16 span at least 200 MHz, against {n['train repeaters >= 200 MHz']:.0f} of 65 in training "
        f"(Fisher p={n['Fisher p, wide-band share test vs train']:.3f})",
        f"median ROC-AUC of {q[1]:.2f} [{q[0]:.2f}, {q[2]:.2f}], and only {n['share of 200 splits with a ROC-AUC as low as ours']:.0%} of the splits",
        f"PR-AUC of {n['LightGBM PR-AUC on its own training data']:.2f} on its own training data and {cv.pr_auc_mean.max():.2f} in CV",
        f"all {len(cv)} settings score between {cv.pr_auc_mean.min():.2f} and {cv.pr_auc_mean.max():.2f}",
        f"Of the {flagged:.0f} flagged test sources, {fp:.0f} are not known repeaters (precision {prec:.0%}, {prec / (16 / 546):.1f} times the base rate)",
        f"Without the {546 - g.loc[('lgbm', new)].sources:.0f} test sources whose status was revised in 2026, LightGBM finds "
        f"{g.loc[('lgbm', new)].recall_at_10pct * g.loc[('lgbm', new)].repeaters:.0f} of {g.loc[('lgbm', new)].repeaters:.0f} repeaters",
        f"its PR-AUC falls from {g.loc[('lgbm', 'catalog')].pr_auc:.2f} to {g.loc[('lgbm', new)].pr_auc:.2f} (logistic regression: "
        f"{g.loc[('logistic', 'catalog')].pr_auc:.2f} to {g.loc[('logistic', new)].pr_auc:.2f})",
        f"With revised labels in CV, PR-AUC stays at {lab.loc[('cross-validation', 'lgbm', 'revised: confirmed in, candidates out')].pr_auc:.2f}",
        f"in {n['share of 200 splits where LightGBM beats logistic (PR-AUC)']:.0%} of the 200 splits",
        f"a ROC-AUC of {old.roc_auc:.2f} and finds {old.recall_at_10pct * old.repeaters:.0f} of {old.repeaters:.0f} repeaters with the 10% budget; "
        f"random halves of the same size give medians of {half.roc_auc:.2f} and {half.recall_at_10pct * half.repeaters:.0f}. "
        f"PR-AUC is lower, {old.pr_auc:.2f} against {half.pr_auc:.2f}",
        f"(CV PR-AUC {run.pr_auc:.2f}, recall {run.recall_at_10pct:.2f}). LightGBM beats it in PR-AUC (p={run.p_pr_auc_vs_lgbm:.2f}) "
        f"and not significantly in recall (p={run.p_recall_vs_lgbm:.2f})",
        f"all {burst.n:,.0f} clean bursts", f"(PR-AUC) is {burst.pr_auc:.2f}. If all bursts of a source stay together, it is {source.pr_auc:.2f}",
        f"{burst.repeater_bursts_seen_in_training:.0%} of the validation bursts", f"because {burst.repeaters / burst.n:.0%} of the bursts"])
    rows = zip(("Bandwidth < 200 MHz", "Bandwidth >= 200 MHz", "DM excess < 500", "DM excess >= 500", "Exposure < 120 h",
                "Exposure >= 120 h", "First seen before 2021", "First seen from 2021"), read("subgroups").itertuples())
    check(tex, [f"{k} & {v.cv_repeaters} & {v.cv_recall:.2f} & {v.test_found} of {v.test_repeaters}" for k, v in rows])


def test_xai_sentences(tex):
    n, g, f = read("paper_numbers", "name")["value"], read("xai_groups", "group"), read("xai_global", "feature")
    q, w, loc = read("xai_quality", "measure"), read("xai_quality_groups", "group"), read("xai_local", "source")
    v = lambda m: q.loc[m, "value"]
    face = "extra score change vs random order, similar, {}"
    rows = []
    a, b = (q.loc[face.format(x)] for x in ("all test sources", "flagged sources"))
    rows.append(f"CI above 0 & {a.value:.2f} [{a.lo:.2f}, {a.hi:.2f}] & {b.value:.2f} [{b.lo:.2f}, {b.hi:.2f}] & yes")
    st, rn = q[q.check == "stability"]["value"], q[q.check == "randomisation"]["value"]
    k1, k2 = "median local rank correlation, {}", "same main group and sign, {}"
    for x, c, met in ((st, ">= 0.7", "yes"), (rn, "<= 0.3", "yes")):
        rows.append(f"{c} & {x[k1.format('all test sources')]:.2f} & {x[k1.format('flagged sources')]:.2f} & {met}")
    rows.append(f">= 0.8 & {st[k2.format('all test sources')]:.2f} & {st[k2.format('flagged sources')]:.2f} & no")
    conf = max(abs(v(f"score vs {c}, non-repeaters (rho)")) for c in ("exposure", "declination", "detection date"))
    sg, dm = w.loc["spectrum"], w.loc["distance (DM)"]
    case = loc.loc["FRB20190417A"]
    check(tex, rows + [
        f"<= 0.2 & {conf:.2f} & -- & yes",
        f"carry {g.share['spectrum']:.0%} and {g.share['distance (DM)']:.0%} of the attribution, followed by the time profile "
        f"({g.share['time profile']:.0%}) and brightness ({g.share['brightness']:.0%};",
        f"the spectrum weighs more ({g.share_flagged['spectrum']:.0%}) and the distance less ({g.share_flagged['distance (DM)']:.0%})",
        f"Bandwidth alone gets {f.share['bandwidth']:.1%}",
        f"{n['train repeaters, scattering > 14 ms']:.0f} of the {n['train sources, scattering > 14 ms']:.0f} training sources above 14 ms are repeaters, "
        f"against {n['train repeaters, no significant scattering']:.0f} of the {n['train sources, no significant scattering']:,.0f} without",
        f"only {n['train repeaters, scattering 4-12 ms']:.0f} of {n['train sources, scattering 4-12 ms']:.0f} sources repeat there",
        f'"repeater" (+{case.group_spectrum:.1f}), but its DM ({case["group_distance (DM)"]:.1f}) and its scattering ({case.shap_scat_time:.1f})'
        .replace('"repeater"', "``repeater''"),
        f"it stays the same in {st[k2.format('all test sources')]:.0%} of the refits ({st[k2.format('flagged sources')]:.0%} for flagged sources)",
        f"stable ({v('post hoc: same main group and sign, 24 flagged sources with main/second >= 1.5'):.0%}) when",
        f"not otherwise ({v('post hoc: same main group and sign, 28 flagged sources with main/second < 1.5'):.0%})",
        f"falls with exposure ({v('score vs exposure, 81 repeaters (rho)'):.2f}, p={q.loc['score vs exposure, 81 repeaters (rho)', 'p']:.3f})",
        f"costs {sg.permute:.2f} of PR-AUC (p={sg.p_permute:.3f}), and refitting without it costs {sg.drop_refit:.2f} (p={sg.p_drop_refit:.2f})",
        f"the losses are {dm.permute:.2f} (p={dm.p_permute:.2f}) and {dm.drop_refit:.2f} (p={dm.p_drop_refit:.2f})",
        f"{v('share of the boxcar width split gain that separates rounding noise'):.0%} of the split gain",
        f"({v('CV PR-AUC without confounders'):.3f} and {v('CV PR-AUC with boxcar width rounded to 1 microsecond'):.3f}, "
        f"p={q.loc['CV PR-AUC with boxcar width rounded to 1 microsecond', 'p']:.2f})"])
    for s in ("similar", "random sources"):
        assert round(v(f"ratio SHAP / random order, {s}, all test sources"), 1) == 1.5


def test_policy_sentences(tex):
    c, n = read("action_cost", "measure", "split"), read("paper_numbers", "name")["value"]
    r, h = read("action_reasons", "by", "group", "split"), read("action_flag_value", "who", "hours")["share"]
    v = lambda m, s="all": c.loc[(m, s), "value"]
    H = {(w, s): c.loc[(f"hours per repeater, {w} choice", s)] for w in ("model", "random") for s in ("cv", "test")}
    a, b, t = H["model", "cv"], H["random", "cv"], H["model", "test"]
    k = "main reason"
    cv = {g: r.loc[(k, g, "cv"), "share"] for g in ("spectrum", "time profile", "distance (DM)")}
    te = {g: r.loc[(k, g, "test")] for g in cv}
    gap = c.loc[("flagged for distance: difference", "cv")]
    wide = "within 0.5 deg and 3 pc/cc"
    check(tex, [
        f"{a.value:.0f} [{a.lo:.0f}, {a.hi:.0f}] against {b.value:.0f} [{b.lo:.0f}, {b.hi:.0f}] with random choice in CV; "
        f"{t.value:.0f} [{t.lo:.0f}, {t.hi:.0f}] against {H['random', 'test'].value:.0f} in test",
        f"recall {v('recall, second burst within 10 h', 'cv'):.2f} if the second burst comes within 10 h, {v('recall, second burst after 10 h or not seen', 'cv'):.2f} otherwise",
        f"{v('repeaters seen again within 10 h'):.0%} of repeaters show a second burst within 10 h",
        f"falls from {h['flagged', 0]:.0%} to {h['flagged', 10]:.0%}",
        f"Flagged sources that repeat: {cv['spectrum']:.0%}, {cv['time profile']:.0%} and {cv['distance (DM)']:.0%} in CV; "
        + ", ".join(f"{te[g].repeaters:.0f} of {te[g].n:.0f}" for g in ("spectrum", "time profile"))
        + f" and {te['distance (DM)'].repeaters:.0f} of {te['distance (DM)'].n:.0f} in test",
        f"({v('recall with the same budget: score only', 'cv'):.2f} to {v('recall with the same budget: distance-driven sources replaced', 'cv'):.2f}, "
        f"p={c.loc[('recall with the same budget: distance-driven sources replaced', 'cv'), 'p']:.2f})",
        f"(correlation {v('peak_freq: first burst vs median of the later ones (Spearman)'):.2f}, "
        f"p={c.loc[('peak_freq: first burst vs median of the later ones (Spearman)', 'all'), 'p']:.2f}, 76 repeaters); for bandwidth it is "
        f"{v('bandwidth: first burst vs median of the later ones (Spearman)'):.2f}",
        f"repeat {-100 * gap.value:.1f} points less often than the other flagged sources ({v('flagged for distance: share that repeats', 'cv'):.1%} against an expected "
        f"{v('flagged for distance: share expected from their score', 'cv'):.1%}; difference [{100 * gap.lo:.1f}, {100 * gap.hi:.1f}])",
        "({0.repeaters:.0f} repeaters among {0.unique_sources:.0f} sources)".format(r.loc[(k, "distance (DM)", "cv")]),
        f"there are {v(f'pairs of one-offs {wide}'):.0f} such pairs, and {v(f'pairs of one-offs {wide}, expected by chance'):.1f} are expected by chance",
        f"Four include a flagged source, and {v(f'pairs with a flagged source {wide}, expected by chance'):.1f} are expected "
        f"(p={c.loc[(f'pairs with a flagged source {wide}', 'all'), 'p']:.3f})",
        f"About {v('sources per arm to confirm model vs random (80 % power)', 'cv'):.0f} sources per arm are enough if the CV yield holds, and "
        f"{v('sources per arm to confirm model vs random (80 % power)', 'test'):.0f} if the test yield does",
        f"We scored all {n['sources in the priority list']:,.0f} clean one-offs", f"Of the {n['flagged sources in the list']:.0f} flagged sources, "
        f"only {n['flagged with less than 10 h of exposure since the first burst']:.0f} had less than 10 h"])
    assert v(f"pairs with a flagged source {wide}") == 4
    assert abs(n["in-scope sources per year"] - 640) < 5 and 4.5 < 10 / n["median exposure per day (h)"] / 30.4 < 5.5
    years = [v("sources per arm to confirm model vs random (80 % power)", x) / (n["in-scope sources per year"] / 10) for x in ("cv", "test")]
    assert [round(y) for y in years] == [1, 3]
    check(tex, [f"we also found {n['unnamed bursts that match a known repeater']:.0f} bursts without a repeater name"])
    assert n["of them in the training split"] == 1
    ext = read("action_external_check")
    assert (ext[ext.kind == "confirmed"].percentile > 0.9).sum() == 0 and (ext.kind == "confirmed").sum() == 4
    assert (ext[ext.kind == "candidate"].percentile > 0.9).sum() == 2 and (ext.kind == "candidate").sum() == 17
    lst = read("priority_list"); top = lst[(lst.tier == 1) & (lst.hours_since_first_burst < 10)]
    assert len(top) == 12
    check(tex, [f"{s.source[:3]} {s.source[3:]} & {s['rank']} & {s.main_reason} & {s.reason_agreement:.0%} & {s.hours_since_first_burst:.1f}"
                for _, s in top.head(5).iterrows()])
