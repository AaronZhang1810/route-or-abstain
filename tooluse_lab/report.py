"""Render aggregate-only Markdown and self-contained HTML experiment reports."""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any


STAGES = ("lexical", "sft", "dpo")
STAGE_LABELS = {
    "lexical": "Lexical reference",
    "sft": "Supervised MLE",
    "dpo": "Guarded preference",
}


def _pct(value: float, digits: int = 1) -> str:
    return f"{100 * float(value):.{digits}f}%"


def _pp(value: float, digits: int = 1) -> str:
    return f"{100 * float(value):+.{digits}f} pp"


def _number(value: float, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}"


def _ci(effect: dict[str, Any]) -> str:
    low, high = effect["cluster_bootstrap_95"]
    return f"[{_pp(low)}, {_pp(high)}]"


def _wilson(metric: dict[str, Any]) -> str:
    low, high = metric["exact_decision_wilson_95"]
    return f"[{_pct(low)}, {_pct(high)}]"


def _effect_interpretation(effect: dict[str, Any], left: str, right: str) -> str:
    difference = float(effect["difference"])
    low, high = (float(value) for value in effect["cluster_bootstrap_95"])
    if low > 0:
        strength = "The descriptive interval is above zero on this development split."
    elif high < 0:
        strength = "The descriptive interval is below zero on this development split."
    else:
        strength = "The interval includes zero, so the run does not establish a reliable lift."
    return (
        f"{right} minus {left}: {_pp(difference)} with a 95% group-bootstrap "
        f"interval {_ci(effect)}. {strength}"
    )


def _guard_interpretation(result: dict[str, Any]) -> str:
    guard = result["training"]["dpo_guard"]
    alpha = float(guard["selected_alpha"])
    if alpha == 0:
        return (
            "Validation selected alpha = 0, activating the exact rollback to the "
            "supervised-MLE policy. The reported preference stage therefore makes "
            "the same routing decisions as the supervised policy."
        )
    if alpha < 1:
        return (
            f"Validation selected alpha = {alpha:.2f}; the reported guarded stage uses a conservative "
            "interpolation between supervised-MLE weights and the raw preference update."
        )
    return "Validation selected alpha = 1.00, retaining the full preference update."


def _promotion_interpretation(result: dict[str, Any]) -> str:
    metrics = result["metrics"]
    lexical = float(metrics["lexical"]["exact_decision_accuracy"])
    sft = float(metrics["sft"]["exact_decision_accuracy"])
    dpo = float(metrics["dpo"]["exact_decision_accuracy"])
    best_learned = max(sft, dpo)
    if lexical > best_learned:
        gap = lexical - best_learned
        return (
            "No-promotion result: the validation-tuned lexical reference leads the best "
            f"learned policy by {100 * gap:.1f} pp on the development-test partition. This run does not "
            "support replacing the simpler router."
        )
    winner = "supervised MLE" if sft >= dpo else "guarded preference"
    gap = best_learned - lexical
    return (
        f"Observed development result: {winner} leads the lexical reference by {_pp(gap)}. "
        "The paired interval determines whether that lift is distinguishable from zero "
        "under the implemented group bootstrap."
    )


def _objective_lesson(result: dict[str, Any]) -> str:
    losses = result["training"]["dpo_loss"]
    effect = float(result["comparison"]["sft_to_dpo"]["difference"])
    direction = "fell" if losses[-1] < losses[0] else "changed"
    return (
        f"The preference loss {direction} from {_number(losses[0])} to "
        f"{_number(losses[-1])}, while guarded preference changed development-test exact "
        f"accuracy by {_pp(effect)} versus supervised MLE. Optimizing the pairwise "
        "objective did not guarantee "
        "routing lift."
    )


def build_markdown(result: dict[str, Any]) -> str:
    metrics = result["metrics"]
    data = result["data"]
    outer = data["outer_split"]
    provenance = data["provenance"]
    reproducibility = result["reproducibility"]
    runtime = result["runtime"]
    lexical_effect = result["comparison"]["lexical_to_sft"]
    dpo_effect = result["comparison"]["sft_to_dpo"]
    guard = result["training"]["dpo_guard"]
    mcnemar = result["comparison"]["mcnemar_sft_to_dpo"]

    lines = [
        "# Experiment report: schema-conditioned tool routing on BFCL V4",
        "",
        "> **Scope:** This is a BFCL-derived routing study. It predicts a tool name or",
        "> `NO_TOOL`; it does not generate arguments, execute tools, or report an official",
        "> BFCL leaderboard score.",
        "",
        "![Experiment architecture](assets/architecture.svg)",
        "",
        "## Executive result",
        "",
        "The experiment compares a lexical-overlap reference with validation-tuned",
        "abstention/calibration, a from-scratch linear conditional-logit router, and a",
        "validation-guarded DPO-style",
        f"update on the same {outer['test']['n']}-request development-test partition.",
        "The primary endpoint is exact tool-name/`NO_TOOL` accuracy.",
        "The router's 4,096 weights start from random initialization. No pretrained",
        "language-model checkpoint is loaded, fine-tuned, or post-trained; the internal",
        "`sft` key is historical shorthand for the supervised-MLE stage.",
        "",
        f"**{_promotion_interpretation(result)}**",
        "",
        "| Development-test metric | Lexical reference | Supervised MLE | Guarded preference |",
        "|---|---:|---:|---:|",
    ]
    rows = (
        ("Exact decision accuracy", "exact_decision_accuracy", "pct"),
        ("Positive tool accuracy", "positive_tool_accuracy", "pct"),
        ("No-tool accuracy", "no_tool_accuracy", "pct"),
        ("Native multi-candidate accuracy", "native_multi_candidate_accuracy", "pct"),
        ("Positive MRR", "positive_mrr", "num"),
        ("Positive recall@2", "positive_recall_at_2", "pct"),
        ("Negative log-likelihood ↓", "negative_log_likelihood", "num"),
        ("Brier score ↓", "brier_score", "num"),
        ("ECE ↓", "ece", "pct"),
    )
    for label, key, format_name in rows:
        formatter = _pct if format_name == "pct" else _number
        values = [formatter(metrics[stage][key]) for stage in STAGES]
        lines.append(f"| {label} | {values[0]} | {values[1]} | {values[2]} |")

    lines.extend(
        [
            "",
            "Descriptive item-level exact-accuracy 95% Wilson intervals: "
            f"lexical {_wilson(metrics['lexical'])}; supervised MLE "
            f"{_wilson(metrics['sft'])}; guarded preference {_wilson(metrics['dpo'])}.",
            "They do not adjust for within-group dependence; the paired group bootstrap is",
            "primary for stage comparisons.",
            "",
            f"- {_effect_interpretation(lexical_effect, 'Lexical', 'Supervised MLE')}",
            f"- {_effect_interpretation(dpo_effect, 'Supervised MLE', 'Guarded preference')}",
            f"- {_guard_interpretation(result)}",
            f"- {_objective_lesson(result)}",
            "",
            "These statements are deliberately benchmark-specific. Statistical uncertainty",
            "does not convert a public development benchmark into production validation.",
            "",
            "## Why this is an engineering result",
            "",
            "The central design question is not whether a large model can memorize a fixed list",
            "of tool labels. It is whether one compact scorer can evaluate the **query together",
            "with the schemas supplied at inference time**, including an explicit abstention",
            "choice. The resulting system has four inspectable stages:",
            "",
            "1. verify five files from a pinned Gorilla commit by byte length and SHA-256;",
            "2. preserve BFCL's genuine one-tool and two-to-four-tool menus and append `NO_TOOL`;",
            "3. fit one shared, randomly initialized 4,096-weight conditional-choice policy,",
            "   then refine against frozen-policy hard negatives with a validation-only guard;",
            "4. evaluate on requests isolated from fitting and calibration under the",
            "   constructed grouping rule, using",
            "   ranking, calibration, failure,",
            "   ablation, and paired-uncertainty diagnostics.",
            "",
            "## Data and split contract",
            "",
            f"- Source: BFCL V4 at Gorilla commit `{provenance['commit']}`.",
            f"- Parsed corpus: **{data['total_n']:,} requests** across "
            f"**{provenance['semantic_groups']:,} constructed query/label-family groups**.",
            f"- Corpus fingerprint: `{data['dataset_fingerprint_sha256']}`.",
            f"- Outer train: {outer['train']['n']:,} requests / {outer['train']['groups']:,} groups.",
            f"- Validation: {outer['validation']['n']:,} requests / "
            f"{outer['validation']['groups']:,} groups.",
            f"- Development test: {outer['test']['n']:,} requests / {outer['test']['groups']:,} groups.",
            f"- Split integrity: **{'PASS' if data['leakage']['passed'] else 'FAIL'}** — "
            "no task ID, normalized query, constructed group, or label-bearing split-family "
            "key crosses partitions.",
            "- Non-target candidate schemas may recur across partitions; this is **not an "
            "unseen-tool evaluation**.",
            "",
            "### Category counts",
            "",
            "| Split | Simple Python | Multiple | Irrelevance | Total |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for split in ("train", "validation", "test"):
        item = outer[split]
        categories = item["categories"]
        split_label = "Development test" if split == "test" else split.title()
        lines.append(
            f"| {split_label} | {categories['simple_python']} | {categories['multiple']} | "
            f"{categories['irrelevance']} | {item['n']} |"
        )

    lines.extend(
        [
            "",
            "### Candidate-schema recurrence audit",
            "",
            "The following intersections count candidate tool names shared by each pair of",
            "partitions. Nonzero values are allowed because a name can occur as a non-target",
            "candidate in a positive menu and therefore not be a split key in that partition.",
            "",
            "| Partition pair | Shared candidate tool names | Split-family overlap |",
            "|---|---:|---:|",
        ]
    )
    for pair in data["leakage"]["pairs"]:
        lines.append(
            f"| {pair['left']} / {pair['right']} | "
            f"{pair['candidate_name_intersection']} | {pair['split_family_overlap']} |"
        )

    inner = data["post_training_partition"]
    lines.extend(
        [
            "",
            "The outer training partition is split again by complete constructed groups:",
            f"{inner['sft_n']} supervised-MLE requests and {inner['preference_n']} "
            "preference requests.",
            "This prevents the preference stage from reusing supervised-fit groups while keeping",
            "validation and development-test partitions unchanged.",
            "",
            "## Model-fitting workflow",
            "",
            "### Lexical reference",
            "",
            "The fixed overlap formula combines normalized query/name overlap and",
            "query/full-schema overlap. Validation selects its `NO_TOOL` bias and",
            "temperature.",
            "",
            "### Supervised conditional MLE",
            "",
            "The 4,096-dimensional signed-hashing representation includes query/schema",
            "tokens, bigrams, overlaps, bounded cross-features, and schema-structure scalars.",
            "One shared weight vector scores every observed schema plus the sentinel; menu-level",
            "cross-entropy supplies the supervised objective. Weights start from random",
            "initialization; no pretrained language-model checkpoint is loaded, fine-tuned,",
            "or post-trained.",
            "",
            "### Guarded DPO-style preference refinement",
            "",
            f"The preference partition contributes {result['training']['preferences']['n']} pairs.",
            "For each request, the gold decision is paired against the frozen supervised policy's",
            "highest-scoring observed rejection. These are constructed hard-negative pairs,",
            "not human feedback.",
            "",
            "The raw preference update is interpolated with the supervised-MLE weights over a",
            "declared alpha grid. Selection",
            "uses validation exact accuracy, then validation NLL, then the smaller alpha:",
            "",
            "| Alpha | Validation exact accuracy | Validation NLL |",
            "|---:|---:|---:|",
        ]
    )
    for trial in guard["trials"]:
        selected = " **← selected**" if trial["alpha"] == guard["selected_alpha"] else ""
        lines.append(
            f"| {trial['alpha']:.2f}{selected} | "
            f"{_pct(trial['exact_routing_accuracy'])} | "
            f"{_number(trial['negative_log_likelihood'])} |"
        )

    lines.extend(
        [
            "",
            "## Feature ablation",
            "",
            "These are post-hoc development-test diagnostics; they do not feed model selection.",
            "",
            "| Guarded-preference input at evaluation | Exact accuracy |",
            "|---|---:|",
            f"| Full schema | {_pct(result['ablations']['full_schema'])} |",
            f"| Without parameter text | {_pct(result['ablations']['without_parameter_text'])} |",
            f"| Function name only | {_pct(result['ablations']['function_name_only'])} |",
            "",
            "Removing schema text improved this post-hoc score, which suggests a concrete",
            "hypothesis: verbose descriptions or parameters may add lexical noise for this",
            "representation. Because this diagnostic was inspected on development-test labels and",
            "does not refit the model, it must not be used to choose or advertise an alternative",
            "policy without a new development/evaluation cycle.",
            "",
            "## Aggregate failure audit",
            "",
            "| Stage | Errors | Unnecessary calls | Missed calls | Wrong tools |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for stage in STAGES:
        failure = result["failure_summary"][stage]
        lines.append(
            f"| {STAGE_LABELS[stage]} | {failure['failures']} | "
            f"{failure['unnecessary_tool']} | {failure['missed_tool']} | "
            f"{failure['wrong_tool']} |"
        )

    lines.extend(
        [
            "",
            "The learned stages shifted the error mix rather than uniformly improving it:",
            f"missed calls fell from {result['failure_summary']['lexical']['missed_tool']} "
            f"to {result['failure_summary']['dpo']['missed_tool']}, while wrong-tool errors "
            f"rose from {result['failure_summary']['lexical']['wrong_tool']} to "
            f"{result['failure_summary']['dpo']['wrong_tool']}. A deployment decision would",
            "need explicit costs for these different failures.",
            "",
            "## Confidence triage diagnostic",
            "",
            "Selective accuracy is computed by retaining the most confident decisions at",
            "each coverage level. It is descriptive and does not define a deployment threshold.",
            "",
            "| Coverage | Lexical reference | Supervised MLE | Guarded preference |",
            "|---:|---:|---:|---:|",
        ]
    )
    for index in range(len(metrics["lexical"]["risk_coverage"])):
        lexical_row = metrics["lexical"]["risk_coverage"][index]
        sft_row = metrics["sft"]["risk_coverage"][index]
        dpo_row = metrics["dpo"]["risk_coverage"][index]
        lines.append(
            f"| {_pct(lexical_row['coverage'])} | "
            f"{_pct(lexical_row['selective_accuracy'])} | "
            f"{_pct(sft_row['selective_accuracy'])} | "
            f"{_pct(dpo_row['selective_accuracy'])} |"
        )

    lines.extend(
        [
            "",
            "## Paired uncertainty",
            "",
            "The bootstrap resamples the documented constructed groups and keeps each request's",
            "stage predictions paired. It quantifies test-group resampling uncertainty",
            "conditional on this fitted run and benchmark design.",
            "The development-test partition is excluded from fitting and calibration in code, but",
            "results have been inspected during development; this is not preregistered",
            "confirmatory evidence.",
            "",
            "| Comparison | Difference | 95% group-bootstrap interval | Bootstrap fraction \u0394 > 0 | Groups |",
            "|---|---:|---:|---:|---:|",
            f"| Supervised MLE − lexical | {_pp(lexical_effect['difference'])} | "
            f"{_ci(lexical_effect)} | "
            f"{_pct(lexical_effect['bootstrap_fraction_positive'])} | "
            f"{lexical_effect['clusters']} |",
            f"| Guarded preference − supervised MLE | {_pp(dpo_effect['difference'])} | "
            f"{_ci(dpo_effect)} | "
            f"{_pct(dpo_effect['bootstrap_fraction_positive'])} | {dpo_effect['clusters']} |",
            "",
            "The bootstrap fraction is the empirical share of resampled group replicates",
            "with a positive paired difference. It is neither a posterior probability nor",
            "a frequentist p-value.",
            "",
            f"Secondary exact McNemar diagnostic for supervised MLE vs. guarded preference: "
            f"supervised-only correct = {mcnemar['a_only']}, preference-only correct = "
            f"{mcnemar['b_only']}, "
            f"two-sided p = {_number(mcnemar['exact_two_sided_p'], 4)}.",
            "",
            "## Reproduce and inspect",
            "",
            "```bash",
            "python download_data.py --accept-license",
            "python run_demo.py",
            "python -m unittest discover -s tests -v",
            "python public_release.py --check",
            "```",
            "",
            "The local `artifacts/` directory contains the full experiment manifest, split",
            "manifest, local-only row-level predictions, preference metadata, and compact",
            "model state. The prediction file omits raw queries but remains row-level data.",
            "Raw benchmark rows and all row-level artifacts are excluded from the public repository.",
            "",
            "### Result provenance",
            "",
            f"- Result schema: `{result['result_schema_version']}`.",
            f"- Upstream Gorilla commit: `{provenance['commit']}`.",
            f"- Parsed-corpus SHA-256: `{data['dataset_fingerprint_sha256']}`.",
            f"- Configuration SHA-256: `{result['config']['config_sha256']}`.",
            f"- Executable-source-tree SHA-256: `{reproducibility['source_tree_sha256']}`.",
            f"- Runtime-lock SHA-256: `{reproducibility['runtime_lock_sha256']}`.",
            f"- Runtime: Python `{runtime['python']}`; NumPy `{runtime['numpy']}`.",
            "",
            "The source-tree digest covers the executable source files listed in",
            "`RESULTS.json`; it",
            "is not a Git commit ID and excludes generated reports, raw data, and local",
            "artifacts. `RESULTS.json`, this Markdown report, and the HTML report are generated",
            "from the same aggregate result object.",
            "",
            "## Claim boundary",
            "",
            "This report supports statements about relative routing performance on the pinned",
            "BFCL-derived split. It does not support claims about argument generation, API",
            "execution, official BFCL performance, production safety, or real customer traffic.",
            "See [MATH.md](MATH.md), [DATA.md](DATA.md), and",
            "[LIMITATIONS.md](LIMITATIONS.md) for the full audit trail.",
            "",
            "## Next experiments",
            "",
            "Without reusing development-test labels for selection, the next development cycle should",
            "compare regularized schema channels, semantic representations, and cost-sensitive",
            "abstention on a fresh validation design; then evaluate argument generation and",
            "execution on an external BFCL-compatible partition.",
            "",
            f"_Configuration `{result['config']['config_sha256'][:12]}` · dataset "
            f"`{data['dataset_fingerprint_sha256'][:12]}` · "
            f"source `{reproducibility['source_tree_sha256'][:12]}` · "
            f"lock `{reproducibility['runtime_lock_sha256'][:12]}` · "
            f"{result['config']['bootstrap_repetitions']:,} bootstrap repetitions._",
            "",
        ]
    )
    return "\n".join(lines)


def _metric_rows_html(metrics: dict[str, Any]) -> str:
    definitions = (
        ("Exact decision accuracy", "exact_decision_accuracy", _pct),
        ("Positive tool accuracy", "positive_tool_accuracy", _pct),
        ("No-tool accuracy", "no_tool_accuracy", _pct),
        ("Multiple-menu accuracy", "native_multi_candidate_accuracy", _pct),
        ("Positive MRR", "positive_mrr", _number),
        ("NLL ↓", "negative_log_likelihood", _number),
        ("ECE ↓", "ece", _pct),
    )
    return "".join(
        "<tr><th>" + escape(label) + "</th>" + "".join(
            f"<td>{escape(formatter(metrics[stage][key]))}</td>" for stage in STAGES
        ) + "</tr>"
        for label, key, formatter in definitions
    )


def _bars_html(metrics: dict[str, Any]) -> str:
    colors = {"lexical": "#f5b942", "sft": "#65b5e8", "dpo": "#6fd6b4"}
    return "".join(
        f'<div class="bar-row"><span>{escape(STAGE_LABELS[stage])}</span>'
        f'<div class="track"><i style="width:{100*metrics[stage]["exact_decision_accuracy"]:.2f}%;'
        f'background:{colors[stage]}"></i></div><b>{_pct(metrics[stage]["exact_decision_accuracy"])}</b></div>'
        for stage in STAGES
    )


def build_html(result: dict[str, Any]) -> str:
    metrics = result["metrics"]
    data = result["data"]
    outer = data["outer_split"]
    reproducibility = result["reproducibility"]
    runtime = result["runtime"]
    lexical_effect = result["comparison"]["lexical_to_sft"]
    dpo_effect = result["comparison"]["sft_to_dpo"]
    guard = result["training"]["dpo_guard"]
    guard_rows = "".join(
        "<tr>"
        f"<td>{trial['alpha']:.2f}{' ✓' if trial['alpha'] == guard['selected_alpha'] else ''}</td>"
        f"<td>{_pct(trial['exact_routing_accuracy'])}</td>"
        f"<td>{_number(trial['negative_log_likelihood'])}</td>"
        "</tr>"
        for trial in guard["trials"]
    )
    failure_rows = "".join(
        "<tr>"
        f"<th>{escape(STAGE_LABELS[stage])}</th>"
        f"<td>{result['failure_summary'][stage]['failures']}</td>"
        f"<td>{result['failure_summary'][stage]['unnecessary_tool']}</td>"
        f"<td>{result['failure_summary'][stage]['missed_tool']}</td>"
        f"<td>{result['failure_summary'][stage]['wrong_tool']}</td>"
        "</tr>"
        for stage in STAGES
    )
    risk_rows = "".join(
        "<tr>"
        f"<th>{_pct(metrics['lexical']['risk_coverage'][index]['coverage'])}</th>"
        f"<td>{_pct(metrics['lexical']['risk_coverage'][index]['selective_accuracy'])}</td>"
        f"<td>{_pct(metrics['sft']['risk_coverage'][index]['selective_accuracy'])}</td>"
        f"<td>{_pct(metrics['dpo']['risk_coverage'][index]['selective_accuracy'])}</td>"
        "</tr>"
        for index in range(len(metrics["lexical"]["risk_coverage"]))
    )
    split_rows = "".join(
        "<tr>"
        f"<th>{'Development test' if name == 'test' else name.title()}</th>"
        f"<td>{outer[name]['n']}</td>"
        f"<td>{outer[name]['groups']}</td>"
        f"<td>{outer[name]['categories']['simple_python']}</td>"
        f"<td>{outer[name]['categories']['multiple']}</td>"
        f"<td>{outer[name]['categories']['irrelevance']}</td>"
        "</tr>"
        for name in ("train", "validation", "test")
    )
    leakage_rows = "".join(
        "<tr>"
        f"<th>{escape(pair['left'])} / {escape(pair['right'])}</th>"
        f"<td>{pair['candidate_name_intersection']}</td>"
        f"<td>{pair['split_family_overlap']}</td>"
        "</tr>"
        for pair in data["leakage"]["pairs"]
    )
    statement = _effect_interpretation(
        dpo_effect, "Supervised MLE", "Guarded preference"
    )
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="description" content="Aggregate BFCL-derived small-model tool-routing experiment report">
<title>BFCL schema-routing experiment report</title>
<style>
:root{{--bg:#071321;--panel:#101f2d;--panel2:#152b3d;--ink:#edf5fa;--muted:#9fb2c0;--line:#2b465b;--green:#6fd6b4;--blue:#65b5e8;--gold:#f5b942;--warn:#d4a85e}}
*{{box-sizing:border-box}} html{{scroll-behavior:smooth}} body{{margin:0;background:radial-gradient(circle at 82% 0,#17384d 0,var(--bg) 42%);color:var(--ink);font:15px/1.62 ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif}}
main{{max-width:1120px;margin:auto;padding:54px 24px 84px}} h1{{font-size:clamp(38px,6vw,66px);line-height:1.02;margin:.18em 0 .28em;letter-spacing:-.035em}} h2{{font-size:27px;margin-top:52px}} h3{{font-size:18px;margin-top:0}} p{{max-width:880px}} .eyebrow{{color:var(--green);letter-spacing:.15em;text-transform:uppercase;font-weight:800;font-size:12px}} .lede{{color:#c9d7e1;font-size:20px;max-width:930px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:16px}} .card{{background:linear-gradient(145deg,rgba(21,43,61,.96),rgba(13,29,42,.96));border:1px solid var(--line);border-radius:17px;padding:20px;box-shadow:0 18px 45px #0004}} .scope{{border-color:#705a35;background:#211b12}} .big{{font-size:36px;line-height:1;margin:.35em 0;color:var(--green);font-weight:800}} .muted{{color:var(--muted)}}
.pipeline{{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}} .step{{border:1px solid var(--line);border-radius:14px;background:var(--panel);padding:17px;min-height:126px}} .step b{{display:block;color:var(--green);margin-bottom:8px}} table{{width:100%;border-collapse:collapse;background:rgba(16,31,45,.92);border:1px solid var(--line);border-radius:13px;overflow:hidden}} th,td{{padding:11px 13px;border-bottom:1px solid var(--line);text-align:right}} th:first-child,td:first-child{{text-align:left}} thead th{{color:#bfd0dc;background:#0c1a27}} code{{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;color:#bce8e2}} .bar-row{{display:grid;grid-template-columns:165px 1fr 58px;gap:10px;align-items:center;margin:13px 0}} .track{{height:12px;background:#07111b;border-radius:8px;overflow:hidden}} .track i{{display:block;height:100%;border-radius:8px}} .pill{{display:inline-block;border:1px solid var(--line);border-radius:99px;padding:5px 10px;color:#c4d6e1;margin:3px 4px 3px 0}} a{{color:#8fd5ff}} footer{{margin-top:58px;color:var(--muted);border-top:1px solid var(--line);padding-top:20px}}
@media(max-width:780px){{.pipeline{{grid-template-columns:1fr 1fr}} .bar-row{{grid-template-columns:120px 1fr 53px}} th,td{{padding:8px;font-size:12px}}}} @media(max-width:480px){{.pipeline{{grid-template-columns:1fr}}}}
</style></head><body><main>
<div class="eyebrow">Reproducible aggregate report · BFCL-derived study</div>
<h1>Can a 4K-parameter router choose the right tool—and know when not to call one?</h1>
<p class="lede">A pinned public function-calling benchmark, dynamic schema menus, a from-scratch linear conditional-logit router, DPO-style hard-negative refinement, and a validation guard evaluated on a code-isolated development-test partition.</p>
<div class="card scope"><b>Decision:</b> {escape(_promotion_interpretation(result))}</div>
<p class="muted">The router's 4,096 weights start from random initialization. It is not a pretrained language model: no checkpoint is loaded, fine-tuned, or post-trained. The internal <code>sft</code> key is historical shorthand for supervised conditional-MLE fitting.</p>

<section><h2>Executive result</h2><div class="grid">
<div class="card"><h3>Development-test exact routing</h3>{_bars_html(metrics)}</div>
<div class="card"><h3>Guarded preference − supervised MLE</h3><div class="big">{_pp(dpo_effect['difference'])}</div><p>95% group-bootstrap interval <b>{escape(_ci(dpo_effect))}</b></p><p class="muted">{escape(statement)}</p></div>
<div class="card"><h3>Validation guard</h3><div class="big">α = {guard['selected_alpha']:.2f}</div><p>{escape(_guard_interpretation(result))}</p></div>
</div></section>
<p class="muted">{escape(_objective_lesson(result))}</p>

<section><h2>System in four stages</h2><div class="pipeline">
<div class="step"><b>01 · Verify</b>Five BFCL files pinned by commit, byte length, and SHA-256.</div>
<div class="step"><b>02 · Split</b>Queries and label-bearing families remain within one partition; other candidates may recur.</div>
<div class="step"><b>03 · Fit</b>Shared schema scorer: lexical → supervised MLE → guarded preference.</div>
<div class="step"><b>04 · Audit</b>Exact decisions, ranking, calibration, ablations, and paired uncertainty.</div>
</div></section>

<section><h2>Development-test metrics</h2><table><thead><tr><th>Metric</th><th>Lexical</th><th>Supervised MLE</th><th>Guarded preference</th></tr></thead><tbody>{_metric_rows_html(metrics)}</tbody></table><p class="muted">Descriptive item-level exact-accuracy 95% Wilson intervals: lexical {_wilson(metrics['lexical'])}; supervised MLE {_wilson(metrics['sft'])}; guarded preference {_wilson(metrics['dpo'])}. They do not adjust for within-group dependence; the paired group bootstrap is primary for stage comparisons.</p></section>

<section><h2>Dataset and split contract</h2><div class="grid"><div class="card"><h3>Published source</h3><p><b>{data['total_n']} requests</b> from BFCL V4 at pinned Gorilla commit <code>{escape(data['provenance']['commit'][:12])}</code>.</p><p><span class="pill">400 simple Python</span><span class="pill">200 multiple menus</span><span class="pill">240 irrelevance</span></p></div>
<div class="card"><h3>Leakage boundary</h3><p><b>{data['provenance']['semantic_groups']} constructed groups</b>. Task ID, normalized query, group ID, and label-bearing split-family overlaps are asserted at zero.</p><p class="muted">Non-target candidates can recur; this is not an unseen-tool evaluation. Exact-key isolation does not rule out paraphrases or shared benchmark templates. Corpus <code>{escape(data['dataset_fingerprint_sha256'][:16])}</code></p></div>
<div class="card"><h3>Scope</h3><p>Tool-name or <code>NO_TOOL</code> routing only. No argument generation, tool execution, or official BFCL score.</p></div></div>
<table><thead><tr><th>Split</th><th>Requests</th><th>Groups</th><th>Simple</th><th>Multiple</th><th>Irrelevance</th></tr></thead><tbody>{split_rows}</tbody></table><h3>Candidate-schema recurrence audit</h3><p class="muted">Shared candidate names are allowed when a name occurs as a positive-menu non-target and is therefore not a split key in that partition.</p><table><thead><tr><th>Partition pair</th><th>Shared candidate names</th><th>Split-family overlap</th></tr></thead><tbody>{leakage_rows}</tbody></table></section>

<section><h2>What was fitted</h2><div class="grid">
<div class="card"><h3>Lexical reference</h3><p>The overlap scores require no fitted feature weights; validation still fits a sentinel bias and temperature.</p></div>
<div class="card"><h3>Supervised conditional MLE</h3><p>One from-scratch, randomly initialized 4,096-weight linear vector scores each supplied schema and <code>NO_TOOL</code> from hashed pair features.</p></div>
<div class="card"><h3>DPO-style preference refinement</h3><p>Gold decisions are paired with frozen supervised-policy hard negatives from a separate constructed-group preference partition.</p></div>
</div></section>

<section><h2>Validation-only preference guard</h2><p>Exact accuracy selects alpha; NLL and smaller alpha break ties. Alpha zero is a complete rollback to supervised MLE.</p><table><thead><tr><th>Alpha</th><th>Validation exact accuracy</th><th>Validation NLL</th></tr></thead><tbody>{guard_rows}</tbody></table></section>

<section><h2>Ablation and failure audit</h2><div class="grid"><div class="card"><h3>Post-hoc feature ablation</h3><p>Full schema: <b>{_pct(result['ablations']['full_schema'])}</b></p><p>No parameter text: <b>{_pct(result['ablations']['without_parameter_text'])}</b></p><p>Name only: <b>{_pct(result['ablations']['function_name_only'])}</b></p></div><div class="card"><h3>Interpretation</h3><p>Ablations diagnose representation dependence on the development-test partition; they do not select the policy or justify a causal claim about feature value. The name-only result is a hypothesis about lexical noise, not a replacement model.</p></div></div>
<table><thead><tr><th>Stage</th><th>Errors</th><th>Unnecessary calls</th><th>Missed calls</th><th>Wrong tools</th></tr></thead><tbody>{failure_rows}</tbody></table><p class="muted">The learned policy reduced missed calls from {result['failure_summary']['lexical']['missed_tool']} to {result['failure_summary']['dpo']['missed_tool']}, but wrong-tool errors rose from {result['failure_summary']['lexical']['wrong_tool']} to {result['failure_summary']['dpo']['wrong_tool']}. Different error types need explicit costs.</p></section>

<section><h2>Confidence triage diagnostic</h2><p class="muted">Selective accuracy retains the most confident decisions at each coverage. This is descriptive, not a deployment threshold.</p><table><thead><tr><th>Coverage</th><th>Lexical</th><th>Supervised MLE</th><th>Guarded preference</th></tr></thead><tbody>{risk_rows}</tbody></table></section>

<section><h2>Paired uncertainty</h2><div class="grid"><div class="card"><h3>Supervised MLE − lexical</h3><div class="big">{_pp(lexical_effect['difference'])}</div><p>95% interval {escape(_ci(lexical_effect))}</p><p class="muted">Bootstrap fraction Δ &gt; 0: {_pct(lexical_effect['bootstrap_fraction_positive'])}</p></div><div class="card"><h3>Guarded preference − supervised MLE</h3><div class="big">{_pp(dpo_effect['difference'])}</div><p>95% interval {escape(_ci(dpo_effect))}</p><p class="muted">Bootstrap fraction Δ &gt; 0: {_pct(dpo_effect['bootstrap_fraction_positive'])}</p></div></div><p class="muted">The nonparametric bootstrap resamples the documented constructed groups and preserves paired predictions. It covers test-group resampling variation conditional on this run—not deployment shift. The bootstrap fraction is the empirical share of resampled group replicates with a positive paired difference; it is neither a posterior probability nor a p-value. The development-test partition is excluded from fitting and calibration in code, but its results have been inspected during development; these intervals are descriptive rather than preregistered confirmatory evidence.</p></section>

<section><h2>Result provenance</h2><div class="grid"><div class="card"><h3>Data and configuration</h3><p>Gorilla commit <code>{escape(data['provenance']['commit'][:12])}</code><br>Parsed corpus <code>{escape(data['dataset_fingerprint_sha256'][:16])}</code><br>Configuration <code>{escape(result['config']['config_sha256'][:16])}</code></p></div><div class="card"><h3>Executable source</h3><p>Source tree <code>{escape(reproducibility['source_tree_sha256'][:16])}</code><br>Runtime lock <code>{escape(reproducibility['runtime_lock_sha256'][:16])}</code><br>Python {escape(runtime['python'])} · NumPy {escape(runtime['numpy'])}</p></div></div><p class="muted">The source-tree digest covers the executable files listed in <code>RESULTS.json</code>; it is not a Git commit ID and excludes generated reports, raw data, and local artifacts. The canonical <code>RESULTS.json</code>, Markdown report, and HTML report are generated from the same aggregate result object.</p></section>

<section><h2>Next experiments</h2><div class="card"><p>Without reusing development-test labels for selection, compare regularized schema channels, semantic representations, and cost-sensitive abstention on a fresh validation design; then extend evaluation to argument generation and execution on an external BFCL-compatible partition.</p></div></section>

<section><h2>Claim boundary</h2><div class="card scope"><p><b>Supported:</b> relative schema-routing behavior on this pinned BFCL-derived split.</p><p><b>Not supported:</b> argument correctness, API execution, official BFCL ranking, production security, customer-traffic performance, or general language-model improvement.</p></div></section>

<footer>Configuration <code>{escape(result['config']['config_sha256'][:12])}</code> · dataset <code>{escape(data['dataset_fingerprint_sha256'][:12])}</code> · source <code>{escape(reproducibility['source_tree_sha256'][:12])}</code> · lock <code>{escape(reproducibility['runtime_lock_sha256'][:12])}</code> · {result['config']['bootstrap_repetitions']} bootstrap repetitions · aggregate data only<br>Upstream source: <a href="https://github.com/ShishirPatil/gorilla/tree/{escape(data['provenance']['commit'])}">Gorilla/BFCL</a> · methodology and limitations are documented in the repository.</footer>
</main></body></html>"""
    return html


def build_report(result: dict[str, Any], output: str | Path) -> None:
    """Backward-compatible helper: render the self-contained HTML report."""

    Path(output).write_text(build_html(result), encoding="utf-8")


def build_public_reports(result: dict[str, Any], repository_root: str | Path) -> None:
    """Write reviewed aggregate reports without publishing row-level benchmark data."""

    root = Path(repository_root)
    docs = root / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    (root / "REPORT.md").write_text(build_markdown(result), encoding="utf-8")
    (docs / "index.html").write_text(build_html(result), encoding="utf-8")
