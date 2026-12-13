"""Generate source-backed figures, tables and a standalone academic PDF report."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from xml.sax.saxutils import escape

import numpy as np

from differential_ml.experiments import write_csv, write_json

COLORS = {"standard": "#D55E00", "differential": "#0072B2", "quadratic": "#555555"}


def read_rows(path):
    with Path(path).open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key, value in row.items():
            if value == "":
                row[key] = None
            else:
                try:
                    row[key] = float(value)
                except ValueError:
                    pass
    return rows


def build_materials(output, root):
    tick = perf_counter()
    output, root = Path(output), Path(root)
    run = json.loads((output / "run.json").read_text())
    config = run["config"]
    raw = read_rows(output / "metrics.csv")
    max_n = max(config["train_sizes"])
    summaries = []
    grouped = defaultdict(list)
    for row in raw:
        if row["region"] == "all" and row["training_states"] == max_n:
            grouped[(row["case"], row["method"])].append(row)
    for (case, method), rows in grouped.items():
        summary = {"case": case, "method": method, "training_states": max_n, "seeds": len(rows)}
        for name in [
            "price_rmse",
            "delta_rmse",
            "vega_rmse",
            "rho_rmse",
            "price_p95_abs_error",
            "price_max_abs_error",
            "reference_price_se_rms",
            "reference_delta_se_rms",
            "reference_vega_se_rms",
            "training_seconds",
            "joint_label_seconds_max_dataset",
            "value_label_seconds_max_dataset",
            "inference_seconds_test_batch",
            "reference_seconds_test_batch",
            "break_even_evaluations_timing_estimate",
        ]:
            numbers = [r[name] for r in rows if r[name] is not None]
            summary[name] = float(np.mean(numbers)) if numbers else None
            summary[name + "_seed_sd"] = (
                float(np.std(numbers, ddof=1)) if len(numbers) > 1 else None
            )
        summaries.append(summary)
    write_csv(output / "summary_metrics.csv", summaries)
    regional = defaultdict(list)
    for row in raw:
        if row["training_states"] == max_n and row["region"] != "all":
            regional[(row["case"], row["method"], row["region"])].append(row)
    regional_rows = []
    for (case, method, region), rows in regional.items():
        regional_rows.append(
            {
                "case": case,
                "method": method,
                "region": region,
                **{
                    key: float(np.mean([r[key] for r in rows]))
                    for key in (
                        "price_rmse",
                        "delta_rmse",
                        "price_p95_abs_error",
                        "price_max_abs_error",
                    )
                },
            }
        )
    write_csv(output / "regional_summary.csv", regional_rows)
    lookup = {(s["case"], s["method"]): s for s in summaries}
    cases = config["cases"]
    wins = {
        metric: sum(
            lookup[(c, "differential")][metric] < lookup[(c, "standard")][metric]
            for c in cases
            if lookup[(c, "standard")][metric] is not None
        )
        for metric in ("price_rmse", "delta_rmse", "vega_rmse")
    }
    sample_efficiency = []
    for c in cases:
        small = [
            r["price_rmse"]
            for r in raw
            if r["case"] == c
            and r["method"] == "differential"
            and r["region"] == "all"
            and r["training_states"] == min(config["train_sizes"])
        ]
        large = lookup[(c, "standard")]["price_rmse"]
        sample_efficiency.append(
            {
                "case": c,
                "differential_small_n": min(config["train_sizes"]),
                "small_price_rmse": float(np.mean(small)),
                "standard_large_n": max_n,
                "large_price_rmse": large,
                "smaller_differential_beats_larger_standard": bool(np.mean(small) < large),
            }
        )
    write_csv(output / "sample_efficiency.csv", sample_efficiency)
    _figures(output, raw, summaries, config)
    report = _report_text(run, summaries, wins, sample_efficiency, output)
    # Repository documentation is kept local alongside this source-backed research code.
    (root / "docs/final_report.md").write_text(report)
    _pdf(output, root, run, summaries, wins, sample_efficiency)
    write_json(
        output / "materials.json",
        {
            "seconds": perf_counter() - tick,
            "wins": wins,
            "neural_fits": sum(
                r["method"] in ("standard", "differential") and r["region"] == "all" for r in raw
            ),
            "scope": "fixed synthetic experiment; two seeds are descriptive",
        },
    )


def _figures(output, raw, summaries, config):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    cases = config["cases"]
    fig, axes = plt.subplots(
        int(np.ceil(len(cases) / 2)),
        2,
        figsize=(11, 2.5 * int(np.ceil(len(cases) / 2))),
        constrained_layout=True,
        squeeze=False,
    )
    for ax, case in zip(axes.flat, cases, strict=False):
        for method, marker in [("standard", "o"), ("differential", "s"), ("quadratic", "^")]:
            sizes, means, sd = [], [], []
            for n in config["train_sizes"]:
                numbers = [
                    r["price_rmse"]
                    for r in raw
                    if r["case"] == case
                    and r["method"] == method
                    and r["region"] == "all"
                    and r["training_states"] == n
                ]
                sizes.append(n)
                means.append(np.mean(numbers))
                sd.append(np.std(numbers, ddof=1) if len(numbers) > 1 else 0)
            means, sd = np.array(means), np.array(sd)
            ax.plot(sizes, means, marker + "-", color=COLORS[method], label=method)
            ax.fill_between(
                sizes, np.maximum(means - sd, 1e-8), means + sd, color=COLORS[method], alpha=0.12
            )
        ax.set(
            xscale="log",
            yscale="log",
            title=case,
            xlabel="Training market states",
            ylabel="Price RMSE (product units)",
        )
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle("Sample efficiency: means over seeds; shading = +/- one seed SD (not a CI)")
    fig.savefig(figures / "sample_efficiency.png", dpi=155)
    plt.close(fig)
    lookup = {(s["case"], s["method"]): s for s in summaries}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), constrained_layout=True)
    for ax, metric, label in zip(
        axes,
        ["price_rmse", "delta_rmse", "vega_rmse"],
        ["Price", "Delta", "Shared vega"],
        strict=True,
    ):
        names = [c for c in cases if lookup[(c, "standard")][metric] is not None]
        ratios = [
            lookup[(c, "differential")][metric] / lookup[(c, "standard")][metric] for c in names
        ]
        ax.barh(names, ratios, color=["#0072B2" if r < 1 else "#D55E00" for r in ratios])
        ax.axvline(1, color="black", linestyle="--", lw=1)
        ax.set(
            xlabel="Differential / standard RMSE",
            title=label,
            xlim=(0, max(1.15, max(ratios) * 1.15)),
        )
        ax.tick_params(axis="y", labelsize=8)
    fig.suptitle(
        f"At {max(config['train_sizes']):,} states: below 1 favors differential; reference noise included"
    )
    fig.savefig(figures / "accuracy_ratios.png", dpi=160)
    plt.close(fig)
    histories = json.loads((output / "histories.json").read_text())
    selected_cases = [c for c in ("bachelier_d7", "autocallable_d3") if c in cases]
    if selected_cases:
        fig, axes = plt.subplots(
            1, len(selected_cases), figsize=(10, 3.6), constrained_layout=True, squeeze=False
        )
        for ax, case in zip(axes.flat, selected_cases, strict=True):
            for method in ("standard", "differential"):
                key = f"{case}_{method}_seed{config['seeds'][0]}_n{max(config['train_sizes'])}"
                history = histories[key]
                ax.plot(
                    [h["epoch"] for h in history],
                    [h["validation_price_mse_normalized"] for h in history],
                    label=method,
                    color=COLORS[method],
                )
            ax.set(
                title=case, xlabel="Epoch", ylabel="Validation normalized price MSE", yscale="log"
            )
            ax.legend()
        fig.savefig(figures / "learning_curves.png", dpi=160)
        plt.close(fig)
    if not (output / "portfolio_scenarios.csv").exists():
        return
    rows = read_rows(output / "portfolio_scenarios.csv")
    names = list(dict.fromkeys(r["scenario"] for r in rows if r["scenario"] != "base"))
    fig, ax = plt.subplots(figsize=(11, 4.5), constrained_layout=True)
    index = np.arange(len(names))
    standard = [
        next(r for r in rows if r["scenario"] == n and r["method"] == "standard") for n in names
    ]
    differential = [
        next(r for r in rows if r["scenario"] == n and r["method"] == "differential") for n in names
    ]
    ax.bar(
        index - 0.27,
        [r["reference_pnl"] for r in standard],
        width=0.18,
        color="#222222",
        yerr=[1.96 * r["reference_pnl_paired_se"] for r in standard],
        capsize=2,
        label="MC reference +/- 1.96 paired SE",
    )
    ax.bar(
        index - 0.09,
        [r["surrogate_full_pnl"] for r in standard],
        width=0.18,
        color=COLORS["standard"],
        label="Standard NN full revaluation",
    )
    ax.bar(
        index + 0.09,
        [r["surrogate_full_pnl"] for r in differential],
        width=0.18,
        color=COLORS["differential"],
        label="Differential NN full revaluation",
    )
    ax.bar(
        index + 0.27,
        [r["local_reference_pnl"] for r in standard],
        width=0.18,
        color="#999999",
        label="Local reference first-order estimate",
    )
    ax.set(
        xticks=index,
        xticklabels=[n.replace("_", "\n") for n in names],
        ylabel="Portfolio P&L (currency units)",
        title="Mixed-book simultaneous shocks; new-issue contracts with fixed references",
    )
    ax.axhline(0, color="black", lw=0.6)
    ax.legend(fontsize=8)
    fig.savefig(figures / "portfolio_scenarios.png", dpi=160)
    plt.close(fig)


def _report_text(run, summaries, wins, efficiency, output):
    config = run["config"]
    table = ["| Case | Method | Price RMSE | Delta RMSE | Vega RMSE |", "|---|---|---:|---:|---:|"]
    for s in summaries:
        if s["method"] == "quadratic":
            continue
        v = "N/A" if s["vega_rmse"] is None else f"{s['vega_rmse']:.5g}"
        table.append(
            f"| {s['case']} | {s['method']} | {s['price_rmse']:.5g} | {s['delta_rmse']:.5g} | {v} |"
        )
    smaller = sum(r["smaller_differential_beats_larger_standard"] for r in efficiency)
    portfolio = (
        json.loads((output / "portfolio.json").read_text())
        if (output / "portfolio.json").exists()
        else None
    )
    text = f"""# Differential Machine Learning for Derivatives Pricing and Portfolio Risk

NYU Courant - Trends in Financial Data Science | Independent research prototype | 12 December 2026

## Executive summary

Under the fixed synthetic configurations tested here, training on values and sensitivities improves mean held-out price RMSE in {wins["price_rmse"]} of {len(config["cases"])} cases and delta RMSE in {wins["delta_rmse"]} of {len(config["cases"])} cases at {max(config["train_sizes"]):,} training states. Shared-vega improvement is not universal ({wins["vega_rmse"]} of {len(config["cases"]) - 1} GBM cases). Differential training at {min(config["train_sizes"]):,} states beats the standard network at {max(config["train_sizes"]):,} states for price RMSE in {smaller} of {len(efficiency)} cases. These are means across {len(config["seeds"])} seeds, not statistical significance claims or original paper results. [1]

The research question is answered positively within these tested cases, with qualifications: finite model capacity, derivative-label variance, stress extrapolation and reference Monte Carlo noise remain important. Autocallable differential results are experimental. A mixed-book scenario demonstration exposes nonlinear P&L missed by local first-order estimates; it does not establish trading alpha or production readiness. [1,2]

## Financial model and product definition

The preserved seven-asset Bachelier setup follows a driftless Gaussian model with fixed project weights/covariance, strike 110 and one-year maturity. It remains a replication benchmark rather than an exact match of Figure 3 numerical values. The independent extension uses risk-neutral correlated GBM, `dS_i/S_i=(r-q_i)dt+v*a_i*dW_i`, with continuous dividend yield 1%, positive prices, fixed relative volatilities and equicorrelation 0.35. Exact exponential transitions are sampled at contractual observation dates; there is no Euler discretization or continuous barrier monitoring. Discount every payment at its settlement date. [3]

Implemented products are vanilla calls/puts, arithmetic and geometric basket calls/puts, normalized worst-of Europeans, and a quarterly worst-of autocallable. The learning sweep uses representative calls and a worst-of put, rather than every product/option combination. The note pays an eligible 8% annualized coupon (70% barrier), then autocalled principal at the first three dates (100% barrier). At maturity a terminal-only 60% knock-in activates 1:1 downside participation, otherwise principal repays at par. Discrete knock-in and coupon memory are implemented and tested but not swept. See the complete worked contract specification in `autocallable_contract.md`.

## Learning and sensitivity methodology

Value-only learning fits conditional values. Differential learning also fits input gradients. Differentiating an already trained model is available for either method; it is not differential training. The financial model determines the pricing expectation and the network approximates it. This is unrelated to double/debiased machine learning.

Targets average {config["training_inner"]} discounted path payoffs per GBM state; Bachelier uses one path. Continuous European payoffs admit pathwise/autograd labels under integrability and almost-sure differentiability. The discontinuous note uses full discrete-path likelihood-ratio scores and explicit discount derivatives, with a deterministic principal control variate. These are unbiased price-gradient estimators under this model, not derivatives of indicator functions holding the normal noise fixed. They can have high variance. Five representative states and two CRN finite-difference bump sizes were checked; paired standard errors are in the saved estimator-validation table. [4]

For train-only standardization, `z=(x-mu_x)/s_x`, `u=(y-mu_y)/s_y`, the gradient target is `g_z=g_x*s_x/s_y`. The differential objective adds training-RMS-normalized gradient error with fixed weight 1; `create_graph=True` preserves the parameter gradient of that loss. Both MLPs use three 32-unit Softplus layers, matched seeds/batches and {config["epochs"]} Adam/cosine epochs. Both select the best common validation price MSE, without test tuning. The value-only quadratic ridge baseline is also measured. [1,3]

## Independent experiments and results

Training sizes are {config["train_sizes"]}; model/data seeds are {config["seeds"]}. GBM evaluation contains {config["test_states_per_region"]} ordinary, {config["test_states_per_region"]} stressed and {config["test_states_per_region"]} near-boundary states per case. Bachelier has {config["bachelier_test_states"]} independent states. Arithmetic baskets span 1, 3 and 7 assets, but their distributions and independent draws change with dimension, so this is a robustness check, not an isolated causal dimension effect.

Black-Scholes and geometric-basket references are analytical. Remaining test prices/Greeks use {config["reference_paths"]:,} independent paths per state, with per-state standard errors. Errors against MC contain reference noise. Worst-of prices are in normalized performance units; most other prices are currency units. Vega is per 1.0 decimal shared volatility, not per 1%. [1]

{chr(10).join(table)}

![Sample-size study](../results/final/figures/sample_efficiency.png)

![Price and Greek error ratios](../results/final/figures/accuracy_ratios.png)

The seven-asset GBM arithmetic basket is a useful counterexample to uniform improvement: shared vega can worsen even when price and delta improve. Regional tail/worst errors, per-asset deltas, both seeds and all fits remain in `metrics.csv`; the summary does not replace them. Two seeds are too few for general significance claims. [1]

## Runtime and amortization

The measured main experiment stage took {run["total_experiment_seconds"]:.3f} seconds on {run["platform"]}, CPU float64 with {run["threads"]} PyTorch thread(s). It includes the full sample-size/method sweep and shared maximum-size datasets, not just one fit. Greek validation, portfolio reference work and material generation have separate recorded costs. Per-fit tables distinguish value/joint label generation, validation, training, inference and reference time. Inference includes prices and input Greeks. [1]

A per-fit break-even estimate includes the actual shared maximum-data cost plus validation and training, divided by measured per-state reference/inference savings. No benefit is asserted if that denominator is nonpositive. Analytical pricing is already extremely cheap; MC comparisons include their Greek computation and Python batching choices. These throughput measurements are environment-dependent, not production speed guarantees.
"""
    if portfolio:
        rows = read_rows(output / "portfolio_scenarios.csv")
        stress = next(
            r for r in rows if r["scenario"] == "combined_stress" and r["method"] == "differential"
        )
        text += f"""
## Portfolio applications

The five-instrument long/short book aggregates `quantity * multiplier * unit_price` and the same scaled gradients. It includes explicit worst-of multiplier 100, shares market inputs, and stores instrument attribution and post-shock risk. A proposed +3 worst-of-put trade changes model value by {portfolio["proposed_trade"]["value_change"]:.3f}; costs/premium financing are separate from mark-to-market. [2]

Under the simultaneous combined stress, reference P&L is {stress["reference_pnl"]:.3f} with paired MC SE {stress["reference_pnl_paired_se"]:.3f}, while the local reference delta/vega/rho estimate gives {stress["local_reference_pnl"]:.3f}. Differential full revaluation gives {stress["surrogate_full_pnl"]:.3f}; its approximation error is {stress["surrogate_pnl_error"]:.3f}. Other scenarios still show material surrogate errors. This is evidence of a useful approximation workflow, not exact pricing. [2]

![Portfolio scenario revaluation](../results/final/figures/portfolio_scenarios.png)

Stocks alone remove the selected deltas but leave common vega. Adding an ATM call can remove those targeted first-order risks subject to fractional +/-250 bounds, at the reported premium/transaction cost assumptions. It materially changes untargeted rho: inspect `portfolio.json`. There is no dynamic hedging backtest, gamma hedge, integer-lot constraint or cost-optimal execution claim. The scenarios revalue new issues instantaneously with fixed references; seasoned notes require historical contract state.
"""
    if (output / "differential_pca.json").exists():
        pca = json.loads((output / "differential_pca.json").read_text())
        text += f"""
## Focused optional methods

Differential PCA whitens inputs and diagonalizes the **uncentered** gradient second moment, preserving constant linear risk. On the saved Bachelier datasets it reduces seven inputs to {pca[0]["relevant_dimension"]} relevant direction, aligned with the basket weights (absolute cosine {pca[0]["basket_direction_abs_cosine"]:.10f}). Differential quadratic least squares is compared on the same data in `differential_regression.csv`. These are completed controlled checks, not a full high-dimensional portfolio factor study. [5]
"""
    text += """
## Limitations and conclusion

The evidence supports the value of first-order labels for these finite synthetic problems, with weaker conclusions for high-variance LR-trained barrier products. It does not show universal dominance, calibrated market accuracy, accurate second derivatives or profitable trading. Gamma/cross-Greeks require separate validation. The large configuration and exact Figure-3-budget configuration are provided but were not executed in this laptop study. Full local-volatility autocallables, continuous barriers, Asian options, stochastic volatility, seasoned notes, conditional cross-contract models and real-market calibration were deferred to protect validation quality and presentation coherence.

## Evidence and references

[1] `results/final/run.json`, `metrics.csv`, `summary_metrics.csv`, `histories.json`, `seed_manifest.json` and saved `.npz` split/reference/error arrays. Configuration: `configs/demo.json`. All reported experiments are independent project results.

[2] `results/final/portfolio_scenarios.csv`, `portfolio_attribution.csv`, `portfolio_exposures.csv` and `portfolio.json`. Reference paths and scenario seeds are recorded there; base/scenario P&L uncertainty uses paired paths.

[3] Huge, B. and Savine, A. (2020), *Differential Machine Learning*, arXiv:2005.02347v4, https://arxiv.org/abs/2005.02347v4. Authors' demonstration repository: https://github.com/differential-machine-learning/notebooks. Our GBM autocallable, LR labels and mixed equity-options book are independent extensions, not the paper's proprietary examples.

[4] Broadie, M. and Glasserman, P. (1996), *Estimating Security Price Derivatives Using Simulation*, Management Science 42(2), 269-285, https://doi.org/10.1287/mnsc.42.2.269. Numerical evidence: `results/final/greek_validation.csv` and `greek_validation_summary.json`. LR scores are derived specifically for this project's discrete GBM in `methodology.md`.

[5] `results/final/differential_pca.json` and `differential_regression.csv`; source: `reduction.py` and `extensions.py`. The paper's appendices and follow-up work motivate differential PCA/regression; implementation and results here are independent.

Reproduce the full local workflow with `python scripts/run_project.py`, then `python scripts/build_materials.py` and `python scripts/execute_notebook.py notebooks/02_end_to_end_project.ipynb`. See the README for setup, tests and larger optional configurations.
"""
    return text


def _pdf(output, root, run, summaries, wins, efficiency):
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import (
        Image,
        PageBreak,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    destination = root / "output/pdf"
    destination.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="BodyResearch", fontName="Helvetica", fontSize=10, leading=14, spaceAfter=9
        )
    )
    styles.add(
        ParagraphStyle(
            name="SmallResearch", fontName="Helvetica", fontSize=8, leading=11, spaceAfter=6
        )
    )
    story = []
    config = run["config"]
    case_count = len(config["cases"])
    gbm_count = sum(not case.startswith("bachelier") for case in config["cases"])

    def title(text):
        story.append(Paragraph(escape(text), styles["Heading1"]))

    def p(text, small=False):
        story.append(Paragraph(escape(text), styles["SmallResearch" if small else "BodyResearch"]))

    def table(rows, widths):
        converted = [
            [Paragraph(escape(str(cell)), styles["SmallResearch"]) for cell in row] for row in rows
        ]
        t = Table(converted, colWidths=widths, repeatRows=1, hAlign="LEFT")
        t.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e5eef5")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                    ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.HexColor("#557080")),
                ]
            )
        )
        story.append(t)

    def figure(name, width=6.7 * inch):
        from PIL import Image as PILImage

        path = output / "figures" / name
        with PILImage.open(path) as im:
            height = width * im.height / im.width
        story.append(Image(str(path), width=width, height=height))

    title("Differential Machine Learning for Derivatives Pricing and Portfolio Risk")
    p(
        "NYU Courant | Trends in Financial Data Science | Independent research prototype | 12 December 2026",
        True,
    )
    title("Executive summary")
    p(
        f"At {max(config['train_sizes']):,} training states, differential training lowered mean price RMSE in {wins['price_rmse']}/{case_count} cases and delta RMSE in {wins['delta_rmse']}/{case_count} cases. Shared vega improved in {wins['vega_rmse']}/{gbm_count} GBM cases. Results average {len(config['seeds'])} training seeds; these counts are descriptive and are not significance tests. [1]"
    )
    p(
        "The evidence favors sensitivity labels within the tested synthetic models, with limitations from finite data, stressed extrapolation and derivative-label variance. Differentiated networks are approximations to a financial model, not predictors of market returns."
    )
    p(
        "The discontinuous autocallable is priced without smoothing using discrete GBM and likelihood-ratio labels. Its differential-learning results remain experimental: estimator agreement was checked numerically, but Greek reference noise and approximation errors remain visible. [4]"
    )
    rows = [["Case", "Standard price RMSE", "Differential price RMSE"]]
    lookup = {(s["case"], s["method"]): s for s in summaries}
    for c in run["config"]["cases"]:
        rows.append(
            [
                c,
                f"{lookup[(c, 'standard')]['price_rmse']:.5g}",
                f"{lookup[(c, 'differential')]['price_rmse']:.5g}",
            ]
        )
    table(rows, [190, 140, 150])
    p(
        "All numbers are independently generated project results. Worst-of prices are normalized performance units; other prices are currency units. Model errors against MC references include sampling noise. Original paper numerical results are not inserted into these tables.",
        True,
    )
    story.append(PageBreak())
    title("1. Financial model, labels and learning")
    p(
        "Research question: does adding value sensitivities improve price/Greek accuracy, sample efficiency and practical scenario analysis? Differential Machine Learning here is unrelated to double/debiased machine learning."
    )
    p(
        "GBM dynamics: dS_i/S_i = (r-q_i)dt + v*a_i*dW_i. Inputs are absolute spots, shared decimal volatility v and decimal rate r. Dividends are fixed at 1%; correlation is 0.35; relative volatilities a_i are fixed at one. Exact exponential transitions are sampled at observation dates. Each payment is discounted at its own settlement date. Bachelier is retained as a separate Gaussian replication benchmark. [3]"
    )
    p(
        "Vanilla calls/puts have Black-Scholes prices, deltas, vegas and rho. A geometric basket is lognormal and supplies another exact reference. Arithmetic baskets and worst-of options use MC when no closed form applies. Greeks use physical units: vega per 1.0 volatility, rho per 1.0 rate; multiply by 0.01 or 0.0001 for one vol point or basis point."
    )
    p(
        "Continuous European payoffs use fixed-noise pathwise autograd. Kinks/ties are probability-zero under the nonsingular model, and integrability permits differentiation under expectation. Autocall indicators are discontinuous; naive pathwise AD is rejected."
    )
    p(
        "For the note, LR differentiates the path density. With A_k = inverse(correlation)*z_k: spot score A_1i/(S_i*sigma_i*sqrt(dt_1)); vol-increment score (z_k*A_k-d)/v - sqrt(dt_k)*sum_i(a_i*A_ki); rate-increment score sqrt(dt_k)*sum_i(A_ki/sigma_i). For a payment use cumulative scores through its date, and include -t*discounted_cashflow in rho. A deterministic final-notional control variate reduces score variance without changing the expectation. [4]"
    )
    p(
        "Training labels average 8 discounted path payoffs/gradients per GBM state (one path for Bachelier). They remain noisy estimates. Distinct state/shock seeds separate training, validation, test and final portfolio reference work."
    )
    p(
        "Train-only scaling: z=(x-mean_x)/scale_x; u=(y-mean_y)/scale_y; gradient target du/dz = (dy/dx)*scale_x/scale_y. Loss adds value MSE and training-RMS-normalized sensitivity MSE, with fixed weight 1. Softplus activations and create_graph=True let sensitivity errors update network parameters."
    )
    p(
        f"Paired networks share {config['depth']} hidden layers of {config['width']} units, initialization, batches and {config['epochs']} Adam/cosine epochs. Both select the lowest independent validation price MSE. Equal epoch budgets entail different measured compute costs. Autograd of a trained value-only net is not differential training."
    )
    story.append(PageBreak())
    title("2. Precisely specified autocallable")
    rows = [
        ["Term", "Default contract"],
        [
            "Reference/observations",
            "Three fixed initial levels 100; quarterly times 0.25, 0.5, 0.75, 1.0 years",
        ],
        ["Worst performance", "W=min(S_i/reference_i); notional 100; new issue at valuation"],
        ["Coupon", "Annual 8% times quarter accrual; pay 2 if W>=0.70 and alive"],
        ["Autocall", "First three dates only: W>=1.00 repays 100 after any eligible coupon"],
        ["Terminal principal", "If W_final<0.60, pay 100*min(1,W_final); otherwise 100"],
        [
            "Alternative KI/memory",
            "Discrete KI monitors contractual dates only. Memory pays missed coupons at a later qualifying date; both are configurable/tested but not in the main sweep",
        ],
        [
            "Settlement",
            "Cash settlement immediately on each observation; discount exp(-r*t). No issuer default, spread or funding costs",
        ],
    ]
    table(rows, [115, 365])
    story.append(Spacer(1, 12))
    p(
        "Coupons precede autocall; future cash flows cease on redemption. Maturity pays the last eligible coupon and principal, without a separate autocall. Coupon/call equality qualifies; knock-in requires strict inequality. Unpaid memory is forfeited if the contract terminates without another eligible coupon."
    )
    table(
        [
            ["Worst levels", "Convention", "Undiscounted payments"],
            ["1.05,.5,.5,.5", "Default", "102,0,0,0"],
            [".65,.9,.9,.9", "No memory", "0,2,2,102"],
            [".65,.9,.9,.9", "Memory", "0,4,2,102"],
            [".5,.5,.5,.5", "Default", "0,0,0,50"],
            [".5,.8,.8,.9", "Terminal KI", "0,2,2,102"],
            [".5,.8,.8,.9", "Discrete KI", "0,2,2,92"],
        ],
        [170, 115, 195],
    )
    p(
        "Terminal-only and path-dependent discrete knock-in are never silently interchanged. No continuously monitored barrier or seasoned-note valuation is claimed. Full terms and tested edge cases: docs/autocallable_contract.md.",
        True,
    )
    story.append(PageBreak())
    title("3. Sample efficiency and independent evaluation")
    p(
        f"{case_count} cases; training sizes {config['train_sizes']}; seeds {config['seeds']}; {config['test_states_per_region']} states per GBM region, and {config['bachelier_test_states']} Bachelier states. Arithmetic cases vary asset count; diversification and different random draws confound a pure dimension effect. No test tuning. [1]"
    )
    figure("sample_efficiency.png", 6.4 * inch)
    smaller = sum(r["smaller_differential_beats_larger_standard"] for r in efficiency)
    p(
        f"Differential at {min(config['train_sizes']):,} states beats standard at {max(config['train_sizes']):,} states for price RMSE in {smaller}/{case_count} cases. Bands show one empirical seed SD, not confidence intervals. Analytical BS/geometric references have no MC noise; other references use {config['reference_paths']:,} paths/state with per-state SE. [1]",
        True,
    )
    story.append(PageBreak())
    title("4. Greek accuracy, stress regions and training")
    figure("accuracy_ratios.png")
    p(
        "Ratios below one favor differential. Vega worsens in the seven-asset GBM arithmetic basket despite improved mean price/delta accuracy. First-order training does not guarantee gamma or cross-Greeks. Case-level price, delta and vega units differ; ratios compare matched methods within a case. [1]"
    )
    figure("learning_curves.png")
    p(
        "Validation curves use the same normalized price criterion for both models and never the test set. Raw per-seed histories, tail errors, regional metrics, per-asset delta errors and reference noise are saved. Two seeds are too few for broad statistical confidence. Autocallable Greek comparisons include high-variance LR reference noise. [1,4]",
        True,
    )
    story.append(PageBreak())
    title("5. Portfolio scenario management")
    if (output / "portfolio.json").exists():
        portfolio = json.loads((output / "portfolio.json").read_text())
        rows = read_rows(output / "portfolio_scenarios.csv")
        stress = next(
            r for r in rows if r["scenario"] == "combined_stress" and r["method"] == "differential"
        )
        p(
            "The mixed book holds long/short vanilla, arithmetic/geometric basket, normalized worst-of and autocallable positions. Values and Greeks aggregate q*multiplier; instrument attribution and changed exposures are saved. Scenarios are instantaneous changes at valuation time with references fixed. [2]"
        )
        figure("portfolio_scenarios.png")
        p(
            f"Combined-stress reference P&L = {stress['reference_pnl']:.3f} (paired SE {stress['reference_pnl_paired_se']:.3f}); local first-order reference P&L = {stress['local_reference_pnl']:.3f}; differential full revaluation = {stress['surrogate_full_pnl']:.3f}. Remaining errors in other shocks are material; these are approximations, not exact marks. [2]"
        )
        p(
            f"The proposed +3 worst-of-put trade changes mark-to-market by {portfolio['proposed_trade']['value_change']:.3f}. Stocks-only and stocks-plus-ATM-call hedges use fractional +/-250 bounds. They minimize delta/common-vega risk under fixed shock scales; rates are not targeted. Costs are 5bp stock notional and 0.01/option unit, with premiums separate. Rho can worsen when targeted risk is removed; see portfolio.json."
        )
        p(
            "Reference prices/Greeks use 131,072 paths per instrument/scenario. Base/shock paths are paired within an instrument; independent instrument streams make estimation variances additive. This is price-expectation uncertainty, not a real-world portfolio return distribution. No alpha or dynamic hedge-performance claim is made.",
            True,
        )
    story.append(PageBreak())
    title("6. Computational cost, extensions and limits")
    p(
        f"The main sample-size/method experiment stage took {run['total_experiment_seconds']:.3f} seconds on CPU float64, with one PyTorch thread. This is a measured laptop configuration, not a portable performance guarantee. Greek validation, portfolio references, serialization and material generation are separately recorded; job.json covers the computational stages. [1]"
    )
    p(
        "Tables distinguish value-only/joint label generation, validation labels, training, price+Greek inference and analytical/MC reference costs. A sweep shares the largest dataset: the reported label cost is that actual dataset cost, not a fabricated small-sample scaling. Per-fit break-even estimates include labels, validation and fit time; no benefit is asserted when inference is slower than the reference. MC reference cost includes Greeks and state-loop overhead; analytic pricing can already be cheaper than a network."
    )
    costs = [
        ["Case", "Joint labels ms", "Std fit ms", "Diff fit ms", "Ref batch ms", "Diff infer ms"]
    ]
    for case in config["cases"]:
        standard = lookup[(case, "standard")]
        differential = lookup[(case, "differential")]
        costs.append(
            [
                case,
                f"{1000 * differential['joint_label_seconds_max_dataset']:.3f}",
                f"{1000 * standard['training_seconds']:.1f}",
                f"{1000 * differential['training_seconds']:.1f}",
                f"{1000 * differential['reference_seconds_test_batch']:.3f}",
                f"{1000 * differential['inference_seconds_test_batch']:.3f}",
            ]
        )
    table(costs, [102, 74, 72, 72, 80, 80])
    p(
        "Means across seeds at the larger training size. Label times cover the shared largest dataset; reference/inference times cover the full test batch (GBM 72 states, Bachelier 128 in the laptop run), including first Greeks. Value-only labels and validation costs are retained in metrics.csv. Milliseconds are wall time on this machine.",
        True,
    )
    if (output / "differential_pca.json").exists():
        pca = json.loads((output / "differential_pca.json").read_text())
        p(
            f"Optional completed checks: differential quadratic regression and differential PCA on the saved Bachelier data. Whitening followed by the uncentered gradient second moment identifies {pca[0]['relevant_dimension']} effective direction, aligned with the basket weights (absolute cosine {pca[0]['basket_direction_abs_cosine']:.8f}). See saved extension tables. [5]"
        )
    p(
        "Limitations: fixed-parameter risk-neutral models and synthetic state distributions; two training seeds; noisy references; finite network capacity; extrapolation; high-variance LR note Greeks; no market calibration, issuer risk, arbitrage constraints, model uncertainty, gamma guarantee or realized hedge backtest. Barrier memory/discrete KI are tested as contract alternatives but not swept."
    )
    p(
        "Deferred: Asian/continuous-barrier products, stochastic volatility, seasoned notes with historical state, cross-contract conditional networks and production systems. Larger and Figure-3-budget configs are supplied but not executed in this laptop run. Our note uses GBM/LR, not the authors' local-volatility/smoothed proprietary product. These choices prioritize a coherent validated prototype over product count."
    )
    p(
        "Conclusion: tested results support value-and-sensitivity training as a useful approximation tool, with explicit negative results and uncertainty. They do not establish universal superiority or profitable trading."
    )
    story.append(PageBreak())
    title("7. Regional tails and reference uncertainty")
    regional = read_rows(output / "regional_summary.csv")
    worst_rows = [["Case", "Worst region", "Price RMSE", "P95 abs", "Max abs", "Ref SE RMS"]]
    for case in config["cases"]:
        candidates = [r for r in regional if r["case"] == case and r["method"] == "differential"]
        worst = max(candidates, key=lambda row: row["price_rmse"])
        worst_rows.append(
            [
                case,
                worst["region"],
                f"{worst['price_rmse']:.4g}",
                f"{worst['price_p95_abs_error']:.4g}",
                f"{worst['price_max_abs_error']:.4g}",
                f"{lookup[(case, 'differential')]['reference_price_se_rms']:.3g}",
            ]
        )
    table(worst_rows, [102, 92, 72, 68, 68, 78])
    p(
        "Larger training size; differential-network rows. Each regional statistic is averaged over training seeds; P95/max describe absolute PRICE error within that region, not portfolio loss tails. Reference price SE RMS uses all test states. Units vary by product; worst-of uses normalized performance. The preserved Bachelier test has only the ordinary region. See regional_summary.csv and raw metrics.csv for matched standard/quadratic results."
    )
    p(
        "MC reference errors are random. Per-state price and Greek SE accompany reference means in saved test arrays, and mean SE floors accompany the main metrics. Observed RMSE therefore combines network error and reference noise. A noise-subtracted mean-square diagnostic is supplied, but finite-sample clipping means it is not an exact true-error estimate. Analytical vanilla/geometric references have zero simulation noise. [1]"
    )
    if (output / "greek_validation_summary.json").exists():
        validation = json.loads((output / "greek_validation_summary.json").read_text())
        p(
            f"Autocallable LR/CRN validation used {validation['n_paths_per_state']:,} paths at each of five ordinary, stress and near-barrier states. Central bumps were 1 spot unit, 0.004 vol and 0.001 rate, with a second half-size comparison. The maximum absolute paired-standardized discrepancy across the saved checks was {validation['max_paired_standardized_difference']:.3f}. Paired SE accounts for dependence between estimators. Finite-bump bias and estimator variance remain; this is evidence for the implementation, not proof of reliable Greeks throughout the domain. [4]"
        )
    p(
        "The test grids were fixed before model evaluation. Larger stress domains, additional seeds and higher-precision references are appropriate next checks; they were not silently run or claimed. First-order accuracy is not a guarantee about gamma, cross-Greeks, realized P&L, execution costs or market-calibrated prices."
    )
    story.append(PageBreak())
    title("8. Reproduction and evidence")
    p(
        'Install Python 3.12; create .venv; pip install -e ".[dev,notebooks,torch,report]". Run pytest, scripts/run_project.py, scripts/build_materials.py and scripts/execute_notebook.py notebooks/02_end_to_end_project.ipynb. Use the platform-scoped lock for recorded versions. Notebook 01 and milestone1 reference material are preserved. No GitHub push or hosted CI execution is claimed.'
    )
    p(
        "[1] Generated evidence: results/final/metrics.csv, summary_metrics.csv, histories.json, run.json, job.json, seed_manifest.json and saved data/checkpoints. Configuration: configs/demo.json. All reported results are independently computed."
    )
    p(
        "[2] Portfolio evidence: results/final/portfolio_scenarios.csv, portfolio_exposures.csv, portfolio_attribution.csv and portfolio.json. Scenario seeds, uncertainty and hedge assumptions are retained."
    )
    p(
        "[3] Huge, B.; Savine, A. (2020). Differential Machine Learning. arXiv:2005.02347v4. https://arxiv.org/abs/2005.02347v4 . Authors' notebooks: https://github.com/differential-machine-learning/notebooks . Bachelier setup follows their model family; our realized parameters and extensions are independent."
    )
    p(
        "[4] Broadie, M.; Glasserman, P. (1996). Estimating Security Price Derivatives Using Simulation. Management Science 42(2), 269-285. https://doi.org/10.1287/mnsc.42.2.269 . Project estimator checks: greek_validation.csv and greek_validation_summary.json. Complete LR derivation: docs/methodology.md."
    )
    p(
        "[5] Project differential PCA/regression evidence: differential_pca.json and differential_regression.csv. See reduction.py, extensions.py and tests/test_reduction.py. The authors' appendices/follow-up work motivate these optional methods."
    )
    p(
        "Read docs/methodology.md for full mathematical assumptions, exact simulation, chain rules, LR control variate, uncertainty and runtime definitions. Read docs/autocallable_contract.md for complete event ordering and worked examples. Read docs/project_scope.md and validation_final.md for implemented/tested versus deferred scope."
    )

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#52616b"))
        canvas.drawString(
            45, 25, "Independent Courant research prototype | Synthetic risk-neutral results"
        )
        canvas.drawRightString(565, 25, str(doc.page))
        canvas.restoreState()

    SimpleDocTemplate(
        str(destination / "final_report.pdf"),
        pagesize=(612, 792),
        rightMargin=45,
        leftMargin=45,
        topMargin=38,
        bottomMargin=42,
        title="Differential Machine Learning: Pricing and Portfolio Risk",
    ).build(story, onFirstPage=footer, onLaterPages=footer)
