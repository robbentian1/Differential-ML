"""Author the lightweight, saved-artifact results notebook (no training on execution)."""

from pathlib import Path

import nbformat as nb

root = Path(__file__).resolve().parents[1]
cells = []


def md(s):
    cells.append(nb.v4.new_markdown_cell(s))


def code(s):
    cells.append(nb.v4.new_code_cell(s))


md("""# Complete project results: Differential Machine Learning for Pricing and Portfolio Risk

## Executive summary
**Question:** Does adding value sensitivities improve pricing, first Greeks, sample efficiency and portfolio scenario analysis compared with value-only training?

This independent synthetic study implements Black–Scholes/GBM, arithmetic/geometric baskets, worst-of Europeans, a specified worst-of autocallable and a mixed long/short book, preserving the seven-asset Bachelier benchmark. Differential training lowered mean price and delta RMSE in all eight cases at 2,048 states across two seeds; shared vega improved in six of seven GBM cases. Smaller differential models did not uniformly beat larger standard models. Autocallable risk remains experimental. These are finite experimental findings, not universal or statistically significant claims, market forecasts, or the original paper's numbers.

This notebook loads the published saved artifacts; it does **not** rerun training. All results below trace to `results/final/run.json`, `configs/demo.json`, and recorded seed roles. No missing measurement is replaced by an illustration.""")
code("""import csv, json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display, Markdown, Image
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'configs/demo.json').exists())
OUT = ROOT / 'results/final'
def read(name):
    return json.loads((OUT/name).read_text())
def rows(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))
def table(data, columns):
    lines = ['| ' + ' | '.join(columns) + ' |', '|' + '---|'*len(columns)]
    lines += ['| ' + ' | '.join(str(r.get(c, '')) for c in columns) + ' |' for r in data]
    display(Markdown('\\n'.join(lines)))
run = read('run.json')
assert run['config'] == json.loads((ROOT/'configs/demo.json').read_text())
print('Configuration:', 'configs/demo.json', '| SHA256:', run['config_sha256'])
print('Seeds:', run['config']['seeds'], '| sizes:', run['config']['train_sizes'])
print('Financial experiments: independent project results; device:',run['device'],run['dtype'])
summary = rows('summary_metrics.csv')
""")
md(
    "## Methodology and precise contract assumptions\n\n"
    + (root / "docs/methodology.md")
    .read_text()
    .split("## Models, simulation and units")[1]
    .split("## Portfolio use and limits")[0]
)
md(
    "## Product coverage and contract event ordering\n\n"
    + (root / "docs/autocallable_contract.md").read_text().split("\n", 1)[1]
    + """

**Status:** pricing APIs and tests cover calls and puts. The learning sweep covers representative calls and a worst-of put, not every option/configuration combination. Coupon memory and discrete KI are implemented/payoff-tested but not separate learning sweeps. PCA/regression are completed controlled Bachelier extensions. Autocallable LR learning is experimental. Seasoned notes, continuous barriers, stochastic volatility and gamma/cross-Greek validation are unimplemented/deferred.
"""
)
md("""## Benchmark and pricing comparisons
Values are currency units except normalized worst-of payoffs (book multiplier 100). Price RMSE is absolute, avoiding unstable relative errors near zero. The summary table averages per-seed RMSE at 2,048 training states. The quadratic baseline is value-only. Analytical references apply to vanilla/geometric/Bachelier; arithmetic/worst-of/autocallable references use 32,768 independent paths/state and saved SE. Errors against MC include reference noise.

The plots below cover **every executed product case**, with both neural methods and the regression baseline. Error bars show nominal 95% reference-price intervals, not network confidence. Raw states and error arrays are saved under `data/`.
""")
code(
    "table(summary, ['case','method','price_rmse','price_p95_abs_error','price_max_abs_error','reference_price_se_rms'])"
)
code("""for case in run['config']['cases']:
    reference = np.load(OUT/'data'/f'{case}_test.npz')
    fig, axes = plt.subplots(1,3, figsize=(12,3.2), constrained_layout=True)
    for ax,method in zip(axes, ['standard','differential','quadratic']):
        arrays = [np.load(OUT/'data'/f'{case}_{method}_seed{s}_n2048_errors.npz') for s in run['config']['seeds']]
        for arr in arrays:
            ax.errorbar(reference['price'],arr['predicted'],xerr=1.96*reference['price_se'],
                        fmt='.',alpha=.45,elinewidth=.4)
        lo=min(reference['price'].min(), *(a['predicted'].min() for a in arrays))
        hi=max(reference['price'].max(), *(a['predicted'].max() for a in arrays))
        ax.plot([lo,hi],[lo,hi],'k--',lw=1)
        ax.set(title=method,xlabel='Reference price',ylabel='Predicted price')
    fig.suptitle(case+' | both seeds | units: '+('normalized payoff' if case=='worst_d3' else 'currency'))
    plt.show()
""")
md("""## Sensitivity accuracy and discontinuities
Deltas are per unit of spot. Shared vega is per **1.0 absolute decimal volatility**; multiply by 0.01 for one volatility percentage point (25% to 26%), not for a 1% relative change (25% to 25.25%). Rho is per 1.0 rate; multiply by 0.0001 for one bp. Only first Greeks are validated; no gamma claim follows from differential training.

Continuous European payoffs admit almost-sure pathwise differentiation. Autocallable indicator derivatives miss moving event probabilities; likelihood-ratio scores are used instead. The following table reports reference Greek noise separately from observed approximation error. LR/CRN checks are local numerical evidence with finite-bump bias, not proof of uniform Greek reliability.
""")
code(
    "table([r for r in summary if r['method']!='quadratic'], ['case','method','delta_rmse','vega_rmse','rho_rmse','reference_delta_se_rms','reference_vega_se_rms'])\ndisplay(Image(filename=str(OUT/'figures/accuracy_ratios.png')))\nvalidation=read('greek_validation_summary.json')\nprint('LR/CRN validation:',validation)\ntable(rows('greek_validation.csv'),['product','region','estimator','greek','bump_scale','estimate','estimator_se','reference','reference_se','paired_difference_se'])"
)
md("""## Learning efficiency and variability
Methods use matched architectures, batches, initializations and epochs. Both select independent validation price MSE; test data do not tune models. Bands are one empirical seed SD across two seeds, not confidence intervals. The learning curves show the common validation criterion. Different dimensions have different diversified distributions and random draws; dimensional comparisons are robustness checks, not isolated causal effects.
""")
code(
    "display(Image(filename=str(OUT/'figures/sample_efficiency.png')))\ndisplay(Image(filename=str(OUT/'figures/learning_curves.png')))\ntable(rows('sample_efficiency.csv'),['case','differential_small_n','small_price_rmse','standard_large_n','large_price_rmse','smaller_differential_beats_larger_standard'])\ntable(rows('regional_summary.csv'),['case','method','region','price_rmse','price_p95_abs_error','price_max_abs_error'])"
)
md("""## Computational performance
Costs below are measured wall times in seconds. Fit costs average seeds at the larger training size. Label costs cover the **actual shared maximum-size dataset**, not a fabricated small-size scaling. Inference and reference times cover the full test batch and include prices and first Greeks. Reference paths, model construction, Python batching and analytical formulas differ; analytic pricing can be cheaper than a network. The break-even diagnostic includes labels, validation and fitting but is not a portable production guarantee. Training and inference cost should not be conflated.
""")
code(
    "table(summary,['case','method','value_label_seconds_max_dataset','joint_label_seconds_max_dataset','training_seconds','inference_seconds_test_batch','reference_seconds_test_batch','break_even_evaluations_timing_estimate'])\nprint('Whole computation:',read('job.json'))\nprint('Recorded environment:', {k:run[k] for k in ['python','platform','packages','threads']})"
)
md("""## Portfolio application
The book aggregates `quantity * multiplier * unit price` and corresponding gradients over shared market factors. Contracts are newly issued at valuation time; simultaneous scenario changes retain fixed contract references. The worst-of put uses multiplier 100. Independent instrument simulation streams make estimator variances additive, while paired base/scenario paths give P&L SE. These are pricing-expectation uncertainties, not real-world return distributions.
""")
code(
    "portfolio=read('portfolio.json')\nprint('Base state:',portfolio['base_state'],'| reference value:',portfolio['base_reference_value'])\ntable(rows('portfolio_attribution.csv'),['instrument','quantity','multiplier','position_value','delta_0','delta_1','delta_2','vega_per_1pct','rho_per_1bp'])\ndisplay(Image(filename=str(OUT/'figures/portfolio_scenarios.png')))\ntable(rows('portfolio_scenarios.csv'),['scenario','method','reference_pnl','reference_pnl_paired_se','surrogate_full_pnl','surrogate_pnl_error','local_reference_pnl'])\ntable(rows('portfolio_exposures.csv'),['scenario','factor','reference_exposure','standard_error'])"
)
md("""### Pre-trade and hedge comparisons
The proposed trade adds three worst-of puts at multiplier 100. Static fractional hedges are bounded by +/-250 and target delta/common vega under fixed shock scales. Transaction costs are illustrative: 5bp stock notional and 0.01 per option unit; premium financing is separate. Untargeted rho may worsen even if targeted risk is removed. There is no dynamic hedging or realized-alpha claim.
""")
code(
    "display(portfolio['proposed_trade'])\ntable(portfolio['hedges'],['hedge','quantities','scaled_risk_before','scaled_risk_after','residual_gradient','premium_cash_outlay','assumed_transaction_cost'])\nprint('Differential PCA:',read('differential_pca.json'))\ntable(rows('differential_regression.csv'),['dataset','method','price_rmse','delta_rmse','fit_seconds'])"
)
md("""## Conclusions and limitations
In this completed small study, derivative labels improved mean price/delta accuracy at the larger size. Vega did not improve in the seven-asset GBM basket, and the fourfold training-size advantage was not universal. The autocallable and stressed regions retain material errors. Two seeds are insufficient for general significance; reference noise must remain distinct from network error. No exact historical Figure 3 image reproduction, real-market calibration, profitable-trading result, second-order risk guarantee or seasoned-note capability is claimed. Large and Figure-3-budget configurations are supplied but unrun.

All sections here are computed from saved evidence or documented contract mathematics. Full native browser notebook-layout inspection is separate from fresh-kernel execution; the saved output and underlying numeric reconciliation checks provide the verification record.

## Reproduction and references
Python 3.12; install `pip install -e '.[dev,notebooks,torch,report]'`. Run this notebook with `python scripts/execute_notebook.py notebooks/00_final_project_summary.ipynb`. It loads only published saved artifacts. Optional small experiment below is disabled by default. Full training: `python scripts/run_project.py --config configs/demo.json`; then `python scripts/build_materials.py`. Larger runs use `configs/large.json` or `configs/figure3.json` with separate output directories. Seeds/configuration/environment are displayed above and recorded in `results/final/seed_manifest.json` and `run.json`.

Supporting implementation: [GBM](../src/differential_ml/gbm.py), [products](../src/differential_ml/products.py), [labels](../src/differential_ml/labels.py), [learning](../src/differential_ml/learning.py), [portfolio](../src/differential_ml/portfolio.py), [tests](../tests/), [report](../output/pdf/final_report.pdf).

- Huge & Savine (2020), [Differential Machine Learning](https://arxiv.org/abs/2005.02347v4); [authors' notebooks](https://github.com/differential-machine-learning/notebooks).
- Broadie & Glasserman (1996), [Estimating Security Price Derivatives Using Simulation](https://doi.org/10.1287/mnsc.42.2.269).

All proprietary course materials and third-party datasets are excluded; only references and independently generated synthetic outputs are needed.
""")
code("""RUN_SMALL_EXPERIMENT = False
if RUN_SMALL_EXPERIMENT:
    from differential_ml.gbm import GBM, black_scholes
    from differential_ml.products import European
    from differential_ml.labels import estimate
    result=estimate(GBM(np.eye(1),np.ones(1),np.zeros(1)),European(),[100,.2,.05],10000,87654)
    exact=float(black_scholes(100,100,.2,1,.05)['price'])
    print('Small independent MC:',result.price,'SE:',result.price_se,'analytic:',exact)
    assert abs(result.price-exact) < 6*result.price_se
# Reconcile an independently recomputed RMSE for every saved error file.
for case in run['config']['cases']:
    for method in ['standard','differential','quadratic']:
        rmses=[]
        for seed in run['config']['seeds']:
            arr=np.load(OUT/'data'/f'{case}_{method}_seed{seed}_n2048_errors.npz')
            rmses.append(float(np.sqrt(np.mean(arr['price_error']**2))))
        row=next(r for r in summary if r['case']==case and r['method']==method)
        np.testing.assert_allclose(np.mean(rmses),float(row['price_rmse']),rtol=1e-12)
print('All product/method price RMSE summaries reconciled to saved path-independent test errors.')
""")
notebook = nb.v4.new_notebook(
    cells=cells,
    metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
)
nb.validate(notebook)
nb.write(notebook, root / "notebooks/00_final_project_summary.ipynb")
