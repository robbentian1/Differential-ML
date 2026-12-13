# Sources and reproduction boundaries

Sources inspected on 5 December 2026:

1. Huge, Brian and Savine, Antoine (2020), [SSRN landing page](https://ssrn.com/abstract=3591734). The SSRN full text was not retrievable through the research tool in this session; the accessible authors' arXiv version below controls our interpretation.
2. [Differential Machine Learning, arXiv:2005.02347v4](https://arxiv.org/abs/2005.02347v4), [PDF](https://arxiv.org/pdf/2005.02347v4), especially §2.1, printed pages 10–11, Figure 3. Version v4 was submitted 30 September 2020; the PDF title page says updated October 2020.
3. [Authors' notebook repository and README](https://github.com/differential-machine-learning/notebooks). The README identifies the main differential-learning demonstration, a TensorFlow 2 update, and separate differential PCA/regression notebooks. No upstream notebook implementation was copied into this milestone, and no claim is made that our parameters match its current defaults.

## Published setup versus this implementation

| Aspect | Paper, §2.1 / Figure 3 | This milestone |
| --- | --- | --- |
| Model | Correlated Bachelier, 7 assets | Same model family and dimension |
| Contract | 1-year call, strike 110 | Same remaining maturity and strike |
| Asset scale | Levels normalized at 100 | Initial forwards all 100 |
| Weights | Sum to 1; footnote says regenerated randomly in demo | Fixed, explicit positive weights summing to 1 |
| Covariance | Randomly regenerated in demo; realized matrix not specified in §2.1 | Explicit volatilities, equicorrelation 0.35 |
| Test states | 1,024 independent test scenarios | 32 states for a small infrastructure validation |
| Training sizes | 1,024 and 65,536 examples in headline comparison | No training yet; MC path counts are distinct |
| Networks | Standard and differential; shared architecture discussed in §2 | Not implemented |
| Results | Authors' published accuracy and timing statements | Only independently executed simulation results |

The fixed weights, volatilities, state horizon, seed choices and small validation grid are project design choices. They must not be described as the original realized Figure 3 parameters. Later Figure 3 work will reproduce the experiment's design and qualitative comparison under documented parameters, with all differences disclosed. Matching an exact historical image would require matching its realized data and training configuration.

The formulas in this implementation follow the Gaussian terminal law and direct payoff integration. Tests compare with mathematical identities, numerical quadrature and independent seeded samples; using one implementation to generate both a result and its sole oracle would be insufficient.

Only independent milestone-1 outputs belong under `results/milestone1/`. Do not insert published paper values into generated files. Future tables must identify the origin of every result and leave uncomputed metrics missing instead of inventing values.

## Extension sources and provenance (12 December 2026)

The original milestone-1 reference record above is retained. The full project now adds independent GBM/learning/portfolio implementations; the current mathematical derivations and boundaries are in `methodology.md` and `project_scope.md`.

- Broadie, M. and Glasserman, P. (1996), [Estimating Security Price Derivatives Using Simulation](https://doi.org/10.1287/mnsc.42.2.269), *Management Science* 42(2), 269-285; [authors' PDF](https://www.columbia.edu/~mnb2/broadie/Assets/bg_ms_1996.pdf). Primary source for pathwise and likelihood-ratio simulation derivatives. Our discrete-GBM score formulas, control variate, numerical tests and results are independently derived/implemented.
- The Huge/Savine paper explicitly distinguishes continuous/pathwise labels from discontinuous cash flows, with smoothing in its proprietary autocallable example. Our unsmoothed discrete GBM note instead uses LR scores. We do not claim replication of its local-volatility model or proprietary trading-book results.
- The main local experiment uses `configs/demo.json`. `large.json` and `figure3.json` are optional unexecuted designs. Read the generated report and run metadata for actual numerical evidence; never copy published values into those output files.
