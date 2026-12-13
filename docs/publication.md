# Publication contents and reproduction

Main entry point: `notebooks/00_final_project_summary.ipynb`. Routine execution reads saved results and requires no training. Its final cell independently recomputes all product/method price RMSE summaries from error arrays. Set `RUN_SMALL_EXPERIMENT=True` for a separate 10,000-path vanilla benchmark. For the full suite use `python scripts/run_project.py`, then `python scripts/build_materials.py`.

Publication includes independently authored package code, tests, configurations, three notebooks, documentation, the final report, and compact synthetic artifacts in `results/final/` and the preserved milestone-1 results. Training/reference/error arrays (about 4.6 MB total) and local checkpoints (about 1.8 MB total) are retained to support inspection and the scenario demonstration. No third-party datasets or copied course materials are required. Papers and upstream implementations are referenced by links, not redistributed.

Excluded: local environments/caches, build distributions, temporary renderings, secrets and `groups.csv` at any depth. No class roster is included. Larger and Figure-3-budget results do not exist and are not claimed; regenerate them using their separate configurations and output directories.

Local verification: summary notebook executed from a fresh kernel with outputs retained; all product/method RMSE means reconciled to saved errors. 83 tests, Ruff lint/format and the optional small benchmark passed. Notebook outputs were checked programmatically; a full browser layout inspection of the new summary has not been performed. The earlier nine-page report was visually inspected. Hosted GitHub CI and publication require separate remote verification.

An isolated copy containing only the 265 selected publication files also passed all 83 tests and fresh-kernel summary execution. The selection totals approximately 11.4 MB, with no individual file exceeding 10 MB. A filename/credential-signature audit found no roster, environment secrets or private key material among selected files. This is a bounded publication audit, not a comprehensive security certification.
