# Changelog

All notable changes to PhantomPacket will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-02-22

### Added
- Project structure with full directory layout
- Feature extraction pipeline with 5 feature groups:
  - Group A: Lexical features (~14 features) — character-level statistics
  - Group B: Naming convention features (~12 features) — PyPI/npm compliance
  - Group C: Semantic/NLP features (~10 features) — word validity, segmentation
  - Group D: Statistical features (~11 features) — n-gram LM, TF-IDF, edit distance
  - Group E: Composite features (~8 features) — derived interaction features
- Training orchestrator for 12 ML models with hyperparameter search
- Evaluation module with metrics, significance tests (paired t-test, McNemar's)
- Model explainability with SHAP values and feature importance
- Data loading and stratified splitting utilities
- Data collection scripts for hallucinated names (Spracklen, Trend Micro) and real names (PyPI, npm)
- Unit tests for features, integration tests for pipeline, regression tests for performance
- 5 Jupyter notebooks (exploration, feature engineering, training, results, presentation)
- ACM acmart paper template with full section outline
- GitHub Actions CI workflow (lint + test on Python 3.10-3.12)
- Project configuration (pyproject.toml, requirements.txt, .gitignore)
- CLAUDE.md with versioning, tagging, and changelog guidelines
