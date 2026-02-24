# Changelog

All notable changes to PhantomPacket will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-02-24

### Added
- Ollama-based hallucination generation pipeline (`generate_hallucinations.py`)
  - Two-phase approach: code generation + import extraction (regex + LLM)
  - Checkpoint/resume with SIGINT-safe saving
  - Support for 4 models: deepseek-coder, codellama, starcoder2, mistral
- Three-tier name verification system (`verify_names.py`)
  - Tier 1: Local registry lookup (instant, from real_pypi/npm.txt)
  - Tier 2: API verification with rate limiting and exponential backoff
  - Tier 3: Standard library / builtin filtering
- Dataset assembly and quality checks (`build_dataset.py`)
  - Cross-source conflict resolution (real wins)
  - Class balancing with ecosystem-stratified sampling
  - 5 automated quality checks with manifest output
- 55 Python coding prompts targeting high-hallucination domains
- 55 JavaScript coding prompts targeting high-hallucination domains
- Ollama configuration constants in `config.py`
- `tqdm` dependency for progress indication

### Changed
- `collect_hallucinations.py`: Replaced `fetch_spracklen_dataset()` with `fetch_spracklen_prompts()`
  - Downloads coding prompts (what the public repo actually contains) instead of searching for non-existent names
  - Extracts prompts from 8 JSON files (Python/Javascript x LLM_AT/LLM_LY/SO_AT/SO_LY)
- `collect_hallucinations.py`: Fixed Trend Micro JSONL parsing
  - Now reads `modulenotfound` array (correct field) instead of guessing `name`/`package`/etc.
  - Added provenance tracking with model and question metadata
- `collect_registry_names.py`: Added timeout, retry, and idempotency
  - `timeout=300` on git clone to prevent hanging
  - 3 retries with exponential backoff (5s, 15s, 45s) on all HTTP requests
  - Freshness check: skips download if data is <7 days old
  - New flags: `--force`, `--pypi-only`, `--npm-only`
- `.gitignore`: Added `data/raw/.*.json` for checkpoint files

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
