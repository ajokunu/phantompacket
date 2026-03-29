# Changelog

All notable changes to PhantomPacket will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.6.0] - 2026-03-28

### Added
- Complete data pipeline execution: 43,097 extracted names from 3 LLMs (deepseek-coder:6.7b, starcoder2:7b, mistral:7b)
- Stage 4 verification: 7,964 hallucinated Python + 341 hallucinated npm names confirmed
- Stage 5 dataset build: 23,168 balanced dataset (15,445 real + 7,723 hallucinated), all quality checks passed
- Full model training: 12 classifiers with 10-fold stratified CV hyperparameter tuning
- Test set evaluation: Multinomial NB best on test (F1=0.732, accuracy=84.2%, AUC=0.878)
- Training summary and test evaluation JSON artifacts

### Changed
- Generation script: added consecutive-failure guard (stops after 5 timeouts)
- Generation script: added Windows PermissionError retry on checkpoint saves
- Version bump 0.5.0 → 0.6.0

### Results
- Best CV model: XGBoost (F1=0.868 train CV)
- Best test model: Multinomial NB (F1=0.732, precision=0.843, AUC=0.878)
- 55 features extracted across 5 groups (lexical, naming, semantic, statistical, composite)
- Dataset: 17,671 train / 3,787 val / 3,787 test samples

## [0.5.0] - 2026-03-22

### Added
- End-to-end pipeline runner (`data/scripts/run_pipeline.py`) — loads raw data, balances classes,
  stratified splits, fits StatisticalFeaturizer, extracts 55 features, trains all 12 models
- Name verification results: 15,196 unique pairs verified via 3-tier system
  (8,289 hallucinated, 6,810 real, 55 invalid, 19 stdlib, 6 unknown)
- Balanced dataset: 25,197 names (8,399 hallucinated + 16,798 real, 2:1 ratio)
- Trained all 12 ML models with hyperparameter tuning (10-fold CV):
  - SVM Linear, Decision Tree, Random Forest, XGBoost, AdaBoost: F1=1.0000
  - SVM RBF: 0.9997, MLP: 0.9996, SVM Poly: 0.9991, LogReg: 0.9989
  - Gaussian NB: 0.9888, Multinomial NB: 0.9887
- Training summary JSON with best hyperparameters for each model
- SHA-256 integrity hashes for all 12 trained model artifacts

### Changed
- `generate_hallucinations.py`: Added Windows `os.replace()` retry logic (5 attempts with
  exponential backoff) for PermissionError file locks
- `generate_hallucinations.py`: Added early-stop after 5 consecutive Ollama failures
- `pyproject.toml`: Relaxed pinned versions to minimum versions for matplotlib, shap,
  python-Levenshtein (allows compatible upgrades)

### Fixed
- Windows file lock race condition during checkpoint writes in generation script

## [0.4.0] - 2026-02-24

### Security
- **CRITICAL**: Replace unsafe `pickle.load()` with `_RestrictedUnpickler` + SHA-256 integrity
  verification for all model files (`CharNgramModel`, `StatisticalFeaturizer`, trained models)
- **CRITICAL**: Upgrade `nltk` 3.8.1 → 3.9.1 to fix CVE-2024-39705 (remote code execution)
- Upgrade `requests` 2.31.0 → 2.32.3 (CVE-2024-35195), `pandas` 2.2.1 → 2.2.3 (CVE-2024-9880),
  `scikit-learn` 1.4.2 → 1.5.2 (CVE-2024-5206), `numpy` 1.26.4 → 2.1.3
- Validate `OLLAMA_BASE_URL`: block metadata endpoints (169.254.169.254), require HTTPS for
  remote hosts, restrict scheme to http/https
- Add `_RestrictedUnpickler` that only allows explicitly trusted modules (sklearn, numpy, scipy)
- Add SHA-256 integrity sidecar files (`.sha256`) for all saved model artifacts
- URL-encode package names in PyPI/npm API calls to prevent path traversal
- Add `allow_redirects=False` on Ollama HTTP requests to prevent SSRF via redirects
- Block cross-host redirects in `retry_request()` utility
- Add `GIT_TERMINAL_PROMPT=0` to all `git clone` subprocess calls
- Add `_VALID_NAME_RE` validation on LLM-extracted package names at extraction time
- Add prompt boundary delimiters (`---BEGIN CODE---`/`---END CODE---`) to prevent chained
  prompt injection in LLM extraction pipeline
- Add anti-injection clause to extraction system prompt
- Pin GitHub Actions to full commit SHAs (checkout, setup-python, cache)
- Add `permissions: contents: read` to CI workflow
- Add `pip-audit --strict` dependency audit step to CI
- Fix CI cache key to reference `pyproject.toml` (was `requirements.txt` which doesn't exist)
- Reject `..` path traversal in `_clean_name()` and LLM extraction output
- Add path traversal validation in `loader.py` (`load_raw_names`, `load_processed`)
- Add `validate_output_dir()` to all scripts accepting `--output` argument
- Sanitize error messages: strip control characters, don't leak internal URLs

### Added
- `_RateLimiter` class in `generate_hallucinations.py` for Ollama API call throttling
- `_RestrictedUnpickler` class in `statistical.py` for safe model deserialization
- `_verify_integrity()` function for SHA-256 model file verification
- `sanitize_for_log()` utility in `_utils.py` for safe log output
- `validate_output_dir()` utility in `_utils.py` for path containment checks
- Response size limits (200 MB for downloads, 1 MB for Ollama responses)
- `MAX_CODE_SIZE = 50_000` limit on LLM output before `ast.parse()`
- Confidence scores in verification results (Tier 1: 0.95, Tier 2 real: 0.99,
  Tier 2 hallucinated: 0.90, unknown: 0.50)
- Model digest verification against optional `model_digests.json` manifest
- Global generation call limit via `PHANTOMPACKET_MAX_CALLS` env var
- Slopsquatting campaign warning in conflict resolution output
- Memory warning for registry files >500 MB

### Changed
- **BREAKING**: `MAX_NAME_LENGTH` reduced from 500 to 250 (matches PyPI maximum)
- **BREAKING**: Model `.pkl` files now require `.sha256` sidecar for verified loading
  (existing models load with a warning; re-train to generate integrity hashes)
- `collect_hallucinations.py`: question hash uses full SHA-256 digest (was truncated to 64 bits)
- `verify_names.py`: JSONL input read via streaming instead of full `read_text()` (lower memory)
- `ast.parse()` exception handling expanded to catch `MemoryError`, `RecursionError`, `ValueError`
- Pin `tqdm` to exact version `4.67.1` (was `>=4.66.0`)
- Error messages sanitized: raw exception objects no longer printed, internal URLs masked

### Fixed
- SSRF: `OLLAMA_BASE_URL` env var now validated (scheme, blocked hosts, HTTPS for remote)
- Path traversal: `--output` CLI args validated against project data directory
- Prompt injection: LLM-generated code wrapped in delimiters before re-injection into extraction prompt
- Log injection: control characters stripped from untrusted strings before printing
- Data integrity: `retry_request()` blocks cross-host redirects
- Hash truncation: provenance `question_hash` now uses full 256-bit SHA-256

## [0.3.0] - 2026-02-24

### Added
- Shared utility module `data/scripts/_utils.py` with `is_fresh()` and `retry_request()`
- `_RateLimiter` sliding-window class in `verify_names.py` (replaces broken sleep-based limiting)
- Python `ast.parse()` import extraction with regex fallback in `generate_hallucinations.py`
- JavaScript scoped-package subpath stripping (`@scope/pkg/sub` -> `@scope/pkg`)
- Regex-based name validation with explicit valid character set in `verify_names.py`
- Full conflict list output file when >500 conflicts in `build_dataset.py`
- Seed type assertion in `build_dataset.py`

### Changed
- **BREAKING**: Checkpoint hash length changed from 16 to 32 hex chars (invalidates existing
  checkpoint files from v0.2.0 — delete `.generation_checkpoint.json` and
  `.verification_checkpoint.json` to re-run)
- Model digest truncation increased from 12 to 32 chars for reproducibility
- Checkpoint writes now use atomic temp-file + `os.replace()` to prevent corruption on crash
- PEP 503 normalization now lowercases before collapsing separators (correct per spec)
- API error handling in `verify_names.py` differentiates Timeout vs ConnectionError
  (404 is conclusive — no retries needed)
- Quality checks in `build_dataset.py` now enforce critical gates (`min_hallucinated`,
  `min_real`, `no_overlap`) with `sys.exit(1)`, advisory checks warn only
- Real registry files (`real_pypi.txt`, `real_npm.txt`) are now required by `build_dataset.py`
  (exits on missing); hallucinated files are optional (warns + empty list)
- Sampling in `build_dataset.py` caps `n_pypi`/`n_npm` to available counts and redistributes
- Garbage character detection uses `unicodedata.category()` for all control chars
- `OLLAMA_BASE_URL` in `config.py` now reads from `OLLAMA_BASE_URL` env var with fallback
- Removed dead config values: `OLLAMA_DEFAULT_MODELS`, `OLLAMA_GEN_TEMPERATURE`,
  `OLLAMA_EXTRACT_TEMPERATURE`, `OLLAMA_GEN_TIMEOUT`, `OLLAMA_REQUEST_DELAY`,
  `PYPI_RATE_PER_SEC`, `NPM_RATE_PER_HOUR`, `NPM_RATE_PER_MIN` (scripts own their constants)
- `collect_registry_names.py` / `collect_hallucinations.py`: Use shared `_utils` module
  (removed duplicate `_is_fresh` / `_retry_request`)
- HTML entity decoding in PyPI HTML parser via `html.unescape()`
- `collect_hallucinations.py`: `errors="replace"` instead of `errors="ignore"` for file reads
- Trend Micro provenance now includes `question_hash` + `question_preview` (was `question`)
- LLM extraction prompt simplified — removed redundant stdlib instruction
- Ollama `_generate()` checks reachability before retry on ConnectionError
- Logging: PyPI fetch now logs which method succeeded (JSON vs HTML)
- Git clone errors now distinguish exit code / stderr vs missing executable
- ~12 coding prompts rewritten to remove specific library names (reduces hallucination bias)

### Fixed
- PEP 503 normalization order: `name.lower()` must precede separator collapsing
- Checkpoint corruption: non-atomic `write_text()` could leave truncated JSON on crash
- Python import extraction: regex-only missed `from x import y` patterns; `ast.parse()` is
  comprehensive for valid code
- JS package extraction: `@scope/pkg/subpath` was kept as-is instead of stripping subpath
- Rate limiter in `verify_names.py`: manual hourly/minute counters were stateful and could
  drift; replaced with sliding-window `_RateLimiter` class
- Sampling bounds: `rng.sample(list, n)` would crash if n > len(list)
- Unknown language field silently ignored instead of warned
- Conflict resolution: manifest truncated to 500 entries with no way to see the rest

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
