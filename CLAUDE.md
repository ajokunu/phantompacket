# PhantomPacket — Project Guidelines

## Overview

PhantomPacket is an ML classifier for detecting hallucinated package names (slopsquatting).
NYU Tandon ML final project + publishable paper targeting ACM CCS '26 or SCORED '26.

## Git Commits

- Never add Co-Authored-By tags referencing Claude or Anthropic
- Never reference Claude, Anthropic, or any AI assistant in commit messages
- All commits should appear as solely authored by the repository owner

## Versioning & Tagging

- Every commit must include a version bump following Semantic Versioning (SemVer)
- **Major version** (X.0.0): Breaking changes, major architectural overhauls, paper submission milestones
- **Minor version** (0.X.0): New feature groups, new models, new experiments, new data sources
- **Patch version** (0.0.X): Bug fixes, small tweaks, config changes, doc updates
- Update the version in:
  1. `pyproject.toml` — `version = "X.Y.Z"` under `[project]`
  2. `src/phantompacket/__init__.py` — `__version__ = "X.Y.Z"`
- **Tag every version** with `git tag vX.Y.Z` after the commit
- Push tags with `git push --tags`

## Changelog

- Document **every** version change in `CHANGELOG.md` at the repo root
- Follow Keep a Changelog format (https://keepachangelog.com)
- Categories: Added, Changed, Fixed, Removed, Security
- Include the date in YYYY-MM-DD format

## Project Architecture

```
src/phantompacket/
├── features/       # 5 feature groups (lexical, conventions, semantic, statistical, composite)
│   └── pipeline.py # Orchestrator — assembles all groups
├── models/         # train.py, evaluate.py, explain.py
├── data/           # loader.py, splitter.py
└── utils/          # config.py (seeds, paths, constants)
```

## Key Invariants

- **No data leakage**: StatisticalFeaturizer (Group D) must be `.fit()` on training data only
- **Reproducibility**: Always use `RANDOM_SEED = 42` from config.py
- **Labels**: 0 = real package, 1 = hallucinated package
- **Splits**: 70/15/15 train/val/test, stratified by label

## Feature Groups

| Group | Module | Count | Fit Required? |
|-------|--------|-------|--------------|
| A: Lexical | `lexical.py` | ~14 | No |
| B: Conventions | `conventions.py` | ~12 | No |
| C: Semantic | `semantic.py` | ~10 | No (lazy NLTK load) |
| D: Statistical | `statistical.py` | ~11 | **Yes** (train only) |
| E: Composite | `composite.py` | ~8 | No (derived from A-D) |

## Models (12 total)

1. Logistic Regression, 2-4. SVM (Linear/RBF/Poly), 5. Decision Tree,
6. Random Forest, 7. XGBoost, 8. AdaBoost, 9-10. Naive Bayes (Gaussian/Multinomial),
11. MLP, 12. Stacking Ensemble

## Testing

- Run tests: `pytest tests/ -v --tb=short`
- Skip slow tests: `pytest tests/ -v -m "not slow"`
- Performance regression tests require trained models (marked `@pytest.mark.slow`)

## Dependencies

- Core: scikit-learn, xgboost, pandas, numpy
- NLP: wordninja, nltk, python-Levenshtein
- Viz: matplotlib, seaborn, shap
- Dev: pytest, ruff
