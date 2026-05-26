![PhantomPacket banner](assets/banner.png)

# PhantomPacket

**The first ML classifier for detecting hallucinated package names (slopsquatting).**

LLMs hallucinate ~20% of package recommendations. Attackers register these phantom names with malware. PhantomPacket detects hallucinated package names using only the name itself — no registry lookups required.

## Problem

When LLMs generate code, they frequently recommend packages that don't exist. This creates a new attack vector called **slopsquatting**: adversaries register these hallucinated names on PyPI/npm with malicious payloads. Developers who trust LLM suggestions install malware.

## Approach

PhantomPacket extracts ~65 features from a package name across 5 groups:

| Group | Features | Examples |
|-------|----------|---------|
| **Lexical** | ~15 | Character entropy, digit ratio, vowel/consonant ratio |
| **Naming Conventions** | ~12 | PEP 503 compliance, ecosystem prefix/suffix patterns |
| **Semantic/NLP** | ~15 | Valid word ratio, word segmentation quality |
| **Statistical** | ~15 | Character n-gram probabilities, TF-IDF similarity |
| **Composite** | ~10 | Plausibility score, novelty score |

We train 12 classifiers spanning logistic regression, SVMs, decision trees, ensembles (Random Forest, XGBoost, AdaBoost), Naive Bayes, and MLPs.

## Quick Start

```bash
# Install
pip install -e .

# Run feature extraction
python -m phantompacket.features.pipeline --input names.txt --output features.parquet

# Train models
python -m phantompacket.models.train --data data/processed/features.parquet

# Evaluate
python -m phantompacket.models.evaluate --model models/xgboost_best.pkl --test data/processed/test.parquet
```

## Project Structure

```
phantompacket/
├── data/                    # Data collection and processing
│   ├── raw/                 # Immutable source data
│   ├── processed/           # Featurized parquet files
│   └── scripts/             # Collection scripts
├── src/phantompacket/       # Main package
│   ├── features/            # Feature extraction (5 groups)
│   ├── models/              # Training, evaluation, explainability
│   ├── data/                # Data loading and splitting
│   └── utils/               # Configuration and constants
├── notebooks/               # Jupyter notebooks (exploration → presentation)
├── tests/                   # Unit, integration, and regression tests
├── paper/                   # ACM acmart LaTeX paper
└── .github/workflows/       # CI pipeline
```

## Dataset

- **Positive class**: Hallucinated package names from Spracklen et al., Trend Micro slopsquatting dataset, and our own LLM generation
- **Negative class**: Real package names from PyPI (~600K) and npm (~286K)
- **Split**: 70% train / 15% validation / 15% test

## Models (12 total)

1. Logistic Regression
2. SVM (Linear, RBF, Polynomial)
3. Decision Tree
4. Random Forest
5. XGBoost
6. AdaBoost
7. Gaussian Naive Bayes
8. Multinomial Naive Bayes
9. MLP Neural Network
10. Stacking Ensemble

## Status

This repository is being released publicly alongside the NYU Tandon CS GY 6923 (Spring 2026) coursework deliverables. The codebase, notebooks, and result artifacts are complete. The accompanying research paper (`paper/main.tex`) is a working draft intended for submission to ACM CCS '26 / SCORED '26 — sections are still being filled in and numbers will be finalized for the camera-ready version.

The 10-minute presentation video and slide deck are attached to the [latest release](../../releases/latest) rather than checked into git.

## License

MIT — see [LICENSE](LICENSE).

## Citation

```bibtex
@inproceedings{phantompacket2026,
  title={PhantomPacket: Detecting Hallucinated Package Names via Name-Based Feature Classification},
  year={2026}
}
```
