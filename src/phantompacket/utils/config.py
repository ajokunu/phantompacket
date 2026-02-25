"""Global configuration: seeds, paths, constants."""

import os
from urllib.parse import urlparse
from pathlib import Path

# Reproducibility
RANDOM_SEED = 42

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

# Data splits
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Feature extraction
MAX_NAME_LENGTH = 250
MIN_NAME_LENGTH = 1

# N-gram language model
BIGRAM_SMOOTHING = 1e-6
TRIGRAM_SMOOTHING = 1e-8

# TF-IDF
TFIDF_NGRAM_RANGE = (2, 4)
TFIDF_SVD_COMPONENTS = 50
TFIDF_ANALYZER = "char_wb"

# Edit distance
EDIT_DISTANCE_SAMPLE_SIZE = 50_000

# Class balance
REAL_TO_HALLUCINATED_RATIO = 2

# Tech vocabulary — common terms that appear in package names but aren't dictionary words
TECH_VOCAB = {
    "api", "async", "auth", "aws", "boto", "cli", "config", "cpp", "css",
    "csv", "cuda", "db", "dev", "django", "dns", "docker", "env", "fastapi",
    "flask", "fs", "gcp", "git", "gpu", "graphql", "grpc", "html", "http",
    "https", "io", "js", "json", "jwt", "kafka", "kubernetes", "lib", "linux",
    "llm", "lstm", "ml", "mongo", "mqtt", "mysql", "nginx", "nlp", "npm",
    "oauth", "orm", "os", "pdf", "pg", "pip", "postgres", "proto", "py",
    "pypi", "pytest", "pytorch", "redis", "regex", "req", "rest", "rpc",
    "sdk", "smtp", "sql", "sqlite", "srv", "ssh", "ssl", "tcp", "tls",
    "toml", "ts", "udp", "ui", "unix", "uri", "url", "utf", "util", "utils",
    "uuid", "vue", "wasm", "ws", "xml", "yaml", "yml",
    # Common package name components
    "async", "compat", "contrib", "core", "extra", "helpers", "lambda",
    "lite", "meta", "mini", "mock", "multi", "nano", "plus", "pro", "proto",
    "pure", "quick", "super", "tiny", "uber", "ultra", "wrapper",
}

# Ecosystem-specific patterns
PYPI_COMMON_PREFIXES = {
    "py", "python", "django", "flask", "celery", "pytest", "sphinx",
    "aws", "azure", "google", "boto",
}
PYPI_COMMON_SUFFIXES = {
    "py", "python", "lib", "utils", "tools", "client", "sdk", "api",
    "core", "ext", "extra", "plus", "dev", "test", "tests",
}
NPM_COMMON_PREFIXES = {
    "react", "vue", "angular", "next", "nuxt", "express", "webpack",
    "babel", "eslint", "jest", "ts", "node",
}
NPM_COMMON_SUFFIXES = {
    "js", "ts", "cli", "plugin", "loader", "middleware", "utils",
    "helper", "core", "config", "server", "client", "api",
}

# Cross-validation
CV_FOLDS = 10

# Ollama — scripts own their own operational constants
_raw_ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
_parsed_ollama = urlparse(_raw_ollama_url)
_BLOCKED_HOSTS = {"169.254.169.254", "metadata.google.internal", "metadata.azure.com"}
if _parsed_ollama.scheme not in ("http", "https"):
    raise ValueError(f"OLLAMA_BASE_URL must use http or https, got: {_parsed_ollama.scheme}")
if _parsed_ollama.hostname in _BLOCKED_HOSTS or (
    _parsed_ollama.hostname and _parsed_ollama.hostname.startswith("169.254.")
):
    raise ValueError(f"OLLAMA_BASE_URL points to a blocked metadata endpoint")
if (
    _parsed_ollama.hostname not in ("localhost", "127.0.0.1", "::1", None)
    and _parsed_ollama.scheme != "https"
):
    import warnings
    warnings.warn(
        "OLLAMA_BASE_URL points to a remote host over HTTP. Use HTTPS for security.",
        stacklevel=1,
    )
OLLAMA_BASE_URL = _raw_ollama_url
