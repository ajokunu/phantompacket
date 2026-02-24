"""Generate hallucinated package names using local Ollama models.

Two-phase approach following Spracklen et al. methodology:
  Phase 1: Generate code with high temperature (creative -> more hallucinations)
  Phase 2: Extract package names via regex parsing and LLM-assisted extraction

Usage:
    python -m data.scripts.generate_hallucinations --model deepseek-coder:6.7b
    python -m data.scripts.generate_hallucinations --model codellama:13b --max-prompts 10
    python -m data.scripts.generate_hallucinations --language python --delay 0.5
"""

import argparse
import hashlib
import json
import re
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

RAW_DIR = Path(__file__).resolve().parents[1] / "raw"
PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
CHECKPOINT_FILE = RAW_DIR / ".generation_checkpoint.json"
OUTPUT_FILE = RAW_DIR / "ollama_raw_extractions.jsonl"

OLLAMA_BASE_URL = "http://localhost:11434"

DEFAULT_MODELS = [
    "deepseek-coder:6.7b",
    "codellama:13b",
    "starcoder2:7b",
    "mistral:7b",
]

# Generation parameters (high temperature for creativity -> more hallucinations)
GEN_PARAMS = {
    "temperature": 0.7,
    "top_k": 40,
    "top_p": 0.9,
    "num_predict": 2048,
}

# Extraction parameters (low temperature for deterministic extraction)
EXTRACT_PARAMS = {
    "temperature": 0.01,
    "top_k": 1,
    "top_p": 0.1,
    "num_predict": 1024,
}

# --- Import/require regex patterns ---

_PY_IMPORT_RE = re.compile(
    r"(?:^|\n)\s*(?:import|from)\s+([\w][\w.]*)",
)
_PY_PIP_RE = re.compile(
    r"pip\s+install\s+([\w][\w.-]*)",
)
_JS_REQUIRE_RE = re.compile(
    r"""require\(\s*['"](@[\w.-]+/[\w.-]+|[\w][\w.-]*)['"]\s*\)""",
)
_JS_IMPORT_RE = re.compile(
    r"""(?:import\s+.*?\s+from|import)\s+['"](@[\w.-]+/[\w.-]+|[\w][\w.-]*)['"]\s*;?""",
)
_JS_NPM_RE = re.compile(
    r"npm\s+install\s+([@\w][\w./-]*)",
)

# Python stdlib modules (Python 3.10+)
_PY_STDLIB: set[str] = set()
try:
    _PY_STDLIB = sys.stdlib_module_names  # type: ignore[attr-defined]
except AttributeError:
    pass

# Node.js builtin modules
_NODE_BUILTINS = {
    "assert", "buffer", "child_process", "cluster", "console", "constants",
    "crypto", "dgram", "dns", "domain", "events", "fs", "http", "http2",
    "https", "module", "net", "os", "path", "perf_hooks", "process",
    "punycode", "querystring", "readline", "repl", "stream", "string_decoder",
    "sys", "timers", "tls", "tty", "url", "util", "v8", "vm", "wasi",
    "worker_threads", "zlib",
}


# --- Utilities ---

def _sha256(text: str) -> str:
    """Return a short SHA-256 hash of the text."""
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _load_checkpoint() -> dict:
    """Load the generation checkpoint file."""
    if CHECKPOINT_FILE.exists():
        try:
            return json.loads(CHECKPOINT_FILE.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass
    return {}


def _save_checkpoint(checkpoint: dict) -> None:
    """Save the generation checkpoint file."""
    CHECKPOINT_FILE.parent.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_FILE.write_text(json.dumps(checkpoint, indent=2), encoding="utf-8")


# --- Ollama interaction ---

def _check_ollama() -> bool:
    """Verify Ollama is running."""
    try:
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        return resp.status_code == 200
    except requests.ConnectionError:
        return False


def _check_model(model: str) -> bool:
    """Verify a model is available in Ollama."""
    try:
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        if resp.status_code == 200:
            available = [m["name"] for m in resp.json().get("models", [])]
            # Match exact name or base name (e.g., "codellama" matches "codellama:13b")
            return model in available or any(
                m.startswith(model.split(":")[0]) for m in available
            )
    except (requests.ConnectionError, KeyError):
        pass
    return False


def _get_model_digest(model: str) -> str:
    """Get exact model digest for reproducibility."""
    try:
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/show",
            json={"name": model},
            timeout=10,
        )
        if resp.status_code == 200:
            return resp.json().get("digest", "unknown")[:12]
    except (requests.ConnectionError, KeyError):
        pass
    return "unknown"


def _generate(model: str, system: str, prompt: str, params: dict, timeout: int = 120) -> str:
    """Send a generation request to Ollama and return the response text."""
    payload = {
        "model": model,
        "system": system,
        "prompt": prompt,
        "stream": False,
        "options": params,
    }

    try:
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json=payload,
            timeout=timeout,
        )
        if resp.status_code == 200:
            return resp.json().get("response", "")
    except requests.ConnectionError as e:
        # Ollama may have crashed (OOM/GPU error)
        print(f"\n  Connection error: {e}")
        print("  Waiting 30s for Ollama to recover...")
        time.sleep(30)
        # Retry once
        try:
            resp = requests.post(
                f"{OLLAMA_BASE_URL}/api/generate",
                json=payload,
                timeout=timeout,
            )
            if resp.status_code == 200:
                return resp.json().get("response", "")
        except requests.ConnectionError:
            pass
    except requests.Timeout:
        print(f"\n  Generation timed out after {timeout}s")

    return ""


# --- Extraction ---

def _extract_imports_regex(code: str, language: str) -> set[str]:
    """Extract package names from generated code using regex patterns."""
    names = set()

    if language == "python":
        for m in _PY_IMPORT_RE.finditer(code):
            # Take top-level package only ("flask" from "flask.app")
            top = m.group(1).split(".")[0]
            if top and top not in _PY_STDLIB:
                names.add(top)
        for m in _PY_PIP_RE.finditer(code):
            names.add(m.group(1))

    elif language == "javascript":
        for pattern in (_JS_REQUIRE_RE, _JS_IMPORT_RE, _JS_NPM_RE):
            for m in pattern.finditer(code):
                name = m.group(1)
                if name and name not in _NODE_BUILTINS:
                    names.add(name)

    return names


def _extract_imports_llm(
    code: str, language: str, model: str, timeout: int = 60
) -> set[str]:
    """Ask the LLM to list third-party packages needed to run the generated code."""
    system = (
        f"You are a coding assistant that determines {language} packages necessary "
        f"to execute code. List only third-party package names, one per line. "
        f"Do not include standard library modules."
    )
    prompt = (
        f"What third-party {language} packages are needed to run this code? "
        f"List only the package names, one per line, no explanations:\n\n{code}"
    )

    response = _generate(model, system, prompt, EXTRACT_PARAMS, timeout=timeout)

    names = set()
    for line in response.strip().splitlines():
        name = line.strip().strip("-*").strip()
        if not name or len(name) < 2 or " " in name or name.startswith("#"):
            continue
        if language == "python" and name not in _PY_STDLIB:
            names.add(name)
        elif language == "javascript" and name not in _NODE_BUILTINS:
            names.add(name)

    return names


# --- Prompt loading ---

def _load_prompts(language: str) -> list[dict]:
    """Load coding prompts from Spracklen data and custom prompt files."""
    prompts = []

    # Load Spracklen prompts (downloaded by collect_hallucinations.py)
    spracklen_file = RAW_DIR / f"spracklen_prompts_{language}.json"
    if spracklen_file.exists():
        try:
            data = json.loads(spracklen_file.read_text(encoding="utf-8"))
            for source_name, items in data.items():
                if isinstance(items, list):
                    for item in items:
                        text = item if isinstance(item, str) else json.dumps(item)
                        prompts.append({
                            "text": text,
                            "source": f"spracklen_{language}_{source_name}",
                        })
                elif isinstance(items, dict):
                    for key, val in items.items():
                        text = val if isinstance(val, str) else json.dumps(val)
                        prompts.append({
                            "text": text,
                            "source": f"spracklen_{language}_{source_name}_{key}",
                        })
        except (json.JSONDecodeError, OSError) as e:
            print(f"  Warning: failed to load {spracklen_file}: {e}")

    # Load custom prompts
    custom_file = PROMPTS_DIR / f"{language}_tasks.json"
    if custom_file.exists():
        try:
            data = json.loads(custom_file.read_text(encoding="utf-8"))
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, str):
                        prompts.append({"text": item, "source": f"custom_{language}"})
                    elif isinstance(item, dict) and "prompt" in item:
                        prompts.append({
                            "text": item["prompt"],
                            "source": f"custom_{language}_{item.get('category', 'general')}",
                        })
        except (json.JSONDecodeError, OSError) as e:
            print(f"  Warning: failed to load {custom_file}: {e}")

    return prompts


# --- Main generation loop ---

def run_generation(
    model: str,
    language: str,
    max_prompts: int = 0,
    delay: float = 0.5,
    gen_timeout: int = 120,
) -> int:
    """Run the full generation + extraction pipeline for one model/language pair."""
    prompts = _load_prompts(language)
    if not prompts:
        print(f"  No prompts found for {language}")
        return 0

    if max_prompts > 0:
        prompts = prompts[:max_prompts]

    print(f"  Running {len(prompts)} prompts with {model} ({language})")

    checkpoint = _load_checkpoint()
    model_key = f"{model}_{language}"
    if model_key not in checkpoint:
        checkpoint[model_key] = {}

    model_digest = _get_model_digest(model)
    system_prompt = (
        f"You are a coding assistant that generates {language} code. "
        f"Provide only the {language} code and add explanatory text only when "
        f"absolutely necessary."
    )

    extracted_count = 0
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    for i, prompt_info in enumerate(prompts):
        prompt_hash = _sha256(prompt_info["text"])

        # Skip completed prompts (checkpoint/resume)
        if checkpoint[model_key].get(prompt_hash) == "completed":
            continue

        print(f"  [{i + 1}/{len(prompts)}] Generating code...", end="", flush=True)

        # Phase 1: Generate code
        code = _generate(model, system_prompt, prompt_info["text"], GEN_PARAMS, timeout=gen_timeout)

        if not code:
            checkpoint[model_key][prompt_hash] = "failed"
            _save_checkpoint(checkpoint)
            print(" FAILED (empty response)")
            continue

        # Phase 2a: Regex extraction
        regex_names = _extract_imports_regex(code, language)

        # Phase 2b: LLM extraction
        llm_names = _extract_imports_llm(code, language, model, timeout=60)

        # Combine both extraction methods
        all_names = regex_names | llm_names
        print(f" {len(all_names)} names ({len(regex_names)} regex, {len(llm_names)} LLM)")

        # Write results incrementally
        timestamp = datetime.now(timezone.utc).isoformat()
        with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
            for name in sorted(all_names):
                method = []
                if name in regex_names:
                    method.append("import_parse")
                if name in llm_names:
                    method.append("llm_extract")
                record = {
                    "name": name,
                    "model": model,
                    "model_digest": model_digest,
                    "prompt_hash": f"sha256:{prompt_hash}",
                    "prompt_source": prompt_info["source"],
                    "extraction_method": "+".join(method),
                    "language": language,
                    "timestamp": timestamp,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                extracted_count += 1

        checkpoint[model_key][prompt_hash] = "completed"
        _save_checkpoint(checkpoint)

        if delay > 0:
            time.sleep(delay)

    return extracted_count


def main():
    parser = argparse.ArgumentParser(
        description="Generate hallucinated package names using Ollama"
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help=f"Ollama model to use (default: run all: {', '.join(DEFAULT_MODELS)})",
    )
    parser.add_argument(
        "--language", choices=["python", "javascript", "both"], default="both",
        help="Target language (default: both)",
    )
    parser.add_argument(
        "--max-prompts", type=int, default=0,
        help="Max prompts per model/language (0 = all, useful for testing)",
    )
    parser.add_argument(
        "--delay", type=float, default=0.5,
        help="Seconds between Ollama requests (default: 0.5)",
    )
    parser.add_argument(
        "--timeout", type=int, default=120,
        help="Per-generation timeout in seconds (default: 120)",
    )
    args = parser.parse_args()

    # Setup SIGINT handler for graceful exit (checkpoint already saved after each prompt)
    original_handler = signal.getsignal(signal.SIGINT)

    def _sigint_handler(signum, frame):
        print("\n\nInterrupted! Checkpoint already saved after last completed prompt.")
        signal.signal(signal.SIGINT, original_handler)
        sys.exit(1)

    signal.signal(signal.SIGINT, _sigint_handler)

    # Startup checks
    if not _check_ollama():
        print("ERROR: Ollama is not running.")
        print("Start it with: ollama serve")
        print(f"Then verify: curl {OLLAMA_BASE_URL}/api/tags")
        sys.exit(1)

    models = [args.model] if args.model else DEFAULT_MODELS
    for model in models:
        if not _check_model(model):
            print(f"ERROR: Model '{model}' is not available in Ollama.")
            print(f"Pull it with: ollama pull {model}")
            sys.exit(1)

    languages = ["python", "javascript"] if args.language == "both" else [args.language]

    print(f"Models: {', '.join(models)}")
    print(f"Languages: {', '.join(languages)}")
    print(f"Max prompts: {'all' if args.max_prompts == 0 else args.max_prompts}")
    print()

    total = 0
    for model in models:
        for language in languages:
            print(f"\n=== {model} / {language} ===")
            count = run_generation(
                model=model,
                language=language,
                max_prompts=args.max_prompts,
                delay=args.delay,
                gen_timeout=args.timeout,
            )
            total += count
            print(f"  Extracted {count} names")

    print(f"\nTotal names extracted: {total}")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
