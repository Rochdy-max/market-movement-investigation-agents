"""Record explicit Ollama runs and replay exact requests without network access."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from ..config import Settings
from .base import LLMResponse


class ReplayMiss(LookupError):
    pass


def request_key(model, system, prompt, temperature, schema):
    raw = json.dumps(
        [model, system, prompt, temperature, schema], sort_keys=True, ensure_ascii=False
    )
    return hashlib.sha256(raw.encode()).hexdigest()


def read_cache(path: Path):
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError("Invalid replay cache")
    return data


class ReplayProvider:
    name = "replay"

    def __init__(self, settings: Settings):
        self.model = settings.ollama_model
        try:
            self.cache = read_cache(settings.replay_cache_path)
        except (ValueError, OSError, TypeError):
            self.cache = {}

    def generate(self, system, prompt, *, temperature=0.0, schema=None):
        key = request_key(self.model, system, prompt, temperature, schema)
        item = self.cache.get(key)
        if (
            not isinstance(item, dict)
            or item.get("model") != self.model
            or not isinstance(item.get("text"), str)
        ):
            raise ReplayMiss(key)
        return LLMResponse(
            text=item["text"], provider=self.name, model=self.model, from_replay=True
        )

    def embed(self, texts):
        return None


class RecordingProvider:
    """Single-writer CLI recorder. Persist raw completions before any validation."""

    def __init__(self, provider, path: Path):
        self.provider = provider
        self.name = provider.name
        self.model = provider.model
        self.path = path
        self.cache = read_cache(path)

    def generate(self, system, prompt, *, temperature=0.0, schema=None):
        key = request_key(self.model, system, prompt, temperature, schema)
        response = self.provider.generate(system, prompt, temperature=temperature, schema=schema)
        self.cache[key] = {
            "model": self.model,
            "text": response.text,
            "prompt_tokens": response.prompt_tokens,
            "completion_tokens": response.completion_tokens,
        }
        return response

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile("w", dir=self.path.parent, delete=False, encoding="utf-8") as f:
            json.dump(self.cache, f, indent=2, sort_keys=True)
        Path(f.name).replace(self.path)
