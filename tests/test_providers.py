import pytest

from mmia.config import Settings
from mmia.providers.factory import get_provider


def test_replay_provider_works_offline():
    settings = Settings(llm_provider="replay")
    provider = get_provider(settings=settings)
    resp = provider.generate("system", "prompt")
    assert resp.from_replay is True
    assert provider.embed(["hello"]) is None


def test_openai_provider_requires_api_key():
    settings = Settings(llm_provider="openai", openai_api_key="")
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        get_provider(settings=settings)
