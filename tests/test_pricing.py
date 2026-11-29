from types import SimpleNamespace

import pytest

from cacheguardian.config import CacheGuardConfig, PricingConfig
from cacheguardian.core.advisor import ModelAdvisor
from cacheguardian.core.metrics import MetricsCollector


def test_openai_mini_snapshot_costs_match_the_mini_alias():
    config = CacheGuardConfig()
    usage = SimpleNamespace(
        prompt_tokens=1_000_000,
        prompt_tokens_details=SimpleNamespace(cached_tokens=500_000),
        completion_tokens=1_000,
    )
    response = SimpleNamespace(usage=usage)
    collector = MetricsCollector(config)
    alias = collector.extract_openai(response, "gpt-4o-mini")
    snapshot = collector.extract_openai(response, "gpt-4o-mini-2024-07-18")

    assert snapshot.estimated_cost_actual == alias.estimated_cost_actual
    assert snapshot.estimated_savings == alias.estimated_savings
    assert ModelAdvisor._model_family(snapshot.model) == "gpt-4o-mini"


def test_exact_snapshot_override_takes_precedence_over_family_rate():
    family = PricingConfig(base_input=1)
    snapshot = PricingConfig(base_input=2)
    config = CacheGuardConfig(pricing_overrides={"openai": {
        "gpt-4o-mini": family,
        "gpt-4o-mini-2024-07-18": snapshot,
    }})
    assert config.get_pricing("openai", "gpt-4o-mini-2024-07-18") is snapshot
    assert config.get_pricing("openai", "gpt-4o-mini-2025-01-01") is family


@pytest.mark.parametrize(("provider", "alias", "snapshot"), [
    ("anthropic", "claude-sonnet-4-5", "claude-sonnet-4-5-20250929"),
    ("gemini", "gemini-2.5-flash", "gemini-2.5-flash-001"),
    ("openai", "gpt-4o-mini", "gpt-4o-mini-latest"),
])
def test_snapshot_suffix_uses_the_registered_alias(provider, alias, snapshot):
    config = CacheGuardConfig()
    assert config.get_pricing(provider, snapshot) is config.get_pricing(provider, alias)


def test_bare_alias_can_use_its_own_registered_snapshot():
    config = CacheGuardConfig()
    assert config.get_pricing("anthropic", "claude-opus-4") is config.get_pricing(
        "anthropic", "claude-opus-4-20250514",
    )


@pytest.mark.parametrize("model", ["", "gpt", "o10", "gpt-4o-audio-preview", "gpt-4o-miniature"])
def test_unregistered_models_do_not_inherit_another_models_rates(model):
    assert CacheGuardConfig().get_pricing("openai", model) == PricingConfig()


def test_conflicting_snapshot_rates_require_an_explicit_alias_price():
    config = CacheGuardConfig(pricing_overrides={"custom": {
        "model-20240101": PricingConfig(base_input=1),
        "model-20250101": PricingConfig(base_input=2),
    }})
    assert config.get_pricing("custom", "model") == PricingConfig()
