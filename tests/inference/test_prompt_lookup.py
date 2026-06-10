"""Prompt-lookup speculative decoding: token-identical vs plain decode."""

import mlx.core as mx
import pytest

from easymlx.inference.prompt_lookup import (
    PromptLookupStats,
    prompt_lookup_generate,
)
from easymlx.modules.qwen3_next import Qwen3NextConfig, Qwen3NextForCausalLM


@pytest.fixture
def tiny_model():
    mx.random.seed(7)
    config = Qwen3NextConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        max_position_embeddings=256,
        head_dim=16,
        num_experts=4,
        num_experts_per_tok=2,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
    )
    model = Qwen3NextForCausalLM(config)
    mx.eval(model.parameters())
    return model


def _fresh_views(model, max_length=256):
    cache = model.init_operations_cache(1, max_length, cache_type="hybrid")
    return list(cache.views)


# Repetitive prompt: gives the n-gram drafter something to match.
REPETITIVE_PROMPT = [5, 9, 23, 42, 5, 9, 23, 42, 5, 9, 23, 42, 5, 9]
ARBITRARY_PROMPT = [3, 17, 91, 54, 2, 88, 13, 60, 7, 45]


class TestPromptLookup:
    @pytest.mark.parametrize("prompt", [REPETITIVE_PROMPT, ARBITRARY_PROMPT])
    def test_token_identical_to_plain_decode(self, tiny_model, prompt):
        baseline = prompt_lookup_generate(
            tiny_model,
            prompt,
            cache_views=_fresh_views(tiny_model),
            max_new_tokens=48,
            lookup_k=0,  # plain incremental loop
        )
        spec = prompt_lookup_generate(
            tiny_model,
            prompt,
            cache_views=_fresh_views(tiny_model),
            max_new_tokens=48,
            lookup_k=6,
        )
        assert spec == baseline

    def test_acceptance_on_repetitive_context(self, tiny_model):
        stats = PromptLookupStats()
        prompt_lookup_generate(
            tiny_model,
            REPETITIVE_PROMPT,
            cache_views=_fresh_views(tiny_model),
            max_new_tokens=48,
            lookup_k=6,
            stats=stats,
        )
        # The drafter must at least fire on a prompt this repetitive.
        assert stats.cycles > 0
        assert stats.drafted > 0

    def test_max_new_tokens_respected(self, tiny_model):
        out = prompt_lookup_generate(
            tiny_model,
            ARBITRARY_PROMPT,
            cache_views=_fresh_views(tiny_model),
            max_new_tokens=16,
            lookup_k=6,
        )
        assert len(out) <= 16

    def test_lookup_draft_prefers_full_k(self):
        from easymlx.inference.prompt_lookup import _lookup_draft

        # tail [1,2,3] matched earlier with a full continuation available
        history = [1, 2, 3, 7, 8, 9, 10, 4, 1, 2, 3]
        assert _lookup_draft(history, 4) == [7, 8, 9, 10]

    def test_lookup_draft_copies_through_tail(self):
        from easymlx.inference.prompt_lookup import _lookup_draft

        # The continuation may overlap the current tail — that is how
        # periodic sequences get speculated (same semantics as the Swift
        # implementation).
        history = [1, 2, 3, 7, 1, 2, 3]
        assert _lookup_draft(history, 4) == [7, 1, 2, 3]

    def test_lookup_draft_no_match(self):
        from easymlx.inference.prompt_lookup import _lookup_draft

        assert _lookup_draft([3, 17, 91, 54, 2], 4) == []
