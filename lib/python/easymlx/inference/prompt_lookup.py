"""Prompt-lookup speculative decoding (greedy, single-stream).

Drafts the ``k`` tokens that followed the most recent occurrence of the
trailing n-gram in the generated context, verifies them in ONE batched
forward, and accepts the matching prefix plus one corrected token.

Hybrid-GDN models make rejection non-trivial: the recurrent state is
irreversible, so each cycle snapshots decode state and restores it on
partial acceptance before a commit pass over the accepted tokens. Two
places hold live state: KV arrays on the
:class:`~easymlx.caching.hybrid.cache.HybridCacheView`, and — crucially —
the GDN conv/recurrent state on the **linear-attention layers themselves**
(the cache view tracks only the offset for those layers; see
``get_decode_state`` / ``set_decode_state``). All mutation is functional
(arrays are replaced, never written in place), so a snapshot is a tuple
of references — O(layers), not O(bytes). Plain KV-offset trimming alone
corrupts hybrid-GDN output (the failure mode ngram speculation hits on
this architecture family in other engines).

Per cycle the model streams its weights once (full accept) or twice
(partial) for ``a + 1`` emitted tokens, versus ``a + 1`` streams
sequentially — a win on bandwidth-bound decode whenever the mean
accepted length beats ~1 (an M-series MLX implementation of this exact
scheme measured +26% single-stream decode, token-identical).
"""

from __future__ import annotations

import dataclasses
import typing as tp

import mlx.core as mx

if tp.TYPE_CHECKING:
    from easymlx.caching.hybrid.cache import HybridCacheView

__all__ = ["PromptLookupStats", "prompt_lookup_generate"]


@dataclasses.dataclass(slots=True)
class PromptLookupStats:
    """Acceptance statistics for one ``prompt_lookup_generate`` call."""

    cycles: int = 0
    drafted: int = 0
    accepted: int = 0

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / self.drafted if self.drafted else 0.0

    @property
    def mean_accepted(self) -> float:
        return self.accepted / self.cycles if self.cycles else 0.0


_ViewSnapshot = tuple[
    mx.array | None,  # keys
    mx.array | None,  # values
    int,  # _kv_offset
    mx.array | None,  # conv_state
    mx.array | None,  # recurrent_state
    int,  # seqlen_offset
]


def _stateful_layers(model: tp.Any) -> list[tp.Any]:
    """Modules carrying live GDN decode state (duck-typed)."""
    found = []
    seen: set[int] = set()
    stack = [model]
    while stack:
        m = stack.pop()
        if id(m) in seen:
            continue
        seen.add(id(m))
        if callable(getattr(m, "get_decode_state", None)) and callable(getattr(m, "set_decode_state", None)):
            found.append(m)
            continue
        children = getattr(m, "children", None)
        if callable(children):
            for c in children().values():
                if isinstance(c, (list, tuple)):
                    stack.extend(c)
                elif isinstance(c, dict):
                    stack.extend(c.values())
                else:
                    stack.append(c)
    return found


def _snapshot(views: tp.Sequence["HybridCacheView"], layers: tp.Sequence[tp.Any]) -> tuple:
    # Reference copies suffice: every update path replaces the arrays.
    view_snaps: list[_ViewSnapshot] = [
        (v.keys, v.values, v._kv_offset, v.conv_state, v.recurrent_state, v.seqlen_offset)
        for v in views
    ]
    layer_snaps = [dict(m.get_decode_state()) for m in layers]
    return view_snaps, layer_snaps


def _restore(
    views: tp.Sequence["HybridCacheView"],
    layers: tp.Sequence[tp.Any],
    snap: tuple,
) -> None:
    view_snaps, layer_snaps = snap
    for v, (keys, values, kv_off, conv, rec, seq_off) in zip(views, view_snaps):
        v.keys = keys
        v.values = values
        v._kv_offset = kv_off
        v.conv_state = conv
        v.recurrent_state = rec
        v.seqlen_offset = seq_off
    for m, st in zip(layers, layer_snaps):
        m.set_decode_state(st)


def _eval_views(views: tp.Sequence["HybridCacheView"], extra: list[mx.array]) -> None:
    # Bounded sync boundary: force materialization of the live cache state
    # each cycle so the lazy graph cannot accumulate across cycles.
    arrays = list(extra)
    for v in views:
        for a in (v.keys, v.values, v.conv_state, v.recurrent_state):
            if a is not None:
                arrays.append(a)
    mx.eval(arrays)


def _lookup_draft(history: list[int], k: int) -> list[int]:
    """Tokens that followed the most recent match of the trailing n-gram.

    Prefers the match with the longest available continuation (a match near
    the end of history has little to copy); early-exits on a full-``k``
    continuation. Falls back from 3-grams to 2-grams; requires at least a
    2-token continuation to bother speculating.
    """
    for n in (3, 2):
        if len(history) <= n:
            continue
        tail = history[-n:]
        best_start, best_len = -1, 0
        j = len(history) - n - 1
        while j >= 0:
            if history[j : j + n] == tail:
                start = j + n
                length = min(k, len(history) - start)
                if length >= k:
                    return history[start : start + k]
                if length > best_len:
                    best_start, best_len = start, length
            j -= 1
        if best_len >= 2:
            return history[best_start : best_start + best_len]
    return []


def prompt_lookup_generate(
    model: tp.Any,
    input_ids: mx.array | tp.Sequence[int],
    *,
    cache_views: tp.Sequence["HybridCacheView"],
    max_new_tokens: int,
    lookup_k: int = 8,
    eos_token_id: int | None = None,
    on_token: tp.Callable[[int], bool] | None = None,
    stats: PromptLookupStats | None = None,
) -> list[int]:
    """Greedy cached generation with prompt-lookup speculation.

    Args:
        model: Causal LM accepting ``model(ids, cache_views=...)`` and
            returning logits (or an object with ``.logits``).
        input_ids: Prompt token IDs, ``[seq_len]`` or ``[1, seq_len]``.
        cache_views: Per-layer :class:`HybridCacheView` list (fresh —
            prefill happens inside this call).
        max_new_tokens: Number of tokens to generate.
        lookup_k: Draft length per cycle (``0`` disables speculation and
            runs the plain incremental loop — useful as an identical-
            output baseline).
        eos_token_id: Stop token, if any.
        on_token: Optional streaming callback; return ``False`` to stop.
        stats: Optional :class:`PromptLookupStats` accumulator.

    Returns:
        The generated token IDs (prompt not included).
    """
    from easymlx.infra.mixins.generation import _as_logits

    ids = mx.array(input_ids, dtype=mx.int32)
    if ids.ndim == 1:
        ids = ids[None, :]
    if ids.shape[0] != 1:
        raise ValueError("prompt_lookup_generate is single-stream (batch == 1)")

    views = list(cache_views)
    gdn_layers = _stateful_layers(model)
    history: list[int] = [int(t) for t in ids[0].tolist()]

    def forward(step_ids: list[int]) -> mx.array:
        arr = mx.array(step_ids, dtype=mx.int32)[None, :]
        return _as_logits(model(arr, cache_views=views))

    # Prefill; emit the first token.
    logits = forward(history)
    next_token = int(mx.argmax(logits[0, -1]).item())
    generated: list[int] = [next_token]
    history.append(next_token)
    if on_token is not None and not on_token(next_token):
        return generated
    if eos_token_id is not None and next_token == eos_token_id:
        return generated

    while len(generated) < max_new_tokens:
        draft = _lookup_draft(history, lookup_k) if lookup_k > 0 else []

        if not draft:
            logits = forward([next_token])
            next_token = int(mx.argmax(logits[0, -1]).item())
            _eval_views(views, [])
            generated.append(next_token)
            history.append(next_token)
            if on_token is not None and not on_token(next_token):
                break
            if eos_token_id is not None and next_token == eos_token_id:
                break
            continue

        snap = _snapshot(views, gdn_layers)

        # Verify pass: [next_token] + draft in one forward. Position i of
        # the output predicts the token after ids[i].
        verify_ids = [next_token, *draft]
        logits = forward(verify_ids)
        preds = [int(t) for t in mx.argmax(logits[0], axis=-1).tolist()]

        a = 0
        while a < len(draft) and preds[a] == draft[a]:
            a += 1
        emitted = [*draft[:a], preds[a]]  # accepted prefix + correction/bonus

        if stats is not None:
            stats.cycles += 1
            stats.drafted += len(draft)
            stats.accepted += a

        if a < len(draft):
            # Partial acceptance: the verify pass advanced the caches past
            # the rejection point with wrong tokens. Restore and replay
            # [next_token] + accepted in one commit pass. The correction
            # token (preds[a]) stays OUT of the cache; it is fed next.
            _restore(views, gdn_layers, snap)
            commit_ids = [next_token, *draft[:a]]
            forward(commit_ids)
        # Full acceptance: the verify pass advanced the caches by exactly
        # [next_token] + draft; the bonus token (preds[-1]) is not in the
        # cache yet, which is precisely the invariant the loop maintains.
        _eval_views(views, [])

        stop = False
        for t in emitted:
            generated.append(t)
            history.append(t)
            if on_token is not None and not on_token(t):
                stop = True
                break
            if eos_token_id is not None and t == eos_token_id:
                stop = True
                break
            if len(generated) >= max_new_tokens:
                stop = True
                break
        if stop:
            break
        next_token = emitted[-1]

    return generated
