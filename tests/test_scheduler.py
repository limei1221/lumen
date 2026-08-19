"""Scheduler + block manager behaviour, including the speculative path."""
import random

import pytest

from conftest import BLOCK, Cfg, check_pool, run
from lumen.core.scheduler import Scheduler
from lumen.core.sequence import Sequence
from lumen.sampling_params import SamplingParams

PROMPTS = [([1] * 40, 60), ([2] * 17, 55), ([3] * 93, 70)]


def test_plain_decode():
    run(Cfg(), PROMPTS, tag="plain")


@pytest.mark.parametrize("K", [1, 3, 5])
def test_speculative_decode(K):
    """Propose/verify/rollback must keep the block tables sound for any K."""
    cfg = Cfg(num_draft_kvcache_blocks=64, num_speculative_tokens=K)
    run(cfg, PROMPTS, K=K, seed=K, tag=f"spec-K{K}")


def test_speculative_decode_under_preemption():
    """A pool too small for all sequences forces preempt/re-prefill cycles."""
    cfg = Cfg(num_kvcache_blocks=14, num_draft_kvcache_blocks=14,
              num_speculative_tokens=4, max_num_seqs=4)
    run(cfg, [([i] * 40, 50) for i in range(1, 7)], K=4, seed=99, tag="tight")


def test_draft_pool_is_binding_constraint():
    """Target sees prefix-cache hits, draft never does: draft capacity must gate admission."""
    prefix = list(range(BLOCK * 4))
    cfg = Cfg(num_kvcache_blocks=64, num_draft_kvcache_blocks=10,
              num_speculative_tokens=3, max_num_seqs=4)
    run(cfg, [(prefix + [700 + i] * 3, 30) for i in range(5)],
        K=3, seed=11, tag="small-draft")


def test_chunked_prefill():
    """A prompt far longer than the token budget must prefill in chunks."""
    cfg = Cfg(max_num_batched_tokens=BLOCK, num_kvcache_blocks=64)
    run(cfg, [(list(range(200)), 20)], tag="chunked")


def test_chunked_prefill_with_speculative_decode():
    cfg = Cfg(max_num_batched_tokens=BLOCK, num_kvcache_blocks=64,
              num_draft_kvcache_blocks=64, num_speculative_tokens=3)
    run(cfg, [(list(range(200)), 20)], K=3, seed=5, tag="chunked-spec")


def test_prefix_cache_hit():
    """A second sequence on the same prefix must reuse the cached blocks."""
    shared = list(range(BLOCK * 3))
    sch = run(Cfg(num_kvcache_blocks=64),
              [(shared + [9] * 5, 5)], tag="prefix-warm")
    probe = Sequence(shared + [42] * 5, SamplingParams(max_tokens=5, ignore_eos=True))
    num_cached = sch.block_manager.can_allocate(probe)
    assert num_cached == 3, (
        f"expected 3 cached blocks from the shared {len(shared)}-token prefix, "
        f"got {num_cached}")


def test_prefix_cache_stays_consistent_under_recycling():
    """Blocks get evicted and reused; no hash may outlive the block it names."""
    shared = list(range(BLOCK * 3))
    cfg = Cfg(num_kvcache_blocks=24, max_num_seqs=3)
    sch = Scheduler(cfg)
    for i in range(6):
        sch.add(Sequence(shared + [900 + i] * 5,
                         SamplingParams(max_tokens=25, ignore_eos=True)))
    rng = random.Random(7)
    steps = 0
    while not sch.is_finished():
        steps += 1
        assert steps < 50_000
        seqs, is_prefill = sch.schedule()
        check_pool(sch, "recycle:schedule")
        _assert_cache_entries_valid(sch)
        sch.postprocess(seqs, [rng.randint(1, 50) for _ in seqs], is_prefill)
        check_pool(sch, "recycle:postprocess")
        _assert_cache_entries_valid(sch)


def _assert_cache_entries_valid(sch):
    bm = sch.block_manager
    for h, bid in bm.hash_to_block_id.items():
        blk = bm.blocks[bid]
        assert blk.hash == h, f"stale cache entry {h} -> block {bid}"
        assert len(blk.token_ids) == BLOCK, (
            f"cache entry {h} names a partially filled block "
            f"({len(blk.token_ids)} of {BLOCK} tokens)")


def test_all_sequences_terminate_at_max_tokens():
    """max_tokens must be honoured exactly, including mid-speculative-span stops."""
    cfg = Cfg(num_draft_kvcache_blocks=64, num_speculative_tokens=5)
    sch = run(cfg, [([7] * 20, n) for n in (1, 2, 3, 7, 13)],
              K=5, seed=3, tag="max-tokens")
    assert sch.is_finished()


def test_fully_cached_prompt_still_schedules_work():
    """A prompt that is an exact multiple of the block size and matches the
    cache completely must still have a token left to prefill.

    The block manager deliberately never caches a sequence's last block. If it
    did, an exactly-block-aligned repeat prompt would schedule zero tokens, and
    a zero-token forward pass yields no logits to sample from.
    """
    prompt = list(range(BLOCK * 3))    # exact multiple of the block size
    sch = run(Cfg(num_kvcache_blocks=64), [(prompt, 5)], tag="warm")

    probe = Sequence(prompt, SamplingParams(max_tokens=5, ignore_eos=True))
    num_cached = sch.block_manager.can_allocate(probe)
    assert 0 <= num_cached < probe.num_blocks, (
        f"the last block must never be served from cache: got {num_cached} "
        f"cached of {probe.num_blocks} blocks")

    sch.add(probe)
    seqs, is_prefill = sch.schedule()
    assert is_prefill and seqs, "a repeat prompt should still be scheduled for prefill"
    assert seqs[0].num_scheduled_tokens >= 1, (
        "a fully cached prompt scheduled zero tokens; the forward pass would "
        "produce no logits")
