"""Shared fixtures for the scheduling-core tests. No GPU required."""
import random
from dataclasses import dataclass

import pytest

from lumen.core.scheduler import Scheduler
from lumen.core.sequence import Sequence
from lumen.sampling_params import SamplingParams

# Small blocks so decode crosses block boundaries constantly. The production
# default is 256, which would hide nearly every boundary bug at test scale.
BLOCK = 16


@pytest.fixture(autouse=True)
def _block_size():
    prev = Sequence.block_size
    Sequence.block_size = BLOCK
    yield
    Sequence.block_size = prev


@dataclass
class Cfg:
    """Stand-in for lumen.config.Config (which imports transformers)."""
    max_num_seqs: int = 8
    max_num_batched_tokens: int = 2048
    eos: int = 0
    kvcache_block_size: int = BLOCK
    num_kvcache_blocks: int = 64
    num_draft_kvcache_blocks: int = 0
    num_speculative_tokens: int = 0


def check_pool(sch, tag):
    """The block pools must stay a clean partition with honest refcounts."""
    bm = sch.block_manager
    free, used = list(bm.free_block_ids), bm.used_block_ids
    assert len(set(free)) == len(free), f"{tag}: duplicate free block ids"
    assert not (set(free) & used), f"{tag}: block is both free and used"
    assert len(free) + len(used) == len(bm.blocks), f"{tag}: pool leak"
    for bid in used:
        assert bm.blocks[bid].ref_count > 0, f"{tag}: used block {bid} has ref_count 0"
    for bid in free:
        assert bm.blocks[bid].ref_count == 0, f"{tag}: free block {bid} has a live ref"
    for h, bid in bm.hash_to_block_id.items():
        assert bm.blocks[bid].hash == h, f"{tag}: stale hash {h} -> block {bid}"
    if bm.has_draft:
        dfree, dused = list(bm.free_draft_block_ids), bm.used_draft_block_ids
        assert len(set(dfree)) == len(dfree), f"{tag}: duplicate free draft ids"
        assert not (set(dfree) & dused), f"{tag}: draft block both free and used"
        assert len(dfree) + len(dused) == len(bm.draft_blocks), f"{tag}: draft pool leak"


def check_seq(sch, seq, tag, cover=None):
    """Block tables stay length-synced and cover `cover` tokens."""
    bm = sch.block_manager
    cover = len(seq) if cover is None else cover
    need = (cover + BLOCK - 1) // BLOCK
    assert len(seq.block_table) >= need, (
        f"{tag}: seq {seq.seq_id} must cover {cover} tokens but holds "
        f"{len(seq.block_table)} blocks (needs {need})")
    if bm.has_draft:
        assert len(seq.draft_block_table) == len(seq.block_table), (
            f"{tag}: seq {seq.seq_id} tables desynced "
            f"target={len(seq.block_table)} draft={len(seq.draft_block_table)}")


def spec_step(sch, seqs, K, rng, tag):
    """Mirror ModelRunner.run_speculative_decode: propose K, verify, roll back, correct."""
    out = []
    for seq in seqs:
        before = len(seq)
        for _ in range(K):
            seq.append_token(rng.randint(1, 50))
            check_seq(sch, seq, f"{tag}:propose")
        n_accepted = rng.randint(0, K)
        seq.pop_last_n_tokens(K - n_accepted)
        seq.append_token(rng.randint(1, 50))
        # A fully-accepted round reaches len+K+1 while may_append reserved only
        # len+K. Safe because this token's KV is written after the next
        # may_append, so assert sync here rather than coverage.
        check_seq(sch, seq, f"{tag}:correct", cover=len(seq) - 1)
        seq.draft_kv_len = len(seq)
        out.append(seq.token_ids[before:])
    return out


def run(cfg, prompts, K=0, seed=0, tag="run"):
    """Drive the scheduler to completion with a simulated model runner."""
    rng = random.Random(seed)
    sch = Scheduler(cfg)
    created = []
    for token_ids, max_tokens in prompts:
        seq = Sequence(token_ids, SamplingParams(max_tokens=max_tokens, ignore_eos=True))
        sch.add(seq)
        created.append(seq)

    steps = 0
    while not sch.is_finished():
        steps += 1
        assert steps < 50_000, f"{tag}: scheduler made no progress"
        seqs, is_prefill = sch.schedule()
        check_pool(sch, f"{tag}:schedule#{steps}")
        for seq in seqs:
            check_seq(sch, seq, f"{tag}:schedule#{steps}",
                      cover=len(seq) + (0 if is_prefill else K))
        if is_prefill or K == 0:
            tokens = [rng.randint(1, 50) for _ in seqs]
        else:
            tokens = spec_step(sch, seqs, K, rng, f"{tag}#{steps}")
        sch.postprocess(seqs, tokens, is_prefill)
        check_pool(sch, f"{tag}:postprocess#{steps}")

    for seq in created:
        assert seq.is_finished, f"{tag}: seq {seq.seq_id} never finished"
        assert seq.num_completion_tokens == seq.max_tokens, (
            f"{tag}: seq {seq.seq_id} produced {seq.num_completion_tokens} tokens, "
            f"expected exactly {seq.max_tokens}")
    return sch
