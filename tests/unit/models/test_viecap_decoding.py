"""The ViECap decoding of the model side: the packed prefix and its attention mask."""

from __future__ import annotations

import torch

from caption_curation.models.viecap_decoding import attention_mask, pack_prefix

# --- the packed prefix and its mask ----------------------------------------------------------


def test_pack_prefix_left_pads_and_keeps_the_real_columns() -> None:
    embed = torch.nn.Embedding(20, 8)
    soft = torch.randn(2, 3, 8)
    packed, valid = pack_prefix(soft, [[5, 6, 7], [9]], embed)
    assert packed.shape == (2, 6, 8)
    assert valid.tolist() == [[True] * 6, [False, False] + [True] * 4]
    assert torch.equal(packed[0], torch.cat([soft[0], embed(torch.tensor([5, 6, 7]))]))
    assert torch.equal(packed[1, 2:], torch.cat([soft[1], embed(torch.tensor([9]))]))
    assert (packed[1, :2] == 0).all()


def test_the_attention_mask_never_leaves_a_row_empty_and_hides_the_pad_columns() -> None:
    valid = torch.tensor([[False, False, True, True], [True, True, True, True]])
    allowed = attention_mask(valid, queries=4, dtype=torch.float32)[:, 0] == 0  # [2, 4, 4]
    assert allowed[0].tolist() == [
        [True, False, False, False],  # pad queries see only themselves
        [False, True, False, False],
        [False, False, True, False],
        [False, False, True, True],
    ]
    assert torch.equal(allowed[1], torch.tril(torch.ones(4, 4)).bool())
    step = attention_mask(valid, queries=1, dtype=torch.float32)  # one new token at the end
    assert step.shape == (2, 1, 1, 4)
    assert (step[:, 0, 0] == 0).tolist() == [[False, False, True, True], [True] * 4]
