# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import hashlib

import numpy as np
import pytest
import torch
from tensordict import TensorDict

from verl.utils import tensordict_utils as tu
from verl.workers.utils.padding import (
    KIMI_FULL_MODEL_ROUTE_PAYLOAD_KEY,
    KIMI_FULL_MODEL_ROUTE_SEMANTICS,
    left_right_2_no_padding,
)


def _make_record(payload: np.ndarray, topk: int) -> dict:
    return {
        "semantics": KIMI_FULL_MODEL_ROUTE_SEMANTICS,
        "topk": topk,
        "shape": list(payload.shape),
        "sha256": hashlib.sha256(memoryview(payload).cast("B")).hexdigest(),
        "payload": payload.copy(),
    }


def _make_padded_batch(batch_size: int = 2, seq_len: int = 8, resp_len: int = 4) -> TensorDict:
    input_ids = torch.arange(batch_size * seq_len, dtype=torch.int64).reshape(batch_size, seq_len)
    attention_mask = torch.ones((batch_size, seq_len), dtype=torch.int64)
    attention_mask[0, :2] = 0
    attention_mask[1, -1:] = 0
    response_mask = torch.ones((batch_size, resp_len), dtype=torch.int64)
    position_ids = torch.arange(seq_len, dtype=torch.int64).unsqueeze(0).expand(batch_size, -1).clone()
    return TensorDict(
        {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "response_mask": response_mask,
            "position_ids": position_ids,
        },
        batch_size=[batch_size],
    )


def test_kimi_full_model_r3_routes_preserved_without_truncation():
    topk = 6
    layers = 4
    # Simulate multimodal image-expanded model rows strictly longer than raw token length (seq_len=8).
    r0 = np.arange(15 * layers * 3 * topk, dtype=np.uint8).reshape(15, layers, 3 * topk)
    r1 = (np.arange(23 * layers * 3 * topk, dtype=np.uint8) ^ 0x5A).reshape(23, layers, 3 * topk)

    td = _make_padded_batch(batch_size=2, seq_len=8, resp_len=4)
    tu.assign_non_tensor_data(td, KIMI_FULL_MODEL_ROUTE_PAYLOAD_KEY, [_make_record(r0, topk), _make_record(r1, topk)])

    out = left_right_2_no_padding(td)
    assert KIMI_FULL_MODEL_ROUTE_PAYLOAD_KEY not in out
    routes = out["routed_experts"]
    assert routes.is_nested
    unpacked = routes.unbind()
    assert len(unpacked) == 2
    assert tuple(unpacked[0].shape) == r0.shape
    assert tuple(unpacked[1].shape) == r1.shape
    assert torch.equal(unpacked[0], torch.from_numpy(r0))
    assert torch.equal(unpacked[1], torch.from_numpy(r1))


def test_kimi_full_model_r3_detects_tampered_checksum():
    topk = 2
    r0 = np.zeros((10, 2, 3 * topk), dtype=np.uint8)
    rec = _make_record(r0, topk)
    rec["payload"][0, 0, 0] = 1  # corrupt byte after checksum

    td = _make_padded_batch(batch_size=1, seq_len=6, resp_len=3)
    tu.assign_non_tensor_data(td, KIMI_FULL_MODEL_ROUTE_PAYLOAD_KEY, [rec])

    with pytest.raises(ValueError, match="checksum"):
        left_right_2_no_padding(td)


def test_kimi_full_model_r3_rejects_conflicting_routed_experts():
    topk = 2
    r0 = np.zeros((10, 2, 3 * topk), dtype=np.uint8)
    td = _make_padded_batch(batch_size=1, seq_len=6, resp_len=3)
    td["routed_experts"] = torch.zeros((1, 6, 2, topk), dtype=torch.uint8)
    tu.assign_non_tensor_data(td, KIMI_FULL_MODEL_ROUTE_PAYLOAD_KEY, [_make_record(r0, topk)])

    with pytest.raises(ValueError, match="Both raw-token"):
        left_right_2_no_padding(td)
