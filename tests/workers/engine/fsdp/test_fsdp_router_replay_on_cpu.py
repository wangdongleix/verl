# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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

from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

import verl.utils.tensor.tensordict_utils as tu
from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics, AgentLoopOutput
from verl.utils.distributed.device import is_torch_npu_available
from verl.workers.config.engine import EngineRouterReplayConfig, FSDPEngineConfig, VeOmniEngineConfig
from verl.workers.engine.fsdp import FSDPEngineWithLMHead
from verl.workers.engine.fsdp.utils import ulysses


@pytest.fixture
def batch():
    # The second sample has responses, but none contribute to the loss.
    samples = [([1, 2], [3, 4], [1, 1]), ([5, 6], [7], [0])]
    outputs = []
    for prompt, response, mask in samples:
        processed_tokens = torch.tensor((prompt + response)[:-1])
        routes = 4 * processed_tokens[:, None, None] + torch.arange(4).reshape(2, 2)
        outputs.append(
            AgentLoopOutput(
                prompt_ids=prompt,
                response_ids=response,
                response_mask=mask,
                routed_experts=routes.numpy(),
                metrics=AgentLoopMetrics(),
            ).as_dict()
        )
    tokens = [torch.cat((out["prompts"], out["responses"])) for out in outputs]
    return TensorDict(
        {
            "input_ids": torch.nested.as_nested_tensor(tokens, layout=torch.jagged),
            "position_ids": torch.nested.as_nested_tensor(
                [torch.arange(t.numel()) for t in tokens], layout=torch.jagged
            ),
            "routed_experts": torch.nested.as_nested_tensor(
                [out["routed_experts"] for out in outputs], layout=torch.jagged
            ),
            "response_mask": torch.nn.utils.rnn.pad_sequence(
                [out["response_mask"] for out in outputs], batch_first=True
            ),
            "temperature": torch.ones(len(outputs)),
        },
        batch_size=[len(outputs)],
    )


@pytest.mark.parametrize("strategy", ["fsdp", "fsdp2"])
def test_r3_routes_follow_input_tokens(batch, strategy):
    device = "npu" if is_torch_npu_available() else "cpu"
    batch = batch.to(device)
    engine = FSDPEngineWithLMHead.__new__(FSDPEngineWithLMHead)
    engine.engine_config = FSDPEngineConfig(strategy=strategy, router_replay=EngineRouterReplayConfig(mode="R3"))
    engine.use_ulysses_sp = False
    engine.pad_to_length = True
    engine.pad_to_length_bucket = 8
    tu.assign_non_tensor(batch, enable_routing_replay=True, use_remove_padding=True)
    inputs, _ = engine.prepare_model_inputs(batch)

    expected_tokens = [[1, 2, 3, 4, 5, 6, 7, 0]]
    _assert_token_routes(inputs, expected_tokens)


def _assert_token_routes(inputs, expected_tokens):
    # Zero denotes padding or the uncaptured final token of either sample.
    by_token = torch.arange(32, device=inputs["input_ids"].device, dtype=torch.int16).reshape(8, 2, 2)
    by_token[[0, 4, 7]] = 0
    expected_tokens = torch.tensor(expected_tokens, device=inputs["input_ids"].device)
    torch.testing.assert_close(inputs["input_ids"], expected_tokens)
    torch.testing.assert_close(inputs["routed_experts"], by_token[expected_tokens])
    torch.testing.assert_close(inputs["router_replay_mask"], (expected_tokens > 0) & (expected_tokens < 4))


@pytest.mark.parametrize("vision", [False, True], ids=["text", "vision_language"])
@pytest.mark.parametrize("rank", [0, 1])
def test_packed_r3_uses_same_sp_slice_as_model_input(batch, monkeypatch, vision, rank):
    # Input preparation only needs the group size and rank to slice tensors.
    monkeypatch.setattr(ulysses.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(ulysses, "get_ulysses_sequence_parallel_rank", lambda: rank)
    engine = FSDPEngineWithLMHead.__new__(FSDPEngineWithLMHead)
    engine.engine_config = FSDPEngineConfig(router_replay=EngineRouterReplayConfig(mode="R3"))
    engine.module = SimpleNamespace(config=SimpleNamespace(vision_config={}) if vision else SimpleNamespace())
    engine.use_ulysses_sp = True
    engine.ulysses_sequence_parallel_size = 2
    engine.pad_to_length = False
    tu.assign_non_tensor(batch, enable_routing_replay=True, use_remove_padding=True)
    inputs, _ = engine.prepare_model_inputs(batch)
    # VLMs take every row and slice after embedding. Text models take the local slice.
    tokens = [1, 2, 3, 4, 5, 6, 7, 0]
    _assert_token_routes(inputs, [tokens if vision else tokens[4 * rank : 4 * (rank + 1)]])


@pytest.mark.parametrize(
    "config,enabled",
    [
        (FSDPEngineConfig(), False),
        (VeOmniEngineConfig(router_replay=EngineRouterReplayConfig(mode="R2")), True),
    ],
    ids=["fsdp_disabled", "veomni_r2"],
)
def test_common_input_preparation_leaves_other_replay_paths_alone(batch, config, enabled):
    engine = FSDPEngineWithLMHead.__new__(FSDPEngineWithLMHead)
    engine.engine_config = config
    engine.use_ulysses_sp = False
    engine.pad_to_length = False
    del batch["routed_experts"]
    tu.assign_non_tensor(batch, enable_routing_replay=enabled)
    inputs, _ = engine.prepare_model_inputs(batch)
    assert "routed_experts" not in inputs
    assert "router_replay_mask" not in inputs
