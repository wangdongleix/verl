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
import torch.distributed as dist
from tensordict import TensorDict

import verl.utils.tensor.tensordict_utils as tu
from verl.utils.distributed.device import get_torch_device, is_torch_npu_available
from verl.workers.config.engine import EngineRouterReplayConfig, FSDPEngineConfig, VeOmniEngineConfig
from verl.workers.engine.fsdp import FSDPEngineWithLMHead
from verl.workers.engine.fsdp.utils.ulysses import set_ulysses_sequence_parallel_group


def _prepare_inputs(config, *, sp_size=1, vision=False, device="cpu"):
    offsets = torch.tensor([0, 3, 7])
    batch = TensorDict(
        {
            "input_ids": torch.nested.nested_tensor_from_jagged(torch.arange(1, 8), offsets),
            "position_ids": torch.nested.nested_tensor_from_jagged(torch.tensor([0, 1, 2, 0, 1, 2, 3]), offsets),
            "response_mask": torch.tensor([[0, 0], [1, 1]]),
            "temperature": torch.ones(2),
        },
        batch_size=[2],
    )
    if config.router_replay.mode == "R3":
        routes = torch.arange(4, 32, dtype=torch.int16).reshape(7, 2, 2)
        routes[[2, 6]] = 0  # No route was captured for the last token of each sample.
        batch["routed_experts"] = torch.nested.nested_tensor_from_jagged(routes, offsets)
    tu.assign_non_tensor(batch, enable_routing_replay=config.router_replay.mode != "disabled")
    engine = object.__new__(FSDPEngineWithLMHead)
    engine.engine_config = config
    engine.module = SimpleNamespace(config=SimpleNamespace(vision_config={}) if vision else SimpleNamespace())
    engine.pass_packed_cu_seqlens = True
    engine.pad_to_length = sp_size == 1
    engine.pad_to_length_bucket = 8
    engine.use_ulysses_sp = sp_size > 1
    engine.ulysses_sequence_parallel_size = sp_size
    return engine.prepare_model_inputs(batch.to(device))[0]


def _assert_routes(inputs, rank=None):
    device = inputs["input_ids"].device
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 0]])
    if rank is not None:
        tokens = tokens.chunk(2, dim=1)[rank]
    routes = torch.arange(32, dtype=torch.int16).reshape(8, 2, 2)
    routes[[0, 3, 7]] = 0
    torch.testing.assert_close(inputs["input_ids"], tokens.to(device))
    torch.testing.assert_close(inputs["routed_experts"], routes[tokens].to(device))
    # Only the second sample contributes to loss. Its last token predicts no response.
    torch.testing.assert_close(inputs["router_replay_mask"], ((tokens >= 4) & (tokens < 7)).to(device))
    assert inputs["cu_seqlens"].tolist() == [0, 3, 7, 8]


@pytest.mark.parametrize("strategy", ["fsdp", "fsdp2"])
def test_r3_static_padding(strategy):
    config = FSDPEngineConfig(strategy=strategy, router_replay=EngineRouterReplayConfig(mode="R3"))
    _assert_routes(_prepare_inputs(config))


def _check_sp_routes(rank, rendezvous, use_npu):
    if use_npu:
        get_torch_device().set_device(rank)
    backend = "cpu:gloo,npu:hccl" if use_npu else "gloo"
    dist.init_process_group(backend, init_method=rendezvous, rank=rank, world_size=2)
    try:
        set_ulysses_sequence_parallel_group(dist.group.WORLD)
        config = FSDPEngineConfig(router_replay=EngineRouterReplayConfig(mode="R3"))
        device = f"npu:{rank}" if use_npu else "cpu"
        _assert_routes(_prepare_inputs(config, sp_size=2, device=device), rank)
        # VLMs slice after embedding and need all routes on both ranks.
        _assert_routes(_prepare_inputs(config, sp_size=2, vision=True, device=device))
    finally:
        set_ulysses_sequence_parallel_group(None)
        dist.destroy_process_group()


def test_packed_r3_follows_sequence_parallel_inputs(tmp_path):
    use_npu = is_torch_npu_available() and get_torch_device().device_count() >= 2
    torch.multiprocessing.spawn(_check_sp_routes, args=((tmp_path / "sp").as_uri(), use_npu), nprocs=2)


@pytest.mark.parametrize(
    "config", [FSDPEngineConfig(), VeOmniEngineConfig(router_replay=EngineRouterReplayConfig(mode="R2"))]
)
def test_disabled_fsdp_and_veomni_r2_do_not_require_routes(config):
    inputs = _prepare_inputs(config)
    assert "routed_experts" not in inputs and "router_replay_mask" not in inputs
