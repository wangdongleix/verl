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

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

from verl.workers.engine.fsdp import transformer_impl
from verl.workers.engine.fsdp.transformer_impl import FSDPEngine


def _check_weight_export(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2)
    try:
        mesh = init_device_mesh("cpu", (2,))
        full = torch.arange(24, dtype=torch.float32).reshape(6, 4)
        module = torch.nn.Linear(4, 6, bias=False)
        module.weight = torch.nn.Parameter(full.clone())
        module.alias = module.weight
        module.register_buffer("scale", torch.tensor(0.5))
        module.register_buffer("scratch", torch.zeros(1), persistent=False)
        fully_shard(module, mesh=mesh)

        engine = FSDPEngine.__new__(FSDPEngine)
        engine.module = module
        engine.model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type="test"), lora={})
        engine._rollout_weight_quantizer = None
        engine._is_offload_param = engine._uses_fsdp2_cpu_offload_policy = False
        device = torch.device("cpu")
        with (
            patch.object(transformer_impl, "get_device_id", return_value=device),
            patch.object(transformer_impl, "log_gpu_memory_usage"),
        ):
            stream, _ = engine.get_per_tensor_param()
            weights = dict(stream)
            torch.testing.assert_close(weights["weight"], full)
            torch.testing.assert_close(weights["alias"], full)
            assert "scratch" not in weights

            layout = dict(
                expert_parallel_size=2, tensor_parallel_size=2, data_parallel_size=1, pipeline_model_parallel_size=1
            )
            for target in (None, layout):
                module.iter_checkpoint_weights = Mock(return_value=[("exported.scale", module.scale)])
                stream, _ = engine.get_per_tensor_param(rollout_layout=target)
                [(name, tensor)] = stream
                assert name == "exported.scale" and tensor is module.scale

                (state,), options = module.iter_checkpoint_weights.call_args
                assert state.keys() == {"weight", "alias", "scale"}
                assert state["weight"] is state["alias"] is module.weight
                torch.testing.assert_close(state["weight"].to_local(), full.chunk(2)[rank])
                assert state["scale"] is module.scale
                assert options == {"device": device, "rollout_layout": target}
    finally:
        dist.destroy_process_group()


def test_fsdp2_exports_full_weights_or_delegates_local_shards(tmp_path):
    torch.multiprocessing.spawn(_check_weight_export, args=(str(tmp_path / "weight_export"),), nprocs=2)


def test_merged_lora_hf_export_preserves_packed_expert_keys():
    module = torch.nn.Module()
    module.layer = torch.nn.Module()
    module.layer.mlp = torch.nn.Module()
    module.layer.mlp.experts = torch.nn.Module()
    packed = torch.nn.Parameter(torch.zeros(2, 4, 3))
    module.layer.mlp.experts.gate_up_proj = packed
    engine = FSDPEngine.__new__(FSDPEngine)
    engine.module = module
    engine._is_lora = True
    engine._is_offload_param = False
    engine.model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3_moe"))

    @contextmanager
    def merge(*args, **kwargs):
        with torch.no_grad():
            packed.add_(1)
            try:
                yield
            finally:
                packed.sub_(1)

    with (
        patch.object(transformer_impl, "merged_lora_context", merge),
        patch.object(transformer_impl, "get_device_id", return_value=torch.device("cpu")),
        patch.object(transformer_impl, "log_gpu_memory_usage"),
    ):
        stream, _ = engine._get_hf_export_per_tensor_param()
        weights = dict(stream)
    assert weights.keys() == module.state_dict().keys()
    torch.testing.assert_close(weights["layer.mlp.experts.gate_up_proj"], torch.ones_like(packed))
    torch.testing.assert_close(packed, torch.zeros_like(packed))
