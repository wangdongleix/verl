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

"""Packed model outputs reuse the ordinary processors and SP gradient contract."""

from functools import partial
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tensordict import TensorDict

import verl.utils.tensor.tensordict_utils as tu
from verl.trainer.ppo.score_centering import score_centering_logits_processor
from verl.utils.distributed.device import get_torch_device, is_torch_npu_available
from verl.utils.tensor.torch_functional import entropy_from_logits
from verl.workers.config.engine import FSDPEngineConfig
from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead
from verl.workers.engine.fsdp.utils.ulysses import set_ulysses_sequence_parallel_group


def _engine(world_size):
    engine = object.__new__(FSDPEngineWithLMHead)
    engine.use_ulysses_sp = world_size > 1
    engine.ulysses_sequence_parallel_size = world_size
    engine.pad_to_length = None
    engine.pass_packed_cu_seqlens = True
    engine.module = SimpleNamespace(config=SimpleNamespace())
    engine.engine_config = FSDPEngineConfig()
    engine.compute_entropy_from_logits = entropy_from_logits
    return engine


def _output(inputs, embedding, weight):
    hidden = torch.nn.functional.embedding(inputs["input_ids"], embedding)
    return SimpleNamespace(logits=hidden @ weight)


def _compare_outputs(world_size, score_centering):
    torch.manual_seed(7)
    ids = torch.nested.as_nested_tensor([torch.tensor([2, 3, 4]), torch.tensor([5, 6])], layout=torch.jagged)
    offsets = ids.offsets()
    topk = torch.tensor([[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]])
    data = TensorDict(
        {
            "input_ids": ids,
            "position_ids": torch.nested.nested_tensor_from_jagged(torch.tensor([0, 1, 2, 0, 1]), offsets),
            "temperature": torch.tensor([0.8, 1.3], dtype=torch.float32),
            "rollout_topk_ids": torch.nested.nested_tensor_from_jagged(topk, offsets),
            "rollout_topk_log_probs": torch.nested.nested_tensor_from_jagged(torch.full((5, 2), -2.0), offsets),
        },
        batch_size=[2],
    )
    tu.assign_non_tensor(
        data,
        use_remove_padding=True,
        score_centering=score_centering,
        calculate_entropy=True,
        calculate_sum_pi_squared=True,
    )
    single_rank_data = data.clone()
    set_ulysses_sequence_parallel_group(dist.group.WORLD)
    model_inputs, args = _engine(world_size).prepare_model_inputs(data)
    assert model_inputs["cu_seqlens"].tolist() == [0, 3, 5, 6]
    set_ulysses_sequence_parallel_group(None)
    single_rank_inputs, single_rank_args = _engine(1).prepare_model_inputs(single_rank_data)
    embedding = torch.randn(11, 7, dtype=torch.float32, requires_grad=True)
    weight = torch.randn(7, 11, dtype=torch.float32, requires_grad=True)
    reference_embedding = embedding.detach().clone().requires_grad_()
    reference = weight.detach().clone().requires_grad_()
    parameters = (embedding, weight)
    references = (reference_embedding, reference)
    optimizers = [torch.optim.SGD(values, lr=0.01) for values in (parameters, references)]
    processor = (
        partial(
            score_centering_logits_processor,
            config=SimpleNamespace(
                strategy="fsdp2", policy_loss=SimpleNamespace(rollout_correction={"loss_type": "reinforce"})
            ),
        )
        if score_centering
        else None
    )
    coefficients = torch.arange(1, 6, dtype=weight.dtype)
    for _ in range(3):
        for optimizer in optimizers:
            optimizer.zero_grad()
        set_ulysses_sequence_parallel_group(dist.group.WORLD)
        actual = _engine(world_size).prepare_model_outputs(
            _output(model_inputs, embedding, weight),
            args,
            data,
            processor,
        )
        set_ulysses_sequence_parallel_group(None)
        expected = _engine(1).prepare_model_outputs(
            _output(single_rank_inputs, reference_embedding, reference), single_rank_args, single_rank_data, processor
        )
        assert ("sc_correction" in actual) == score_centering
        assert actual.keys() == expected.keys()
        for key in expected:
            torch.testing.assert_close(actual[key].values(), expected[key].values(), rtol=1e-4, atol=1e-4)
        for output in (actual, expected):
            sum((value.values() * coefficients).sum() for value in output.values()).backward()
        for parameter, baseline in zip(parameters, references, strict=True):
            dist.all_reduce(parameter.grad)
            parameter.grad /= world_size
            torch.testing.assert_close(parameter.grad, baseline.grad, rtol=1e-4, atol=1e-4)
        for optimizer in optimizers:
            optimizer.step()
        for parameter, baseline in zip(parameters, references, strict=True):
            torch.testing.assert_close(parameter, baseline, rtol=1e-4, atol=1e-4)


def _worker(rank, rendezvous, device_type):
    torch.set_num_threads(1)
    device = torch.device(device_type)
    backend = "gloo"
    if device_type == "npu":
        get_torch_device().set_device(rank)
        device = torch.device("npu", rank)
        backend = "cpu:gloo,npu:hccl"
    dist.init_process_group(backend, init_method=f"file://{rendezvous}", rank=rank, world_size=2)
    try:
        with torch.device(device):
            for score_centering in (False, True):
                _compare_outputs(2, score_centering)
    finally:
        set_ulysses_sequence_parallel_group(None)
        dist.destroy_process_group()


def test_packed_outputs_match_single_rank_values_and_gradients(tmp_path):
    device = "npu" if is_torch_npu_available() and get_torch_device().device_count() >= 2 else "cpu"
    mp.spawn(_worker, args=(str(tmp_path / "packed_outputs"), device), nprocs=2, join=True)
