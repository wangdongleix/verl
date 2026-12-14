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
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, LlamaConfig

from verl.workers.engine.fsdp.utils.hf_checkpoint import ShardedHFCheckpoint


@pytest.fixture
def checkpoint(tmp_path):
    config = LlamaConfig(
        vocab_size=17,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        tie_word_embeddings=True,
    )
    reference = AutoModelForCausalLM.from_config(config)
    reference.save_pretrained(tmp_path)
    return reference, SimpleNamespace(hf_config=config, trust_remote_code=False), ShardedHFCheckpoint.open(tmp_path)


def test_materialized_tied_weights_and_rotary_buffers(checkpoint):
    reference, config, reader = checkpoint
    model = reader.build_meta_model(AutoModelForCausalLM, config, torch.float32)
    assert all(p.is_meta for p in model.parameters())
    reader.load(model, device="cpu", cpu_offload=True)
    assert model.get_input_embeddings().weight is model.get_output_embeddings().weight
    for name, tensor in reference.named_parameters():
        torch.testing.assert_close(model.get_parameter(name), tensor, rtol=0, atol=0)
    for name, tensor in reference.named_buffers():
        torch.testing.assert_close(model.get_buffer(name), tensor, rtol=0, atol=0)
    ids = torch.tensor([[1, 5, 2]])
    torch.testing.assert_close(model(ids).logits, reference(ids).logits, rtol=0, atol=0)


def test_defer_checkpoint_with_both_aliases(checkpoint, tmp_path):
    reference, config, _ = checkpoint
    state = {name: param.detach().clone() for name, param in reference.named_parameters(remove_duplicate=False)}
    state["lm_head.weight"].zero_()
    save_file(state, tmp_path / "model.safetensors")
    reader = ShardedHFCheckpoint.open(tmp_path)
    assert reader.build_meta_model(AutoModelForCausalLM, config, torch.float32) is None


def test_defer_same_name_hf_conversion(checkpoint, monkeypatch):
    from transformers import conversion_mapping
    from transformers.core_model_loading import Transpose, WeightConverter

    _, config, reader = checkpoint
    key = "self_attn.k_proj.weight"
    conversion = WeightConverter(key, key, [Transpose(0, 1)])
    monkeypatch.setattr(conversion_mapping, "get_model_conversion_mapping", lambda model: [conversion])
    assert reader.build_meta_model(AutoModelForCausalLM, config, torch.float32) is None


def _load_two_ranks(rank, checkpoint_dir, rendezvous):
    from torch.distributed import destroy_process_group, init_process_group
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    torch.set_num_threads(1)
    init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        reference = AutoModelForCausalLM.from_pretrained(checkpoint_dir)
        config = SimpleNamespace(hf_config=reference.config, trust_remote_code=False)
        reader = ShardedHFCheckpoint.open(checkpoint_dir)
        model = reader.build_meta_model(AutoModelForCausalLM, config, torch.float32)
        mesh = init_device_mesh("cpu", (2,))
        fully_shard(model.model.layers[0], mesh=mesh)
        fully_shard(model, mesh=mesh)
        embedding = model.get_input_embeddings().weight
        assert embedding.to_local().is_meta and embedding.to_local().shape[0] < embedding.shape[0]
        reader.load(model, device="cpu", cpu_offload=False)
        assert model.get_output_embeddings().weight is model.get_input_embeddings().weight
        for name, param in model.named_parameters():
            torch.testing.assert_close(param.full_tensor(), reference.get_parameter(name), rtol=0, atol=0)
        ids = torch.tensor([[1, 5, 2]])
        torch.testing.assert_close(model(ids).logits, reference(ids).logits, rtol=0, atol=0)
    finally:
        destroy_process_group()


def test_reads_final_uneven_fsdp_shards(checkpoint, tmp_path):
    torch.multiprocessing.spawn(_load_two_ranks, args=(tmp_path, (tmp_path / "rdzv").as_uri()), nprocs=2)
