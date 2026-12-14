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

"""Read Hugging Face safetensors into the final FSDP2 parameter layout."""

import json
from collections import defaultdict
from functools import lru_cache
from inspect import getattr_static
from pathlib import Path

import torch
from safetensors import safe_open
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

from .fsdp_utils import meta_device_init


def physical_state(module):
    """Collect physical FSDP2 state, including persistent buffers and tied aliases."""
    params = dict(module.named_parameters(remove_duplicate=False))
    for prefix, child in module.named_modules(remove_duplicate=False):
        for name, buffer in child._buffers.items():
            if buffer is not None and name not in child._non_persistent_buffers_set:
                params[f"{prefix}.{name}" if prefix else name] = buffer
    return params


class ShardedHFCheckpoint:
    def __init__(self, directory, weight_map):
        self.directory = directory
        self.weight_map = weight_map

    @classmethod
    def open(cls, path):
        directory = Path(path)
        index = directory / "model.safetensors.index.json"
        if index.is_file():
            weight_map = json.loads(index.read_text())["weight_map"]
            if not weight_map or any(Path(f).is_absolute() or ".." in Path(f).parts for f in weight_map.values()):
                raise ValueError(f"Invalid weight map in {index}")
        elif (directory / "model.safetensors").is_file():
            with safe_open(directory / "model.safetensors", framework="pt") as handle:
                weight_map = dict.fromkeys(handle.keys(), "model.safetensors")
        else:
            return None
        return cls(directory, weight_map)

    def build_meta_model(self, auto_class, config, dtype):
        """Use direct shards for matching physical names or a model-provided layout mapping."""
        with torch.random.fork_rng(devices=[]), meta_device_init():
            if hasattr(auto_class, "from_config"):
                model = auto_class.from_config(
                    config.hf_config, torch_dtype=dtype, trust_remote_code=config.trust_remote_code
                )
            elif hasattr(auto_class, "_from_config"):
                model = auto_class._from_config(config.hf_config, torch_dtype=dtype)
            else:
                return None
        model.tie_weights()
        model.eval()
        state = physical_state(model)
        checkpoint_keys = self.weight_map.keys()
        supplied = [id(state[k]) for k in checkpoint_keys & state.keys()]
        if len(set(supplied)) != len(supplied):
            # HF may untie aliases if both are saved with different values.
            return None
        if any(buf.is_meta for buf in model.buffers()):
            # An uncheckpointed buffer needs its model-specific initialization.
            return None
        if callable(getattr(model, "get_hf_weight_slice_loader", None)):
            return model
        from transformers import PreTrainedModel
        from transformers.conversion_mapping import get_model_conversion_mapping

        if any(
            getattr_static(type(model), method) is not getattr_static(PreTrainedModel, method)
            for method in ("from_pretrained", "_load_pretrained_model")
        ):
            return None

        if checkpoint_keys <= state.keys() and set(supplied) == {id(t) for t in state.values()}:
            # HF also supports same-name converters, e.g. transposed MoE weights.
            transforms = get_model_conversion_mapping(model)
            if not any(rule.rename_source_key(key)[1] is not None for rule in transforms for key in checkpoint_keys):
                return model
        # HF handles checkpoints needing key conversions, additional heads or custom initialization.
        return None

    @torch.no_grad()
    def load(self, model, *, device, cpu_offload):
        """Materialize final shards and fill them in-place before building the optimizer."""
        # Preserve tied parameters across meta materialization. FSDP's _apply
        # refreshes its own references and padding for the materialized shards.
        aliases = defaultdict(list)
        for name, value in physical_state(model).items():
            aliases[id(value)].append(name)
        buffers = {id(b) for b in model.buffers()}
        param_device = "cpu" if cpu_offload else device

        def materialize(tensor):
            target = device if id(tensor) in buffers else param_device
            return torch.empty_like(tensor, device=target) if tensor.is_meta else tensor.to(target)

        model._apply(materialize)

        @lru_cache(maxsize=8)
        def open_file(filename):
            return safe_open(self.directory / filename, framework="pt", device="cpu")

        def source(name):
            if name not in self.weight_map:
                raise ValueError(f"Missing checkpoint tensor: {name}")
            return open_file(self.weight_map[name]).get_slice(name)

        get_loader = getattr(model, "get_hf_weight_slice_loader", None)
        convert = get_loader(self.weight_map.keys()) if get_loader else None
        state = physical_state(model)
        if torch.distributed.is_initialized():
            # Nonpersistent buffers are initialized by the constructor on each rank.
            for name, buffer in sorted(model.named_buffers()):
                if name not in state and not isinstance(buffer, DTensor):
                    torch.distributed.broadcast(buffer, src=0)

        for names in aliases.values():
            name = next((n for n in names if n in self.weight_map), names[0])
            tensor = state[names[0]]
            for other in names:
                if state[other] is not tensor:
                    parent, _, attr = other.rpartition(".")
                    setattr(model.get_submodule(parent), attr, tensor)
            if isinstance(tensor, DTensor):
                local = tensor.to_local()
                shape, offset = compute_local_shape_and_global_offset(
                    tensor.shape, tensor.device_mesh, tensor.placements
                )
                if tuple(local.shape) != tuple(shape):
                    raise ValueError(f"Unexpected local shard shape for {name}: {local.shape} vs {shape}")
            else:
                local, offset = tensor, (0,) * tensor.ndim
            if convert and convert(name, tensor.shape, offset, local, source):
                continue
            accessor = source(name)
            if tuple(accessor.get_shape()) != tuple(tensor.shape):
                raise ValueError(f"Checkpoint shape mismatch for {name}: {accessor.get_shape()} vs {tensor.shape}")
            indices = tuple(slice(o, o + n) for o, n in zip(offset, local.shape, strict=True))
            local.copy_(accessor[indices])
