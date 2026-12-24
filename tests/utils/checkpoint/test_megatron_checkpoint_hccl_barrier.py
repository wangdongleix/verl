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

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from verl.utils.checkpoint.megatron_checkpoint_manager import MegatronCheckpointManager


def test_checkpoint_barrier_uses_dedicated_hccl_group_on_npu():
    mgr = MegatronCheckpointManager.__new__(MegatronCheckpointManager)
    mgr._checkpoint_barrier_group = None

    fake_group = object()
    fake_device = SimpleNamespace(current_device=lambda: 3, synchronize=MagicMock())

    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=16),
        patch("torch.distributed.new_group", return_value=fake_group) as mock_new_group,
        patch("torch.distributed.barrier") as mock_barrier,
        patch("verl.utils.checkpoint.megatron_checkpoint_manager.get_device_name", return_value="npu"),
        patch("verl.utils.checkpoint.megatron_checkpoint_manager.get_torch_device", return_value=fake_device),
    ):
        mgr._checkpoint_barrier()
        mgr._checkpoint_barrier()

    mock_new_group.assert_called_once_with(ranks=list(range(16)), backend="hccl")
    assert mock_barrier.call_count == 2
    mock_barrier.assert_called_with(group=fake_group, device_ids=[3])
    assert fake_device.synchronize.call_count == 2


def test_checkpoint_barrier_falls_back_to_default_barrier_off_npu():
    mgr = MegatronCheckpointManager.__new__(MegatronCheckpointManager)
    mgr._checkpoint_barrier_group = None

    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=8),
        patch("torch.distributed.new_group") as mock_new_group,
        patch("torch.distributed.barrier") as mock_barrier,
        patch("verl.utils.checkpoint.megatron_checkpoint_manager.get_device_name", return_value="gpu"),
    ):
        mgr._checkpoint_barrier()

    mock_new_group.assert_not_called()
    mock_barrier.assert_called_once_with()
