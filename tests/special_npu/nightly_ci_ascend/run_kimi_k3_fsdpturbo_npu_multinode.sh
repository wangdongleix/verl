#!/usr/bin/env bash
# Kimi-K3 4-node CI: synchronous FSDPTurbo run, aligned with the Kimi-K3 patch.
#
# Layout: 4 worker nodes x 16 NPU (64 NPUs total), all used by the hybrid
# trainer/rollout engine:
#   FSDP=64, EP=16, eFSDP=4
#   rollout TP=16, EP=16, DP=1
#
# This script is launched by the RayJob wrapper on the submitter pod and
# connects to the Ray cluster created by KubeRay (RAY_ADDRESS is ambient).
# It must NOT start its own Ray cluster.
#
# The source checkpoint from ModelScope is not FSDPTurbo-prepared. This script
# prepares a symlinked view in the shared cache and injects the FSDP-Turbo
# modeling code, so every worker pod can read the same path.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd -P)"
echo "SCRIPT_DIR=$SCRIPT_DIR"
echo "REPO_ROOT=$REPO_ROOT"

# ── Model / data ────────────────────────────────────────────────────────
MODEL_PATH=${KIMI_MODEL_PATH:-/root/.cache/modelscope/hub/models/wangdongleix/Kimi-K3-expert16-top8-100B-CountBenchQA}
TRAIN_FILE=${KIMI_TRAIN_FILE:-/root/.cache/modelscope/hub/datasets/wangdongleix/CountBenchQA/train_448.parquet}
TEST_FILE=${TEST_FILE:-$TRAIN_FILE}

# ── Cluster layout ──────────────────────────────────────────────────────
NNODES=${NNODES:-4}
NPUS_PER_NODE=${NPUS_PER_NODE:-16}

# FSDP-Turbo actor topology (93-layer checkpoint).
TURBO_EP_SIZE=${TURBO_EP_SIZE:-16}
# Rollout topology: TP16/EP16/DP1.
ROLLOUT_TP=${ROLLOUT_TP:-16}
ROLLOUT_EP=${ROLLOUT_EP:-16}
ROLLOUT_DP=${ROLLOUT_DP:-1}

# ── Training recipe (patch release baseline) ────────────────────────────
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-16}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-16}
ROLLOUT_N=${ROLLOUT_N:-4}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-1024}
MAX_RESPONSE_LENGTH=${VERL_MAX_RESPONSE_LENGTH:-2048}
rollout_multimodal_token_margin=${VERL_VLLM_MULTIMODAL_TOKEN_MARGIN:-16384}
MAX_MODEL_LENGTH=${VERL_VLLM_MAX_MODEL_LEN:-$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH + rollout_multimodal_token_margin))}
ppo_max_token_len=${PPO_MAX_TOKEN_LEN_PER_GPU:-3072}

rollout_max_num_seqs=${VERL_VLLM_MAX_NUM_SEQS:-64}
rollout_max_num_batched_tokens=${VERL_VLLM_MAX_NUM_BATCHED_TOKENS:-8192}
ROLLOUT_CUDAGRAPH_MODE=${ROLLOUT_CUDAGRAPH_MODE:-FULL_DECODE_ONLY}
ROLLOUT_CUDAGRAPH_CAPTURE_SIZES=${ROLLOUT_CUDAGRAPH_CAPTURE_SIZES:-'[1,2,4,8,16,32,64]'}
ROLLOUT_MAX_CUDAGRAPH_CAPTURE_SIZE=${ROLLOUT_MAX_CUDAGRAPH_CAPTURE_SIZE:-64}
ROLLOUT_GPU_MEMORY_UTILIZATION=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.6}
ROLLOUT_ENFORCE_EAGER=${VERL_VLLM_ENFORCE_EAGER:-False}
MC2_HIERARCHY_COMM=${VLLM_ASCEND_ENABLE_MC2_HIERARCHY_COMM:-False}

total_training_steps=${VERL_TOTAL_TRAINING_STEPS:-5}
save_freq=${VERL_SAVE_FREQ:--1}
resume_mode=${VERL_RESUME_MODE:-disable}
project_name=${VERL_PROJECT_NAME:-GRPO-Kimi-K3-A3B}
RUN_TIMESTAMP=${VERL_RUN_TIMESTAMP:-$(date +%Y%m%d_%H%M%S)}
EXPERIMENT_NAME=${VERL_EXPERIMENT_NAME:-kimi_k3_fsdpturbo_sync_ci_4nodes_${RUN_TIMESTAMP}}

# ── Topology validation ─────────────────────────────────────────────────
turbo_fsdp_size=$((NNODES * NPUS_PER_NODE))
if ((TURBO_EP_SIZE <= 0 || turbo_fsdp_size % TURBO_EP_SIZE != 0)); then
    echo "FSDP requires turbo_fsdp_size($turbo_fsdp_size) divisible by EP($TURBO_EP_SIZE)" >&2
    exit 2
fi
turbo_efsdp_size=$((turbo_fsdp_size / TURBO_EP_SIZE))

if ((ROLLOUT_EP % ROLLOUT_TP != 0)); then
    echo "rollout EP=$ROLLOUT_EP must be divisible by TP=$ROLLOUT_TP" >&2
    exit 2
fi
computed_rollout_dp=$((ROLLOUT_EP / ROLLOUT_TP))
if ((ROLLOUT_DP != computed_rollout_dp)); then
    echo "ROLLOUT_DP=$ROLLOUT_DP does not match EP/TP=$computed_rollout_dp" >&2
    exit 2
fi
rollout_world_size=$((ROLLOUT_TP * ROLLOUT_DP))
if ((ROLLOUT_EP != rollout_world_size || turbo_fsdp_size % rollout_world_size != 0)); then
    echo "invalid rollout topology: world=$turbo_fsdp_size TP=$ROLLOUT_TP DP=$ROLLOUT_DP EP=$ROLLOUT_EP" >&2
    exit 2
fi

# ── Input checks ────────────────────────────────────────────────────────
if [[ ! -f "$MODEL_PATH/config.json" ]]; then
    echo "Model checkpoint not found: $MODEL_PATH/config.json" >&2
    exit 1
fi
if [[ ! -f "$TRAIN_FILE" ]]; then
    echo "Training dataset not found: $TRAIN_FILE" >&2
    exit 1
fi

# ── FSDPTurbo model preparation ─────────────────────────────────────────
prepare_script="$SCRIPT_DIR/prepare_kimi_k3_model.py"
if [[ ! -f "$prepare_script" ]]; then
    echo "Missing prepare script: $prepare_script" >&2
    exit 1
fi
fsdp_code="${KIMI_FSDP_MODEL_CODE:-}"
if [[ -z "$fsdp_code" && -n "${FSDP_TURBO_ROOT:-}" ]]; then
    fsdp_code="$FSDP_TURBO_ROOT/fsdp_turbo/models/kimi"
fi
if [[ -z "$fsdp_code" ]]; then
    fsdp_code="$(python3 -c 'import pathlib, fsdp_turbo; print(pathlib.Path(fsdp_turbo.__file__).parent / "models" / "kimi")' 2>/dev/null || true)"
fi
if [[ ! -d "$fsdp_code" ]]; then
    echo "FSDPTurbo model code not found; set KIMI_FSDP_MODEL_CODE or FSDP_TURBO_ROOT" >&2
    exit 1
fi

prepared_root="${KIMI_PREPARED_MODEL_ROOT:-/root/.cache/cicd_test/models}"
prepared_path="$prepared_root/fsdpturbo-$(basename "$MODEL_PATH")-${EXPERIMENT_NAME}"
mkdir -p "$prepared_root"
python3 "$prepare_script" "$MODEL_PATH" "$prepared_path" --code "$fsdp_code"
MODEL_PATH="$prepared_path"

# ── Environment ─────────────────────────────────────────────────────────
export NON_MEGATRON=${NON_MEGATRON:-true}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-10}
export OMP_PROC_BIND=${OMP_PROC_BIND:-false}
export PYTHONHASHSEED=${PYTHONHASHSEED:-0}
export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-true}
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=${RAY_ENABLE_UV_RUN_RUNTIME_ENV:-0}
export RAY_DEDUP_LOGS=${RAY_DEDUP_LOGS:-0}
export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-1}
export VLLM_LOGGING_LEVEL=${VLLM_LOGGING_LEVEL:-WARN}
export VERL_LOGGING_LEVEL=${VERL_LOGGING_LEVEL:-WARN}
export VLLM_DISABLE_COMPILE_CACHE=${VLLM_DISABLE_COMPILE_CACHE:-1}
export VLLM_BATCH_INVARIANT=${VLLM_BATCH_INVARIANT:-0}
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=${VLLM_ALLOW_RUNTIME_LORA_UPDATING:-true}
export VLLM_USE_V1=${VLLM_USE_V1:-1}
export VLLM_USE_V2_MODEL_RUNNER=${VLLM_USE_V2_MODEL_RUNNER:-1}
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=${RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES:-1}
export VERL_KIMI_MLP_CHUNK_TOKENS=${VERL_KIMI_MLP_CHUNK_TOKENS:-128}
export MULTI_STREAM_MEMORY_REUSE=${MULTI_STREAM_MEMORY_REUSE:-1}
export CPU_AFFINITY_CONF=${CPU_AFFINITY_CONF:-1}
export TASK_QUEUE_ENABLE=${TASK_QUEUE_ENABLE:-1}
export STREAMS_PER_DEVICE=${STREAMS_PER_DEVICE:-32}
export TORCHDYNAMO_DISABLE=${TORCHDYNAMO_DISABLE:-1}
export HCCL_OP_EXPANSION_MODE=${HCCL_OP_EXPANSION_MODE:-AIV}
export HCCL_HOST_SOCKET_PORT_RANGE=${HCCL_HOST_SOCKET_PORT_RANGE:-auto}
export HCCL_NPU_SOCKET_PORT_RANGE=${HCCL_NPU_SOCKET_PORT_RANGE:-auto}
export HCCL_IF_BASE_PORT=${HCCL_IF_BASE_PORT:-50000}
export HCCL_EXEC_TIMEOUT=${HCCL_EXEC_TIMEOUT:-17340}
export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-7200}
export HCCL_ASYNC_ERROR_HANDLING=${HCCL_ASYNC_ERROR_HANDLING:-0}
export HCCL_BUFFSIZE=${HCCL_BUFFSIZE:-256}
export P2P_HCCL_BUFFSIZE=${P2P_HCCL_BUFFSIZE:-20}
if [[ -n "${HCCL_SOCKET_IFNAME:-}" ]]; then
    export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-$HCCL_SOCKET_IFNAME}
fi
export NPUS_PER_NODE=$NPUS_PER_NODE
export RAY_ADDRESS=${RAY_ADDRESS:-auto}
export KIMI_RUN_TOKEN=${KIMI_RUN_TOKEN:-$(cat /proc/sys/kernel/random/uuid)}

# ── Output dirs ─────────────────────────────────────────────────────────
OUTPUT_ROOT=${OUTPUT_ROOT:-/root/.cache/cicd_test/runs/${project_name}/${EXPERIMENT_NAME}}
LOG_DIR=${LOG_DIR:-/root/.cache/cicd_test/logs}
rollout_data_dir=${VERL_ROLLOUT_DATA_DIR:-/root/.cache/cicd_test/rollout_dump/${RUN_TIMESTAMP}}
mkdir -p "$OUTPUT_ROOT" "$LOG_DIR" "$rollout_data_dir"
log_file="$LOG_DIR/${EXPERIMENT_NAME}.log"

# ── Hydra config ────────────────────────────────────────────────────────
DATA=(
    data.train_files="$TRAIN_FILE"
    data.val_files="$TEST_FILE"
    "data.train_batch_size=$TRAIN_BATCH_SIZE"
    "data.max_prompt_length=$MAX_PROMPT_LENGTH"
    "data.max_response_length=$MAX_RESPONSE_LENGTH"
    data.filter_overlong_prompts=True
    data.filter_overlong_prompts_workers=null
    data.truncation=error
    data.image_key=images
    data.shuffle=False
    data.validation_shuffle=False
    data.trust_remote_code=True
)

MODEL=(
    "actor_rollout_ref.model.path=$MODEL_PATH"
    actor_rollout_ref.model.trust_remote_code=True
    actor_rollout_ref.model.use_remove_padding=False
    actor_rollout_ref.model.enable_gradient_checkpointing=False
    +actor_rollout_ref.model.override_config.attn_implementation=flash_attention_2
)

ACTOR=(
    actor_rollout_ref.actor.checkpoint.save_contents="['model','optimizer','extra']"
    actor_rollout_ref.actor.checkpoint.load_contents="['model','optimizer','extra']"
    actor_rollout_ref.actor.optim.lr=1e-6
    actor_rollout_ref.actor.optim.lr_scheduler_type=constant
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.0
    actor_rollout_ref.actor.optim.weight_decay=0.01
    actor_rollout_ref.actor.optim.clip_grad=1.0
    actor_rollout_ref.actor.optim.optimizer=AdamW
    "actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI_BATCH_SIZE"
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.actor.use_kl_loss=True
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.kl_loss_coef=0.01
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.use_dynamic_bsz=True
    "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$ppo_max_token_len"
)

# FSDP-Turbo config for actor + ref (patch release topology).
fsdp_modules='{vision_tower.encoder.blocks.\{*\}:{},mm_projector:{},language_model.model.embed_tokens:{},language_model.model.layers.\{*\}.self_attn:{},language_model.model.layers.\{*\}.mlp:{},language_model.model.layers.\{*\}.block_sparse_moe:{},language_model.lm_head:{}}'
FSDP_CONFIG=()
for role in actor ref; do
    prefix="actor_rollout_ref.$role"
    FSDP_CONFIG+=(
        "$prefix.strategy=fsdp_turbo"
        "$prefix.fsdp_config.model_dtype=bfloat16"
        "$prefix.fsdp_config.dtype=bfloat16"
        "+$prefix.fsdp_config.turbo_config.model.attn_implementation=flash_attention_2"
        "+$prefix.fsdp_config.turbo_config.distributed.fsdp_plan.ignored_modules=[]"
        "++$prefix.fsdp_config.turbo_config.distributed.fsdp_plan.apply_modules=$fsdp_modules"
        "$prefix.fsdp_config.turbo_config.distributed.fsdp_plan.reduce_dtype=bf16"
        "$prefix.fsdp_config.turbo_config.distributed.fsdp_plan.fsdp_implementation=native"
        "$prefix.fsdp_config.turbo_config.distributed.fully_shard_parallel_size=$turbo_fsdp_size"
        "$prefix.fsdp_config.turbo_config.distributed.ulysses_parallel_size=1"
        "$prefix.fsdp_config.turbo_config.distributed.expert_parallel_size=$TURBO_EP_SIZE"
        "+$prefix.fsdp_config.turbo_config.distributed.ep_plan.apply_modules=['language_model.model.layers.{*}.block_sparse_moe.experts']"
        "+$prefix.fsdp_config.turbo_config.distributed.ep_plan.dispatcher=custom_ep_forward_fused"
        "++$prefix.fsdp_config.turbo_config.distributed.ep_plan.efsdp_shard_placements=[[gate_up_proj,2],[down_proj,1]]"
        "$prefix.fsdp_config.turbo_config.distributed.expert_fully_shard_parallel_size=$turbo_efsdp_size"
        "+$prefix.fsdp_config.turbo_config.distributed.ep_plan.apply_efsdp_modules=['language_model.model.layers.{*}.block_sparse_moe.experts']"
        "$prefix.fsdp_config.reshard_after_forward=True"
        "$prefix.fsdp_config.offload_policy=False"
        "$prefix.fsdp_config.param_offload=False"
        "$prefix.entropy_from_logits_with_chunking=True"
        "$prefix.use_torch_compile=False"
    )
done
FSDP_CONFIG+=(
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
    actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.num_to_forward_prefetch=1
    actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.num_to_backward_prefetch=1
    +actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.ep_plan.fixed_router=False
    +actor_rollout_ref.actor.fsdp_config.turbo_config.memory.recompute=True
    '+actor_rollout_ref.actor.fsdp_config.turbo_config.memory.recompute_plan=["language_model.model.layers.{*}","vision_tower.encoder.blocks.{*}"]'
    actor_rollout_ref.ref.fsdp_config.wrap_policy.min_num_params=0
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
    "actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$ppo_max_token_len"
)

ROLLOUT=(
    "+actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.enable_flashcomm1=${VLLM_ASCEND_ENABLE_FLASHCOMM:-1}"
    "+actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.enable_mc2_hierarchy_comm=${MC2_HIERARCHY_COMM}"
    "+actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.weight_nz_mode=${VLLM_ASCEND_ENABLE_NZ:-0}"
    +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.kimi_training_backend=fsdpturbo
    +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.kimi_training_causal_conv1d=True
    +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.kimi_kda_oproj_fp32_reduce=True
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
    "actor_rollout_ref.rollout.tensor_model_parallel_size=$ROLLOUT_TP"
    "actor_rollout_ref.rollout.data_parallel_size=$ROLLOUT_DP"
    +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_encoder_tp_mode=data
    "actor_rollout_ref.rollout.expert_parallel_size=$ROLLOUT_EP"
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.ignore_eos=False
    "actor_rollout_ref.rollout.gpu_memory_utilization=$ROLLOUT_GPU_MEMORY_UTILIZATION"
    actor_rollout_ref.rollout.enable_rollout_routing_replay=True
    "actor_rollout_ref.rollout.max_model_len=$MAX_MODEL_LENGTH"
    "actor_rollout_ref.rollout.max_num_seqs=$rollout_max_num_seqs"
    "actor_rollout_ref.rollout.n=$ROLLOUT_N"
    actor_rollout_ref.rollout.enable_chunked_prefill=True
    "actor_rollout_ref.rollout.max_num_batched_tokens=$rollout_max_num_batched_tokens"
    actor_rollout_ref.rollout.free_cache_engine=True
    "actor_rollout_ref.rollout.enforce_eager=$ROLLOUT_ENFORCE_EAGER"
    actor_rollout_ref.rollout.enable_prefix_caching=False
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=256
    actor_rollout_ref.rollout.load_format=dummy
    actor_rollout_ref.rollout.logprobs_mode=processed_logprobs
    actor_rollout_ref.rollout.calculate_log_probs=True
    actor_rollout_ref.rollout.temperature=1.0
    actor_rollout_ref.rollout.top_p=1.0
    actor_rollout_ref.rollout.top_k=-1
)

case "${ROLLOUT_ENFORCE_EAGER,,}" in
    false|0|no|off)
        ROLLOUT+=(
            +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode="$ROLLOUT_CUDAGRAPH_MODE"
            "+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_capture_sizes=$ROLLOUT_CUDAGRAPH_CAPTURE_SIZES"
            "+actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.max_cudagraph_capture_size=$ROLLOUT_MAX_CUDAGRAPH_CAPTURE_SIZE"
            +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.rl_config.sleep_mode_extra_cleanup=False
        )
        ;;
esac

TRAINER=(
    trainer.critic_warmup=0
    'trainer.logger=["console"]'
    trainer.project_name="$project_name"
    trainer.experiment_name="$EXPERIMENT_NAME"
    "trainer.nnodes=$NNODES"
    "trainer.n_gpus_per_node=$NPUS_PER_NODE"
    trainer.balance_batch=True
    trainer.val_before_train=False
    "trainer.resume_mode=$resume_mode"
    "trainer.save_freq=$save_freq"
    trainer.max_actor_ckpt_to_keep=2
    trainer.test_freq=-1
    trainer.total_epochs=10
    "trainer.total_training_steps=$total_training_steps"
    trainer.default_local_dir="$OUTPUT_ROOT"
    trainer.rollout_data_dir="$rollout_data_dir"
)

# ── Ray env propagation ─────────────────────────────────────────────────
RAY=()
ray_env_vars=(
    TMPDIR XDG_CACHE_HOME HF_HOME HF_MODULES_CACHE TRITON_CACHE_DIR TORCHINDUCTOR_CACHE_DIR PYTHONDONTWRITEBYTECODE
    ASCEND_RT_VISIBLE_DEVICES PYTHONPATH OMP_NUM_THREADS OMP_PROC_BIND PYTHONHASHSEED
    STREAMS_PER_DEVICE TORCHDYNAMO_DISABLE VLLM_ASCEND_ENABLE_MC2_HIERARCHY_COMM
    TOKENIZERS_PARALLELISM NON_MEGATRON FSDP_TURBO_ROOT VLLM_ASCEND_PATH
    VLLM_USE_V1 VLLM_USE_V2_MODEL_RUNNER VLLM_ASCEND_ENABLE_FLASHCOMM VLLM_ASCEND_ENABLE_NZ
    VLLM_DISABLE_COMPILE_CACHE VLLM_ALLOW_RUNTIME_LORA_UPDATING VLLM_BATCH_INVARIANT
    VLLM_LOGGING_LEVEL VERL_LOGGING_LEVEL VERL_KIMI_MLP_CHUNK_TOKENS
    CUDA_DEVICE_MAX_CONNECTIONS KIMI_RUN_TOKEN
    TASK_QUEUE_ENABLE MULTI_STREAM_MEMORY_REUSE CPU_AFFINITY_CONF
    HCCL_SOCKET_IFNAME GLOO_SOCKET_IFNAME HCCL_HOST_SOCKET_PORT_RANGE
    HCCL_NPU_SOCKET_PORT_RANGE HCCL_CONNECT_TIMEOUT HCCL_EXEC_TIMEOUT
    HCCL_ASYNC_ERROR_HANDLING HCCL_BUFFSIZE P2P_HCCL_BUFFSIZE
    HCCL_IF_BASE_PORT HCCL_OP_EXPANSION_MODE
)
for name in "${ray_env_vars[@]}"; do
    [[ -v "$name" ]] || continue
    RAY+=("++ray_kwargs.ray_init.runtime_env.env_vars.${name}=\"${!name}\"")
done

echo "run=sync model=$MODEL_PATH nodes=$NNODES NPU/node=$NPUS_PER_NODE FSDP=$turbo_fsdp_size EP=$TURBO_EP_SIZE eFSDP=$turbo_efsdp_size rollout_TP=$ROLLOUT_TP rollout_DP=$ROLLOUT_DP rollout_EP=$ROLLOUT_EP steps=$total_training_steps"
echo "Kimi batches: train=$TRAIN_BATCH_SIZE rollout_n=$ROLLOUT_N effective=$((TRAIN_BATCH_SIZE * ROLLOUT_N)) ppo_mini=$PPO_MINI_BATCH_SIZE micro_per_gpu=1 max_num_seqs=$rollout_max_num_seqs max_batched_tokens=$rollout_max_num_batched_tokens"
echo "Kimi sequence: prompt=$MAX_PROMPT_LENGTH response=$MAX_RESPONSE_LENGTH multimodal_margin=$rollout_multimodal_token_margin model_len=$MAX_MODEL_LENGTH actor_ref_tokens_per_gpu=$ppo_max_token_len"
echo "log=$log_file output=$OUTPUT_ROOT"

cd "$REPO_ROOT"
python3 -m verl.trainer.main_ppo \
    --config-path=config \
    --config-name=ppo_trainer.yaml \
    model_engine=dp \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    algorithm.rollout_correction.bypass_mode=False \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${ACTOR[@]}" \
    "${ROLLOUT[@]}" \
    "${FSDP_CONFIG[@]}" \
    "${TRAINER[@]}" \
    "${RAY[@]}" \
    "$@" 2>&1 | tee "$log_file"
