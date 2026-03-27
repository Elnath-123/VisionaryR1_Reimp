set -x
# Some models are optimized by vllm ascend. While in some case, e.g. rlhf training, 
# the optimized model may not be suitable. In this case, set this value to 0 to disable the optimized model.
export http_proxy="http://agent.baidu.com:8891"
export https_proxy="http://agent.baidu.com:8891"
export no_proxy="baidu.com,baidubce.com,localhost,127.0.0.1,bj.bcebos.com,gz.bcebos.com"

export MASTER_PORT=12121
export WANDB_API_KEY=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

# POLAR reward model server config
POLAR_SERVER_ADDRESS="10.67.196.146:8000"
POLAR_SERVER_TYPE="vllm"
POLAR_MODEL_PATH="${RQHOME}/models/POLAR-7B"
POLAR_SIGMOID_BIAS="-6.28"
POLAR_SIGMOID_T="1.0"

project_name="Verl"
sub_project_name="polar_oe_single_ablation"
experiment_name=$(basename "$0" .sh)

# train_files=${dataset_base_dir}/visionary_r1_filtered_easy_samples_qwen3vl4binstruct.parquet

dataset_base_dir=/root/paddlejob/workspace/env_run/output/rqli/datasets/filtered_easy_data_visionary_r1_with_unique_id
dataset_paths=(
    "Robut_sqa_data_processed_data_processed_filtered_open_text_train_filtered.parquet"
)

train_files="["
for p in "${dataset_paths[@]}"; do
    train_files+="'${dataset_base_dir}/${p}',"
done
train_files="${train_files%,}]"

rollout_data_dir=${RQHOME}/logs/${project_name}/${sub_project_name}/${experiment_name}/rollout_examples
caption_rollout_data_dir=${RQHOME}/logs/${project_name}/${sub_project_name}/${experiment_name}/caption_rollout_examples
validation_data_dir=${RQHOME}/logs/${project_name}/${sub_project_name}/${experiment_name}/validation_examples
default_local_dir=${RQHOME}/logs/${project_name}/${sub_project_name}/${experiment_name}/checkpoints
actor_rollout_ref_model_path=${RQHOME}/models/Qwen2.5-VL/Qwen2.5-VL-3B-Instruct

custom_reward_fn_path=${RQHOME}/repos/verl/verl/utils/reward_score/two_rollout_reward_polar_for_oe.py



TRAIN_BS=128
MINI_TRAIN_BS=32
TP_SIZE=1
NNODES=2
N_GPUS=8
ROLLOUT_N=8
TRAINER_LOGGER="['console','wandb']"
GPU_MEMORY_UTILIZATION=0.8

MAX_PROMPT_LENGTH=18000
MAX_RESPONSE_LENGTH=4096
#for vllm inference
MAX_NUM_SEQS=16
MAX_NUM_BATCHED_TOKENS=57600

# 这个val files没有用，只是占个位，在训练中不会执行任何test
val_files=${RQHOME}/datasets/geo3k/data_processed_wo_instruction_prompt/test.parquet

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=${train_files} \
    data.val_files=${val_files} \
    data.train_batch_size=${TRAIN_BS} \
    data.max_prompt_length=${MAX_PROMPT_LENGTH} \
    data.max_response_length=${MAX_RESPONSE_LENGTH} \
    data.filter_overlong_prompts=True \
    data.filter_overlong_prompts_workers=48 \
    data.truncation='error' \
    data.image_key=images \
    actor_rollout_ref.model.path=${actor_rollout_ref_model_path}\
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=${MINI_TRAIN_BS} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.use_torch_compile=False \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${TP_SIZE} \
    actor_rollout_ref.rollout.name=vllm \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.disable_mm_preprocessor_cache=True \
    actor_rollout_ref.rollout.gpu_memory_utilization=${GPU_MEMORY_UTILIZATION} \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.n=${ROLLOUT_N} \
    actor_rollout_ref.rollout.max_num_seqs=${MAX_NUM_SEQS} \
    actor_rollout_ref.rollout.max_num_batched_tokens=${MAX_NUM_BATCHED_TOKENS} \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    custom_reward_function.path=${custom_reward_fn_path} \
    custom_reward_function.name=compute_score \
    +custom_reward_function.reward_kwargs.polar_server_address=${POLAR_SERVER_ADDRESS} \
    +custom_reward_function.reward_kwargs.polar_server_type=${POLAR_SERVER_TYPE} \
    +custom_reward_function.reward_kwargs.polar_model_path=${POLAR_MODEL_PATH} \
    +custom_reward_function.reward_kwargs.polar_sigmoid_bias=${POLAR_SIGMOID_BIAS} \
    +custom_reward_function.reward_kwargs.polar_sigmoid_t=${POLAR_SIGMOID_T} \
    reward_model.use_reward_loop=False \
    trainer.critic_warmup=0 \
    trainer.val_before_train=False \
    trainer.logger=${TRAINER_LOGGER} \
    trainer.rollout_data_dir=${rollout_data_dir} \
    +trainer.caption_rollout_data_dir=${caption_rollout_data_dir} \
    trainer.validation_data_dir=${validation_data_dir} \
    trainer.default_local_dir=${default_local_dir} \
    trainer.project_name=${project_name} \
    trainer.experiment_name=${experiment_name} \
    trainer.n_gpus_per_node=${N_GPUS} \
    trainer.nnodes=${NNODES} \
    trainer.save_freq=50 \
    trainer.max_actor_ckpt_to_keep=1 \
    trainer.test_freq=-1 \
    trainer.total_epochs=200 $@