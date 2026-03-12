set -x
# Some models are optimized by vllm ascend. While in some case, e.g. rlhf training, 
# the optimized model may not be suitable. In this case, set this value to 0 to disable the optimized model.
unset_proxy
export https_proxy=http://agent.baidu.com:8891
export MASTER_PORT=12121
export WANDB_API_KEY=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

project_name="Verl"
experiment_name=$(basename "$0" .sh)

dataset_base_dir=/root/paddlejob/workspace/env_run/output/rqli/datasets/visionary-r1
dataset_paths=(
    "A-OKVQA/data_processed_wo_instruction_prompt/train.parquet"
    "AI2D/data_processed/train.parquet"
    "ChartQA/data_processed/data_processed_filtered_num/train.parquet"
    "ChartQA/data_processed/data_processed_filtered_open_text/train.parquet"
    "clevr-math/data_processed/train.parquet"
    "DocVQA/data_processed/train*.parquet"
    "GeoQA_plus/data_processed/train.parquet"
    "IconQA/data_processed/data_processed_filtered_mc/train.parquet"
    "IconQA/data_processed/data_processed_filtered_num/train.parquet"
    "IconQA/data_processed/data_processed_filtered_open_text/train.parquet"
    "Robut_sqa/data_processed/data_processed_filtered_num/train.parquet"
    "Robut_sqa/data_processed/data_processed_filtered_open_text/train.parquet"
    "ScienceQA/data_processed/train.parquet"
    "TabMWP/data_processed/data_processed_filtered_num/train.parquet"
    "TabMWP/data_processed/data_processed_filtered_open_text/train.parquet"
    "TextVQA/data_processed/data_processed_filtered_num/train.parquet"
    "TextVQA/data_processed/data_processed_filtered_open_text/train.parquet"
)

train_files="["
for p in "${dataset_paths[@]}"; do
    train_files+="'${dataset_base_dir}/${p}',"
done
train_files="${train_files%,}]"


rollout_data_dir=${RQHOME}/logs/${project_name}/${experiment_name}/rollout_examples
caption_rollout_data_dir=${RQHOME}/logs/${project_name}/${experiment_name}/caption_rollout_examples
validation_data_dir=${RQHOME}/logs/${project_name}/${experiment_name}/validation_examples
default_local_dir=${RQHOME}/logs/${project_name}/${experiment_name}/checkpoints
# actor_rollout_ref_model_path=${RQHOME}/models/Qwen3-VL/Qwen3-VL-4B-Instruct
actor_rollout_ref_model_path=${RQHOME}/models/Qwen2.5-VL/Qwen2.5-VL-3B-Instruct
custom_reward_fn_path=${RQHOME}/repos/verl/verl/utils/reward_score/two_rollout_reward.py

TRAIN_BS=128
MINI_TRAIN_BS=32
TP_SIZE=1
NNODES=2
N_GPUS=8
ROLLOUT_N=8

MAX_PROMPT_LENGTH=18000
MAX_RESPONSE_LENGTH=4096
#for vllm inference
MAX_NUM_SEQS=2
MAX_NUM_BATCHED_TOKENS=57600

# 这个val files没有用，只是占个位，在训练中不会执行任何test
val_files=${RQHOME}/datasets/geo3k/data_processed_wo_instruction_prompt/test.parquet
# actor_rollout_ref.rollout.max_num_seqs=${MAX_NUM_SEQS} \
# actor_rollout_ref.rollout.max_num_batched_tokens=${MAX_NUM_BATCHED_TOKENS} \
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
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.use_torch_compile=False \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${TP_SIZE} \
    actor_rollout_ref.rollout.name=vllm \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.disable_mm_preprocessor_cache=True \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.n=${ROLLOUT_N} \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    custom_reward_function.path=${custom_reward_fn_path} \
    custom_reward_function.name=compute_score \
    reward_model.use_reward_loop=False \
    trainer.critic_warmup=0 \
    trainer.val_before_train=False \
    trainer.logger="['console','wandb']" \
    trainer.rollout_data_dir=${rollout_data_dir} \
    +trainer.caption_rollout_data_dir=${caption_rollout_data_dir} \
    trainer.validation_data_dir=${validation_data_dir} \
    trainer.default_local_dir=${default_local_dir} \
    trainer.project_name=${project_name} \
    trainer.experiment_name=${experiment_name} \
    trainer.n_gpus_per_node=${N_GPUS} \
    trainer.nnodes=${NNODES} \
    trainer.save_freq=20 \
    trainer.test_freq=-1 \
    trainer.total_epochs=200 $@