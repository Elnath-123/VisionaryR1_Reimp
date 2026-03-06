set -x
# Some models are optimized by vllm ascend. While in some case, e.g. rlhf training, 
# the optimized model may not be suitable. In this case, set this value to 0 to disable the optimized model.
project_name="Verl"
experiment_name="VisionaryR1-reimp"


export MASTER_PORT=12121
export WANDB_API_KEY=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
TRAIN_BS=128
MINI_TRAIN_BS=32
TP_SIZE=2
NNODES=1
N_GPUS=8
ROLLOUT_N=4

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=/root/paddlejob/workspace/env_run/output/rqli/datasets/geo3k/data_processed/train.parquet \
    data.val_files=/root/paddlejob/workspace/env_run/output/rqli/datasets/geo3k/data_processed/test.parquet \
    data.train_batch_size=${TRAIN_BS} \
    data.max_prompt_length=16384 \
    data.max_response_length=2048 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.image_key=images \
    actor_rollout_ref.model.path=/root/paddlejob/workspace/env_run/output/rqli/models/Qwen2.5-VL-3B-Instruct \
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
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.n=${ROLLOUT_N} \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    custom_reward_function.path=/root/paddlejob/workspace/env_run/output/rqli/repos/verl/verl/utils/reward_score/two_rollout_reward.py \
    trainer.critic_warmup=0 \
    trainer.val_before_train=False \
    trainer.logger="['console','wandb']" \
    trainer.project_name='Verl' \
    trainer.experiment_name='VisionaryR1-reimp' \
    trainer.n_gpus_per_node=${N_GPUS} \
    trainer.nnodes=${NNODES} \
    trainer.save_freq=50 \
    trainer.test_freq=-1 \
    trainer.total_epochs=15 $@