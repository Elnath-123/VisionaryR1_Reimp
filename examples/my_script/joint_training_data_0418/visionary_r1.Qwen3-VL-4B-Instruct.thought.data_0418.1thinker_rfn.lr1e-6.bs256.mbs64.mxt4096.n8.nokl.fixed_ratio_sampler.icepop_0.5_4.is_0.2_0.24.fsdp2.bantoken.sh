# set -x
# Some models are optimized by vllm ascend. While in some case, e.g. rlhf training, 
# the optimized model may not be suitable. In this case, set this value to 0 to disable the optimized model.
export http_proxy="http://agent.baidu.com:8891"
export https_proxy="http://agent.baidu.com:8891"
export no_proxy="baidu.com,baidubce.com,localhost,127.0.0.1,bj.bcebos.com,gz.bcebos.com"

export MASTER_PORT=12121
export WANDB_API_KEY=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
# 
# export CUDA_LAUNCH_BLOCKING=1    # 强制 CUDA 同步执行，报错位置 = 真实出错位置
# export TORCH_USE_CUDA_DSA=1      # PyTorch 2.0+ 增强版 device-side assert，给出更详细的错误信息

# train_files=${dataset_base_dir}/visionary_r1_filtered_easy_samples_qwen3vl4binstruct.parquet

dataset_base_dir=/root/paddlejob/workspace/env_run/output/rqli/datasets/filtered_easy_data_visionary_r1_with_unique_id_0418

# 每行格式: "data_source权重 parquet路径"
# 权重可以是任意正数，sampler会自动归一化；想要均匀分布就都写1
# data_source 名必须与 parquet 中 data_source 列的值完全一致
dataset_entries=(
    # 文档理解 (23 batches, 9.0%)
    "DocVQA              0.0234   DocVQA_data_processed_train_filtered/part_*.parquet"
    "MMRenderedText      0.0195   MMRenderedText_data_processed_train_filtered/part_*.parquet"
    "TextOCR             0.0469   TextOCR_data_processed_train_filtered.parquet"
    # 图表问答 (35 batches, 13.7%)
    "AI2D                0.0195   AI2D_data_processed_train_filtered.parquet"
    "ChartQA_num         0.0312   ChartQA_data_processed_data_processed_filtered_num_train_filtered.parquet"
    "ChartQA_open_text   0.0195   ChartQA_data_processed_data_processed_filtered_open_text_train_filtered.parquet"
    "Robut_sqa_num       0.0195   Robut_sqa_data_processed_data_processed_filtered_num_train_filtered.parquet"
    "Robut_sqa_open_text 0.0469   Robut_sqa_data_processed_data_processed_filtered_open_text_train_filtered.parquet"
    # 数学/科学问答 (90 batches, 35.2%)
    "clevr-math          0.0312   clevr-math_data_processed_train_filtered.parquet"
    "GeoQA_plus          0.0234   GeoQA_plus_data_processed_train_filtered.parquet"
    "ScienceQA           0.0195   ScienceQA_data_processed_train_filtered.parquet"
    "TabMWP_num          0.0234   TabMWP_data_processed_data_processed_filtered_num_train_filtered.parquet"
    "TabMWP_open_text    0.0273   TabMWP_data_processed_data_processed_filtered_open_text_train_filtered.parquet"
    "mmk12               0.0352   MMK12_data_processed_train_filtered.parquet"
    "wemath_standard     0.0312   Wemath_standard_data_processed_train_filtered.parquet"
    "wemath_pro          0.0312   Wemath_pro_data_processed_train_filtered.parquet"
    "ArxivQA             0.1289   ArxivQA_data_processed_train_filtered/part_*.parquet"
    # 通用视觉问答 (35 batches, 13.7%)
    "A-OKVQA             0.0195   A-OKVQA_data_processed_wo_instruction_prompt_train_filtered.parquet"
    "TextVQA_num         0.0195   TextVQA_data_processed_data_processed_filtered_num_train_filtered.parquet"
    "TextVQA_open_text   0.0391   TextVQA_data_processed_data_processed_filtered_open_text_train_filtered.parquet"
    "MapQA               0.0586   MapQA_data_processed_train_filtered/part_*.parquet"
    # 图形推理 (29 batches, 11.3%)
    "IconQA_mc           0.0195   IconQA_data_processed_data_processed_filtered_mc_train_filtered.parquet"
    "IconQA_num          0.0273   IconQA_data_processed_data_processed_filtered_num_train_filtered.parquet"
    "RAVEN               0.0664   RAVEN_data_processed_train_filtered/part_*.parquet"
    # 空间计算 (44 batches, 17.2%)
    "VSR                 0.0195   VSR_data_processed_train_filtered.parquet"
    "FSC-147             0.0195   FSC-147_data_processed_train_filtered.parquet"
    "Spatial-SSRL_mc     0.0664   Spatial-SSRL_data_processed_data_processed_mc_train_filtered/part_*.parquet"
    "Spatial-SSRL_order  0.0664   Spatial-SSRL_data_processed_data_processed_order_train_filtered/part_*.parquet"
)

# 自动生成 train_files 和 ratios_str
train_files="["
ratios_str="{"
for entry in "${dataset_entries[@]}"; do
    read -r src weight path <<< "${entry}"
    train_files+="'${dataset_base_dir}/${path}',"
    ratios_str+="${src}:${weight},"
done
train_files="${train_files%,}]"
ratios_str="${ratios_str%,}}"
echo "ratios_str=${ratios_str}"
project_name="Verl"
experiment_name=$(basename "$0" .sh)
sub_projbect_name="Joint_training"

rollout_data_dir=${RQHOME}/logs/${project_name}/${sub_projbect_name}/${experiment_name}/rollout_examples
caption_rollout_data_dir=${RQHOME}/logs/${project_name}/${sub_projbect_name}/${experiment_name}/caption_rollout_examples
validation_data_dir=${RQHOME}/logs/${project_name}/${sub_projbect_name}/${experiment_name}/validation_examples
default_local_dir=${RQHOME}/logs/${project_name}/${sub_projbect_name}/${experiment_name}/checkpoints
actor_rollout_ref_model_path=${RQHOME}/models/Qwen3-VL/Qwen3-VL-4B-Instruct

custom_reward_fn_path=${RQHOME}/repos/verl/verl/utils/reward_score/two_rollout_reward.py
fixed_ratio_sampler_path=${RQHOME}/repos/verl/verl/utils/dataset/fixed_ratio_sampler.py


TRAIN_BS=256
MINI_TRAIN_BS=64
TP_SIZE=1
NNODES=4
N_GPUS=8
ROLLOUT_N=8

USE_KL_LOSS=False

ROLLOUT_IS=icepop
ICE_POP_CLIP_LOW=0.5
ICE_POP_CLIP_HIGH=4

IS_CLIP_LOW=0.2
IS_CLIP_HIGH=0.24

FSDP_BACKEND=fsdp2

MAX_PROMPT_LENGTH=10000
MAX_RESPONSE_LENGTH=4096
#for vllm inference
MAX_NUM_SEQS=16
MAX_NUM_BATCHED_TOKENS=57600

ACTOR_MAX_TOKEN_PER_GPU=28672
ROLLOUT_LOG_PROB_MAX_TOKEN_PER_GPU=28672


ACTOR_USE_DYNAMIC_BSZ=True
ROLLOUT_USE_DYNAMIC_BSZ=True

# 这个val files没有用，只是占个位，在训练中不会执行任何test
val_files=${RQHOME}/datasets/filtered_easy_data_visionary_r1_with_unique_id_0418/ScienceQA_data_processed_train_filtered.parquet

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
    data.dataloader_num_workers=0 \
    data.sampler.class_path="file://${fixed_ratio_sampler_path}" \
    data.sampler.class_name=FixedRatioSampler \
    "+data.sampler.ratios=${ratios_str}" \
    actor_rollout_ref.model.path=${actor_rollout_ref_model_path}\
    actor_rollout_ref.actor.fsdp_config.fsdp_size=8 \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.use_dynamic_bsz=${ACTOR_USE_DYNAMIC_BSZ} \
    actor_rollout_ref.actor.ppo_mini_batch_size=${MINI_TRAIN_BS} \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${ACTOR_MAX_TOKEN_PER_GPU} \
    actor_rollout_ref.actor.use_kl_loss=${USE_KL_LOSS} \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.use_torch_compile=True \
    actor_rollout_ref.actor.clip_ratio_low=${IS_CLIP_LOW} \
    actor_rollout_ref.actor.clip_ratio_high=${IS_CLIP_HIGH} \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.actor.strategy=${FSDP_BACKEND} \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${ROLLOUT_USE_DYNAMIC_BSZ} \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${ROLLOUT_LOG_PROB_MAX_TOKEN_PER_GPU} \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${TP_SIZE} \
    actor_rollout_ref.rollout.name=vllm \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.disable_mm_preprocessor_cache=True \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.75 \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.n=${ROLLOUT_N} \
    actor_rollout_ref.rollout.max_num_seqs=${MAX_NUM_SEQS} \
    actor_rollout_ref.rollout.max_num_batched_tokens=${MAX_NUM_BATCHED_TOKENS} \
    actor_rollout_ref.rollout.max_model_len=$(($MAX_PROMPT_LENGTH + $MAX_RESPONSE_LENGTH)) \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.actor.ban_token_ids=[151655,151656] \
    actor_rollout_ref.ref.ban_token_ids=[151655,151656] \
    algorithm.use_kl_in_reward=False \
    algorithm.rollout_correction.rollout_is=${ROLLOUT_IS} \
    algorithm.rollout_correction.rollout_is_threshold=${ICE_POP_CLIP_HIGH} \
    algorithm.rollout_correction.rollout_is_threshold_lower=${ICE_POP_CLIP_LOW} \
    algorithm.rollout_correction.rollout_is_batch_normalize=False \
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
    trainer.save_freq=40 \
    trainer.test_freq=-1 \
    trainer.total_epochs=1 \
    trainer.total_training_steps=8000 \
    "+ray_kwargs.ray_init.runtime_env.env_vars.CUDA_LAUNCH_BLOCKING='1'" \
    "+ray_kwargs.ray_init.runtime_env.env_vars.TORCH_USE_CUDA_DSA='1'" \
    $@
