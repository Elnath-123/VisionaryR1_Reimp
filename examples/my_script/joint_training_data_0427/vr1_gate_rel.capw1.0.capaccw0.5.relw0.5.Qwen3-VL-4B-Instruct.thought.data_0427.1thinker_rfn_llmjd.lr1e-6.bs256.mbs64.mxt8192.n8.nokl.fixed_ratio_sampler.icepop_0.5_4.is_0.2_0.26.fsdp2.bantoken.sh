# set -x
# Some models are optimized by vllm ascend. While in some case, e.g. rlhf training, 
# the optimized model may not be suitable. In this case, set this value to 0 to disable the optimized model.
export http_proxy="http://agent.baidu.com:8891"
export https_proxy="http://agent.baidu.com:8891"
export no_proxy="baidu.com,baidubce.com,localhost,127.0.0.1,bj.bcebos.com,gz.bcebos.com,10.0.0.0/8,10.52.106.152"

export MASTER_PORT=12121
export WANDB_API_KEY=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

OPENAI_API_KEY="EMPTY"
ACC_JUDGE_BASE_URL="http://10.52.106.152:8000/v1"
ACC_JUDGE_MODEL_NAME="Qwen3.5-27B"
CAPTION_JUDGE_BASE_URL="http://10.52.106.152:8001/v1"
CAPTION_JUDGE_MODEL_NAME="Qwen3-VL-32B-Instruct"
USE_LLM_JUDGE=True

# train_files=${dataset_base_dir}/visionary_r1_filtered_easy_samples_qwen3vl4binstruct.parquet

dataset_base_dir=/root/paddlejob/workspace/env_run/output/rqli/datasets/filtered_easy_data_visionary_r1_with_unique_id_0427

# 每行格式: "data_source权重 parquet路径"
# 权重可以是任意正数，sampler会自动归一化；想要均匀分布就都写1
# data_source 名必须与 parquet 中 data_source 列的值完全一致
dataset_entries=(
    # 文档理解 (16 batches, 6.25%)
    "TextOCR             0.0313   TextOCR.parquet"
    "DocVQA              0.0195   DocVQA/part_*.parquet"
    "MMRenderedText      0.0117   MMRenderedText/part_*.parquet"
    # 图表问答 (17 batches, 6.64%)
    "ChartQA_num         0.0234   ChartQA_num.parquet"
    "AI2D                0.0117   AI2D.parquet"
    "Robut_sqa_open_text 0.0234 Robut_sqa_open_text.parquet"
    "Robut_sqa_num  0.0078   Robut_sqa_num.parquet"
    "ChartQA_open_text 0.0078 ChartQA_open_text.parquet"
    # 通用视觉问答 (45 batches, 17.58%)
    "FineVision-visualwebinstruct(filtered) 0.0703 FineVision-visualwebinstructfiltered.parquet"
    "LLaVA-CoT           0.0313   LLaVA-CoT/part_*.parquet"
    "FineVision-tqa      0.0078   FineVision-tqa.parquet"
    "MapQA               0.0117   MapQA/part_*.parquet"
    "A-OKVQA             0.0195   A-OKVQA.parquet"
    "TextVQA_open_text   0.0352   TextVQA_open_text.parquet"
    "TextVQA_num         0.0078   TextVQA_num.parquet"
    # 图形推理 (12 batches, 4.69%)
    "RAVEN               0.0234   RAVEN/part_*.parquet"
    "IconQA_num     0.0117   IconQA_num.parquet"
    "IconQA_mc      0.0117   IconQA_mc.parquet"
    # 空间计算 (30 batches, 11.72%)
    "Spatial-SSRL_mc     0.0195   Spatial-SSRL_mc/part_*.parquet"
    "Spatial-SSRL_order  0.0313   Spatial-SSRL_order/part_*.parquet"
    "FSC-147            0.0156 FSC-147.parquet"
    "VSR                0.0117 VSR.parquet"
    # 空间计算/逻辑推理 (16 batches, 6.25%)
    "GameQA-140K         0.0391   GameQA-140K.parquet"
    "VisualSphinx       0.0117   VisualSphinx.parquet"
    "PuzzleQA            0.0117   PuzzleQA.parquet"
    # 数学/科学问答 (104 batches, 40.63%)
    "MMR1                0.1133   MMR1/part_*.parquet"
    "BMMR                0.0586   BMMR/part_*.parquet"
    "Euclid30K           0.0313   Euclid30K.parquet"
    "ViRL39K             0.0352   ViRL39K.parquet"
    "WaltonColdStart     0.0391   WaltonColdStart.parquet"
    "FineVision-geo170k(qa) 0.0273  FineVision-geo170kqa.parquet"
    "FineVision-geometry3k(mathv360k) 0.0273 FineVision-geometry3kmathv360k.parquet"
    "Zebra-CoT-Physics   0.0078   Zebra-CoT-Physics.parquet"
    "mmopenr1-8k         0.0078   mmopenr1-8k.parquet"
    "WeMath2-SFT         0.0078   WeMath2-SFT.parquet"
    "ArxivQA            0.0273 ArxivQA/part_*.parquet"
    "mmk12              0.0273 MMK12.parquet"
    "clevr-math         0.0078 clevr-math.parquet"
    "wemath_standard     0.0195 Wemath_standard.parquet"
    "wemath_pro          0.0195 Wemath_pro.parquet"
    "TabMWP_open_text   0.0117 TabMWP_open_text.parquet"
    "TabMWP_num         0.0078 TabMWP_num.parquet"
    "GeoQA_plus         0.0078 GeoQA.parquet"
    "ScienceQA          0.0078 ScienceQA.parquet"
)

# 自动生成 train_files 和 ratios_str
train_files="["
ratios_str="{"
for entry in "${dataset_entries[@]}"; do
    read -r src weight path <<< "${entry}"
    train_files+="'${dataset_base_dir}/${path}',"
    # 对括号做转义，避免 Hydra override 语法将其解析为函数调用
    escaped_src=$(printf '%s' "$src" | sed 's/(/\\(/g; s/)/\\)/g')
    ratios_str+="${escaped_src}:${weight},"
done
train_files="${train_files%,}]"
ratios_str="${ratios_str%,}}"
echo "ratios_str=${ratios_str}"
project_name="Verl"
experiment_name=$(basename "$0" .sh)
sub_projbect_name="Joint_training"

rollout_data_dir=${RQHOME}/logs/${project_name}/${sub_projbect_name}/${experiment_name}/rollout_examples
caption_rollout_data_dir=${RQHOME}/logs/${project_name}/${sub_projbect_name}/${experiment_name}/caption_rollout_examples
judge_log_dir=${RQHOME}/logs/${project_name}/${sub_projbect_name}/${experiment_name}/judge_logs
validation_data_dir=${RQHOME}/logs/${project_name}/${sub_projbect_name}/${experiment_name}/validation_examples
default_local_dir=${RQHOME}/logs/${project_name}/${sub_projbect_name}/${experiment_name}/checkpoints
actor_rollout_ref_model_path=${RQHOME}/models/Qwen3-VL/Qwen3-VL-4B-Instruct

custom_reward_fn_path=${RQHOME}/repos/verl/verl/utils/reward_score/two_rollout_reward_gate_rel.py
fixed_ratio_sampler_path=${RQHOME}/repos/verl/verl/utils/dataset/fixed_ratio_sampler.py
prompt_config_file=${RQHOME}/repos/verl/examples/my_script/joint_training_data_0427/prompts/gate_rel_improve.yaml


TRAIN_BS=256
MINI_TRAIN_BS=64
TP_SIZE=1
NNODES=2
N_GPUS=8
ROLLOUT_N=8

USE_KL_LOSS=False

ROLLOUT_IS=icepop
ICE_POP_CLIP_LOW=0.5
ICE_POP_CLIP_HIGH=4

IS_CLIP_LOW=0.2
IS_CLIP_HIGH=0.26

FSDP_BACKEND=fsdp2

MAX_PROMPT_LENGTH=10000
MAX_RESPONSE_LENGTH=8192
#for vllm inference
MAX_NUM_SEQS=32
MAX_NUM_BATCHED_TOKENS=57600

ACTOR_MAX_TOKEN_PER_GPU=28672
ROLLOUT_LOG_PROB_MAX_TOKEN_PER_GPU=28672


ACTOR_USE_DYNAMIC_BSZ=True
ROLLOUT_USE_DYNAMIC_BSZ=True

# 这个val files没有用，只是占个位，在训练中不会执行任何test
val_files=${RQHOME}/datasets/filtered_easy_data_visionary_r1_with_unique_id_0427/ScienceQA.parquet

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
    actor_rollout_ref.rollout.gpu_memory_utilization=0.85 \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.n=${ROLLOUT_N} \
    actor_rollout_ref.rollout.max_num_seqs=${MAX_NUM_SEQS} \
    actor_rollout_ref.rollout.max_num_batched_tokens=${MAX_NUM_BATCHED_TOKENS} \
    actor_rollout_ref.rollout.max_model_len=$(($MAX_PROMPT_LENGTH + $MAX_RESPONSE_LENGTH)) \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.rollout.agent.default_agent_loop=two_rollout_agent \
    +actor_rollout_ref.actor.ban_token_ids=[151655,151656] \
    +actor_rollout_ref.ref.ban_token_ids=[151655,151656] \
    algorithm.use_kl_in_reward=False \
    algorithm.rollout_correction.rollout_is=${ROLLOUT_IS} \
    algorithm.rollout_correction.rollout_is_threshold=${ICE_POP_CLIP_HIGH} \
    algorithm.rollout_correction.rollout_is_threshold_lower=${ICE_POP_CLIP_LOW} \
    algorithm.rollout_correction.rollout_is_batch_normalize=False \
    custom_reward_function.path=${custom_reward_fn_path} \
    custom_reward_function.name=compute_score \
    +custom_reward_function.reward_kwargs.caption_weight=1.0 \
    +custom_reward_function.reward_kwargs.caption_relevance_weight=0.5 \
    +custom_reward_function.reward_kwargs.caption_accuracy_weight=0.5 \
    +custom_reward_function.reward_kwargs.prompt_config_file=${prompt_config_file} \
    +custom_reward_function.reward_kwargs.acc_judge_base_url=${ACC_JUDGE_BASE_URL} \
    +custom_reward_function.reward_kwargs.acc_judge_model_name=${ACC_JUDGE_MODEL_NAME} \
    +custom_reward_function.reward_kwargs.caption_judge_base_url=${CAPTION_JUDGE_BASE_URL} \
    +custom_reward_function.reward_kwargs.caption_judge_model_name=${CAPTION_JUDGE_MODEL_NAME} \
    +custom_reward_function.reward_kwargs.openai_api_key=${OPENAI_API_KEY} \
    +custom_reward_function.reward_kwargs.use_llm_judge=${USE_LLM_JUDGE} \
    +algorithm.prompt_config_file=${prompt_config_file} \
    reward_model.use_reward_loop=True \
    trainer.critic_warmup=0 \
    trainer.val_before_train=False \
    trainer.logger="['console','wandb']" \
    trainer.rollout_data_dir=${rollout_data_dir} \
    +trainer.caption_rollout_data_dir=${caption_rollout_data_dir} \
    +trainer.judge_log_dir=${judge_log_dir} \
    trainer.validation_data_dir=${validation_data_dir} \
    trainer.default_local_dir=${default_local_dir} \
    trainer.project_name=${project_name} \
    trainer.experiment_name=${experiment_name} \
    trainer.n_gpus_per_node=${N_GPUS} \
    trainer.nnodes=${NNODES} \
    trainer.save_freq=40 \
    trainer.test_freq=-1 \
    trainer.total_epochs=1 \
    trainer.total_training_steps=8000 $@