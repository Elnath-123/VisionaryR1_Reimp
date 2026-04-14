model_path=/root/paddlejob/workspace/env_run/output/rqli/models/Verl_training_model/pure_grpo.Qwen3-VL-4B-Instruct.thought.filter_easy_data_all.1thinker_rfn.lr1e-6.bs256.mbs64.mxt4096.n8.nokl.fix_ratio_sampler.icepop_0.5_4/step240
python -m verl.model_merger merge \
    --backend fsdp \
    --local_dir ${model_path}/actor \
    --target_dir ${model_path}/merged_hf_model