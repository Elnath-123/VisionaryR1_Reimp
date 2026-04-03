python -m verl.model_merger merge \
    --backend fsdp \
    --local_dir /root/paddlejob/workspace/env_run/output/rqli/logs/Verl/Joint_training/visionary_r1.Qwen3-VL-4B-Instruct-lightSFT.ep1.filter_easy_data_all.1thinker_rfn.lr1e-6.bs128.mbs32.mxt4096.n8.kl1e-2/checkpoints/global_step_200/actor \
    --target_dir /root/paddlejob/workspace/env_run/output/rqli/logs/Verl/Joint_training/visionary_r1.Qwen3-VL-4B-Instruct-lightSFT.ep1.filter_easy_data_all.1thinker_rfn.lr1e-6.bs128.mbs32.mxt4096.n8.kl1e-2/checkpoints/global_step_200/merged_hf_model