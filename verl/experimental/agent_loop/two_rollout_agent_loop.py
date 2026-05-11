# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
"""Two-rollout agent loop.

First rollout: the model generates a response with <info>/<thought>/<answer> tags.
Second rollout (caption): a text-only pass that answers a question derived from <info>.

Both accuracy reward (first rollout) and caption reward (second rollout) are computed
inside the agent loop via RewardLoopWorker, so that the combined rm_score is ready by
the time generate_sequences() returns to ray_trainer — no need for a separate second_gen
block in the trainer.

Usage: set
    actor_rollout_ref.rollout.agent.default_agent_loop=two_rollout_agent
    reward_model.use_reward_loop=True
in the training script.
"""
import base64
import io
import logging
import os
import re
from typing import Any
from uuid import uuid4

import yaml

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput, register

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

# Reuse the same prompt constants as ray_trainer so behaviour is identical.
# These are defined in ray_trainer.py; we import them here to avoid duplication.
from verl.trainer.ppo.ray_trainer import SECOND_ROLLOUT_SYSTEM_PROMPT
from verl.trainer.ppo.type_prompt_template import TYPE_TEMPLATE_SECOND_ROLLOUT
from verl.utils.reward_score.two_rollout_reward import extract_tag_content as _extract_tag_content


@register("two_rollout_agent")
class TwoRolloutAgentLoop(AgentLoopBase):
    """Agent loop that performs two vLLM generations per sample.

    1. First generation  – multimodal, identical to SingleTurnAgentLoop.
    2. Second generation – text-only caption rollout built from <info> content.

    The caption_response is injected into extra_info before _compute_score() is
    called, so NaiveRewardManager.run_single() → compute_score() receives both
    the first-rollout response and caption_response and can compute the combined
    accuracy + caption reward in one shot.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.prompt_length = self.config.actor_rollout_ref.rollout.prompt_length
        self.response_length = self.config.actor_rollout_ref.rollout.response_length

        # Load second_rollout_system_prompt from YAML config if available
        self.second_rollout_system_prompt = SECOND_ROLLOUT_SYSTEM_PROMPT
        prompt_cfg_file = self.config.algorithm.get("prompt_config_file", None)
        if prompt_cfg_file and os.path.exists(prompt_cfg_file):
            with open(prompt_cfg_file, "r") as f:
                prompt_cfg = yaml.safe_load(f)
            if "second_rollout_system_prompt" in prompt_cfg:
                self.second_rollout_system_prompt = prompt_cfg["second_rollout_system_prompt"]
                logger.info(f"Loaded second_rollout_system_prompt from {prompt_cfg_file}")

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _build_caption_messages(self, caption: str, extra_info: dict, kwargs: dict) -> list[dict]:
        """Build the second-rollout (caption) message list.

        Mirrors the logic in RayPPOTrainer._build_second_rollout_batch() so that
        the prompt format is identical regardless of whether use_reward_loop is on.
        """
        problem_type = extra_info.get("problem_type", "")
        question_raw = extra_info.get("question", "")
        # Strip <image> tokens – second rollout is text-only
        question = re.sub(r"<image>\s*", "", question_raw).strip()

        # For multiple choice: append the options block from the original raw_prompt
        if problem_type == "multiple choice":
            orig_raw_prompt = kwargs.get("raw_prompt", [])
            user_content = next(
                (msg["content"] for msg in orig_raw_prompt if msg.get("role") == "user"), ""
            )
            if isinstance(user_content, list):
                text_parts = [item["text"] for item in user_content if item.get("type") == "text"]
                text_for_search = " ".join(text_parts)
            else:
                text_for_search = user_content
            options_match = re.search(r"(Options:\n(?:[A-Z]\.\s*.+\n?)+)", text_for_search)
            if options_match:
                question = question + "\n" + options_match.group(1).rstrip("\n")

        tail = TYPE_TEMPLATE_SECOND_ROLLOUT.get(problem_type, "")
        return [
            {"role": "system", "content": self.second_rollout_system_prompt},
            {"role": "user", "content": f"Input Format:\nText:{caption}\nQuestion:{question}\n{tail}"},
        ]

    # ------------------------------------------------------------------
    # main entry point
    # ------------------------------------------------------------------

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        messages = list(kwargs["raw_prompt"])

        # ---- First rollout (multimodal, same as SingleTurnAgentLoop) ----
        multi_modal_data = await self.process_vision_info(messages)
        images = multi_modal_data.get("images")
        videos = multi_modal_data.get("videos")

        prompt_ids = await self.apply_chat_template(messages, images=images, videos=videos)

        first_out = await self.server_manager.generate(
            request_id=uuid4().hex,
            prompt_ids=prompt_ids,
            sampling_params=sampling_params,
            image_data=images,
            video_data=videos,
        )

        response_ids = first_out.token_ids[: self.response_length]
        response_mask = [1] * len(response_ids)
        response_logprobs = (
            first_out.log_probs[: self.response_length] if first_out.log_probs else None
        )
        routed_experts = (
            first_out.routed_experts[: len(prompt_ids) + self.response_length]
            if first_out.routed_experts is not None
            else None
        )

        # ---- Extract <info> caption from first-rollout response ----
        response_text = self.tokenizer.decode(response_ids, skip_special_tokens=True)
        caption = _extract_tag_content(response_text, "info")

        # ---- Prepare extra_info with caption_response (default empty) ----
        # IMPORTANT: _compute_score() receives kwargs by reference — the same kwargs dict
        # that this run() method gets.  We must modify the extra_info dict IN-PLACE so
        # that _compute_score() → NaiveRewardManager.run_single() sees caption_response.
        # (Unlike the trainer-side second_gen, here each sample gets its own independent
        # kwargs, so DataProto.repeat()-aliasing is not a concern.)
        extra_info: dict = kwargs.get("extra_info") or {}
        if not isinstance(extra_info, dict):
            extra_info = {}
            kwargs["extra_info"] = extra_info
        extra_info["caption_response"] = ""

        # ---- Encode image to base64 for reward judge (relevance judge) ----
        extra_info["image_base64"] = ""
        if images:
            try:
                img = images[0]
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=85)
                extra_info["image_base64"] = base64.b64encode(buf.getvalue()).decode("utf-8")
            except Exception as e:
                logger.warning(f"Failed to encode image to base64: {e}")

        # Initialise log fields for all samples (including those without a valid caption)
        caption_input_for_log = ""
        caption_output_for_log = ""

        # ---- Second rollout (text-only caption generation) ----
        if caption.strip():
            second_messages = self._build_caption_messages(caption, extra_info, kwargs)

            # Text-only: no images / videos
            second_prompt_ids = await self.apply_chat_template(second_messages)

            second_out = await self.server_manager.generate(
                request_id=uuid4().hex,
                prompt_ids=second_prompt_ids,
                sampling_params=sampling_params,
                image_data=None,
                video_data=None,
            )

            caption_response = self.tokenizer.decode(
                second_out.token_ids[: self.response_length], skip_special_tokens=True
            )
            extra_info["caption_response"] = caption_response

            caption_input_for_log = self.tokenizer.decode(
                second_prompt_ids, skip_special_tokens=True
            )
            caption_output_for_log = caption_response

        # ---- Build AgentLoopOutput ----
        # caption_input_for_log / caption_output_for_log are stored in extra_fields so
        # _postprocess() collects them into non_tensor_batch, making them available to
        # _log_caption_rollout_data() in ray_trainer without any additional changes.
        output = AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=response_ids,
            response_mask=response_mask,
            response_logprobs=response_logprobs,
            routed_experts=routed_experts,
            multi_modal_data=multi_modal_data,
            num_turns=2,
            metrics={},
            extra_fields={
                "caption_input_for_log": caption_input_for_log,
                "caption_output_for_log": caption_output_for_log,
            },
        )
        return output
