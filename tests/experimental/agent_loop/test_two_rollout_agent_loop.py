"""Unit tests for TwoRolloutAgentLoop.

Tests cover:
1. Registration: @register("two_rollout_agent") works, class importable
2. _build_caption_messages: correct prompt construction for all problem types
3. run(): caption_response injected into extra_info, extra_fields set for logging
4. run(): samples without <info> get caption_response="" and empty log fields
5. ray_trainer second_gen guard: the if-block is syntactically correct and skipped
   when use_reward_loop=True

All tests run without GPU/Ray/vLLM by mocking heavy dependencies.
"""
import asyncio
import re
import sys
import types
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _make_minimal_config():
    """Build a minimal OmegaConf DictConfig that satisfies TwoRolloutAgentLoop.__init__."""
    from omegaconf import OmegaConf

    cfg = OmegaConf.create({
        "actor_rollout_ref": {
            "rollout": {
                "prompt_length": 1024,
                "response_length": 512,
                "agent": {
                    "default_agent_loop": "two_rollout_agent",
                },
            },
            "model": {
                "custom_chat_template": None,
            },
        },
        "data": {
            "apply_chat_template_kwargs": {},
        },
    })
    return cfg


def _make_loop(extra_config_overrides=None):
    """Instantiate TwoRolloutAgentLoop with all heavy deps mocked."""
    from omegaconf import OmegaConf

    from verl.experimental.agent_loop.agent_loop import DictConfigWrap
    from verl.experimental.agent_loop.two_rollout_agent_loop import TwoRolloutAgentLoop
    from verl.utils.dataset.rl_dataset import RLHFDataset

    config = _make_minimal_config()
    if extra_config_overrides:
        config = OmegaConf.merge(config, OmegaConf.create(extra_config_overrides))

    tokenizer = MagicMock()
    tokenizer.decode = lambda ids, **kw: " ".join(str(i) for i in ids)
    tokenizer.apply_chat_template = MagicMock(return_value=[1, 2, 3, 4])
    tokenizer.chat_template = None

    processor = None  # text-only for most tests
    server_manager = MagicMock()
    dataset_cls = MagicMock(spec=RLHFDataset)
    dataset_config = config.data

    loop = TwoRolloutAgentLoop(
        trainer_config=DictConfigWrap(config=config),
        server_manager=server_manager,
        tokenizer=tokenizer,
        processor=processor,
        dataset_cls=dataset_cls,
        dataset_config=dataset_config,
    )
    return loop


# ---------------------------------------------------------------------------
# Test 1: registration
# ---------------------------------------------------------------------------

class TestRegistration:
    def test_importable(self):
        """TwoRolloutAgentLoop can be imported from the package."""
        from verl.experimental.agent_loop.two_rollout_agent_loop import TwoRolloutAgentLoop
        assert TwoRolloutAgentLoop is not None

    def test_registered_in_init(self):
        """Importing verl.experimental.agent_loop registers 'two_rollout_agent'."""
        from verl.experimental.agent_loop.agent_loop import _agent_loop_registry
        # The import of __init__ triggers the @register decorator
        import verl.experimental.agent_loop  # noqa: F401
        assert "two_rollout_agent" in _agent_loop_registry, (
            f"'two_rollout_agent' not found. Registry: {list(_agent_loop_registry.keys())}"
        )

    def test_register_decorator_target(self):
        """The registered target points to TwoRolloutAgentLoop."""
        from verl.experimental.agent_loop.agent_loop import _agent_loop_registry
        import verl.experimental.agent_loop  # noqa: F401
        entry = _agent_loop_registry["two_rollout_agent"]
        assert "TwoRolloutAgentLoop" in entry["_target_"]


# ---------------------------------------------------------------------------
# Test 2: _build_caption_messages
# ---------------------------------------------------------------------------

class TestBuildCaptionMessages:

    def setup_method(self):
        self.loop = _make_loop()

    def test_non_mc_format(self):
        """Non-MC types: prompt contains caption text and question."""
        caption = "A bar chart with values 10, 20, 30."
        extra_info = {"problem_type": "numerical", "question": "What is the maximum value?"}
        msgs = self.loop._build_caption_messages(caption, extra_info, kwargs={})

        assert msgs[0]["role"] == "system"
        assert msgs[1]["role"] == "user"
        user_content = msgs[1]["content"]
        assert caption in user_content
        assert "maximum value" in user_content

    def test_image_token_stripped(self):
        """<image> tokens are removed from the question in the caption prompt."""
        extra_info = {
            "problem_type": "open-ended",
            "question": "<image> What is shown in the image?",
        }
        msgs = self.loop._build_caption_messages("some caption", extra_info, kwargs={})
        user_content = msgs[1]["content"]
        assert "<image>" not in user_content
        assert "What is shown" in user_content

    def test_multiple_choice_options_appended(self):
        """For multiple choice, options block is extracted from raw_prompt and appended."""
        raw_prompt = [
            {"role": "user", "content": (
                "Look at the image.\n"
                "Options:\nA. cat\nB. dog\nC. bird\n"
                "First provide a caption..."
            )},
        ]
        extra_info = {"problem_type": "multiple choice", "question": "What animal is this?"}
        kwargs = {"raw_prompt": raw_prompt}
        msgs = self.loop._build_caption_messages("a fluffy cat", extra_info, kwargs)
        user_content = msgs[1]["content"]
        assert "Options:" in user_content
        assert "A. cat" in user_content

    def test_multiple_choice_multimodal_raw_prompt(self):
        """MC: raw_prompt user content as list of dicts (multimodal format)."""
        raw_prompt = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": "Options:\nA. yes\nB. no\nSome instruction."},
                ],
            }
        ]
        extra_info = {"problem_type": "multiple choice", "question": "Is this correct?"}
        kwargs = {"raw_prompt": raw_prompt}
        msgs = self.loop._build_caption_messages("a description", extra_info, kwargs)
        user_content = msgs[1]["content"]
        assert "Options:" in user_content
        assert "A. yes" in user_content

    def test_type_template_tail_included(self):
        """The TYPE_TEMPLATE_SECOND_ROLLOUT tail is appended for the problem type."""
        from verl.trainer.ppo.type_prompt_template import TYPE_TEMPLATE_SECOND_ROLLOUT
        for ptype, expected_tail in TYPE_TEMPLATE_SECOND_ROLLOUT.items():
            extra_info = {"problem_type": ptype, "question": "A question."}
            msgs = self.loop._build_caption_messages("caption text", extra_info, kwargs={})
            user_content = msgs[1]["content"]
            # At least the first 20 chars of the tail should appear
            assert expected_tail[:20] in user_content, (
                f"Expected tail for '{ptype}' not found in: {user_content[:200]}"
            )

    def test_unknown_problem_type_no_crash(self):
        """Unknown problem_type falls back to empty tail without crashing."""
        extra_info = {"problem_type": "some_unknown_type", "question": "Q?"}
        msgs = self.loop._build_caption_messages("caption", extra_info, kwargs={})
        assert msgs[1]["role"] == "user"

    def test_system_prompt_content(self):
        """System prompt matches SECOND_ROLLOUT_SYSTEM_PROMPT."""
        from verl.trainer.ppo.ray_trainer import SECOND_ROLLOUT_SYSTEM_PROMPT
        extra_info = {"problem_type": "math", "question": "Solve x+1=2"}
        msgs = self.loop._build_caption_messages("some caption", extra_info, kwargs={})
        assert msgs[0]["content"] == SECOND_ROLLOUT_SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# Test 3: run() — sample WITH valid <info>
# ---------------------------------------------------------------------------

class TestRunWithCaption:

    def _make_token_output(self, text, loop):
        """Mock TokenOutput whose token_ids decode to `text`."""
        # We need token ids that decode to the desired text.
        # Since our mock tokenizer.decode does " ".join(str(i)), we encode as individual chars.
        # Simpler: just use arbitrary ids and patch decode to return text.
        out = MagicMock()
        out.token_ids = list(range(10))  # arbitrary
        out.log_probs = [0.0] * 10
        out.routed_experts = None
        return out

    def test_caption_response_injected(self):
        """When <info> is valid, caption_response is injected into extra_info in-place."""
        loop = _make_loop()

        first_response = "<info>A bar chart</info><thought>reasoning</thought><answer>42</answer>"
        second_response = "42"
        decode_calls = [first_response, second_response]
        call_count = {"n": 0}

        def mock_decode(ids, **kw):
            val = decode_calls[min(call_count["n"], len(decode_calls) - 1)]
            call_count["n"] += 1
            return val

        loop.tokenizer.decode = mock_decode
        loop.tokenizer.apply_chat_template = MagicMock(return_value=[1, 2, 3])

        async def mock_apply_chat_template(messages, images=None, videos=None, **kw):
            return [1, 2, 3]

        async def mock_process_vision_info(messages):
            return {}

        async def mock_generate(**kw):
            out = MagicMock()
            out.token_ids = list(range(5))
            out.log_probs = [0.0] * 5
            out.routed_experts = None
            return out

        loop.apply_chat_template = mock_apply_chat_template
        loop.process_vision_info = mock_process_vision_info
        loop.server_manager.generate = AsyncMock(side_effect=mock_generate)

        extra_info = {"problem_type": "numerical", "question": "What is the max?"}
        kwargs = {
            "raw_prompt": [{"role": "user", "content": "question text"}],
            "extra_info": extra_info,
        }

        asyncio.run(loop.run(sampling_params={"temperature": 0.0}, **kwargs))

        # caption_response is injected in-place into the original extra_info dict
        assert extra_info["caption_response"] == second_response

    def test_generate_called_twice(self):
        """server_manager.generate is called exactly twice: first rollout + caption rollout."""
        loop = _make_loop()

        first_response = "<info>some caption info</info><thought>r</thought><answer>A</answer>"
        decode_calls = [first_response, "A"]
        call_count = {"n": 0}

        def mock_decode(ids, **kw):
            val = decode_calls[min(call_count["n"], len(decode_calls) - 1)]
            call_count["n"] += 1
            return val

        loop.tokenizer.decode = mock_decode

        async def mock_apply_chat_template(messages, images=None, videos=None, **kw):
            return [1, 2, 3]

        async def mock_process_vision_info(messages):
            return {}

        async def mock_generate(**kw):
            out = MagicMock()
            out.token_ids = [1, 2, 3]
            out.log_probs = [0.0] * 3
            out.routed_experts = None
            return out

        loop.apply_chat_template = mock_apply_chat_template
        loop.process_vision_info = mock_process_vision_info
        loop.server_manager.generate = AsyncMock(side_effect=mock_generate)

        kwargs = {
            "raw_prompt": [{"role": "user", "content": "q"}],
            "extra_info": {"problem_type": "numerical", "question": "Q?"},
        }
        asyncio.run(loop.run(sampling_params={}, **kwargs))

        assert loop.server_manager.generate.call_count == 2

    def test_caption_log_fields_set(self):
        """caption_input_for_log and caption_output_for_log are in output.extra_fields."""
        loop = _make_loop()

        first_response = "<info>caption here</info><thought>r</thought><answer>B</answer>"
        # decode is called for: 1) first rollout response, 2) second rollout response
        second_response = "B"
        decode_calls = [first_response, second_response]
        call_count = {"n": 0}

        def mock_decode(ids, **kw):
            val = decode_calls[min(call_count["n"], len(decode_calls) - 1)]
            call_count["n"] += 1
            return val

        loop.tokenizer.decode = mock_decode

        second_prompt_ids = [10, 11, 12]

        async def mock_apply_chat_template(messages, images=None, videos=None, **kw):
            # Return different ids for caption prompt vs first prompt so we can distinguish
            if images is None and videos is None:
                return second_prompt_ids
            return [1, 2, 3]

        async def mock_process_vision_info(messages):
            return {}

        async def mock_generate(**kw):
            out = MagicMock()
            out.token_ids = [1, 2, 3]
            out.log_probs = None
            out.routed_experts = None
            return out

        loop.apply_chat_template = mock_apply_chat_template
        loop.process_vision_info = mock_process_vision_info
        loop.server_manager.generate = AsyncMock(side_effect=mock_generate)

        kwargs = {
            "raw_prompt": [{"role": "user", "content": "q"}],
            "extra_info": {"problem_type": "multiple choice", "question": "Q?"},
        }
        output = asyncio.run(loop.run(sampling_params={}, **kwargs))

        assert "caption_input_for_log" in output.extra_fields
        assert "caption_output_for_log" in output.extra_fields
        assert isinstance(output.extra_fields["caption_input_for_log"], str)
        assert isinstance(output.extra_fields["caption_output_for_log"], str)
        # caption_output_for_log is the decoded second rollout response
        assert output.extra_fields["caption_output_for_log"] == second_response


# ---------------------------------------------------------------------------
# Test 4: run() — sample WITHOUT valid <info>
# ---------------------------------------------------------------------------

class TestRunWithoutCaption:

    def test_no_second_generate_when_no_info(self):
        """If first rollout has no <info> tag, server_manager.generate called only once."""
        loop = _make_loop()

        # Response has no <info> tag
        loop.tokenizer.decode = MagicMock(
            return_value="<thought>reasoning</thought><answer>42</answer>"
        )

        async def mock_apply_chat_template(messages, images=None, videos=None, **kw):
            return [1, 2, 3]

        async def mock_process_vision_info(messages):
            return {}

        async def mock_generate(**kw):
            out = MagicMock()
            out.token_ids = [1, 2]
            out.log_probs = None
            out.routed_experts = None
            return out

        loop.apply_chat_template = mock_apply_chat_template
        loop.process_vision_info = mock_process_vision_info
        loop.server_manager.generate = AsyncMock(side_effect=mock_generate)

        kwargs = {
            "raw_prompt": [{"role": "user", "content": "q"}],
            "extra_info": {"problem_type": "math", "question": "1+1=?"},
        }
        asyncio.run(loop.run(sampling_params={}, **kwargs))

        assert loop.server_manager.generate.call_count == 1

    def test_caption_response_empty_when_no_info(self):
        """caption_response is '' when the first rollout has no <info> tag."""
        loop = _make_loop()
        loop.tokenizer.decode = MagicMock(return_value="<answer>42</answer>")

        async def mock_apply_chat_template(messages, images=None, videos=None, **kw):
            return [1, 2, 3]

        async def mock_process_vision_info(messages):
            return {}

        async def mock_generate(**kw):
            out = MagicMock()
            out.token_ids = [1, 2]
            out.log_probs = None
            out.routed_experts = None
            return out

        loop.apply_chat_template = mock_apply_chat_template
        loop.process_vision_info = mock_process_vision_info
        loop.server_manager.generate = AsyncMock(side_effect=mock_generate)

        extra_info = {"problem_type": "numerical", "question": "Q?"}
        kwargs = {
            "raw_prompt": [{"role": "user", "content": "q"}],
            "extra_info": extra_info,
        }
        asyncio.run(loop.run(sampling_params={}, **kwargs))

        # in-place modification: caption_response added to the original extra_info dict
        assert extra_info["caption_response"] == ""

    def test_log_fields_empty_when_no_info(self):
        """caption_input/output_for_log are empty strings when no caption ran."""
        loop = _make_loop()
        loop.tokenizer.decode = MagicMock(return_value="<answer>no info</answer>")

        async def mock_apply_chat_template(messages, images=None, videos=None, **kw):
            return [1, 2, 3]

        async def mock_process_vision_info(messages):
            return {}

        async def mock_generate(**kw):
            out = MagicMock()
            out.token_ids = [1]
            out.log_probs = None
            out.routed_experts = None
            return out

        loop.apply_chat_template = mock_apply_chat_template
        loop.process_vision_info = mock_process_vision_info
        loop.server_manager.generate = AsyncMock(side_effect=mock_generate)

        kwargs = {
            "raw_prompt": [{"role": "user", "content": "q"}],
            "extra_info": {"problem_type": "numerical", "question": "Q?"},
        }
        output = asyncio.run(loop.run(sampling_params={}, **kwargs))

        assert output.extra_fields["caption_input_for_log"] == ""
        assert output.extra_fields["caption_output_for_log"] == ""

    def test_extra_info_modified_in_place(self):
        """run() modifies the original extra_info dict in-place (no copy needed per sample)."""
        loop = _make_loop()
        loop.tokenizer.decode = MagicMock(return_value="<answer>x</answer>")

        async def mock_apply_chat_template(messages, images=None, videos=None, **kw):
            return [1, 2]

        async def mock_process_vision_info(messages):
            return {}

        async def mock_generate(**kw):
            out = MagicMock()
            out.token_ids = [1]
            out.log_probs = None
            out.routed_experts = None
            return out

        loop.apply_chat_template = mock_apply_chat_template
        loop.process_vision_info = mock_process_vision_info
        loop.server_manager.generate = AsyncMock(side_effect=mock_generate)

        original_extra_info = {"problem_type": "math", "question": "Q?"}
        kwargs = {
            "raw_prompt": [{"role": "user", "content": "q"}],
            "extra_info": original_extra_info,
        }
        asyncio.run(loop.run(sampling_params={}, **kwargs))

        # The original dict is modified in-place: caption_response key should now exist
        assert "caption_response" in original_extra_info


# ---------------------------------------------------------------------------
# Test 5: ray_trainer second_gen guard
# ---------------------------------------------------------------------------

class TestRayTrainerGuard:

    def test_second_gen_block_guarded(self):
        """ray_trainer.py contains 'if not self.use_reward_loop:' before second_gen."""
        import ast
        import os

        trainer_path = os.path.join(
            os.path.dirname(__file__),
            "../../../verl/trainer/ppo/ray_trainer.py",
        )
        with open(trainer_path) as f:
            source = f.read()

        # Find the guard pattern
        assert "if not self.use_reward_loop:" in source, (
            "Expected 'if not self.use_reward_loop:' guard not found in ray_trainer.py"
        )

    def test_second_gen_inside_guard(self):
        """The second_gen marked_timer call is indented inside the guard (not at top level)."""
        import os

        trainer_path = os.path.join(
            os.path.dirname(__file__),
            "../../../verl/trainer/ppo/ray_trainer.py",
        )
        with open(trainer_path) as f:
            lines = f.readlines()

        # Find the guard line that immediately precedes the marked_timer("second_gen") line.
        # Both must be present and the guard must have less indentation.
        guard_indent = None
        second_gen_indent = None

        for i, line in enumerate(lines):
            stripped = line.rstrip()
            if 'marked_timer("second_gen"' in stripped:
                second_gen_indent = len(stripped) - len(stripped.lstrip())
                # Walk backwards to find the nearest 'if not self.use_reward_loop:' guard
                for j in range(i - 1, max(0, i - 10), -1):
                    prev = lines[j].rstrip()
                    if "if not self.use_reward_loop:" in prev:
                        guard_indent = len(prev) - len(prev.lstrip())
                        break
                break

        assert guard_indent is not None, "Could not find 'if not self.use_reward_loop:' guard before second_gen"
        assert second_gen_indent is not None, "Could not find marked_timer('second_gen') line"
        assert second_gen_indent > guard_indent, (
            f"second_gen (indent={second_gen_indent}) should be more indented "
            f"than the guard (indent={guard_indent})"
        )

    def test_ray_trainer_syntax_valid(self):
        """ray_trainer.py has no syntax errors after the change."""
        import ast
        import os

        trainer_path = os.path.join(
            os.path.dirname(__file__),
            "../../../verl/trainer/ppo/ray_trainer.py",
        )
        with open(trainer_path) as f:
            source = f.read()

        # Will raise SyntaxError if invalid
        ast.parse(source)

    def test_two_rollout_agent_loop_syntax_valid(self):
        """two_rollout_agent_loop.py has no syntax errors."""
        import ast
        import os

        path = os.path.join(
            os.path.dirname(__file__),
            "../../../verl/experimental/agent_loop/two_rollout_agent_loop.py",
        )
        with open(path) as f:
            source = f.read()

        ast.parse(source)
