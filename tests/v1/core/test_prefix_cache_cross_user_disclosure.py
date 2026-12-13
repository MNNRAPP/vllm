# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cross-caller prefix cache must not disclose another caller's prompt.

Prefix caching may stay enabled. These tests pin the security property:
a caller who did not cache a prompt, and who does not present that
caller's cache salt, must not be served those KV blocks and must not
observe a positive cached-token count for them.

The count is published by the responses API on every request, and by
chat completions and completions when prompt-token details are enabled.
"""

import asyncio
from typing import Optional

import torch

from vllm.config import (CacheConfig, DeviceConfig, ModelConfig,
                         SchedulerConfig, VllmConfig)
from vllm.engine.arg_utils import EngineArgs
from vllm.entrypoints.context import SimpleContext
from vllm.entrypoints.openai.protocol import (
    ChatCompletionRequest, CompletionRequest, RequestResponseMetadata,
    ResponsesRequest)
from vllm.entrypoints.openai.serving_chat import OpenAIServingChat
from vllm.entrypoints.openai.serving_completion import OpenAIServingCompletion
from vllm.entrypoints.openai.serving_responses import OpenAIServingResponses
from vllm.entrypoints.renderer import CompletionRenderer, RenderConfig
from vllm.outputs import CompletionOutput, RequestOutput
from vllm.sampling_params import SamplingParams
from vllm.usage.usage_lib import UsageContext
from vllm.utils import get_hash_fn_by_name
from vllm.v1.core.kv_cache_utils import (get_request_block_hasher,
                                         init_none_hash)
from vllm.platforms import current_platform
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine.processor import Processor
from vllm.v1.kv_cache_interface import (FullAttentionSpec, KVCacheConfig,
                                        KVCacheGroupSpec)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

MODEL = "facebook/opt-125m"


def _generation_prefix_caching_default() -> Optional[bool]:
    """Default chosen by the V1 engine for a generation model.

    This is the value ``vllm serve`` applies when the operator does not
    pass ``--enable-prefix-caching`` or ``--no-enable-prefix-caching``.
    """
    model_config = ModelConfig(
        model=MODEL,
        trust_remote_code=True,
        dtype="float16",
        seed=42,
        skip_tokenizer_init=True,
    )
    engine_args = EngineArgs(model=MODEL, skip_tokenizer_init=True)
    engine_args._set_default_args(UsageContext.OPENAI_API_SERVER,
                                  model_config)
    return engine_args.enable_prefix_caching


def _scheduler():
    """Scheduler wired the way the engine wires it, without a GPU worker.

    Prefix caching is the V1 generation default from ``EngineArgs``, not a
    flag forced on for the test. Block size 16 is the CUDA and non-IPEX CPU
    default. When this process has no accelerator platform, the device is
    set to CPU so ``DeviceConfig`` can be built; the KV cache manager does
    not run device kernels.
    """
    enable_prefix_caching = _generation_prefix_caching_default()
    block_size = 16
    num_blocks = 10000
    max_num_batched_tokens = 2048
    model_config = ModelConfig(
        model=MODEL,
        trust_remote_code=True,
        dtype="float16",
        seed=42,
        skip_tokenizer_init=True,
    )
    scheduler_config = SchedulerConfig(
        max_num_seqs=16,
        max_num_batched_tokens=max_num_batched_tokens,
        max_model_len=model_config.max_model_len,
        enable_chunked_prefill=True,
    )
    cache_kwargs = ({} if enable_prefix_caching is None else {
        "enable_prefix_caching": enable_prefix_caching
    })
    cache_config = CacheConfig(
        block_size=block_size,
        gpu_memory_utilization=0.9,
        swap_space=0,
        cache_dtype="auto",
        **cache_kwargs,
    )
    device_config = (DeviceConfig() if current_platform.device_type else
                     DeviceConfig(device="cpu"))
    vllm_config = VllmConfig(
        scheduler_config=scheduler_config,
        model_config=model_config,
        cache_config=cache_config,
        device_config=device_config,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer"],
                FullAttentionSpec(block_size, 1, 1, torch.float32, False),
            )
        ],
    )
    cache_config.num_gpu_blocks = num_blocks
    return Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        log_stats=True,
        structured_output_manager=StructuredOutputManager(vllm_config),
    )


def _block_hasher(scheduler):
    """Hasher EngineCore installs once for the life of the process.

    ``init_none_hash`` draws a random seed when PYTHONHASHSEED is unset.
    Calling it again would change the parent hash and hide a shared cache,
    so it runs only on the first use.
    """
    hash_fn = get_hash_fn_by_name(
        scheduler.cache_config.prefix_caching_hash_algo)
    if not getattr(_block_hasher, "_ready", False):
        init_none_hash(hash_fn)
        _block_hasher._ready = True
    # Mirror EngineCore: the hasher is installed when prefix caching is on.
    if not scheduler.cache_config.enable_prefix_caching:
        return None
    return get_request_block_hasher(scheduler.block_size, hash_fn)


async def _engine_prompt(model_config: ModelConfig, token_ids: list[int],
                         cache_salt: Optional[str]):
    """Render token ids the way the completions API prepares an engine prompt.

    ``cache_salt`` is taken from the caller's request. Chat and responses
    attach a salt only when that same request field is set.
    """
    renderer = CompletionRenderer(model_config, tokenizer=None)
    rendered = await renderer.render_prompt(
        prompt_or_prompts=token_ids,
        config=RenderConfig(
            max_length=model_config.max_model_len,
            cache_salt=cache_salt,
            needs_detokenization=False,
        ),
    )
    assert len(rendered) == 1
    return rendered[0]


def _request_from_api_tokens(scheduler, processor: Processor, request_id: str,
                             token_ids: list[int],
                             cache_salt: Optional[str]) -> Request:
    engine_prompt = asyncio.run(
        _engine_prompt(scheduler.vllm_config.model_config, token_ids,
                       cache_salt))
    _, engine_request = processor.process_inputs(
        request_id,
        engine_prompt,
        SamplingParams(max_tokens=1, ignore_eos=True),
    )
    return Request.from_engine_core_request(engine_request,
                                            _block_hasher(scheduler))


def _run_until_cached(scheduler, request: Request):
    """Schedule and finish a request so its full blocks stay cached."""
    scheduled = scheduler.schedule()
    assert request.request_id in scheduled.num_scheduled_tokens
    scheduler.update_from_output(
        scheduled,
        ModelRunnerOutput(
            req_ids=[request.request_id],
            req_id_to_index={request.request_id: 0},
            sampled_token_ids=[[0]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )
    assert request.is_finished()
    return scheduled


def _schedule_new(scheduler, request: Request):
    scheduler.add_request(request)
    return scheduler.schedule()


def _reported_cached_tokens(usage) -> int:
    details = getattr(usage, "prompt_tokens_details", None)
    if details is None or details.cached_tokens is None:
        return 0
    return details.cached_tokens


def _request_output(request_id: str, prompt_token_ids: list[int],
                    num_cached_tokens: int) -> RequestOutput:
    return RequestOutput(
        request_id=request_id,
        prompt="",
        prompt_token_ids=prompt_token_ids,
        prompt_logprobs=None,
        outputs=[
            CompletionOutput(
                index=0,
                text="ok",
                token_ids=(0, ),
                cumulative_logprob=None,
                logprobs=None,
                finish_reason="length",
            )
        ],
        finished=True,
        num_cached_tokens=num_cached_tokens,
    )


async def _responses_cached_tokens(prompt_token_ids: list[int],
                                   num_cached_tokens: int) -> int:
    """Cached-token count the responses API returns for this result.

    Non-streaming responses and the terminal streaming event both go
    through ``responses_full_generator``.
    """
    request = ResponsesRequest(input="guess", store=False, stream=False)
    context = SimpleContext()
    context.append_output(
        _request_output(request.request_id, prompt_token_ids,
                        num_cached_tokens))

    serving = OpenAIServingResponses.__new__(OpenAIServingResponses)
    serving.use_harmony = False
    serving.reasoning_parser = None
    serving.enable_log_outputs = False
    serving.request_logger = None
    serving.tool_server = None

    response = await serving.responses_full_generator(
        request,
        SamplingParams(max_tokens=1),
        _empty_async_iter(),
        context,
        MODEL,
        tokenizer=None,
        request_metadata=RequestResponseMetadata(request_id=request.request_id
                                                 ),
    )
    return response.usage.input_tokens_details.cached_tokens


async def _empty_async_iter():
    if False:
        yield None


async def _chat_cached_tokens(prompt_token_ids: list[int],
                              num_cached_tokens: int) -> int:
    """Cached-token count chat completions publish when details are on."""
    request = ChatCompletionRequest(
        messages=[{
            "role": "user",
            "content": "guess"
        }],
        stream=False,
    )
    serving = OpenAIServingChat.__new__(OpenAIServingChat)
    serving.tool_call_id_type = "random"
    serving.response_role = "assistant"
    serving.reasoning_parser = None
    serving.enable_auto_tools = False
    serving.tool_parser = None
    serving.use_harmony = False
    serving.enable_prompt_tokens_details = True
    serving.enable_log_outputs = False
    serving.request_logger = None

    async def _one_result():
        yield _request_output(request.request_id
                              if hasattr(request, "request_id") else "chat",
                              prompt_token_ids, num_cached_tokens)

    response = await serving.chat_completion_full_generator(
        request,
        _one_result(),
        "chatcmpl-cross-user",
        MODEL,
        conversation=[{
            "role": "user",
            "content": "guess"
        }],
        tokenizer=None,
        request_metadata=RequestResponseMetadata(
            request_id="chatcmpl-cross-user"),
    )
    return _reported_cached_tokens(response.usage)


async def _completion_cached_tokens(prompt_token_ids: list[int],
                                    num_cached_tokens: int) -> int:
    """Cached-token count completions publish when details are on."""
    request = CompletionRequest(prompt=prompt_token_ids,
                                max_tokens=1,
                                stream=False)
    serving = OpenAIServingCompletion.__new__(OpenAIServingCompletion)
    serving.enable_prompt_tokens_details = True
    response = serving.request_output_to_completion_response(
        [
            _request_output("cmpl-cross-user", prompt_token_ids,
                            num_cached_tokens)
        ],
        request,
        "cmpl-cross-user",
        0,
        MODEL,
        tokenizer=None,
        request_metadata=RequestResponseMetadata(request_id="cmpl-cross-user"),
    )
    return _reported_cached_tokens(response.usage)


def test_unsalted_caller_cannot_recover_another_callers_prompt():
    """A second caller must not confirm or extend another caller's prompt.

    The victim sends a prompt and does not set ``cache_salt``. The attacker
    then submits a guessed prefix of that prompt, also without a salt, and
    a different guess that diverges in the first block. While the victim's
    blocks are still cached, neither guess may be served from that cache,
    and none of the APIs that publish cached-token counts may report a hit
    on the matching guess.
    """
    scheduler = _scheduler()
    processor = Processor(scheduler.vllm_config, tokenizer=None)
    block_size = scheduler.block_size

    # Two full blocks plus a partial block, so a prefix hit is possible
    # only when full blocks are shared.
    victim_tokens = list(range(1, 2 * block_size + 5))
    matching_prefix = victim_tokens[:2 * block_size] + [90, 91, 92, 93]
    mismatched_prefix = ([victim_tokens[0] + 1000] +
                         victim_tokens[1:2 * block_size] + [94, 95, 96])

    victim_api = CompletionRequest(model=MODEL,
                                   prompt=victim_tokens,
                                   max_tokens=1,
                                   user="victim")
    matching_api = CompletionRequest(model=MODEL,
                                     prompt=matching_prefix,
                                     max_tokens=1,
                                     user="attacker")
    mismatched_api = CompletionRequest(model=MODEL,
                                       prompt=mismatched_prefix,
                                       max_tokens=1,
                                       user="attacker")
    # Responses and chat requests carry the same optional salt. Callers
    # who omit it must not land in one shared namespace.
    responses_victim = ResponsesRequest(input="victim prompt",
                                        model=MODEL,
                                        user="victim",
                                        store=False)
    responses_attacker = ResponsesRequest(input="guessed prefix",
                                          model=MODEL,
                                          user="attacker",
                                          store=False)
    chat_victim = ChatCompletionRequest(messages=[{
        "role": "user",
        "content": "victim prompt"
    }],
                                        model=MODEL,
                                        user="victim")
    chat_attacker = ChatCompletionRequest(messages=[{
        "role": "user",
        "content": "guessed prefix"
    }],
                                          model=MODEL,
                                          user="attacker")
    for caller in (victim_api, matching_api, mismatched_api, responses_victim,
                   responses_attacker, chat_victim, chat_attacker):
        assert caller.cache_salt is None

    victim = _request_from_api_tokens(scheduler, processor, "victim",
                                      victim_tokens, victim_api.cache_salt)
    scheduler.add_request(victim)
    _run_until_cached(scheduler, victim)

    mismatched = _request_from_api_tokens(scheduler, processor, "mismatch",
                                          mismatched_prefix,
                                          mismatched_api.cache_salt)
    mismatched_sched = _schedule_new(scheduler, mismatched)
    matching = _request_from_api_tokens(scheduler, processor, "matching",
                                        matching_prefix,
                                        matching_api.cache_salt)
    # The mismatched request is still running. Finish it before the
    # matching guess so the two lookups do not share a token budget.
    scheduler.update_from_output(
        mismatched_sched,
        ModelRunnerOutput(
            req_ids=["mismatch"],
            req_id_to_index={"mismatch": 0},
            sampled_token_ids=[[0]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )
    matching_sched = _schedule_new(scheduler, matching)

    matching_cached = matching.num_cached_tokens
    mismatched_cached = mismatched.num_cached_tokens
    matching_scheduled = matching_sched.num_scheduled_tokens["matching"]

    # The matching guess must not be confirmed by a larger hit than a
    # guess that diverges immediately, and it must not reuse the victim's
    # blocks. A hit would shrink the prefill, which is the latency oracle.
    assert matching_cached == 0
    assert matching_cached <= mismatched_cached
    assert matching_scheduled == len(matching_prefix)

    responses_cached = asyncio.run(
        _responses_cached_tokens(matching_prefix, matching_cached))
    chat_cached = asyncio.run(
        _chat_cached_tokens(matching_prefix, matching_cached))
    completion_cached = asyncio.run(
        _completion_cached_tokens(matching_prefix, matching_cached))
    assert responses_cached == 0
    assert chat_cached == 0
    assert completion_cached == 0


def test_distinct_request_salts_do_not_share_a_prefix():
    """Two callers who each send their own salt must not hit each other.

    A salt is only isolating when it is not shared. This covers the
    completions renderer, which is the OpenAI path that forwards
    ``cache_salt`` onto the engine prompt before the KV block hash.
    """
    scheduler = _scheduler()
    if not scheduler.cache_config.enable_prefix_caching:
        # Salt isolation is vacuous when prefix caching is off.
        return

    processor = Processor(scheduler.vllm_config, tokenizer=None)
    block_size = scheduler.block_size
    tokens = list(range(1, 2 * block_size + 3))

    first = CompletionRequest(model=MODEL,
                              prompt=tokens,
                              max_tokens=1,
                              cache_salt="caller-a-salt",
                              user="a")
    second = CompletionRequest(model=MODEL,
                               prompt=tokens,
                               max_tokens=1,
                               cache_salt="caller-b-salt",
                               user="b")
    assert first.cache_salt != second.cache_salt

    req_a = _request_from_api_tokens(scheduler, processor, "salt-a", tokens,
                                     first.cache_salt)
    scheduler.add_request(req_a)
    _run_until_cached(scheduler, req_a)

    req_b = _request_from_api_tokens(scheduler, processor, "salt-b", tokens,
                                     second.cache_salt)
    scheduled = _schedule_new(scheduler, req_b)
    assert req_b.num_cached_tokens == 0
    assert scheduled.num_scheduled_tokens["salt-b"] == len(tokens)
