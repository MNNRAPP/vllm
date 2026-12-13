# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""API key must gate every inference and scaling route.

The OpenAI server installs a bearer-token check when ``--api-key`` or
``VLLM_API_KEY`` is set. These tests build that real app and send the
request bodies the server actually validates. A request that does not
carry the configured token must not run the serving operation or change
the data-parallel engine count. The same request with the token must.

The serving objects and engine client record the operation the route
dispatches. They are not a second copy of the router: ``build_app``
installs the real middleware and the real route functions parse the body
and call those objects.
"""

from __future__ import annotations

import argparse
from dataclasses import fields

import pytest
from fastapi.testclient import TestClient

from vllm.entrypoints.openai import api_server
from vllm.entrypoints.openai.cli_args import FrontendArgs
from vllm.entrypoints.openai.protocol import (
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatMessage,
    ClassificationData,
    ClassificationResponse,
    CompletionResponse,
    CompletionResponseChoice,
    DetokenizeResponse,
    EmbeddingResponse,
    EmbeddingResponseData,
    PoolingResponse,
    PoolingResponseData,
    RerankDocument,
    RerankResponse,
    RerankResult,
    RerankUsage,
    ScoreResponse,
    ScoreResponseData,
    TokenizeResponse,
    UsageInfo,
)

# Obvious placeholder. Not a deployed credential.
PLACEHOLDER_API_KEY = "placeholder-api-key"
WRONG_API_KEY = "placeholder-wrong-key"

pytestmark = pytest.mark.skip_global_cleanup


def _usage() -> UsageInfo:
    return UsageInfo()


def _chat_response() -> ChatCompletionResponse:
    return ChatCompletionResponse(
        model="placeholder-model",
        choices=[
            ChatCompletionResponseChoice(
                index=0,
                message=ChatMessage(role="assistant", content="ok"),
            )
        ],
        usage=_usage(),
    )


def _completion_response() -> CompletionResponse:
    return CompletionResponse(
        model="placeholder-model",
        choices=[CompletionResponseChoice(index=0, text="ok")],
        usage=_usage(),
    )


def _embedding_response() -> EmbeddingResponse:
    return EmbeddingResponse(
        model="placeholder-model",
        data=[EmbeddingResponseData(index=0, embedding=[0.0])],
        usage=_usage(),
    )


def _pooling_response() -> PoolingResponse:
    return PoolingResponse(
        model="placeholder-model",
        data=[PoolingResponseData(index=0, data=[0.0])],
        usage=_usage(),
    )


def _classify_response() -> ClassificationResponse:
    return ClassificationResponse(
        model="placeholder-model",
        data=[
            ClassificationData(index=0,
                               label="ok",
                               probs=[1.0],
                               num_classes=1)
        ],
        usage=_usage(),
    )


def _score_response() -> ScoreResponse:
    return ScoreResponse(
        model="placeholder-model",
        data=[ScoreResponseData(index=0, score=0.0)],
        usage=_usage(),
    )


def _rerank_response() -> RerankResponse:
    return RerankResponse(
        id="placeholder",
        model="placeholder-model",
        usage=RerankUsage(total_tokens=0),
        results=[
            RerankResult(index=0,
                         document=RerankDocument(text="doc"),
                         relevance_score=0.0)
        ],
    )


def _tokenize_response() -> TokenizeResponse:
    return TokenizeResponse(count=1, max_model_len=8, tokens=[1])


def _detokenize_response() -> DetokenizeResponse:
    return DetokenizeResponse(prompt="ok")


def _request_marker(request) -> str:
    """Identity of the body the route actually handed to the operation."""
    if getattr(request, "messages", None):
        message = request.messages[0]
        content = message["content"] if isinstance(message,
                                                   dict) else message.content
        return f"messages:{content}"
    prompt = getattr(request, "prompt", None)
    if prompt is not None:
        return f"prompt:{prompt}"
    if getattr(request, "input", None) is not None:
        return f"input:{request.input}"
    if getattr(request, "text_1", None) is not None:
        return f"score:{request.text_1}:{request.text_2}"
    if getattr(request, "query", None) is not None:
        return f"rerank:{request.query}"
    if getattr(request, "tokens", None) is not None:
        return f"tokens:{list(request.tokens)}"
    if getattr(request, "data", None) is not None:
        return f"data:{request.data}"
    return type(request).__name__


class RecordingServing:
    """Stand-in for the serving object a route looks up on app.state.

    The real route function validates the request and calls one of these
    methods. Recording that call is how the test sees the operation run.
    """

    def __init__(self, operation: str, response, calls: list):
        self.operation = operation
        self.response = response
        self.calls = calls

    async def _call(self, request, raw_request):
        self.calls.append(
            (self.operation, raw_request.url.path, _request_marker(request)))
        # Score and rerank share one serving object. The route accepts
        # only the response type for the request it parsed.
        if type(request).__name__ == "RerankRequest":
            return _rerank_response()
        return self.response

    create_chat_completion = _call
    create_completion = _call
    create_embedding = _call
    create_pooling = _call
    create_classify = _call
    create_score = _call
    do_rerank = _call
    create_tokenize = _call
    create_detokenize = _call

    def create_error_response(self,
                              message: str,
                              err_type: str = "BadRequestError",
                              status_code=400):
        from http import HTTPStatus

        from vllm.entrypoints.openai.protocol import ErrorInfo, ErrorResponse

        code = status_code.value if isinstance(status_code,
                                               HTTPStatus) else status_code
        return ErrorResponse(
            error=ErrorInfo(message=message, type=err_type, code=code))


class RecordingEngine:
    """Engine client the scale route calls after it accepts the body."""

    def __init__(self):
        self.scales: list[tuple[int, int]] = []

    async def scale_elastic_ep(self, new_data_parallel_size: int,
                               drain_timeout: int = 300) -> None:
        # Captured while the route is inside the call, before it clears
        # the scaling flag in its finally block.
        self.scales.append((new_data_parallel_size, drain_timeout))

    async def check_health(self) -> None:
        return None


def _frontend_args(**overrides) -> argparse.Namespace:
    """The frontend arguments ``build_app`` reads when it installs auth.

    ``FrontendArgs`` is the dataclass the server CLI registers. Passing it
    through ``build_app`` takes the same ``api_key`` field the CLI sets,
    without constructing an engine config.
    """
    frontend = FrontendArgs(**overrides)
    values = {
        item.name: getattr(frontend, item.name)
        for item in fields(frontend)
    }
    if values.get("root_path") is None:
        values["root_path"] = ""
    return argparse.Namespace(**values)


def _build_app():
    args = _frontend_args(api_key=[PLACEHOLDER_API_KEY])
    app = api_server.build_app(args)
    calls: list = []
    engine = RecordingEngine()

    def serving(operation: str, response):
        return RecordingServing(operation, response, calls)

    app.state.log_stats = False
    app.state.enable_server_load_tracking = False
    app.state.server_load_metrics = 0
    app.state.calls = calls
    app.state.engine_client = engine
    app.state.openai_serving_chat = serving("chat", _chat_response())
    app.state.openai_serving_completion = serving("completion",
                                                  _completion_response())
    app.state.openai_serving_embedding = serving("embedding",
                                                 _embedding_response())
    app.state.openai_serving_pooling = serving("pooling", _pooling_response())
    app.state.openai_serving_classification = serving("classify",
                                                      _classify_response())
    app.state.openai_serving_scores = serving("score", _score_response())
    app.state.openai_serving_tokenization = serving("tokenize",
                                                    _tokenize_response())
    # detokenize uses the same tokenization serving object. Give that
    # object a detokenize response when the detokenize route calls it.
    app.state.openai_serving_detokenize = serving("detokenize",
                                                  _detokenize_response())
    return app


@pytest.fixture(scope="module")
def app():
    application = _build_app()
    # The detokenize route calls tokenization(), not a separate state
    # attribute. Point tokenization at an object that can serve both,
    # and keep per-operation responses by swapping inside the call.
    tokenize = application.state.openai_serving_tokenization
    detokenize = application.state.openai_serving_detokenize

    async def create_detokenize(request, raw_request):
        return await detokenize._call(request, raw_request)

    tokenize.create_detokenize = create_detokenize
    return application


@pytest.fixture
def client(app):
    app.state.calls.clear()
    app.state.engine_client.scales.clear()
    api_server._scaling_elastic_ep = False
    # A previous test may have disabled a handler to force /invocations
    # to select a later request type.
    if getattr(app.state, "_saved_handlers", None) is not None:
        for name, handler in app.state._saved_handlers.items():
            setattr(app.state, name, handler)
        app.state._saved_handlers = None
    # Do not enter the context manager: that runs the server lifespan,
    # which drops app.state on shutdown. Requests still go through the
    # real ASGI stack, including authentication middleware.
    test_client = TestClient(app)
    yield test_client
    test_client.close()
    api_server._scaling_elastic_ep = False


def _auth_header():
    return {"Authorization": f"Bearer {PLACEHOLDER_API_KEY}"}


# Bodies that the real route validators accept. Each marker is taken
# from the request object the route passes into the serving method, so
# the test fails if a different body is the one that runs.
INFERENCE_CASES = [
    pytest.param(
        "/invocations",
        {"messages": [{
            "role": "user",
            "content": "chat-body"
        }]},
        "chat",
        "messages:chat-body",
        id="invocations-chat",
    ),
    pytest.param(
        "/invocations",
        {"prompt": "completion-body"},
        "completion",
        "prompt:completion-body",
        id="invocations-completion",
    ),
    pytest.param(
        "/invocations",
        {"input": "embedding-body"},
        "embedding",
        "input:embedding-body",
        id="invocations-embedding",
    ),
    pytest.param(
        "/invocations",
        {
            "text_1": "query-body",
            "text_2": "doc-body"
        },
        "score",
        "score:query-body:doc-body",
        id="invocations-score",
    ),
    pytest.param(
        "/invocations",
        {
            "query": "rerank-body",
            "documents": ["doc"]
        },
        "score",
        "rerank:rerank-body",
        id="invocations-rerank",
    ),
    pytest.param(
        "/pooling",
        {"input": "pooling-body"},
        "pooling",
        "input:pooling-body",
        id="pooling",
    ),
    pytest.param(
        "/classify",
        {"input": "classify-body"},
        "classify",
        "input:classify-body",
        id="classify",
    ),
    pytest.param(
        "/score",
        {
            "text_1": "score-left",
            "text_2": "score-right"
        },
        "score",
        "score:score-left:score-right",
        id="score",
    ),
    pytest.param(
        "/rerank",
        {
            "query": "rerank-direct",
            "documents": ["doc"]
        },
        "score",
        "rerank:rerank-direct",
        id="rerank",
    ),
    pytest.param(
        "/v2/rerank",
        {
            "query": "rerank-v2",
            "documents": ["doc"]
        },
        "score",
        "rerank:rerank-v2",
        id="rerank-v2",
    ),
    pytest.param(
        "/tokenize",
        {"prompt": "tokenize-body"},
        "tokenize",
        "prompt:tokenize-body",
        id="tokenize",
    ),
    pytest.param(
        "/detokenize",
        {"tokens": [7, 8, 9]},
        "detokenize",
        "tokens:[7, 8, 9]",
        id="detokenize",
    ),
]


def _assert_not_served(response, app, operation: str):
    assert response.status_code >= 400
    assert all(call[0] != operation for call in app.state.calls)
    assert app.state.calls == []
    assert app.state.engine_client.scales == []
    assert api_server._scaling_elastic_ep is False


def _assert_served(response, app, path: str, operation: str, marker: str):
    assert response.status_code < 300
    assert app.state.calls == [(operation, path, marker)]
    assert app.state.engine_client.scales == []


@pytest.mark.parametrize(("path", "body", "operation", "marker"),
                         INFERENCE_CASES)
def test_missing_api_key_does_not_run_inference(client, app, path, body,
                                                operation, marker):
    response = client.post(path, json=body)
    _assert_not_served(response, app, operation)


@pytest.mark.parametrize(("path", "body", "operation", "marker"),
                         INFERENCE_CASES)
def test_wrong_api_key_does_not_run_inference(client, app, path, body,
                                              operation, marker):
    response = client.post(
        path,
        json=body,
        headers={"Authorization": f"Bearer {WRONG_API_KEY}"},
    )
    _assert_not_served(response, app, operation)


@pytest.mark.parametrize(("path", "body", "operation", "marker"),
                         INFERENCE_CASES)
def test_configured_api_key_runs_the_same_inference(client, app, path, body,
                                                    operation, marker):
    response = client.post(path, json=body, headers=_auth_header())
    _assert_served(response, app, path, operation, marker)


def test_invocations_classify_and_pooling_follow_the_same_rule(client, app):
    """Classify and pooling are later /invocations candidates.

    A body with ``input`` matches embeddings first, and a classify body
    matches classification before pooling. Disable the earlier handlers
    the server itself skips when the model does not support them, and
    require the key for the operation that then runs.
    """
    saved = {
        "openai_serving_embedding": app.state.openai_serving_embedding,
        "openai_serving_classification":
        app.state.openai_serving_classification,
    }
    app.state._saved_handlers = saved
    try:
        app.state.openai_serving_embedding = None
        classify_body = {"input": "invoke-classify"}
        denied = client.post("/invocations", json=classify_body)
        _assert_not_served(denied, app, "classify")

        allowed = client.post("/invocations",
                              json=classify_body,
                              headers=_auth_header())
        _assert_served(allowed, app, "/invocations", "classify",
                       "input:invoke-classify")

        app.state.calls.clear()
        app.state.openai_serving_classification = None
        pooling_body = {"input": "invoke-pooling"}
        denied = client.post("/invocations", json=pooling_body)
        _assert_not_served(denied, app, "pooling")

        allowed = client.post("/invocations",
                              json=pooling_body,
                              headers=_auth_header())
        _assert_served(allowed, app, "/invocations", "pooling",
                       "input:invoke-pooling")
    finally:
        for name, handler in saved.items():
            setattr(app.state, name, handler)
        app.state._saved_handlers = None


def test_missing_api_key_does_not_scale_engines(client, app):
    response = client.post("/scale_elastic_ep",
                           json={
                               "new_data_parallel_size": 3,
                               "drain_timeout": 5
                           })
    assert response.status_code >= 400
    assert app.state.engine_client.scales == []
    assert app.state.calls == []
    assert api_server._scaling_elastic_ep is False


def test_wrong_api_key_does_not_scale_engines(client, app):
    response = client.post(
        "/scale_elastic_ep",
        json={
            "new_data_parallel_size": 4,
            "drain_timeout": 5
        },
        headers={"Authorization": f"Bearer {WRONG_API_KEY}"},
    )
    assert response.status_code >= 400
    assert app.state.engine_client.scales == []
    assert api_server._scaling_elastic_ep is False


def test_configured_api_key_scales_the_requested_engine_count(client, app):
    response = client.post(
        "/scale_elastic_ep",
        json={
            "new_data_parallel_size": 3,
            "drain_timeout": 5
        },
        headers=_auth_header(),
    )
    assert response.status_code < 300
    assert [size for size, _timeout in app.state.engine_client.scales] == [3]
    assert api_server._scaling_elastic_ep is False


def test_v1_chat_requires_the_same_key(client, app):
    """The existing /v1 check has to keep working with the same token."""
    body = {"messages": [{"role": "user", "content": "v1-chat"}]}
    missing = client.post("/v1/chat/completions", json=body)
    _assert_not_served(missing, app, "chat")

    wrong = client.post(
        "/v1/chat/completions",
        json=body,
        headers={"Authorization": f"Bearer {WRONG_API_KEY}"},
    )
    _assert_not_served(wrong, app, "chat")

    allowed = client.post("/v1/chat/completions",
                          json=body,
                          headers=_auth_header())
    _assert_served(allowed, app, "/v1/chat/completions", "chat",
                   "messages:v1-chat")


def test_v1_completions_embeddings_score_and_rerank_require_the_key(
        client, app):
    cases = [
        ("/v1/completions", {
            "prompt": "v1-completion"
        }, "completion", "prompt:v1-completion"),
        ("/v1/embeddings", {
            "input": "v1-embedding"
        }, "embedding", "input:v1-embedding"),
        ("/v1/score", {
            "text_1": "left",
            "text_2": "right"
        }, "score", "score:left:right"),
        ("/v1/rerank", {
            "query": "v1-rerank",
            "documents": ["doc"]
        }, "score", "rerank:v1-rerank"),
    ]
    for path, body, operation, marker in cases:
        app.state.calls.clear()
        missing = client.post(path, json=body)
        _assert_not_served(missing, app, operation)
        allowed = client.post(path, json=body, headers=_auth_header())
        _assert_served(allowed, app, path, operation, marker)
        app.state.calls.clear()
