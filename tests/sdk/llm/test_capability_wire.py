"""Exercise the real installed provider adapters against a local HTTP endpoint."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from openhands.sdk import LLM, Agent, Conversation
from openhands.sdk.conversation.event_store import EventLog
from openhands.sdk.event import ActionEvent, MessageEvent
from openhands.sdk.io import LocalFileStore
from openhands.sdk.llm import ImageContent, Message, MessageToolCall, TextContent
from openhands.sdk.llm.exceptions import LLMBadRequestError
from openhands.tools.terminal.definition import TerminalAction, TerminalTool


IMAGE = (
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAA"
    "C0lEQVR42mP8/x8AAusB9Wl6XioAAAAASUVORK5CYII="
)


@pytest.fixture
def endpoint():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            response = {
                "id": "wire-test",
                "object": "chat.completion",
                "created": 1,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "ok"},
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            }
            if self.path.endswith("/messages"):
                response = {
                    "id": "wire-test",
                    "type": "message",
                    "role": "assistant",
                    "model": body["model"],
                    "content": [{"type": "text", "text": "ok"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                }
            if self.path.endswith("/responses"):
                response = {
                    "id": "resp_wire_test",
                    "object": "response",
                    "created_at": 1,
                    "model": body["model"],
                    "status": "completed",
                    "output": [
                        {
                            "id": "msg_wire_test",
                            "type": "message",
                            "role": "assistant",
                            "status": "completed",
                            "content": [
                                {"type": "output_text", "text": "ok", "annotations": []}
                            ],
                        }
                    ],
                    "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
                }
            status = 200
            if self.path.startswith("/reject-schema/"):
                status = 400
                response = {
                    "error": {
                        "message": (
                            "Invalid schema for function terminal: "
                            "timeout must be required"
                        ),
                        "type": "invalid_request_error",
                    }
                }
            content_type = "application/json"
            if self.path == "/reasoning/v1/chat/completions":
                content_type, payload = _reasoning_response(body, len(requests))
            else:
                payload = json.dumps(response).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.asyncio
@pytest.mark.parametrize("api_mode", ["chat", "responses"])
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("add_summary", [False, True])
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("provider", ["openai", "litellm_proxy"])
async def test_strict_tool_calling_on_the_wire(
    endpoint, api_mode, strict, add_summary, use_async, provider
):
    base, requests = endpoint
    llm = LLM(
        model=f"{provider}/self-hosted-model",
        base_url=base,
        api_key="local-test",
        api_mode=api_mode,
        strict_tool_calling=strict,
        num_retries=0,
    )
    terminal = TerminalTool(description="Run a command", action_type=TerminalAction)
    request = {
        "messages": [
            Message(role="system", content=[TextContent(text="You are an assistant.")]),
            Message(role="user", content=[TextContent(text="Reply OK.")]),
        ],
        "tools": [terminal],
        "add_summary": add_summary,
    }
    if use_async:
        result = await llm.agenerate(**request)
    else:
        result = llm.generate(**request)

    assert not result.message.tool_calls
    (body,) = requests
    (tool,) = body["tools"]
    if api_mode == "chat":
        assert tool == terminal.to_openai_tool(add_summary=add_summary, strict=strict)
        parameters = tool["function"]["parameters"]
        assert ("strict" in tool["function"]) == strict
        assert body.get("tool_choice") == ("auto" if strict else None)
    else:
        assert tool == terminal.to_responses_tool(
            add_summary=add_summary, strict=strict
        )
        parameters = tool["parameters"]
        assert tool["strict"] is strict
        assert body["tool_choice"] == "auto"
    assert ("summary" in parameters["properties"]) is add_summary


def test_strict_tool_calling_reports_provider_schema_rejection(endpoint):
    base, requests = endpoint
    llm = LLM(
        model="openai/self-hosted-model",
        base_url=base.removesuffix("/v1") + "/reject-schema/v1",
        api_key="local-test",
        api_mode="chat",
        strict_tool_calling=True,
        num_retries=0,
    )
    messages = [Message(role="system", content=[TextContent(text="Assist the user.")])]
    tool = TerminalTool(description="Run a command", action_type=TerminalAction)

    with pytest.raises(LLMBadRequestError, match="terminal: timeout must be required"):
        llm.generate(messages, tools=[tool])

    (body,) = requests
    assert body["tools"][0]["function"]["strict"] is True


def _reasoning_response(body, request_number: int) -> tuple[str, bytes]:
    envelope = {
        "id": f"reasoning-{request_number}",
        "created": 1,
        "model": body["model"],
    }
    tool_call = {
        "id": "call_think",
        "type": "function",
        "function": {"name": "think", "arguments": '{"thought":"check"}'},
    }
    is_tool_turn = request_number == 1
    reasoning = "Consider the request." if is_tool_turn else "Check the result."
    content = "Let me check." if is_tool_turn else "Checked."
    finish_reason = "tool_calls" if is_tool_turn else "stop"
    message: dict[str, object] = {
        "role": "assistant",
        "reasoning_content": reasoning,
        "content": content,
    }
    if is_tool_turn:
        message["tool_calls"] = [tool_call]
    if not body.get("stream"):
        return "application/json", json.dumps(
            {
                **envelope,
                "object": "chat.completion",
                "choices": [
                    {"index": 0, "message": message, "finish_reason": finish_reason}
                ],
            }
        ).encode()

    first_word, rest = reasoning.split(" ", 1)
    deltas: list[dict[str, object]] = [
        {"role": "assistant", "reasoning_content": first_word},
        {"reasoning_content": " " + rest},
        {"content": content},
    ]
    if is_tool_turn:
        deltas.append({"tool_calls": [{"index": 0, **tool_call}]})

    chunks = [
        {
            **envelope,
            "object": "chat.completion.chunk",
            "choices": [
                {
                    "index": 0,
                    "delta": delta,
                    "finish_reason": None if delta else finish_reason,
                }
            ],
        }
        for delta in [*deltas, {}]
    ]
    sse = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
    return "text/event-stream", (sse + "data: [DONE]\n\n").encode()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stream", "use_async", "echo_reasoning", "extra_body"),
    [
        pytest.param(True, False, False, {}, id="sync-stream"),
        pytest.param(True, True, True, {}, id="async-stream-echo"),
        pytest.param(False, False, False, {}, id="non-stream"),
        pytest.param(True, False, False, {"reasoning_effort": "high"}, id="extra-body"),
    ],
)
async def test_self_hosted_reasoning_survives_conversation_history(
    endpoint, tmp_path, stream, use_async, echo_reasoning, extra_body
):
    base, requests = endpoint
    llm = LLM(
        model="openai/self-hosted-chat",
        base_url=base.removesuffix("/v1") + "/reasoning/v1",
        api_key="local-test",
        num_retries=0,
        stream=stream,
        reasoning_effort="high",
        temperature=0.6,
        capability_overrides=(
            {"supports_reasoning_effort": True, "send_reasoning_content": True}
            if echo_reasoning
            else {}
        ),
        litellm_extra_body=extra_body,
    )
    assert llm.model_info is None
    agent = Agent(llm=llm, tools=[], include_default_tools=["ThinkTool"])
    conversation = Conversation(
        agent=agent,
        workspace=str(tmp_path),
        persistence_dir=str(tmp_path / "conversations"),
        visualizer=None,
    )
    try:
        conversation.send_message("Check the result.")
        if use_async:
            await conversation.arun()
        else:
            conversation.run()

        assert len(requests) == 2
        assert conversation.state.persistence_dir is not None
        events = EventLog(LocalFileStore(conversation.state.persistence_dir))
        action = next(event for event in events if isinstance(event, ActionEvent))
        assert action.reasoning_content == "Consider the request."
        reply = next(
            event
            for event in events
            if isinstance(event, MessageEvent) and event.source == "agent"
        )
        assert reply.llm_message.reasoning_content == "Check the result."
        assert "Consider the request." in action.visualize.plain
        assert "Check the result." in reply.visualize.plain
        for send_reasoning_content in (False, True):
            serialized = reply.to_llm_message().to_chat_dict(
                cache_enabled=False,
                vision_enabled=False,
                function_calling_enabled=True,
                force_string_serializer=False,
                send_reasoning_content=send_reasoning_content,
            )
            assert serialized.get("reasoning_content") == (
                "Check the result." if send_reasoning_content else None
            )
        history = next(msg for msg in requests[1]["messages"] if msg.get("tool_calls"))
        assert history.get("reasoning_content") == (
            "Consider the request." if echo_reasoning else None
        )
        assert requests[0].get("reasoning_effort") == (
            "high" if echo_reasoning or extra_body else None
        )
        assert requests[0]["temperature"] == 0.6
    finally:
        conversation.close()


def messages(role):
    content = [TextContent(text="Read this image."), ImageContent(image_urls=[IMAGE])]
    result = [
        Message(role="system", content=[TextContent(text="You are a test assistant.")]),
        Message(role="user", content=[TextContent(text="Inspect the screenshot.")]),
    ]
    if role == "user":
        result[-1] = Message(role="user", content=content)
    else:
        result += [
            Message(
                role="assistant",
                tool_calls=[
                    MessageToolCall(
                        id="call_image",
                        name="screenshot",
                        arguments="{}",
                        origin="completion",
                    )
                ],
            ),
            Message(
                role="tool",
                content=content,
                tool_call_id="call_image",
                name="screenshot",
            ),
        ]
    return result


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("role", ["user", "tool"])
@pytest.mark.parametrize(
    "model",
    [
        "openai/deepseek-v4.1-flash",
        "litellm_proxy/deepseek-v4.1-flash",
        "openai/minimax-m3",
        "openai/qwen3.6-plus",
        "openai/kimi-k3",
    ],
)
async def test_image_reaches_http_boundary(endpoint, use_async, role, model):
    base, requests = endpoint
    llm = LLM(
        model=model,
        base_url=base,
        api_key="local-test",
        num_retries=0,
        reasoning_effort=None,
        capability_overrides={"supports_vision": True},
    )
    if use_async:
        await llm.acompletion(messages(role))
    else:
        llm.completion(messages(role))
    assert len(requests) == 1
    parts = requests[0]["messages"][-1]["content"]
    assert isinstance(parts, list)
    assert any(
        p.get("type") == "image_url" and p["image_url"]["url"] == IMAGE for p in parts
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("role", ["user", "tool"])
async def test_native_deepseek_adapter_must_deliver_or_reject_images(
    endpoint, use_async, role
):
    base, requests = endpoint
    retries = []
    llm = LLM(
        model="deepseek/deepseek-v4.1-flash",
        base_url=base,
        api_key="local-test",
        num_retries=2,
        retry_min_wait=0,
        retry_max_wait=0,
        retry_listener=lambda attempt, _total, _error: retries.append(attempt),
        reasoning_effort=None,
    )
    try:
        if use_async:
            await llm.acompletion(messages(role))
        else:
            llm.completion(messages(role))
    except Exception as error:
        # Resending cannot restore the images, so this is the caller's error to
        # fix, not a provider outage to retry.
        assert isinstance(error, LLMBadRequestError)
        assert "discarded image content" in str(error)
        assert not retries
        assert not requests
    else:
        assert len(requests) == 1
        assert any(
            p.get("type") == "image_url" for p in requests[0]["messages"][-1]["content"]
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_canonical_identity_does_not_rewrite_transport(endpoint, use_async):
    base, requests = endpoint
    llm = LLM(
        model="openai/custom-deployment",
        model_canonical_name="deepseek/deepseek-v4.1-flash",
        base_url=base,
        api_key="local-test",
        num_retries=0,
        reasoning_effort=None,
    )
    if use_async:
        await llm.acompletion(messages("user"))
    else:
        llm.completion(messages("user"))
    assert requests[0]["model"] == "custom-deployment"
    assert any(
        p.get("type") == "image_url" for p in requests[0]["messages"][-1]["content"]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("api_mode", ["chat", "responses"])
async def test_disabled_vision_rejects_request_but_not_token_count(
    endpoint, use_async, api_mode
):
    base, requests = endpoint
    llm = LLM(
        model="openai/gpt-4o",
        base_url=base,
        api_key="local-test",
        num_retries=0,
        disable_vision=True,
        api_mode=api_mode,
    )
    inputs = messages("user")
    assert llm.get_token_count(inputs) > 0
    with pytest.raises(Exception, match="Image-bearing request cannot be sent"):
        if use_async:
            await llm.agenerate(inputs)
        else:
            llm.generate(inputs)
    assert not requests


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "model", ["anthropic/claude-opus-5", "anthropic/claude-sonnet-5"]
)
async def test_anthropic_default_output_budget_is_bounded(endpoint, use_async, model):
    base, requests = endpoint
    llm = LLM(
        model=model,
        base_url=base,
        api_key="local-test",
        num_retries=0,
        reasoning_effort=None,
    )
    inputs = messages("user")[:1] + [
        Message(role="user", content=[TextContent(text="Say ok.")])
    ]
    if use_async:
        await llm.acompletion(inputs)
    else:
        llm.completion(inputs)
    assert len(requests) == 1
    assert 0 < requests[0]["max_tokens"] <= 16384
