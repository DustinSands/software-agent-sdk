"""Tests for TerminalTool subclass."""

import platform
import tempfile
from uuid import uuid4

import pytest
from jsonschema import Draft202012Validator
from pydantic import SecretStr, ValidationError

from openhands.sdk.agent import Agent
from openhands.sdk.conversation.state import ConversationState
from openhands.sdk.llm import LLM
from openhands.sdk.workspace import LocalWorkspace
from openhands.tools.terminal import (
    TerminalAction,
    TerminalObservation,
    TerminalTool,
)


def _create_test_conv_state(temp_dir: str) -> ConversationState:
    """Helper to create a test conversation state."""
    llm = LLM(model="gpt-4o-mini", api_key=SecretStr("test-key"), usage_id="test-llm")
    agent = Agent(llm=llm, tools=[])
    return ConversationState.create(
        id=uuid4(),
        agent=agent,
        workspace=LocalWorkspace(working_dir=temp_dir),
    )


def test_bash_tool_initialization():
    """Test that TerminalTool initializes correctly."""
    with tempfile.TemporaryDirectory() as temp_dir:
        conv_state = _create_test_conv_state(temp_dir)
        tools = TerminalTool.create(conv_state)
        tool = tools[0]

        # Check that the tool has the correct name and properties
        assert tool.name == "terminal"
        assert tool.executor is not None
        assert tool.action_type == TerminalAction


def test_bash_tool_with_username():
    """Test that TerminalTool initializes correctly with username."""
    with tempfile.TemporaryDirectory() as temp_dir:
        conv_state = _create_test_conv_state(temp_dir)
        tools = TerminalTool.create(conv_state, username="testuser")
        tool = tools[0]

        # Check that the tool has the correct name and properties
        assert tool.name == "terminal"
        assert tool.executor is not None
        assert tool.action_type == TerminalAction


def test_bash_tool_execution():
    """Test that TerminalTool can execute commands."""
    with tempfile.TemporaryDirectory() as temp_dir:
        conv_state = _create_test_conv_state(temp_dir)
        tools = TerminalTool.create(conv_state)
        tool = tools[0]

        # Create an action
        action = TerminalAction(command="echo 'Hello, World!'")

        # Execute the action
        result = tool(action)

        # Check the result
        assert result is not None
        assert isinstance(result, TerminalObservation)
        assert "Hello, World!" in result.text


def test_bash_tool_working_directory():
    """Test that TerminalTool respects the working directory."""
    with tempfile.TemporaryDirectory() as temp_dir:
        conv_state = _create_test_conv_state(temp_dir)
        tools = TerminalTool.create(conv_state)
        tool = tools[0]

        # Create an action to check current directory
        action = TerminalAction(command="pwd")

        # Execute the action
        result = tool(action)

        # Check that the working directory is correct
        assert isinstance(result, TerminalObservation)
        assert temp_dir in result.text


def test_bash_tool_to_openai_tool():
    """Test that TerminalTool can be converted to OpenAI tool format."""
    with tempfile.TemporaryDirectory() as temp_dir:
        conv_state = _create_test_conv_state(temp_dir)
        tools = TerminalTool.create(conv_state)
        tool = tools[0]

        # Convert to OpenAI tool format
        openai_tool = tool.to_openai_tool()

        # Check the format
        assert openai_tool["type"] == "function"
        assert openai_tool["function"]["name"] == "terminal"
        assert "description" in openai_tool["function"]
        assert "parameters" in openai_tool["function"]


@pytest.mark.parametrize("add_risk", [False, True])
def test_terminal_strict_schema_preserves_action_arguments(add_risk):
    tool = TerminalTool(description="Run a command", action_type=TerminalAction)
    out = tool.to_responses_tool(strict=True, add_security_risk_prediction=add_risk)

    assert out["strict"] is True
    schema = out["parameters"]
    assert schema is not None
    assert schema["additionalProperties"] is False
    assert schema["required"] == ["command"]
    props = schema["properties"]
    assert isinstance(props, dict)
    assert props["summary"]["type"] == "string"
    assert props["is_input"]["default"] is False
    assert props["reset"]["default"] is False
    assert props["timeout"]["default"] is None
    assert ("security_risk" in props) == add_risk

    validator = Draft202012Validator(schema)
    for arguments in [
        {"command": "pwd"},
        {"command": "pwd", "timeout": None},
        {"command": "pwd", "timeout": 0.5},
    ]:
        assert validator.is_valid(arguments)
        action = tool.action_from_arguments(arguments)
        assert isinstance(action, TerminalAction)
        assert action.timeout == arguments.get("timeout")
        assert action.is_input is action.reset is False

    invalid = {"command": "pwd", "timeout": -1}
    assert not validator.is_valid(invalid)
    with pytest.raises(ValidationError, match="timeout"):
        tool.action_from_arguments(invalid)


@pytest.mark.skipif(
    platform.system() == "Windows",
    reason="This test uses POSIX shell environment variable syntax.",
)
def test_terminal_tool_client_env_is_session_scoped_and_schema_hidden(monkeypatch):
    """Test that client env config reaches the shell without becoming action input."""
    with tempfile.TemporaryDirectory() as temp_dir:
        monkeypatch.setenv("OH_CLIENT_ENV_TEST", "parent-value")
        conv_state = _create_test_conv_state(temp_dir)
        tools = TerminalTool.create(
            conv_state,
            terminal_type="subprocess",
            env={"OH_CLIENT_ENV_TEST": "client-value"},
        )
        tool = tools[0]
        assert tool.executor is not None

        properties = tool.action_type.model_json_schema()["properties"]
        assert "env" not in properties

        action = TerminalAction(command='printf "%s" "$OH_CLIENT_ENV_TEST"')
        result = tool(action)
        assert isinstance(result, TerminalObservation)
        assert "client-value" in result.text
        assert "parent-value" not in result.text

        tool(TerminalAction(command="", reset=True))
        result_after_reset = tool(action)
        assert isinstance(result_after_reset, TerminalObservation)
        assert "client-value" in result_after_reset.text

        tool.executor.close()


@pytest.mark.skipif(
    platform.system() == "Windows",
    reason="This test uses POSIX shell environment variable syntax.",
)
def test_terminal_tool_does_not_expose_observability_credentials(monkeypatch):
    credentials = (
        "LMNR_PROJECT_API_KEY",
        "OTEL_HEADERS",
        "OTEL_EXPORTER_OTLP_HEADERS",
        "OTEL_EXPORTER_OTLP_TRACES_HEADERS",
    )
    for key in credentials:
        monkeypatch.setenv(key, f"host-secret-{key}")
    monkeypatch.setenv("OH_SECRET_KEY", "host-cipher-key")
    monkeypatch.setenv("OTEL_ENDPOINT", "https://collector.example.test")

    with tempfile.TemporaryDirectory() as temp_dir:
        conv_state = _create_test_conv_state(temp_dir)
        tool = TerminalTool.create(
            conv_state,
            terminal_type="subprocess",
            env={"OTEL_HEADERS": "client-secret", "OH_SECRET_KEY": "client-key"},
        )[0]
        assert tool.executor is not None
        try:
            names = (*credentials, "OH_SECRET_KEY")
            values = " ".join(f"${{{name}-unset}}" for name in names)
            result = tool(TerminalAction(command=f'printf "%s\\n" {values}'))
            assert isinstance(result, TerminalObservation)
            assert result.text.count("unset") >= len(names)
            assert (
                "https://collector.example.test"
                in tool(TerminalAction(command='printf "%s" "$OTEL_ENDPOINT"')).text
            )
            for secret in (
                "host-secret-",
                "host-cipher-key",
                "client-secret",
                "client-key",
            ):
                assert secret not in result.text
        finally:
            tool.executor.close()


def test_terminal_tool_client_env_rejects_invalid_names():
    """Test that client env keys must be valid shell environment names."""
    with tempfile.TemporaryDirectory() as temp_dir:
        conv_state = _create_test_conv_state(temp_dir)
        with pytest.raises(ValueError, match="Invalid terminal environment"):
            TerminalTool.create(conv_state, env={"INVALID-NAME": "value"})
