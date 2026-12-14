import pytest

from openhands.sdk import LLM, LLMProfileStore, OpenHandsAgentSettings
from openhands.sdk.llm import Message, TextContent
from openhands.sdk.tool.client_tool import ClientTool, ClientToolSpec


def test_strict_tool_calling_round_trips_through_profile_and_settings(tmp_path):
    llm = LLM(model="openai/gpt-4o", strict_tool_calling=True)
    assert LLM.model_validate_json(llm.model_dump_json()).strict_tool_calling is True
    assert LLM.model_validate({"model": llm.model}).strict_tool_calling is False

    store = LLMProfileStore(base_dir=tmp_path)
    store.save("strict", llm)
    assert store.load("strict").strict_tool_calling is True

    settings = OpenHandsAgentSettings(llm=llm)
    restored = OpenHandsAgentSettings.from_persisted(settings.model_dump(mode="json"))
    assert restored.create_agent().llm.strict_tool_calling is True


@pytest.mark.parametrize("api_mode", ["chat", "responses"])
def test_strict_tool_calling_rejects_incompatible_tool(api_mode):
    llm = LLM(model="openai/gpt-4o", strict_tool_calling=True, api_mode=api_mode)
    tool = ClientTool.from_spec(ClientToolSpec(name="open_root", description="Test"))
    messages = [Message(role="system", content=[TextContent(text="Assist the user.")])]

    with pytest.raises(
        ValueError, match="open_root.*strict tool calling.*additionalProperties"
    ):
        llm.generate(messages, tools=[tool])


@pytest.mark.parametrize(
    ("model", "native_tool_calling", "error"),
    [
        ("openai/gpt-4o", False, "requires native_tool_calling"),
        ("anthropic/claude-sonnet-4-5", True, "provider 'anthropic' is unsupported"),
    ],
)
def test_strict_tool_calling_rejects_unsupported_transport(
    model, native_tool_calling, error
):
    llm = LLM(
        model=model,
        api_mode="chat",
        native_tool_calling=native_tool_calling,
        strict_tool_calling=True,
    )
    tool = ClientTool.from_spec(ClientToolSpec(name="test_tool", description="Test"))
    messages = [Message(role="system", content=[TextContent(text="Assist the user.")])]

    with pytest.raises(ValueError, match=error):
        llm.generate(messages, tools=[tool])
