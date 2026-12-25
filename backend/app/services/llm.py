from anthropic import Anthropic
from google import genai
from google.genai import types
from openai import OpenAI
SUGGESTED_MODELS = [
    "openai/gpt-4o-mini",
    "openai/gpt-4o",
    "anthropic/claude-haiku-4-5",
    "anthropic/claude-sonnet-4-5",
    "gemini/gemini-2.5-flash",
    "gemini/gemini-2.5-pro",
]
def parse_model_id(model_id: str) -> tuple[str, str]:
    """Split 'provider/model-name' into (provider, model_name)."""
    if "/" not in model_id:
        raise ValueError("Model must use 'provider/model' format, e.g. 'openai/gpt-4o-mini'.")
    provider, model_name = model_id.strip().split("/", 1)
    return provider.lower(), model_name.strip()
def chat_completion(
    *,
    model_id: str,
    api_key: str,
    system_prompt: str,
    user_message: str,
    temperature: float = 0.0,
) -> str:
    """Run a grounded text completion across OpenAI, Anthropic, or Gemini."""
    provider, model_name = parse_model_id(model_id)
    if provider == "openai":
        client = OpenAI(api_key=api_key)
        resp = client.chat.completions.create(
            model=model_name,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
        )
        return resp.choices[0].message.content or ""
    if provider == "anthropic":
        client = Anthropic(api_key=api_key)
        resp = client.messages.create(
            model=model_name,
            max_tokens=1200,
            temperature=temperature,
            system=system_prompt,
            messages=[{"role": "user", "content": user_message}],
        )
        text_blocks = [b.text for b in resp.content if getattr(b, "type", "") == "text"]
        return "\n".join(text_blocks)
    if provider == "gemini":
        client = genai.Client(api_key=api_key)
        resp = client.models.generate_content(
            model=model_name,
            contents=user_message,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
            ),
        )
        return resp.text or ""
    raise ValueError(f"Unsupported provider '{provider}'. Use openai, anthropic, or gemini.")
def test_tool_calling(model_id: str, api_key: str) -> tuple[bool, str]:
    """Send one tiny tool-calling request to verify the key AND model tool support."""
    if not api_key.strip():
        return False, "Please enter an API key first."
    try:
        provider, model_name = parse_model_id(model_id)
        if provider == "openai":
            client = OpenAI(api_key=api_key)
            resp = client.chat.completions.create(
                model=model_name,
                max_tokens=60,
                messages=[{"role": "user", "content": "Call the ping tool with message 'ok'."}],
                tools=[
                    {
                        "type": "function",
                        "function": {
                            "name": "ping",
                            "description": "Simple connectivity test tool.",
                            "parameters": {
                                "type": "object",
                                "properties": {"message": {"type": "string"}},
                                "required": ["message"],
                            },
                        },
                    }
                ],
                tool_choice="required",
            )
            called = bool(resp.choices[0].message.tool_calls)
        elif provider == "anthropic":
            client = Anthropic(api_key=api_key)
            resp = client.messages.create(
                model=model_name,
                max_tokens=100,
                messages=[{"role": "user", "content": "Call the ping tool with message 'ok'."}],
                tools=[
                    {
                        "name": "ping",
                        "description": "Simple connectivity test tool.",
                        "input_schema": {
                            "type": "object",
                            "properties": {"message": {"type": "string"}},
                            "required": ["message"],
                        },
                    }
                ],
                tool_choice={"type": "any"},
            )
            called = any(getattr(b, "type", "") == "tool_use" for b in resp.content)
        elif provider == "gemini":
            client = genai.Client(api_key=api_key)
            ping_decl = types.FunctionDeclaration(
                name="ping",
                description="Simple connectivity test tool.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={"message": types.Schema(type=types.Type.STRING)},
                    required=["message"],
                ),
            )
            resp = client.models.generate_content(
                model=model_name,
                contents="Call the ping tool with message 'ok'.",
                config=types.GenerateContentConfig(
                    tools=[types.Tool(function_declarations=[ping_decl])],
                    tool_config=types.ToolConfig(
                        function_calling_config=types.FunctionCallingConfig(
                            mode=types.FunctionCallingConfigMode.ANY
                        )
                    ),
                ),
            )
            called = bool(resp.function_calls)
        else:
            return False, f"Unsupported provider '{provider}'. Use openai, anthropic, or gemini."
        if called:
            return True, f"Connected — `{model_id}` can call tools."
        return False, f"Connected, but `{model_id}` did not return a tool call."
    except Exception as exc:
        return False, f"Connection failed: {exc}"