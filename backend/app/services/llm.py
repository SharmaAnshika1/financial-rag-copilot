from anthropic import Anthropic
from google import genai
from google.genai import types
from openai import OpenAI
SUGGESTED_MODELS = [
    "anthropic/claude-haiku-5-5",
    "anthropic/claude-sonnet-5-6",
    "anthropic/claude-opus-5-6",
    "anthropic/claude-fable-5-2",
    "openai/gpt-6-luna",
    "openai/gpt-6.1-terra",
    "openai/gpt-6.2-sol",
    "openai/gpt-6.3-astra",
    "gemini/gemini-3.5-flash-lite",
    "gemini/gemini-3.8-flash",
    "gemini/gemini-4-hydrogen",
    "gemini/gemini-helium",
]
def parse_model_id(model_id: str) -> tuple[str, str]:
    """Split 'provider/model-name' into (provider, model_name)."""
    if "/" not in model_id:
        raise ValueError("Model must use 'provider/model' format, e.g. 'openai/gpt-4o-mini'.")
    provider, model_name = model_id.strip().split("/", 1)
    return provider.lower(), model_name.strip()
def format_provider_error(exc: Exception) -> str:
    """Turn raw provider SDK errors into plain, safe messages (never leak the API key)."""
    if isinstance(exc, ValueError):
        return str(exc)

    status = getattr(exc, "status_code", None)
    msg = str(exc).lower()

    if status == 401 or any(w in msg for w in ("api key", "authentication", "unauthorized")):
        return "Invalid API key. Check your key and try again."
    if status == 403 or "does not have access" in msg:
        return "Your account does not have access to this model. Try another model from the list."
    if status == 404 or any(w in msg for w in ("not found", "does not exist", "unknown model")):
        return "Model not found. Check the spelling of the model name."
    if status == 402 or any(w in msg for w in ("quota", "credit", "billing", "balance")):
        return "Your provider account has no remaining credits or quota."
    if status == 429 or "rate limit" in msg:
        return "Too many requests right now. Wait a moment and try again."
    return "Could not connect to the AI provider. Check your key and model name."
def test_tool_calling(model_id: str, api_key: str) -> tuple[bool, str]:
    """Send one tiny tool-calling request to verify the key AND model tool support."""
    if not api_key.strip():
        return False, "Please enter an API key first."
    try:
        provider, model_name = parse_model_id(model_id)
        if provider == "openai":
            client = OpenAI(api_key=api_key)
            resp = client.responses.create(
                model=model_name,
                max_output_tokens=2000,
                input="Call the ping tool with message 'ok'.",
                tools=[
                    {
                        "type": "function",
                        "name": "ping",
                        "description": "Simple connectivity test tool.",
                        "parameters": {
                            "type": "object",
                            "properties": {"message": {"type": "string"}},
                            "required": ["message"],
                        },
                    }
                ],
            )
            called = any(getattr(item, "type", "") == "function_call" for item in resp.output)
        elif provider == "anthropic":
            client = Anthropic(api_key=api_key)
            resp = client.messages.create(
                model=model_name,
                max_tokens=2000,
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
        return False, format_provider_error(exc)