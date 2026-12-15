"""
config.py - keys, clients and the model menu.

Topics: .env keys (W1 D1), OpenAI-compatible endpoints via base_url (W1 D2, W2 D1),
Ollama running locally (W1 D2), OpenRouter as a router (W2 D1).
"""
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)  # keys live in .env, never in code

# One OpenAI client per provider. Only base_url and api_key change:
# that's the whole trick of "OpenAI-compatible endpoints".
CLIENTS = {}
if os.getenv("OPENAI_API_KEY"):
    CLIENTS["openai"] = OpenAI()
if os.getenv("ANTHROPIC_API_KEY"):
    CLIENTS["anthropic"] = OpenAI(base_url="https://api.anthropic.com/v1/",
                                  api_key=os.getenv("ANTHROPIC_API_KEY"))
if os.getenv("GOOGLE_API_KEY"):
    CLIENTS["gemini"] = OpenAI(base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                               api_key=os.getenv("GOOGLE_API_KEY"))
if os.getenv("OPENROUTER_API_KEY"):
    CLIENTS["openrouter"] = OpenAI(base_url="https://openrouter.ai/api/v1",
                                   api_key=os.getenv("OPENROUTER_API_KEY"))
# Ollama needs no real key; it must be running (`ollama serve`) with the model pulled.
CLIENTS["ollama"] = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

# label shown in the UI -> (provider, model name, supports reasoning_effort?)
# If a model name stops working, swap in that provider's current one.
ALL_MODELS = {
    "GPT-6 Luna (OpenAI)":        ("openai", "gpt-6-luna", True),
    "Claude Sonnet 5.5":          ("anthropic", "claude-sonnet-5-5", False),
    "Claude Haiku 4.5 (cheap)":   ("anthropic", "claude-haiku-4-5", False),
    "Gemini 3.1 Flash Lite":      ("gemini", "gemini-3.1-flash-lite", False),
    "GLM 4.5 (OpenRouter)":       ("openrouter", "z-ai/glm-4.5", False),
    "Llama 3.2 (local, Ollama)":  ("ollama", "llama3.2", False),
}
# Only offer models whose provider has a key.
MODELS = {label: spec for label, spec in ALL_MODELS.items() if spec[0] in CLIENTS}
DEFAULT_MODEL = next(iter(MODELS))


def call_args(label, messages, effort=None, **extra):
    """Build the keyword arguments for client.chat.completions.create."""
    provider, model, reasons = MODELS[label]
    args = {"model": model, "messages": messages, **extra}
    if reasons and effort:
        args["reasoning_effort"] = effort  # inference-time scaling (W2 D1)
    return CLIENTS[provider], args


def ask(label, messages, effort=None, **extra):
    """One non-streaming call. Returns the reply text."""
    client, args = call_args(label, messages, effort, **extra)
    response = client.chat.completions.create(**args)
    return response.choices[0].message.content


def stream(label, messages, effort=None):
    """Streaming call. Yields the reply text so far (what Gradio wants)."""
    client, args = call_args(label, messages, effort, stream=True)
    reply = ""
    for chunk in client.chat.completions.create(**args):
        if chunk.choices:
            reply += chunk.choices[0].delta.content or ""  # `or ""`: some chunks carry None
            yield reply
