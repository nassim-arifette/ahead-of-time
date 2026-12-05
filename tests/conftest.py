"""Tests are offline: keep them from exporting spans to the real Langfuse project named in .env.

Set before anything imports aot.llm (python-dotenv does not override variables already set)."""
import os

os.environ["LANGFUSE_TRACING_ENABLED"] = "false"
