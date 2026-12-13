"""Use the installed BFCL runner/checker with the local chat-completions adapter."""
import os
import sys
from pathlib import Path
from dataclasses import replace
from urllib.parse import urlparse

def main():
    if len(sys.argv)<3 or sys.argv[1] not in ("generate","evaluate"):
        raise SystemExit("Expected generate/evaluate and BFCL options")
    endpoint = urlparse(os.environ["OPENAI_BASE_URL"])
    if endpoint.hostname != "127.0.0.1" or endpoint.scheme!="http" or endpoint.path!="/v1" or not endpoint.port:
        raise ValueError("Only loopback chat completions are supported")
    project = Path(os.environ["BFCL_PROJECT_ROOT"])
    if not project.is_absolute() or (project/".env").exists():
        raise ValueError("Use isolated, absolute BFCL_PROJECT_ROOT without a .env")
    os.environ.update(OPENAI_API_KEY="local-v17", NO_PROXY="127.0.0.1,localhost", CUDA_VISIBLE_DEVICES="")
    os.environ.pop("OPENAI_DEFAULT_HEADERS",None)
    from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING
    from bfcl_eval.model_handler.api_inference.openai_completion import OpenAICompletionsHandler
    from bfcl_eval.__main__ import cli
    # Keep the Qwen model ID and FC semantics, replace only the transport.
    key="Qwen/Qwen3-8B-FC"
    MODEL_CONFIG_MAPPING[key]=replace(MODEL_CONFIG_MAPPING[key], model_handler=OpenAICompletionsHandler)
    cli()

if __name__=="__main__":
    main()
