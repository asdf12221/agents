"""Official single-thread BFCL client. Log dialog boundaries separately for recovery."""
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlparse
import json
import os
import sys

if __name__ == "__main__":
    dest = Path(os.environ["BFCL_PROJECT_ROOT"])
    url = urlparse(os.environ["OPENAI_BASE_URL"])
    if (not dest.is_absolute() or (dest/".env").exists() or url.hostname != "127.0.0.1"
            or url.scheme != "http" or url.path != "/v1" or not url.port):
        raise ValueError("Expected isolated local project and loopback model")
    os.environ.update(OPENAI_API_KEY="local-bfcl", NO_PROXY="127.0.0.1,localhost", CUDA_VISIBLE_DEVICES="")
    os.environ.pop("OPENAI_DEFAULT_HEADERS", None)
    from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING
    from bfcl_eval.model_handler.api_inference.openai_completion import OpenAICompletionsHandler
    from bfcl_eval.__main__ import cli

    class Tracked(OpenAICompletionsHandler):
        def _pre_query_processing_FC(self, inference_data, test_entry):
            data = super()._pre_query_processing_FC(inference_data, test_entry)
            trace = dest / "trace.jsonl"
            offset = trace.stat().st_size if trace.exists() else 0
            with (dest/"attempts.jsonl").open("a") as f:
                f.write(json.dumps(dict(id=test_entry["id"], offset=offset)) + "\n")
            return data

    key = "Qwen/Qwen3-8B-FC"
    MODEL_CONFIG_MAPPING[key] = replace(MODEL_CONFIG_MAPPING[key], model_handler=Tracked)
    cli()
