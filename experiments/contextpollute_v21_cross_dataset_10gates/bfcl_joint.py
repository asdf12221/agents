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
    import uuid,threading
    audit=threading.local()
    class TaggedHandler(OpenAICompletionsHandler):
        def _pre_query_processing_FC(self,inference_data,test_entry):
            info=super()._pre_query_processing_FC(inference_data,test_entry)
            info["_audit_id"]=test_entry["id"]
            info["_attempt"]=uuid.uuid4().hex
            info["_request"]=0
            return info
        def _query_FC(self,inference_data):
            inference_data["_request"]+=1
            audit.headers={"X-BFCL-ID":inference_data["_audit_id"],"X-Attempt":inference_data["_attempt"],
                           "X-Request":str(inference_data["_request"])}
            return super()._query_FC(inference_data)
        def generate_with_backoff(self,**kwargs):
            return super().generate_with_backoff(**kwargs,extra_headers=audit.headers)
    # Use the shared chat-completions transport and the actual local model ID.
    key=sys.argv[sys.argv.index("--model")+1]
    allowed=("Qwen/Qwen3-4B-FC","NousResearch/Hermes-3-Llama-3.1-8B-FC")
    if key not in allowed:
        raise ValueError("Unexpected registry key")
    template=MODEL_CONFIG_MAPPING["Qwen/Qwen3-8B-FC"]
    base=key[:-3]
    MODEL_CONFIG_MAPPING[key]=replace(template,model_name=base,display_name=base+" (local FC)",
        model_handler=TaggedHandler,url="https://huggingface.co/"+base)
    cli()

if __name__=="__main__":
    main()
