"""Offline tests of production prompts, metrics and all arms using tiny random networks."""
from joint_config import *
import torch
import tempfile

def tiny(model):
    from transformers import Qwen3Config,Qwen3ForCausalLM,LlamaConfig,LlamaForCausalLM
    from transformers import AutoConfig
    cfg=AutoConfig.from_pretrained(model,local_files_only=True)
    ctor=Qwen3ForCausalLM if cfg.model_type=="qwen3" else LlamaForCausalLM
    cfg.num_hidden_layers=4
    cfg.hidden_size=32
    cfg.intermediate_size=48
    cfg.num_attention_heads=4
    cfg.num_key_value_heads=2
    cfg.head_dim=8
    cfg._attn_implementation="sdpa"
    if hasattr(cfg,"layer_types"): cfg.layer_types=["full_attention"]*4
    return ctor(cfg).eval()

if __name__=="__main__":
    from run_v21_10gates_eval import build_parser,run_eval,score_prediction,resolve_arms
    from run_contextpollute_gated_eval import load_official_metrics,parse_action_compat
    from kv_geometry_core import segment_context_roles,get_rope_theta
    from transformers import AutoTokenizer
    from run_contextpollute_dual_gate_probe import compute_message_token_spans
    assert len(set(resolve_arms("all")))==30
    torch.manual_seed(20)
    r=rows(DATA)[0]
    a=r["gold_action"]
    gold="<tool_call>"+json.dumps(dict(name=a["tool_name"],arguments=a["arguments"]))+"</tool_call>"
    metrics=load_official_metrics(Path("third_party/Contextpollute"))
    for text,ok in [(gold,1),("No tool.",0)]:
        assert score_prediction(metrics,parse_action_compat,text,r)["behavior_correct"]==ok
    for tag,m in MODELS.items():
        tok=AutoTokenizer.from_pretrained(m,local_files_only=True)
        msgs=r["polluted_context"]
        ids,sp=compute_message_token_spans(tok,msgs,r.get("current_tools") or r["tools"])
        roles=segment_context_roles(msgs,sp,len(ids)-1)
        assert len(roles.hist_tool_spans)>0 and roles.system_schema_span and roles.last_user_span
        assert any(msgs[2]["tool_calls"][0]["function"]["name"] in t for t in roles.hist_tool_texts)
        with tempfile.TemporaryDirectory() as t:
            dest=Path(t)/"smoke.jsonl"
            cfg=build_parser().parse_args(["--data",str(DATA),"--model",m,"--out",str(dest),
                "--max-new-tokens","3","--max-samples","1","--cpu-smoke","--offload-base-kv","--resume"])
            run_eval(cfg)
            rr=rows(dest)
            assert [x["view"] for x in rr]==["polluted","clean"]
            assert all(x["seed_id"]==r["provenance"]["seed_id"] and list(x["arms"])==resolve_arms("all") for x in rr)
            first=dest.read_bytes()
            run_eval(cfg)
            assert first==dest.read_bytes()
            print("PASS",tag,"30 arms, two views, resume, correct official parser")
