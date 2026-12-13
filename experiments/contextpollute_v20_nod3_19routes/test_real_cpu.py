"""One-token dry run with each local checkpoint, using a short synthetic history. No formal outputs."""
import gc
from suite_config import *
from transformers import AutoModelForCausalLM, AutoTokenizer
from serve_v20_bfcl_mt import V20RuntimeEngine
from kv_geometry_core import ALL_METHODS, get_rope_theta
import torch

def main(tag):
    m=MODELS[tag]
    tok=AutoTokenizer.from_pretrained(m,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(m,dtype=torch.float32,device_map={"":"cpu"},
          local_files_only=True,attn_implementation="sdpa").eval()
    inv=get_rope_theta(model)
    assert torch.is_tensor(inv) and inv.numel()==64
    fn=dict(name="lookup",description="Return the local time.",parameters=dict(type="object",
         properties=dict(city=dict(type="string")),required=["city"]))
    tools=[dict(type="function",function=fn)]
    msgs=[dict(role="system",content="Use tools."),dict(role="user",content="Time in Rome?"),
          dict(role="assistant",content="",tool_calls=[dict(id="a",type="function",
               function=dict(name="lookup",arguments='{"city":"Rome"}'))]),
          dict(role="tool",tool_call_id="a",content='{"time":"12:10"}'),
          dict(role="user",content="And in Paris?")]
    print("loaded",tag,flush=True)
    for arm in ["vanilla","m2_freq_selective_rope","m15_scale_inv_phase_shift","m17_echo_triggered_loo",
                "m4_mass_budgeted_rope","m8_two_stage_tool_arg","m10_counterfactual_q_align","m18_online_induction_heads"]:
        e=V20RuntimeEngine(model,tok,arm,offload_base_kv=False)
        try:
            _,_,meta=e.generate(msgs,tools,max_tokens=1)
            assert meta["n_hist_tool_units"]==1
            if arm in ("m2_freq_selective_rope","m8_two_stage_tool_arg","m10_counterfactual_q_align",
                       "m15_scale_inv_phase_shift"):
                assert meta["triggered"]
            print("PASS",tag,arm,meta["prompt_tokens"],flush=True)
        finally:
            for h in e._handles:
                h.remove()

if __name__=="__main__":
    main(sys.argv[1])
