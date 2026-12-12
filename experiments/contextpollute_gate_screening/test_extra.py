"""Check packed tool-name scoring against independent teacher forcing with real Qwen tokenizer."""
from unittest.mock import patch
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM,AutoTokenizer
from screen_data import MODEL,load_data,inputs,VIEWS,tokenize
from probe_routes import measure,pack,probe,prefill,ARMS
from run_r3_voi_counterfactual_gate import VoIBilinearGate

@torch.no_grad()
def main():
    torch.manual_seed(21)
    val,test=load_data()
    tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True)
    model=Qwen3ForCausalLM(Qwen3Config(vocab_size=151936,hidden_size=16,intermediate_size=32,
         num_hidden_layers=3,num_attention_heads=2,num_key_value_heads=1,head_dim=8,
         rope_theta=1000000.,max_position_embeddings=40960,attn_implementation="sdpa")).eval()
    meta=dict(sc_mean=torch.zeros(5),sc_std=torch.ones(5),calibrated_tau=.5)
    gate=(VoIBilinearGate(16).eval(),meta)
    with patch.object(model,"generate",side_effect=AssertionError("no generation")), \
         patch.object(model,"forward",side_effect=AssertionError("no decode")):
        ids=[1,3,5,7]
        _,kv,_=prefill(model,ids,False)
        plan=pack(tok,["foo","foo_bar","book.a_room","book.a_flight"],ids[-1])
        got=probe(model,kv,ids[-1],plan)
        seq,k,_,pred=plan
        for i,(_,tail) in enumerate(pred):
            path=ids[:-1]+seq[:k]+tail[:-1]
            h=model.model(input_ids=torch.tensor([path])).last_hidden_state[0,-len(tail):]
            ref=model.lm_head(h).log_softmax(-1)[range(len(tail)),tail].sum()
            torch.testing.assert_close(got[i],ref,atol=1e-4,rtol=1e-5)
        print("PASS packed names match separate teacher forcing")
        labels=measure(model,tok,*inputs(val[0],VIEWS[0]),val_name=val[0]["gold_action"]["tool_name"],check=True)
        assert labels
        print("PASS R3 source features",len(labels))
        for view in VIEWS:
            r=measure(model,tok,*inputs(test[0],view),gate=gate,check=True)
            assert r["generated_tokens"]==0 and set(r["selected"])==set(ARMS)
            print("PASS",view,r["n_units"],r["r9_user_tokens"],"user tokens, zero generation")

if __name__=="__main__":
    main()
