"""Check R9 matched question tokens for all OOD views. No model weights required."""
import json
import sys
from pathlib import Path
from transformers import AutoTokenizer
from queue_v18 import DATA, MODEL
from route_utils import user_positions
from run_r4_r6_r10_counterfactual_probes import build_zero_history_messages

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"contextpollute_dual_gate_v3"))
from run_contextpollute_dual_gate_probe import render_chat


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    count, sizes, lengths = 0, [], []
    for line in DATA.read_text().splitlines():
        row=json.loads(line)
        tools=row.get("current_tools") or row.get("tools")
        for name in ("polluted_context","original_context"):
            msgs=row[name]
            queries=[]
            for hist in [msgs, build_zero_history_messages(msgs)]:
                text=render_chat(tokenizer,hist,tools,add_generation_prompt=True)
                prefix=tokenizer(text,add_special_tokens=False)["input_ids"][:-1]
                idx=user_positions(tokenizer,hist,tools,prefix)
                queries.append([prefix[i] for i in idx])
                lengths.append(len(prefix)+1)
            if queries[0] != queries[1]:
                raise ValueError((row["id"],name,"unmatched current user"))
            sizes.append(len(queries[0]))
            count += 1
    assert count == 1200
    print("PASS matched R9 tokens",count,"min/max query",min(sizes),max(sizes),"max sequence",max(lengths))


if __name__=="__main__":
    main()
