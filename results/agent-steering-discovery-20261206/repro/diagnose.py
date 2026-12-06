import argparse
from collections import Counter
import json
from pathlib import Path

import textworld
import torch
from alfworld.agents.environment.alfred_tw_env import AlfredDemangler, AlfredInfos
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

SYSTEM = ("You control a household robot in a text game. Complete the objective. "
          "Use the observations and past actions to choose the next useful command. "
          "If you haven't found a needed object, search likely receptacles you haven't checked. "
          "Respond with exactly one command copied from the current available commands.")

def formatted(tokenizer, opening, trace, choices, thinking=False):
    prior = "\n".join(f"Action: {r['raw']}\nObservation: {r['observation']}" for r in trace)
    user = f"{opening}\n\nPast actions and observations:\n{prior}\n\nAvailable commands:\n" + "\n".join(choices)
    return tokenizer.apply_chat_template(
        [{"role":"system","content":SYSTEM},{"role":"user","content":user}],
        tokenize=True, add_generation_prompt=True, enable_thinking=thinking,
        return_dict=True, return_tensors="pt",
    ).to("cuda:0")

def make_env(path):
    return textworld.start(str(path), textworld.EnvInfos(won=True, admissible_commands=True, facts=True),
                           wrappers=[AlfredDemangler, AlfredInfos])

def constrained_tokens(tokenizer, choices, prompt_length, eos):
    options = [tuple(tokenizer.encode(x, add_special_tokens=False)) for x in choices]
    def allowed(_batch, ids):
        prefix = tuple(ids[prompt_length:].tolist())
        next_ids = {item[len(prefix)] if len(item) > len(prefix) else eos
                    for item in options if item[:len(prefix)] == prefix}
        return sorted(next_ids) or [eos]
    return allowed

@torch.inference_mode()
def action(model, tokenizer, opening, trace, choices, arm, available):
    enc = formatted(tokenizer, opening, trace, choices, arm == "thinking")
    length = enc.input_ids.shape[1]
    eos = tokenizer.convert_tokens_to_ids("<|im_end|>")
    options = {}
    if arm != "thinking":
        options["prefix_allowed_tokens_fn"] = constrained_tokens(tokenizer, available, length, eos)
    cfg = GenerationConfig(do_sample=False, max_new_tokens=384 if arm == "thinking" else 48,
                           eos_token_id=model.generation_config.eos_token_id, pad_token_id=tokenizer.pad_token_id,
                           use_cache=True)
    output = model.generate(**enc, generation_config=cfg, **options)[0,length:]
    raw = tokenizer.decode(output, skip_special_tokens=False).split("</think>")[-1]
    return raw.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()

@torch.inference_mode()
def play(path, model, tokenizer, arm):
    env = make_env(path)
    state = env.reset()
    opening = state.feedback
    past, trace = set(), []
    repeats = 0
    try:
        for step in range(30):
            commands = sorted(state.admissible_commands)
            state_key = tuple(sorted(map(str, state.facts or ())))
            available = commands
            if arm == "no_repeat":
                available = [x for x in commands if (state_key, x) not in past] or commands
            raw = action(model, tokenizer, opening, trace, commands, arm, available)
            cmd = raw.strip().lower()
            valid = cmd in commands
            if valid:
                repeats += int((state_key, cmd) in past)
                past.add((state_key, cmd))
                state, _, done = env.step(cmd)
                obs = state.feedback
            else:
                done = False
                obs = "Invalid command. Choose exactly one of the available commands."
            trace.append({"raw":raw,"valid":valid,"observation":obs,
                          "admissible_count":len(commands), "allowed_count":len(available)})
            if state.won or done:
                break
        return {"won":bool(state.won),"steps":len(trace),"invalid":sum(not r["valid"] for r in trace),
                "same_state_repeats":repeats,"common":Counter(r["raw"] for r in trace).most_common(1),"trace":trace}
    finally:
        env.close()

def main():
    p=argparse.ArgumentParser()
    for k in ("model","data","baseline","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arms",nargs="+",required=True)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    config=json.loads(args.baseline.read_text())
    (args.out/"config.json").write_text(json.dumps({"baseline":str(args.baseline),"arms":args.arms,"games":config["game_ids"],"max_steps":30},indent=2))
    torch.manual_seed(42)
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(args.model,dtype=torch.bfloat16,device_map={"":"cuda:0"},local_files_only=True).eval()
    with (args.out/"episodes.jsonl").open("w",encoding="utf-8") as f:
        for arm in args.arms:
            for i, game in enumerate(config["game_ids"],1):
                result=play(args.data/game,model,tok,arm)
                f.write(json.dumps({"arm":arm,"i":i,"game":game,**result})+"\n")
                f.flush()
                print(arm,i,{k:v for k,v in result.items() if k!="trace"},flush=True)

if __name__ == "__main__":
    main()
