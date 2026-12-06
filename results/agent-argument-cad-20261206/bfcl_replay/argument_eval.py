"""Evaluate BFCL tool-return retrieval and conditional argument generation."""
import argparse
from collections import Counter
import json
from math import log
from pathlib import Path
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

WORD = re.compile(r"[A-Za-z0-9]+")
COMMON = {"the", "to", "from", "in", "and", "is", "a", "of", "for", "with", "this", "it"}


def words(text):
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    return [x for w in WORD.findall(spaced.lower()) if (x := w.removesuffix("s")) and x not in COMMON]


def chunks(history, tokenizer, width=96):
    out = []
    for index, message in enumerate(history):
        if message["role"] != "tool":
            continue
        encoded = tokenizer(message["content"], add_special_tokens=False)["input_ids"]
        for start in range(0, len(encoded), width):
            out.append((index, message["name"], tokenizer.decode(encoded[start:start+width])))
    return out


def lexical_ranks(candidates, query):
    docs = [Counter(words(name+" "+content)) for _, name, content in candidates]
    df = Counter(w for d in docs for w in d)
    avg = sum(sum(d.values()) for d in docs)/max(1,len(docs))
    scores = []
    for d in docs:
        size = sum(d.values())
        norm = 1.2*(0.25+0.75*size/max(1,avg))
        total = sum(log(1+(len(docs)-df[w]+0.5)/(df[w]+0.5)) * 2.2*d[w]/(d[w]+norm)
                    for w in set(query) if d[w])
        scores.append(total)
    return scores


def get_keys(text):
    return [raw for raw in re.findall(r'"([A-Za-z0-9_ -]{1,48})"\s*:',text)]


def key_match(field, text):
    canonical = words(field)
    keys = get_keys(text)
    if not canonical or not keys:
        return 0
    def measure(key):
        tokens = words(key)
        if tokens == canonical:
            return 2
        overlap = set(canonical)&set(tokens)-{"id","name","number","code","type"}
        return len(overlap)/len(canonical)
    return max(measure(key) for key in keys)


def select(row, tokenizer, k):
    events = row["history"]
    candidates = chunks(events, tokenizer)
    current_user = next(x["content"] for x in reversed(events) if x["role"] == "user")
    schema = row["schema"]
    query = words(row["tool"]+" "+row["field"]+" "+schema.get("description","")+" "+current_user)
    lexical = lexical_ranks(candidates, query)
    recent = list(range(len(candidates)))
    bm25 = sorted(recent, key=lambda i:(lexical[i],i))
    field = sorted(recent, key=lambda i:(lexical[i]+2.0*key_match(row["field"],candidates[i][2]),i))
    all_limited = recent[-40:]
    return {
        "full_40": [candidates[i] for i in all_limited],
        "recent": [candidates[i] for i in recent[-k:]],
        "bm25": [candidates[i] for i in sorted(bm25[-k:])],
        "schema": [candidates[i] for i in sorted(field[-k:])],
    }


def build(row, included, tokenizer):
    user_lines = []
    for msg in row["history"]:
        if msg["role"] in ("user","assistant"):
            text = tokenizer.encode(str(msg["content"]), add_special_tokens=False)[-320:]
            user_lines.append(msg["role"]+": "+tokenizer.decode(text))
    response_lines = [f"Tool {name} returned: {text}" for _,name,text in included]
    instr = (
        "Fill exactly one argument of the upcoming tool call using the conversation and recorded returns. "
        "Return a one-key JSON object whose key is the argument name. Never run tools.\n"
        + "\n".join(user_lines)
        + "\nEarlier tool returns in chronological order:\n"
        + "\n".join(response_lines)
        + f"\nUpcoming tool: {row['tool']}\nArgument: {row['field']}"
        + "\nArgument schema: "+json.dumps(row["schema"],ensure_ascii=False)
    )
    return tokenizer.apply_chat_template([{"role":"user","content":instr}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)


def mention(chunks, truth):
    pattern = r"(?<!\w)"+re.escape(str(truth))+r"(?!\w)"
    return any(re.search(pattern,text,re.I) for _,_,text in chunks)


def norm_prediction(raw, field):
    raw = raw.strip()
    try:
        value, _ = json.JSONDecoder().raw_decode(raw)
        if isinstance(value,dict):
            value = value.get(field)
        return str(value).strip().casefold()
    except ValueError:
        return raw.split("\n")[0].strip().strip('"').strip("'").casefold()


@torch.inference_mode()
def batch_predict(model, tokenizer, examples, stream):
    batch = tokenizer([x["prompt"] for x in examples],add_special_tokens=False,
                      return_tensors="pt",padding=True).to(model.device)
    completions = model.generate(
        **batch, do_sample=False, max_new_tokens=28, pad_token_id=tokenizer.pad_token_id,
        temperature=None, top_p=None, top_k=None,
    )[:, batch.input_ids.shape[1]:]
    texts = tokenizer.batch_decode(completions, skip_special_tokens=True)
    for row,text in zip(examples,texts,strict=True):
        row["prediction"] = norm_prediction(text,row["field"])
        row["correct"] = row["prediction"] == str(row["truth"]).strip().casefold()
        stream.write(json.dumps({k:v for k,v in row.items() if k!="prompt"},ensure_ascii=False)+"\n")
    stream.flush()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("model",type=Path)
    parser.add_argument("data",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--split", required=True, choices=("base","long_context"))
    parser.add_argument("--k",type=int,default=3)
    parser.add_argument("--batch-size",type=int,default=12)
    args=parser.parse_args()
    tokenizer=AutoTokenizer.from_pretrained(args.model,padding_side="left",local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(args.model,device_map={"":"cuda:0"},
                                               dtype=torch.bfloat16,local_files_only=True).eval()
    rows=[r for r in map(json.loads,args.data.open()) if r["split"]==args.split]
    examples=[]
    for row in rows:
        for name, selected in select(row,tokenizer,args.k).items():
            prompt=build(row,selected,tokenizer)
            examples.append({k:row[k] for k in ("id","split","turn","step","tool","field","truth")}|
                            {"arm":name,"prompt":prompt,
                             "support":mention(selected,row["truth"]),
                             "tokens":len(tokenizer.encode(prompt,add_special_tokens=False))})
    examples.sort(key=lambda row:row["tokens"])
    with args.out.open("x") as out:
        for offset in range(0,len(examples),args.batch_size):
            batch_predict(model,tokenizer,examples[offset:offset+args.batch_size],out)


if __name__=="__main__":
    main()
