"""Run the vendored COSMIC dialogue state machine with a local inference transport."""
import base64
import importlib
from pathlib import Path
import sys

from runner import _ask_final


def authors():
    vendor = Path(__file__).resolve().parents[2] / "third_party/cosmic"
    if str(vendor) not in sys.path:
        sys.path.insert(0, str(vendor))
    main = importlib.import_module("main")
    if Path(main.__file__).resolve() != vendor / "main.py":
        raise ImportError("Unexpected COSMIC author module")
    return main


def image_bytes(data_url):
    return {"bytes": base64.b64decode(data_url.split(",", 1)[1])}


def run_author_dialogue(backend, sample, native=False, one_exchange=False):
    main = authors()
    task_file = f"{sample.task}/test-00000.parquet"
    answerer_desc, helper_desc = main.get_two_agent_task_descriptions(task_file)
    question = {
        "question_type": sample.question_type,
        "question": sample.question,
        "options": [sample.options[k] for k in sorted(sample.options)],
        "answerer_goal": sample.answerer_goal,
        "helper_goal": sample.helper_goal,
    }
    if sample.map_image_b64:
        question["global_map_image"] = image_bytes(sample.map_image_b64)
    turns, limit, temperature = (10, 8192, 1.0) if native else (1 if one_exchange else 2, 256, 0.0)
    # Keep author prompts, message handling, early stop and native answer parser.
    conv = main.TwoAgentConv(
        question=question, terminate=True, confidence=False, sg_communication=False,
        bbox_tracking=False, max_num_turns=turns, bbox_provided=False,
        answerer_task_description=answerer_desc, helper_task_description=helper_desc,
        answerer_model_name="Qwen/Qwen3-VL-8B-Instruct",
        helper_model_name="Qwen/Qwen3-VL-8B-Instruct",
        answerer_client_name="vllm", helper_client_name="vllm",
        max_completion_tokens=limit, temperature=temperature, enable_logging=False)
    conv.initialize_conversation([image_bytes(sample.answerer_image_b64)],
                                 [image_bytes(sample.helper_image_b64)])
    mode = "nl_author_official" if native else "nl_author_one_exchange" if one_exchange else "nl_author_matched"

    def send(query, agent, turn, role="nl_turn"):
        return backend.generate_history(query, {"role": role, "agent": agent, "turn": turn,
                                                 "mode": mode, "sample_id": sample.sample_id})

    response = send(conv.prepare_turn_1_query(), "answerer", 1)
    if response:
        conv.process_turn_1_response(response)
    else:
        raise RuntimeError("Author helper initialization requires a non-empty first answerer message")
    response = send(conv.prepare_turn_1_helper_query(), "helper", 1)
    if response:
        conv.process_turn_1_helper_response(response)
    for turn in range(2, turns + 1):
        query, _ = conv.prepare_turn_query(turn)
        response = send(query, "answerer", turn)
        if response:
            conv.process_turn_answerer_response(response, turn)
        if conv.is_terminated:
            break
        latest = conv.answerer_agent.chat_history[-1]["content"]
        response = send(conv.prepare_turn_helper_query(latest), "helper", turn)
        if response:
            conv.process_turn_helper_response(response, turn)
    result = conv.finalize_conversation()
    messages = result["conv_dict"]
    if native:
        raw = send(conv.prepare_query_answerer_agent(question), "answerer", None, "final_answer")
        answer = conv.process_query_answerer_agent_response(raw, question)
        pred = answer["answer_letter"] or ""
    else:
        transcript = "\n".join(f'[{m["agent_role"]} t{m["turn"]}]: {m["message"]}' for m in messages)
        pred = _ask_final(backend, sample, "Dialogue:\n" + transcript, sample.images("answerer"), mode)
    return {
        "sample_id": sample.sample_id, "task": sample.task, "mode": mode,
        "pred": pred, "gt": sample.answer, "correct": pred == sample.answer,
        "rounds_used": result["turns_completed"], "early_stop": conv.is_terminated,
        "conversation": messages,
    }
