#!/usr/bin/env python3
"""Run matched communication controls on the frozen v4 Step 2 archive."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from dataclasses import asdict
from hashlib import sha256
import json
import re
from pathlib import Path
import sys
from time import perf_counter
from urllib.error import HTTPError

MODES = ("single_view", "centralized_concat", "nl_debate", "crdt_raw", "crdt_audit_only", "spatial_crdt_full",
         "lww_overwrite", "commcp_gate")
EXTRA_MODES = ("lww_reverse", "crdt_raw_reverse", "spatial_crdt_strict")
CONTROLS = {"lww_overwrite", "lww_reverse", "crdt_raw_reverse", "commcp_gate"}
VARIANTS = ("default", "no_anchor", "no_queries", "verbose", "no_dots")
SCHEMAS = ("continuous_xy", "discrete_bearing")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "manifest", "output"):
        p.add_argument(f"--{key}", type=Path, required=True)
    p.add_argument("--dataset", choices=("mario", "rendered_gt", "vsibench_multiview", "egoteam"), required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--calibration", type=Path)
    p.add_argument("--legacy-gate", action="store_true")
    p.add_argument("--round0-replay", type=Path,
                   help="Reuse only archived crdt_raw Patch attempts; verify reconstructed Raw and LWW prompts")
    p.add_argument("--base-url")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--hf-schema-batch", type=int, default=0,
                   help="Enable local xgrammar-constrained HF decoding with this maximum batch size")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int)
    p.add_argument("--schemas", nargs="+", choices=SCHEMAS, default=SCHEMAS)
    p.add_argument("--modes", nargs="+", choices=MODES+EXTRA_MODES, default=MODES)
    p.add_argument("--poses", nargs="+", choices=("none", "gt_oracle", "identity", "vggt_raw", "vggt_gated"), default=["none"])
    p.add_argument("--pose-dir", type=Path)
    p.add_argument("--select", type=Path, help="Optional explicit sample IDs, one per line")
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=["default"])
    args = p.parse_args()
    from spatial_crdt_v4_comparison import allow_strict_repair, load_gate_calibration, run_control
    if "spatial_crdt_strict" in args.modes and (
            "crdt_audit_only" not in args.modes or
            args.modes.index("crdt_audit_only") >= args.modes.index("spatial_crdt_strict")):
        p.error("Run crdt_audit_only before spatial_crdt_strict")
    use_controls = bool(CONTROLS.intersection(args.modes))
    if use_controls and (args.modes[0] in CONTROLS or "crdt_raw" not in args.modes or
        any(args.modes.index(x) < args.modes.index("crdt_raw") for x in CONTROLS.intersection(args.modes)) or
        args.schemas != ["discrete_bearing"] or args.variants != ["default"]):
        p.error("Run crdt_raw before comparison controls using discrete_bearing and default variant")
    thresholds = {}
    if "commcp_gate" in args.modes:
        if not args.calibration or not args.hf_schema_batch:
            p.error("commcp_gate requires --calibration and the batched HF backend")
        calibration = json.loads(args.calibration.read_text())
        try:
            thresholds = load_gate_calibration(calibration, Path(args.model).name,
                sha256((Path(args.model)/"tokenizer.json").read_bytes()).hexdigest(), legacy=args.legacy_gate)
        except ValueError as err:
            p.error(str(err))
    if args.variants[0] != "default" or len(set(args.variants)) != len(args.variants):
        p.error("Variants must be unique, starting with default")
    if "gt_oracle" in args.poses and args.dataset != "rendered_gt":
        p.error("GT pose is restricted to rendered_gt")
    if any(x.startswith("vggt") for x in args.poses) and not args.pose_dir:
        p.error("Specify --pose-dir")
    if args.jobs < 1 or (args.jobs != 1 and not args.base_url and not args.hf_schema_batch):
        p.error("Concurrent jobs require an HTTP or batched backend")
    if args.hf_schema_batch < 0 or (args.base_url and args.hf_schema_batch):
        p.error("Choose one backend")
    sys.path.insert(0, str(args.source.resolve()))
    from spatial_crdt import coordinator as v3
    from spatial_crdt.datasets import load_mario_jsonl, load_vsibench_multiview_jsonl
    from spatial_crdt.vlm_backend import HFQwen3VLBackend, OpenAICompatibleVLMBackend
    from spatial_crdt.pose_estimator import GTOraclePoseEstimator
    from spatial_crdt.crdt_state import FrameEdge, SE2Transform
    from spatial_crdt_v3_geometry import cached_edges, validate_rgb
    archive = (args.source / "spatial_crdt").resolve()
    if Path(v3.__file__).resolve().parent != archive:
        raise ValueError("Imported a different SpatialCRDT package")
    replay = {}
    if args.round0_replay:
        ref = json.loads((args.round0_replay / "config.json").read_text())
        if (ref["manifest_sha256"] != sha256(args.manifest.read_bytes()).hexdigest()
            or ref["model"] != args.model or ref["schemas"] != args.schemas
            or ref["poses"] != args.poses or args.poses != ["none"] or args.variants != ["default"]
            or ref["source_sha256"] != {x.name: sha256(x.read_bytes()).hexdigest() for x in archive.glob("*.py")}):
            p.error("Archived benchmark, source, or model is incompatible with Round-0 replay")
        for line in (args.round0_replay / "traces.jsonl").read_text().splitlines():
            tr = json.loads(line)
            if tr["mode"] in {"crdt_raw", "lww_overwrite"}:
                replay.setdefault(tr["sample_id"], {})[tr["mode"]] = tr

    def event_key(e):
        return (e["role"], e["agent"], e["system_prompt"], e["user_prompt"], tuple(e["images"]),
                e["max_tokens"], e["schema_name"])

    # Observational hook: return exactly the archive's decision, and preserve both
    # sides of the filter for analysis. Worker state is local to the sample.
    current_backend = ContextVar("current_backend")
    original_enforce = v3.enforce_patch_boundaries

    def observe_enforce(patch, *a, **kw):
        filtered, counts = original_enforce(patch, *a, **kw)
        matches = [e for e in reversed(current_backend.get().calls)
                   if e.get("selected") and "boundary_counts" not in e]
        if not matches:
            raise RuntimeError("Boundary decision cannot be attributed to an accepted patch")
        event = matches[0]
        event["effective_ops"] = [op.to_dict() for op in filtered.ops]
        event["boundary_counts"] = counts
        backend = current_backend.get()
        if backend.mode == "crdt_raw" and event["role"] == "patch_round0":
            backend.round0_patches.append((filtered, event))
        return filtered, counts

    v3.enforce_patch_boundaries = observe_enforce

    class Observed:
        def generate(self, system_prompt, user_prompt, image_paths=(), temperature=0., max_tokens=1024,
                     json_schema=None, metadata=None):
            role = (metadata or {}).get("role")
            agent = (metadata or {}).get("agent_id")
            phase = (metadata or {}).get("round", 0)
            if role == "patch_repair" and self.variant == "no_dots":
                user_prompt = re.sub(r"(?m)(conflicting_dots=)\[[^\]\n]*\]", r"\1[withheld]", user_prompt)
                user_prompt = re.sub(r"'dot': '[^']+', ", "", user_prompt)
                user_prompt = re.sub(r"[A-Za-z0-9_]+:r[0-9]+:op[0-9]+", "<withheld>", user_prompt)
            key = (system_prompt, user_prompt, tuple(image_paths), temperature, max_tokens, json.dumps(json_schema, sort_keys=True))
            now = perf_counter()
            event = dict(role=role, agent=agent, round=phase, system_prompt=system_prompt, user_prompt=user_prompt, images=list(image_paths),
                         max_tokens=max_tokens, retry="\nIMPORTANT: Keep JSON under " in user_prompt,
                         cache_hit=key in self.cache,
                         schema_name=json_schema.get("name") if json_schema else None,
                         task_ids=[m.group(1) for m in map(lambda l: re.match(r"^\[([^\]]+)\]", l), user_prompt.splitlines()) if m]
                                    if role == "patch_repair" else [],
                         assigned_tasks=(metadata or {}).get("open_tasks", []),
                         local_schema="xgrammar" if args.hf_schema_batch and json_schema is not None else None)
            self.calls.append(event)
            if key not in self.cache:
                self.http_attempts = []
                if self.replay_events is not None and role == "patch_round0":
                    raw = self.replay_events[event_key(event)]
                    event.update(cache_hit=True, replayed_round0=True)
                else:
                    raw = (self.uncached(system_prompt, user_prompt, image_paths, temperature, max_tokens, json_schema)
                           if hasattr(self, "uncached")
                           else super().generate(system_prompt, user_prompt, image_paths, temperature, max_tokens, json_schema, None))
                self.cache[key] = raw, self.http_attempts
            event["raw"], event["http_attempts"] = self.cache[key]
            event["seconds"] = perf_counter() - now
            return event["raw"]

    class HTTPBackend(Observed, OpenAICompatibleVLMBackend):
        def _post_payload(self, payload):
            render = payload.get("response_format", {}).get("type", "none")
            try:
                raw = super()._post_payload(payload)
            except HTTPError as err:
                self.http_attempts.append(dict(format=render, status=err.code, error=err.read(4096).decode(errors="replace")))
                raise
            self.http_attempts.append(dict(format=render, status=200))
            return raw

    class LocalBackend(Observed, HFQwen3VLBackend):
        pass

    class BatchedBackend(Observed):
        def __init__(self, decoder):
            self.generate_shared = decoder.generate

        def uncached(self, system, prompt, images, temperature, max_tokens, schema):
            return self.generate_shared(system, prompt, images, temperature, max_tokens, schema)

        def generate_score(self, system, prompt):
            key = (system, prompt)
            if key not in self.scores:
                self.scores[key] = decoder.score_abcd(system, prompt, legacy=args.legacy_gate)
            return self.scores[key]

    if args.dataset == "vsibench_multiview":
        samples = load_vsibench_multiview_jsonl(str(args.manifest), num_agents=2)
    else:
        samples = load_mario_jsonl(str(args.manifest), dataset_name=args.dataset)
    if args.select is not None:
        ids = args.select.read_text().splitlines()
        by_id = {s.sample_id: s for s in samples}
        samples = [by_id[x] for x in ids]
    samples = samples[args.start:args.end]
    if not samples or len({s.sample_id for s in samples}) != len(samples) or any(s.answer not in s.options for s in samples):
        raise ValueError("Empty, repeated or invalid samples")

    for sample in samples:
        for ag in sample.agents:
            if not ag.image_paths or not all(Path(p).is_file() for p in ag.image_paths):
                raise ValueError(f"Missing RGB: {sample.sample_id}/{ag.agent_id}")
    pose_files = {}
    if args.pose_dir is not None:
        for sample in samples:
            record_bytes = (args.pose_dir / f"{sample.sample_id}.json").read_bytes()
            record = json.loads(record_bytes)
            validate_rgb(sample, record)
            pose_files[sample.sample_id] = record, sha256(record_bytes).hexdigest()
    args.output.mkdir(parents=True, exist_ok=False)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(sample_ids=[s.sample_id for s in samples], manifest_sha256=sha256(args.manifest.read_bytes()).hexdigest(),
                  source_sha256={x.name: sha256(x.read_bytes()).hexdigest() for x in sorted(archive.glob("*.py"))},
                  runner_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    config["pose_record_sha256"] = {k: v[1] for k, v in pose_files.items()}
    config["geometry_runner_sha256"] = sha256(Path(__file__).with_name("spatial_crdt_v3_geometry.py").read_bytes()).hexdigest()
    config["control_code_sha256"] = {k: sha256(Path(__file__).with_name(k).read_bytes()).hexdigest()
                for k in ("spatial_crdt_v4_comparison.py","spatial_crdt_comparison_decoder.py")}
    config["calibration_sha256"] = sha256(args.calibration.read_bytes()).hexdigest() if args.calibration else None
    if args.round0_replay:
        config["round0_replay_sha256"] = {name: sha256((args.round0_replay / name).read_bytes()).hexdigest()
                                         for name in ("config.json", "traces.jsonl")}
    model_dir = Path(args.model)
    config["model_config_sha256"] = {p.name: sha256(p.read_bytes()).hexdigest() for p in
                                     sorted(model_dir.glob("*.json")) if p.is_file()}
    if args.hf_schema_batch:
        from importlib.metadata import version
        config.update(backend_sha256=sha256(Path(__file__).with_name("spatial_crdt_v2_hf_schema.py").read_bytes()).hexdigest(),
                      versions={name: version(name) for name in ("torch", "transformers", "xgrammar")})
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    local = None
    decoder = None
    if not args.base_url:
        import torch
        if torch.cuda.device_count() != 1 or "RTX 4090" not in torch.cuda.get_device_name(0):
            raise RuntimeError("The HF process must see exactly one RTX 4090")
        if args.hf_schema_batch:
            from spatial_crdt_comparison_decoder import ComparisonDecoder
            decoder = ComparisonDecoder(HFQwen3VLBackend(args.model), args.hf_schema_batch)
        else:
            local = LocalBackend(args.model)

    def evaluate(sample):
        backend = (BatchedBackend(decoder) if decoder else local) or HTTPBackend(
            model=args.model, base_url=args.base_url, api_key="EMPTY", timeout_s=240)
        backend.cache = {}
        backend.scores = {}
        history = replay[sample.sample_id] if args.round0_replay else None
        backend.replay_events = ({event_key(e): e["raw"] for e in history["crdt_raw"]["calls"]
                                  if e["role"] == "patch_round0"} if history else None)
        rows = []
        class Estimator:
            def __init__(self, name):
                self.source_name = name

            def estimate_edges(self, _):
                if self.source_name == "identity":
                    ref, *peers = sample.agents
                    return [FrameEdge(f"identity:{a.agent_id}", "identity_control", a.agent_id,
                                      ref.agent_id, SE2Transform(0.0, 0.0, 0.0), 1.0, "gt_oracle") for a in peers]
                if self.source_name.startswith("vggt"):
                    return cached_edges(sample, pose_files[sample.sample_id][0], self.source_name)
                return []

        class ObservedCoordinator(v3.SpatialCRDTCoordinator):
            def _emit_patch_with_retry(self, *args, **kwargs):
                patch = super()._emit_patch_with_retry(*args, **kwargs)
                event = next(e for e in reversed(backend.calls) if not e.get("selected")
                             and e["role"] in ("patch_round0", "patch_repair") and e["raw"] == patch.raw_text)
                event["accepted"] = True
                event["selected"] = True
                event["parsed_ops"] = [x.to_dict() for x in patch.ops]
                event["parse_status"] = patch.parse_status
                return patch

        for schema in args.schemas:
            for pose in args.poses:
                estimator = GTOraclePoseEstimator() if pose == "gt_oracle" else Estimator(pose)
                for variant in args.variants:
                    backend.variant = variant
                    backend.round0_patches = []
                    co = ObservedCoordinator(backend, pose_estimator=estimator, schema_mode=schema,
                        compact_patch=variant != "verbose", final_include_anchor_image=variant != "no_anchor",
                        dispatch_occlusion_when_disconnected=variant != "no_queries",
                        max_repair_rounds=1, max_patch_tokens=512)
                    audit_only = None
                    for mode in args.modes:
                        if pose != args.poses[0] and mode != "spatial_crdt_full":
                            continue
                        if variant != "default" and mode != "spatial_crdt_full":
                            continue
                        backend.calls = []
                        backend.mode = mode
                        token = current_backend.set(backend)
                        try:
                            if mode in CONTROLS:
                                trace, diagnosis = run_control(co, sample, mode, backend.round0_patches, thresholds)
                                tr = dict(asdict(trace), control=diagnosis)
                            elif mode == "spatial_crdt_strict":
                                allowed = allow_strict_repair(audit_only["audit_status_round0"])
                                if allowed:
                                    tr = asdict(co.run_sample(sample, "spatial_crdt_full"))
                                else:
                                    tr = dict(audit_only)
                                    backend.calls = [dict(e, cache_hit=True) for e in audit_only["calls"]]
                                tr.update(mode=mode, repair_allowed=allowed)
                            else:
                                tr = asdict(co.run_sample(sample, mode))
                        finally:
                            current_backend.reset(token)
                        tr.update(variant=variant, category=sample.category, options=list(sample.options), calls=backend.calls)
                        if history and mode in ("crdt_raw", "lww_overwrite", "crdt_raw_reverse"):
                            reference = history["crdt_raw" if mode == "crdt_raw_reverse" else mode]
                            actual, expected = ([event_key(e) for e in t["calls"] if e["role"] == "final_answer"]
                                                for t in (tr, reference))
                            if actual != expected or tr["comm_tokens"] != reference["comm_tokens"]:
                                raise RuntimeError(f"Round-0 replay mismatch: {sample.sample_id}/{mode}")
                            tr["archived_final_prompt_verified"] = True
                        if mode == "crdt_audit_only":
                            audit_only = tr
                        rows.append(tr)
        print(sample.sample_id, flush=True)
        return rows

    count = 0
    try:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool, (args.output / "traces.jsonl").open("x") as out:
            for rows in pool.map(evaluate, samples):
                for tr in rows:
                    out.write(json.dumps(tr, ensure_ascii=False) + "\n")
                    count += 1
                out.flush()
    finally:
        if decoder:
            decoder.close()
    (args.output / "done.json").write_text(json.dumps(dict(rows=count)) + "\n")


if __name__ == "__main__":
    main()
