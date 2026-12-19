"""CLI for Behavior Engine V2.0: full pipeline, stages, protocol import and Codex review import."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .core.config import config_sha256, ensure_cloud_disabled, load_config
from .adapters.legacy_v6 import import_v6_outputs
from .pipeline_runner import run_pipeline


def cmd_validate_config(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    ensure_cloud_disabled(cfg)
    print(json.dumps({"ok": True, "config_sha256": config_sha256(cfg),
                      "reasoning": cfg.get("reasoning", {})}, ensure_ascii=False, indent=2))
    return 0


def cmd_import_v6(args: argparse.Namespace) -> int:
    legacy_dir = Path(args.legacy_dir) if args.legacy_dir else (
        Path(args.output_root) / args.video_name
    )
    dest = Path(args.dest) if args.dest else None
    summary = import_v6_outputs(legacy_dir, dest)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    stages = [int(x) for x in args.stages.split(",") if x.strip()] if args.stages else [1, 2, 3, 4]
    result = run_pipeline(args.video, cfg, output_root=args.output_root,
                          config_path=args.config, stages=stages, force=args.force,
                          manual_shots=args.shots)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0 if result.get("ok") else 1


def cmd_stage(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    ensure_cloud_disabled(cfg)
    stage = args.stage
    if stage == 1:
        from .stage1.runner import run_stage1
        result = run_stage1(args.video, cfg, output_root=args.output_root,
                            config_path=args.config, force=args.force, manual_shots=args.shots)
    elif stage == 2:
        from .stage2.runner import run_stage2
        result = run_stage2(args.video, cfg, output_root=args.output_root,
                            config_path=args.config, force=args.force)
    elif stage == 3:
        from .stage3.runner import run_stage3
        result = run_stage3(args.video, cfg, output_root=args.output_root,
                            config_path=args.config, force=args.force)
    else:
        from .stage4.runner import run_stage4
        result = run_stage4(args.video, cfg, output_root=args.output_root,
                            config_path=args.config, force=args.force)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0


def cmd_import_review(args: argparse.Namespace) -> int:
    from .stage3.codex_bridge import CodexBridge
    cfg = load_config(args.config)
    ensure_cloud_disabled(cfg)
    p = Path(args.video)
    video_name = p.stem if p.is_file() else p.name
    v2_root = (Path(args.output_root) / video_name / "v2").resolve()
    q_dir = v2_root / cfg.get("reasoning", {}).get("codex_bridge", {}).get("queue_dir", "review_queue")
    bridge = CodexBridge(q_dir, v2_root, cfg)
    imported = bridge.import_completed()
    print(json.dumps({"queue_dir": str(q_dir), "imported": len(imported),
                      "items": [{"task_id": x["task_id"], "path": x["path"]} for x in imported]},
                     ensure_ascii=False, indent=2))
    return 0


def cmd_export_review(args: argparse.Namespace) -> int:
    from .core.io import read_json, read_jsonl
    from .core.schemas import (AtomicEvent, ContextBundle, EventCluster, EvidencePack,
                               ReasonerInput, ReasonerOutput)
    from .stage3.codex_bridge import CodexBridge
    from .stage3.rule_engine import RuleEngineReasoner
    cfg = load_config(args.config)
    ensure_cloud_disabled(cfg)
    p = Path(args.video)
    video_name = p.stem if p.is_file() else p.name
    v2_root = (Path(args.output_root) / video_name / "v2").resolve()
    s1, s2, s3 = v2_root / "stage1", v2_root / "stage2", v2_root / "stage3"
    clusters = [EventCluster.from_dict(d) for d in read_jsonl(s2 / "event_clusters.jsonl")]
    cluster = next((c for c in clusters if c.cluster_id == args.cluster_id), None)
    if cluster is None:
        raise SystemExit(f"cluster not found: {args.cluster_id}")
    events = {e.event_id: e for e in (AtomicEvent.from_dict(d) for d in read_jsonl(s2 / "atomic_events.jsonl"))}
    clust_events = [events[i] for i in cluster.atomic_event_ids if i in events]
    packs = {p.pack_id: p for p in (EvidencePack.from_dict(d) for d in read_jsonl(s2 / "evidence_packs.jsonl"))}
    pack = packs.get(cluster.evidence_pack_id)
    if pack is None:
        raise SystemExit(f"evidence pack missing for {cluster.cluster_id}")
    contexts = {c.bundle_id: c for c in (ContextBundle.from_dict(d) for d in read_jsonl(s2 / "context_bundles.jsonl"))}
    ctx = contexts.get(pack.context_bundle_id or f"ctx_{cluster.cluster_id}")
    manifest1 = read_json(s1 / "manifest.json") if (s1 / "manifest.json").is_file() else {}
    data_version = manifest1.get("data_version") or {"schema_version": "2.0"}
    outputs = []
    if (s3 / "reasoner_outputs.jsonl").is_file():
        outputs = [ReasonerOutput.from_dict(d) for d in read_jsonl(s3 / "reasoner_outputs.jsonl")]
    local_out = next((o for o in outputs if o.cluster_id == cluster.cluster_id), None)
    if local_out is None:
        graph_path = s2 / "temporal_event_graph.json"
        from .core.schemas import TemporalEventGraph
        graph = TemporalEventGraph.from_dict(read_json(graph_path)) if graph_path.is_file() else None
        payload = ReasonerInput(cluster, clust_events, pack, ctx, graph,
                                {"schema_version": "2.0"}).validate()
        local_out = RuleEngineReasoner(cfg).reason(payload)
    q_dir = v2_root / cfg.get("reasoning", {}).get("codex_bridge", {}).get("queue_dir", "review_queue")
    bridge = CodexBridge(q_dir, v2_root, cfg)
    task = bridge.export_task(cluster, clust_events, pack, ctx, local_out, data_version,
                              [args.reason, "manual_user_selected_event"])
    print(json.dumps({"task_id": task["task_id"], "event_id": task["event_id"],
                      "queue_dir": str(q_dir),
                      "path": str(q_dir / "pending" / f"{task['task_id']}.json")},
                     ensure_ascii=False, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    import sys
    tokens = argv if argv is not None else sys.argv[1:]
    if tokens[:1] == ["mobile"]:
        from .mobile import main as render_mobile
        return render_mobile(tokens[1:])
    if tokens[:1] == ["v3"]:
        from .v3.runner import main as run_v3
        return run_v3(tokens[1:])
    ap = argparse.ArgumentParser(prog="behavior-engine")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("validate-config", help="validate V2 config and confirm cloud APIs are disabled")
    p.add_argument("--config", default=None)
    p.set_defaults(func=cmd_validate_config)

    p = sub.add_parser("import-v6", help="convert legacy v6 outputs into V2 protocol artifacts")
    p.add_argument("video_name")
    p.add_argument("--output-root", default="outputs")
    p.add_argument("--legacy-dir", default=None)
    p.add_argument("--dest", default=None)
    p.set_defaults(func=cmd_import_v6)

    p = sub.add_parser("run", help="run full four-stage V2 pipeline")
    p.add_argument("video")
    p.add_argument("--config", default=None)
    p.add_argument("--output-root", default="outputs")
    p.add_argument("--stages", default="1,2,3,4")
    p.add_argument("--shots", default=None)
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("stage", help="run a single stage (1/2/3/4)")
    p.add_argument("stage", type=int, choices=[1, 2, 3, 4])
    p.add_argument("video")
    p.add_argument("--config", default=None)
    p.add_argument("--output-root", default="outputs")
    p.add_argument("--shots", default=None)
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_stage)

    p = sub.add_parser("import-review", help="import validated Codex completed review files")
    p.add_argument("video")
    p.add_argument("--config", default=None)
    p.add_argument("--output-root", default="outputs")
    p.set_defaults(func=cmd_import_review)

    p = sub.add_parser("export-review", help="manually export any selected event cluster to Codex review queue")
    p.add_argument("video")
    p.add_argument("cluster_id")
    p.add_argument("--config", default=None)
    p.add_argument("--output-root", default="outputs")
    p.add_argument("--reason", default="manual_selection")
    p.set_defaults(func=cmd_export_review)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
