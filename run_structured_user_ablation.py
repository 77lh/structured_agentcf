import argparse
import csv
import json
import os
import shutil
import sys
import traceback
from datetime import datetime
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parent
AGENTCF_DIR = REPO_ROOT / "agentcf"
PRESET_DIR = REPO_ROOT / "ablation_presets"
DEFAULT_SETTINGS = [
    "baseline_text",
    "structured_user_only",
    "structured_user_ops",
    "structured_user_ops_retrieval",
    "structured_user_ops_retrieval_stage2",
]


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        payload = yaml.safe_load(f)
    return payload or {}


def parse_config_overrides(entries):
    overrides = {}
    for entry in entries or []:
        if "=" not in entry:
            raise ValueError(f"Invalid override '{entry}'. Expected key=value.")
        key, raw_value = entry.split("=", 1)
        overrides[key.strip()] = yaml.safe_load(raw_value)
    return overrides


def json_ready(value):
    if isinstance(value, dict):
        return {str(key): json_ready(val) for key, val in value.items()}
    if isinstance(value, list):
        return [json_ready(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            return str(value)
    return value


def flatten_summary(summary):
    metrics = json_ready(summary.get("final_ranking_metrics", {}))
    row = {
        "setting": summary.get("setting", ""),
        "dataset": summary.get("dataset", ""),
        "memory_backend": summary.get("memory_backend", ""),
        "reflection_update_mode": summary.get("reflection_update_mode", ""),
        "enable_structured_retrieval": summary.get("enable_structured_retrieval", False),
        "enable_stage2_selection": summary.get("enable_stage2_selection", False),
        "retrieval_topk": summary.get("retrieval_topk", 0),
        "stage2_topk": summary.get("stage2_topk", 0),
        "stage2_scoring_mode": summary.get("stage2_scoring_mode", ""),
        "average_injected_memory_unit_count": summary.get("average_injected_memory_unit_count", 0.0),
        "average_prompt_length": summary.get("average_prompt_length", 0.0),
        "proposed_edit_count": summary.get("proposed_edit_count", 0),
        "accepted_edit_count": summary.get("accepted_edit_count", 0),
        "rejected_edit_count": summary.get("rejected_edit_count", 0),
        "per_step_accuracy_before_optimization": json.dumps(
            json_ready(summary.get("per_step_accuracy_before_optimization", [])), ensure_ascii=True
        ),
        "per_step_accuracy_after_optimization": json.dumps(
            json_ready(summary.get("per_step_accuracy_after_optimization", [])), ensure_ascii=True
        ),
        "operation_distribution": json.dumps(
            json_ready(summary.get("operation_distribution", {})), ensure_ascii=True
        ),
    }
    for key, value in metrics.items():
        row[key] = value
    return row


def run_one_setting(dataset, setting_name, study_dir, extra_overrides=None):
    preset_path = PRESET_DIR / f"{setting_name}.yaml"
    if not preset_path.exists():
        raise FileNotFoundError(f"Preset not found: {preset_path}")

    run_dir = study_dir / setting_name
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(preset_path, run_dir / "preset.yaml")

    overrides = load_yaml(preset_path)
    overrides.update(
        {
            "enable_experiment_logging": True,
            "experiment_name": setting_name,
            "experiment_output_dir": str(run_dir),
            "record_path": str(run_dir / "records"),
            "memory_snapshot_root": str(run_dir / "memory_state"),
            "data_path": str(AGENTCF_DIR / "dataset"),
        }
    )
    if extra_overrides:
        overrides.update(extra_overrides)
    env_api_key = os.environ.get("AGENTCF_API_KEY")
    if env_api_key and "api_key_list" not in overrides:
        overrides["api_key_list"] = [env_api_key]

    with open(run_dir / "resolved_overrides.json", "w", encoding="utf-8") as f:
        json.dump(json_ready(overrides), f, ensure_ascii=True, indent=2)

    os.chdir(run_dir)
    if str(AGENTCF_DIR) not in sys.path:
        sys.path.insert(0, str(AGENTCF_DIR))
    from run import run_baseline  # pylint: disable=import-outside-toplevel

    model_name, dataset_name, payload = run_baseline("AgentCF", dataset, **overrides)
    summary_path = payload.get("experiment_summary_path")
    if summary_path and Path(summary_path).exists():
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)
    else:
        summary = {"final_ranking_metrics": json_ready(payload.get("test_result", {}))}

    summary["setting"] = setting_name
    summary["model"] = model_name
    summary["dataset"] = dataset_name
    summary["status"] = "ok"

    final_summary_path = run_dir / "final_summary.json"
    with open(final_summary_path, "w", encoding="utf-8") as f:
        json.dump(json_ready(summary), f, ensure_ascii=True, indent=2)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", "-d", type=str, default="CDs-100-user-dense")
    parser.add_argument("--study-name", type=str, default="")
    parser.add_argument("--settings", nargs="*", default=DEFAULT_SETTINGS)
    parser.add_argument("--config", action="append", default=[], help="Extra overrides in key=value form.")
    args = parser.parse_args()
    extra_overrides = parse_config_overrides(args.config)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    study_name = args.study_name or f"{args.dataset}_structured_user_ablation_{timestamp}"
    study_dir = REPO_ROOT / "ablation_results" / study_name
    study_dir.mkdir(parents=True, exist_ok=True)

    all_summaries = []
    for setting_name in args.settings:
        try:
            summary = run_one_setting(args.dataset, setting_name, study_dir, extra_overrides=extra_overrides)
        except Exception as exc:  # pragma: no cover - defensive logging
            error_payload = {
                "setting": setting_name,
                "dataset": args.dataset,
                "status": "failed",
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
            run_dir = study_dir / setting_name
            run_dir.mkdir(parents=True, exist_ok=True)
            with open(run_dir / "final_summary.json", "w", encoding="utf-8") as f:
                json.dump(error_payload, f, ensure_ascii=True, indent=2)
            all_summaries.append(error_payload)
            continue
        all_summaries.append(summary)

    summary_json_path = study_dir / "study_summary.json"
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(json_ready(all_summaries), f, ensure_ascii=True, indent=2)

    summary_rows = [flatten_summary(summary) for summary in all_summaries if summary.get("status") == "ok"]
    if summary_rows:
        fieldnames = []
        for row in summary_rows:
            for key in row.keys():
                if key not in fieldnames:
                    fieldnames.append(key)
        with open(study_dir / "study_summary.csv", "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_rows)

    print(f"Study results saved to: {study_dir}")


if __name__ == "__main__":
    main()
