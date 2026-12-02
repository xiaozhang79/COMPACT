import json
import runpy
import sys
from pathlib import Path


def install_prediction_backup():
    from lmms_eval.evaluator_utils import TaskOutput
    from lmms_eval.utils import handle_non_serializable, simple_parse_args_string
    from .runtime import AGGREGATION, CHECKPOINT_FORMAT
    model_args = simple_parse_args_string(sys.argv[sys.argv.index("--model_args") + 1])
    destination = Path(model_args["token_audit_path"]).parent / "predictions_before_scoring"
    outputs, saved = [], False
    original_init = TaskOutput.__init__
    original_aggregate = TaskOutput.calculate_aggregate_metric

    def initialize(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        outputs.append(self)

    def aggregate(self, *args, **kwargs):
        nonlocal saved
        if not saved:
            gathered = {x.task_name: x for x in outputs if x.logged_samples}
            if not gathered:
                raise ValueError("Expected --log_samples and gathered predictions before scoring")
            destination.mkdir(parents=True, exist_ok=False)
            counts, configs = {}, {}
            for name, task_output in gathered.items():
                with (destination / f"{name}.jsonl").open("x") as handle:
                    for row in task_output.logged_samples:
                        handle.write(json.dumps(row, ensure_ascii=False, default=handle_non_serializable) + "\n")
                counts[name] = len(task_output.logged_samples)
                configs[name] = task_output.task_config
            metadata = {"format": CHECKPOINT_FORMAT, "aggregation": AGGREGATION,
                        "model_args": model_args, "counts": counts, "task_configs": configs,
                        "status": "native predictions saved BEFORE scoring; see official result JSON for scores"}
            (destination / "manifest.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2,
                default=handle_non_serializable) + "\n")
            saved = True
            print(f"[prediction-backup] Saved {sum(counts.values())} questions before scoring: {destination}", flush=True)
        return original_aggregate(self, *args, **kwargs)

    TaskOutput.__init__ = initialize
    TaskOutput.calculate_aggregate_metric = aggregate


def main():
    if "--help" not in sys.argv and "-h" not in sys.argv:
        install_prediction_backup()
    sys.argv = ["lmms_eval", *sys.argv[1:]]
    runpy.run_module("lmms_eval", run_name="__main__")


if __name__ == "__main__":
    main()
