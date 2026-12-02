import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset, DatasetDict
from loguru import logger as eval_logger

from lmms_eval.api.task import ConfigurableTask
from lmms_eval.tasks._task_utils.mcq_extract import extract_mcq_answer


TASK_TYPES = ("anomaly_reco", "count", "ego", "needle", "order", "plotQA", "topic_reasoning")


def mlvu_root():
    return Path(os.getenv("MLVU_ROOT", str(Path(__file__).resolve().parents[3] / "datasets/MLVU_dev"))).expanduser().resolve()


class LocalMLVUDev(ConfigurableTask):
    def __init__(self, config):
        config = dict(config)
        config.pop("class")
        super().__init__(config=config)

    def download(self, dataset_kwargs=None):
        root = mlvu_root()
        files = sorted((root / "mlvu").glob("test-*.parquet"))
        if not files:
            raise FileNotFoundError(f"Missing MLVU metadata: {root}/mlvu/test-*.parquet; set MLVU_ROOT")
        # Read the small local annotation table directly: no Hub lookup or cache locks.
        table = pa.concat_tables([pq.read_table(path) for path in files])
        self.dataset = DatasetDict({"test": Dataset(table)})
        self.dataset_no_image = self.dataset.copy()
        self.config.dataset_kwargs = {"local_root": str(root), "annotation_files": [str(p) for p in files]}
        eval_logger.info(f"MLVU dev: {len(table)} questions loaded from {root}")


def mlvu_doc_to_visual_dev(doc):
    path = mlvu_root() / doc["video_name"]
    if not path.is_file():
        raise FileNotFoundError(f"Missing MLVU video: {path}")
    return [str(path)]


def mlvu_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    options = lmms_eval_specific_kwargs or {}
    return options.get("pre_prompt", "") + doc["question"] + options.get("post_prompt", "")


def mlvu_process_results(doc, results):
    prediction = extract_mcq_answer(results[0], choices=["A", "B", "C", "D"])
    return {"mlvu_percetion_score": {
        "question_id": doc["question_id"], "video_name": doc["video_name"],
        "task_type": doc["task_type"], "pred_answer": prediction, "answer": doc["answer"],
    }}


def mlvu_aggregate_results_dev(results):
    counts = {name: [0, 0] for name in TASK_TYPES}
    for row in results:
        counts[row["task_type"]][0] += row["pred_answer"] == row["answer"]
        counts[row["task_type"]][1] += 1
    scores = []
    for name, (correct, total) in counts.items():
        score = 100.0 * correct / total if total else 0.0
        scores.append(score)
        eval_logger.info(f"MLVU {name}: {score:.2f}% ({correct}/{total})")
    return sum(scores) / len(TASK_TYPES)
