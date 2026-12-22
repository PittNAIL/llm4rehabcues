"""Qwen2.5-7B-Instruct cue classification: three-epoch SFT + LoRA.

Public research code only. Uses locally authorized, pre-partitioned CSVs.
"""
import argparse
import inspect
import json
import os
from datetime import datetime
from pathlib import Path

# Prevent optional telemetry; credentials and cache paths are not embedded.
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("DO_NOT_TRACK", "1")

MODEL = "Qwen/Qwen2.5-7B-Instruct"
TEXT_COL = "text"
LABEL_COL = "Cue Type"
LABELS = ["DIRECTED", "GUIDED", "NONE"]

TRAIN_COUNTS = {
    "balanced": {"DIRECTED": 733, "GUIDED": 733, "NONE": 733},
    "natural": {"DIRECTED": 733, "GUIDED": 1081, "NONE": 2660},
}
TEST_COUNTS = {"DIRECTED": 155, "GUIDED": 552, "NONE": 927}

# Revised cue definitions matching Table 1; this prompt differs from the earlier script.
SYSTEM_PROMPT = """You are an expert in clinical rehabilitation sessions.

Classify each therapist utterance into ONE category:

DIRECTED:
Explicit instructions or commands given by the therapist that clearly direct patient action.

GUIDED:
Therapist asks open-ended questions that encourage patient reflection, reasoning, and independent problem-solving.

NONE:
Statements that do not function as therapeutic cues or instructional guidance.

Respond with ONLY ONE WORD:
DIRECTED
GUIDED
NONE"""


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True,
                        help="Local, pre-partitioned training CSV.")
    parser.add_argument("--test", type=Path, required=True,
                        help="Local, held-out test CSV.")
    parser.add_argument("--training-distribution", choices=TRAIN_COUNTS,
                        default="balanced",
                        help="Balanced main experiment or natural-distribution sensitivity run.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"),
                        help="Private local output directory.")
    parser.add_argument("--session-column", default=None,
                        help="Optional session-ID column for checking partition separation.")
    parser.add_argument("--check-data-only", action="store_true",
                        help="Check input columns, class counts and optional session separation; no model loading.")
    parser.add_argument("--save-local-predictions", action="store_true",
                        help="Save row numbers and labels only for private downstream analysis; no transcript text.")
    return parser.parse_args()


def check_data(df, expected_counts, name):
    """Check, but never modify, the data supplied for the experiment."""
    for column in [TEXT_COL, LABEL_COL]:
        if column not in df:
            raise ValueError(f"{name}: required column {column!r} is missing.")
    if df[TEXT_COL].isna().any() or df[LABEL_COL].isna().any():
        raise ValueError(f"{name}: missing text or cue labels.")
    if not df[TEXT_COL].map(lambda value: isinstance(value, str)).all():
        raise ValueError(f"{name}: all utterances must be strings.")
    if not df[LABEL_COL].isin(LABELS).all():
        raise ValueError(f"{name}: invalid cue label; use DIRECTED, GUIDED or NONE.")
    counts = {label: int((df[LABEL_COL] == label).sum()) for label in LABELS}
    if counts != expected_counts:
        raise ValueError(f"{name}: class counts {counts} do not match {expected_counts}.")
    print(f"{name}: {len(df)} utterances; {counts}")


def check_sessions(train_df, test_df, column):
    """Verify session-level separation if authorized session identifiers exist."""
    for name, frame in [("Training", train_df), ("Test", test_df)]:
        if column not in frame.columns or frame[column].isna().any():
            raise ValueError(f"{name}: missing session column or session identifiers.")
    train_ids = set(train_df[column].astype(str))
    test_ids = set(test_df[column].astype(str))
    if train_ids.intersection(test_ids):
        raise ValueError("Session overlap detected between training and test.")
    if len(train_ids) != 25 or len(test_ids) != 11:
        raise ValueError("Session counts do not match the reported 25/11 split.")
    print("Session separation verified: 25 training and 11 test sessions.")


def format_sample(row):
    # Preserve the original Qwen chat-format construction.
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{row[TEXT_COL]}<|im_end|>\n"
        f"<|im_start|>assistant\n{row[LABEL_COL]}<|im_end|>"
    )


def parse_prediction(output):
    # Preserve original label-substring order and unrecognized-output fallback.
    output = output.strip().upper()
    for label in LABELS:
        if label in output:
            return label
    return "NONE"


def compute_metrics(y_true, y_pred):
    from sklearn.metrics import (
        accuracy_score, confusion_matrix, f1_score,
        precision_score, recall_score,
    )
    per_precision = precision_score(y_true, y_pred, labels=LABELS,
                                   average=None, zero_division=0)
    per_recall = recall_score(y_true, y_pred, labels=LABELS,
                             average=None, zero_division=0)
    per_f1 = f1_score(y_true, y_pred, labels=LABELS,
                      average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "class_metrics": {
            label: {
                "precision": float(per_precision[i]),
                "recall": float(per_recall[i]),
                "f1": float(per_f1[i]),
                "support": int(sum(x == label for x in y_true)),
            }
            for i, label in enumerate(LABELS)
        },
        "confusion_matrix_label_order": LABELS,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
    }


def main():
    args = parse_args()
    import pandas as pd

    # No splitting, resampling, label rewriting, or utterance filtering here.
    # Supply the same preprocessed CSVs used for the study.
    if args.train.resolve() == args.test.resolve():
        raise ValueError("Training and test must be separate files.")
    train_df = pd.read_csv(args.train)
    test_df = pd.read_csv(args.test)
    check_data(train_df, TRAIN_COUNTS[args.training_distribution], "Training")
    check_data(test_df, TEST_COUNTS, "Test")
    if args.session_column:
        check_sessions(train_df, test_df, args.session_column)
    else:
        print("Session separation not checked: no --session-column specified.")
    if args.check_data_only:
        return

    import torch
    from datasets import Dataset
    from transformers import (
        AutoTokenizer, AutoModelForCausalLM, TrainingArguments, BitsAndBytesConfig,
    )
    from peft import LoraConfig, get_peft_model, TaskType
    from trl import SFTTrainer
    from tqdm import tqdm

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA-capable GPU is required for this experiment.")
    # Retain the historical SFTTrainer API; do not silently substitute a new
    # training pipeline with potentially different defaults.
    trainer_parameters = inspect.signature(SFTTrainer.__init__).parameters
    if not {"tokenizer", "dataset_text_field", "max_seq_length", "packing"}.issubset(trainer_parameters):
        raise RuntimeError(
            "This script requires the legacy TRL SFTTrainer API used in the original "
            "experiment. Use the study environment or a compatible legacy TRL release."
        )

    run_dir = args.output_dir / (
        f"qwen_lora_{args.training_distribution}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    )
    run_dir.mkdir(parents=True, exist_ok=False)
    train_dataset = Dataset.from_dict(
        {"text": train_df.apply(format_sample, axis=1).tolist()}
    )

    # Original 4-bit NF4 loading, including FP16 compute and double quantization.
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model.config.use_cache = False

    # Original LoRA targets, rank, scaling and dropout.
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=str(run_dir / "trainer"),
        num_train_epochs=3,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        fp16=True,
        logging_steps=50,
        # Public-release safeguard: no checkpoints or trained weights saved.
        # The in-memory epoch-3 model is used for testing, as in the original.
        save_strategy="no",
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        report_to="none",
        optim="paged_adamw_8bit",
        push_to_hub=False,
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        args=training_args,
        tokenizer=tokenizer,
        dataset_text_field="text",
        max_seq_length=256,
        packing=False,
    )
    trainer.train()

    # No validation set, checkpoint selection, adapter saving, or model merging.
    # Evaluate the trained model once after all three epochs.
    model.eval()
    predictions = []
    for text in tqdm(test_df[TEXT_COL], desc="Evaluating held-out test set"):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=10,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=tokenizer.eos_token_id,
            )
        new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        decoded = tokenizer.decode(new_tokens, skip_special_tokens=True)
        predictions.append(parse_prediction(decoded))

    # Aggregate metrics only by default; never print actual utterances.
    metrics = compute_metrics(test_df[LABEL_COL].tolist(), predictions)
    results = {
        "model": MODEL,
        "method": "SFT + LoRA",
        "training_distribution": args.training_distribution,
        "epochs": 3,
        "train_size": len(train_df),
        "test_size": len(test_df),
        **metrics,
    }
    (run_dir / "metrics.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(results, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

    fig, ax = plt.subplots(figsize=(8, 6))
    ConfusionMatrixDisplay(
        confusion_matrix=confusion_matrix(test_df[LABEL_COL], predictions, labels=LABELS),
        display_labels=LABELS,
    ).plot(ax=ax, cmap="Blues")
    ax.set_title(f"Qwen2.5-7B-Instruct SFT + LoRA ({args.training_distribution})")
    fig.tight_layout()
    fig.savefig(run_dir / "confusion_matrix.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    if args.save_local_predictions:
        # The row number maps to the authorized test CSV in unchanged row order.
        # Keep this file private; do not commit it to a public repository.
        pd.DataFrame({
            "row_index": range(len(test_df)),
            "reference": test_df[LABEL_COL].tolist(),
            "predicted": predictions,
        }).to_csv(run_dir / "predictions_private.csv", index=False)
    print("Finished. Results saved locally; no model weights exported.")


if __name__ == "__main__":
    main()
