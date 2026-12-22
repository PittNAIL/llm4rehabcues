# llm4rehabcues

Fine-tuning code for classifying therapist verbal cues in stroke rehabilitation sessions, accompanying the manuscript:

> **Rehabilitation Quality Assessment Through Automated Classification of Therapist Verbal Cues Using Large Language Models: Algorithm Development and Validation Study** (manuscript under review)

Strategy training encourages therapists to guide patients toward their own solutions rather than tell them what to do. Measuring this normally requires hand-coding session recordings. This code fine-tunes Qwen2.5-7B-Instruct with LoRA to assign each transcribed therapist utterance to one of three classes:

| Label | Definition |
|---|---|
| `DIRECTED` | Explicit instructions or commands given by the therapist that clearly direct patient action |
| `GUIDED` | Open-ended questions that encourage patient reflection, reasoning, and independent problem-solving |
| `NONE` | Statements that do not function as therapeutic cues or instructional guidance |

## What is included

| File | Purpose |
|---|---|
| `Arisecare_qwen_lora.py` | Data checks, LoRA fine-tuning, and test-set evaluation for Qwen2.5-7B-Instruct |
| `tests/test_metrics.py` | Checks the metric code against the published confusion matrix |
| `requirements.txt` | Dependency version ranges |

This repository covers the **Qwen-2.5-7B LoRA** experiments: the main run on balanced training data and the sensitivity run on the natural class distribution. It does not include code for the BERT baseline, Llama-3-8B LoRA, zero-shot and few-shot prompting, session-level bootstrap confidence intervals, paired comparisons, or the intraclass correlation analysis.

Clinical data and trained weights, including LoRA adapters, are not released because of patient privacy.

## Setup

Training requires a CUDA GPU.

```bash
git clone https://github.com/PittNAIL/llm4rehabcues.git
cd llm4rehabcues
pip install -r requirements.txt
```

The script uses the `SFTTrainer` interface from TRL releases before 0.12 and stops with an error on later ones. The exact package versions used in the study were not recorded here, so `requirements.txt` gives ranges chosen for API compatibility instead. These have not been tested with a full GPU training run.

## Data format

Supply two CSV files that are already split into training and test sets, each with these columns:

| Column | Content |
|---|---|
| `text` | One therapist utterance |
| `Cue Type` | `DIRECTED`, `GUIDED`, or `NONE` |
| *(optional)* session ID | Any column name, passed with `--session-column` |

The study split 36 sessions at the session level, 25 for training and 11 for testing:

| Set | Directed | Guided | None | Total |
|---|---:|---:|---:|---:|
| Training, balanced (main) | 733 | 733 | 733 | 2,199 |
| Training, natural (sensitivity) | 733 | 1,081 | 2,660 | 4,474 |
| Test | 155 | 552 | 927 | 1,634 |

The balanced set was made by randomly undersampling the guided and none classes. The script does not perform the split or the undersampling.

**Using your own data:** the script stops if class counts differ from this table. Update `TRAIN_COUNTS` and `TEST_COUNTS` near the top of the script, and the 25/11 session check in `check_sessions` if you use `--session-column`.

## Usage

Check the input files without loading a model:

```bash
python Arisecare_qwen_lora.py --train data/train_balanced.csv --test data/test.csv --check-data-only
```

Train and evaluate the main experiment:

```bash
python Arisecare_qwen_lora.py --train data/train_balanced.csv --test data/test.csv
```

Run the natural-distribution sensitivity analysis:

```bash
python Arisecare_qwen_lora.py --train data/train_natural.csv --test data/test.csv --training-distribution natural
```

| Option | Effect |
|---|---|
| `--session-column NAME` | Verify that no session appears in both sets |
| `--output-dir DIR` | Change the output location (default: `outputs`) |
| `--save-local-predictions` | Also save row numbers with gold and predicted labels, without transcript text |

Each run creates a timestamped folder containing `metrics.json` and `confusion_matrix.png`. Model weights are not saved.

## Configuration

| Setting | Value |
|---|---|
| Base model | `Qwen/Qwen2.5-7B-Instruct`, 4-bit NF4 with double quantization |
| LoRA | r = 16, alpha = 32, dropout = 0.05; attention and feed-forward projections |
| Training | 3 epochs, batch size 4, gradient accumulation 4 |
| Optimizer | 8-bit paged AdamW, learning rate 2e-4, cosine schedule, 3% warmup |
| Maximum training sequence length | 256 tokens |
| Decoding | Greedy, up to 10 new tokens |

There is no validation set or checkpoint selection. The model is evaluated once on the test set, after the third epoch. Output that contains no recognized label is counted as `NONE`.

## Reported results

Qwen-2.5-7B LoRA on the held-out test set, trained on balanced data:

| Accuracy | Macro F1 | Macro precision | Macro recall |
|---:|---:|---:|---:|
| 85.43% | 0.7989 | 0.7775 | 0.8593 |

Precision, recall, and F1 are computed per class and then averaged with equal weight. `metrics.json` also reports weighted F1, which is higher (0.8638) because the test set is mostly `NONE`; the two should not be compared with each other. Training on the natural distribution gave a macro F1 of 0.8265.

To confirm that the metric code reproduces the balanced-training results from the published confusion matrix (no GPU or clinical data needed):

```bash
python tests/test_metrics.py
```

### Reproducibility notes

- The system prompt uses the cue definitions in Table 1 of the revised manuscript, which differ from those in an earlier version of the script. GPU training has not been rerun with this version, so results may differ from those above.
- The script does not set a random seed explicitly, and variability across training runs was not assessed.

## Limitations

The data come from one clinical site, and the test set has 11 sessions. The same therapists appear in both training and test sets. The balanced model over-predicts directed cues (precision 0.50, recall 0.89), which lowers the estimated share of guided cues. This is research code and has not been validated for clinical use.

## Privacy

Use only data you are authorized to access, in an approved environment. Do not commit transcripts, predictions, or model weights; `.gitignore` blocks common formats but is not a substitute for checking. Weights fine-tuned on clinical text may retain patient speech.

## Funding

Supported by the National Institutes of Health under grant R01LM014588.

## Reference

If you use this code, please cite:

> Wang H, Mullen KL, Shih M, Bilalpur M, Zeng J, Purohit M, Hogan W, Zhou L, Tafti AP, Skidmore ER, Wang Y. Rehabilitation Quality Assessment Through Automated Classification of Therapist Verbal Cues Using Large Language Models: Algorithm Development and Validation Study. Manuscript under review, 2026.
