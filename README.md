# CSE711 · Bangla and Banglish chest X-ray VQA

Can a model answer the same question consistently across Bangla and different Banglish spellings when four simulated hospitals train together?

## Start locally

Run from the repository root on Linux. The active project environment is Python 3.12 with PyTorch for CUDA 12.6. The checks run on CPU.

```bash
source .venv312/bin/activate
python scripts/check.py
```

To rebuild with uv, Git, curl and unzip, run `bash setup.sh --optional`. Omit the flag to skip BanglaDual. Downloaded data, checkpoints, logs and environments stay outside Git. The SHA-256 manifest records the initial local files for repeatability. See `scripts/fetch.py` for pinned model and dataset URLs.

## Work plan

1. **Prepare inputs.** Validate downloads and dependencies. Decode all images and inspect question and answer fields. See [image audit](reports/audit.json) and [pair counts](reports/pairs.json).
2. **Design the evaluation.** Inspect answer frequencies, training vocabulary coverage and class balance. Create and review Banglish variants of medical questions. Keep negation, anatomy, laterality and numbers intact. Keep all variants with the original image. Freeze the test set.
3. **Train the normalizer.** Fine-tune ByT5-small on filtered pairs. Score character error rate, exact match and preservation of medical meaning against raw input. Leave BanglaDual out until sources and duplicates have been checked.
4. **Build the VQA baseline.** Cache frozen ResNet-18 and XLM-RoBERTa-base features. Train a small classifier on concatenated features with labels fitted only on training data. Compare question-only, image-only and combined models. Report unseen answer rates.
5. **Simulate four hospitals.** Assign whole training image groups to disjoint clients. Vary language ratios by client, log seeds and counts, and train sequentially with Flower and sample-weighted FedAvg. Compare local, pooled and federated runs under matched budgets. Simulation alone gives no formal privacy guarantee.
6. **Evaluate and report.** Compare raw and normalized input for each training regime. Report answer accuracy, macro F1, per-client results and agreement across spellings alongside correctness. Repeat with multiple seeds and review errors. Use the test split only after model selection.

## Data decisions

- [BanglaMedVQA](https://huggingface.co/datasets/iiCEMAN/BanglaMedVQA) chest X-ray subset only. The official test remains intact. Seed 711 reserves about 10% of training image groups for validation. The index in `data/processed/split.csv` uses zero-based rows within each Parquet file. Matching IDs or decoded RGB pixels bind records together. This does not establish patient independence or rule out near duplicates.
- [BanglaTLit](https://github.com/farhanishmam/BanglaTLit) raw CSV files remain unchanged. The processed pairs use NFC and normalized whitespace. Test has priority followed by validation and training. Repeated pairs are removed within each split. Case-folded source text cannot cross splits. These are general-language pairs, so medical spelling still needs review.
- [BanglaDual v1](https://data.mendeley.com/datasets/pxw2bb4wyt/1) is optional and kept separate in its original archive.
- Pretrained checkpoints are starting points. The project has no trained medical QA system yet. Research use only.

## First findings

The prepared split has 3,167 training, 333 validation and 200 test questions across 1,496 distinct decoded images overall. No exact train/test matches were found by image ID or pixels. After cleaning, BanglaTLit provides 38,812 training pairs, 1,500 validation pairs and 2,499 test pairs.

The [answer profile](reports/answers.json) uses trimmed Bangla strings. Of 620 training labels, 512 occur only once. A classifier restricted to observed training answers cannot exactly match 62 of 333 validation targets. Its best possible raw exact-match accuracy on this split is 81.38%. Review equivalent labels and evaluate open-ended questions separately before deciding on a fixed vocabulary. Keep the original strings for scoring.

## Four-dataset EDA

Open the [executed notebook](notebooks/01_eda.ipynb) for plots, checks and interpretation. The [aggregate results](reports/eda.json) are also available as JSON.

To rerun, use the optional setup above. Place the independently approved [BanTMedQA](https://huggingface.co/datasets/FaiyazAbdullah114708/BanTMedQA) test Parquet file in `data/BanTMedQA/`. Keep this gated data private. From the repository root, activate the environment and run the notebook with JupyterLab or the following command.

```bash
source .venv312/bin/activate
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 notebooks/01_eda.ipynb
```

Review saved outputs for sensitive data before each push. The notebook displays aggregates only. BanglaDual inputs overlap with 2,431 distinct held-out BanglaTLit inputs, so exclude matches before combining training sets. The EDA counts candidates without modifying training files.
