# bn-medvqa · Federated medical VQA in Bangla and Banglish

**CSE711** · Updated 27 Dec 2026 23:16, Dhaka (UTC+06:00) · **Exploratory analysis complete**

Can four simulated hospitals train a model that answers the same chest X-ray question correctly across Bangla and different Banglish spellings?

[Executed notebook](notebooks/01_eda.ipynb) · [Results as JSON](reports/eda.json) · [Paper review](reports/resource_review.md) · [Progress log](#progress-log) · [Reproduce the analysis](#reproduce-the-analysis)

> **What we learned.** The leading limitation is the answer vocabulary. Only 23 of 70 validation questions about a condition have an answer that appears in training. We also found 2,431 held-out BanglaTLit inputs in BanglaDual training. We need to address both issues before comparing models.

We have run data checks and pretrained model forward passes. Fine-tuning and federated training are pending. All percentages below describe the data. Model accuracy, F1 and normalization error rates remain unmeasured.

## Progress log

Times are local to Dhaka. The most recent update appears first.

| Date and time | Completed work | Evidence |
|---|---|---|
| 27 Dec 2026 23:16 | Prepared the team summary with all three plots and instructions to regenerate them | [Figures](reports/figures) |
| 27 Dec 2026 23:14 | Finished two successful EDA runs with identical aggregate JSON. Checked eight code cells and three charts | [Notebook](notebooks/01_eda.ipynb) · commit `e193798` |
| 27 Dec 2026 23:10 | Recorded the reproducible setup, dependency lock, dataset audits and model checks in Git | [Setup](setup.sh) · commit `653739f` |
| 27 Dec 2026 23:05 | Reviewed PuMVR, X-FLoRA and FediLoRA and audited the added BanTMedQA release | [Research notes](reports/resource_review.md) · [External audit](reports/bantmedqa.json) |
| 26 Dec 2026 23:50 | Verified the image split, filtered text pairs and profiled answer coverage | [Images](reports/audit.json) · [Pairs](reports/pairs.json) · [Answers](reports/answers.json) |
| 26 Dec 2026 23:49 | Tested ResNet-18, XLM-RoBERTa-base and ByT5-small on CPU. Initialized Flower FedAvg and detected CUDA | [Check output](reports/smoke.txt) |

## 1. How much of the validation set can a classifier answer?

The [BanglaMedVQA](https://huggingface.co/datasets/iiCEMAN/BanglaMedVQA) chest X-ray subset contains **3,700 questions on 1,496 distinct images**. Every decoded image was 1024 × 1024 pixels. We retained the official test split and used seed 711 to reserve about 10% of training image groups for validation.

| Split | Questions | Distinct X-rays | Distinct normalized question wordings |
|---|---:|---:|---:|
| Training | 3,167 | 1,175 | 917 |
| Validation | 333 | 130 | 169 |
| Test | 200 | 191 | 122 |

Image IDs and decoded RGB pixels do not overlap across splits. This check cannot rule out near duplicates or different images of the same patient. **78.4% of validation questions** repeat a normalized training wording on a different image. A question-only baseline will help measure how much the model relies on wording.

![Unseen answers by category and validation coverage as the training vocabulary grows](reports/figures/answer-coverage.png)

| Question type | Validation questions | Answer absent from training | Answer coverage |
|---|---:|---:|---:|
| Condition | 70 | 47 | 32.9% |
| Position | 63 | 14 | 77.8% |
| Organ | 67 | 1 | 98.5% |
| Abnormality | 68 | 0 | 100% |
| Modality | 65 | 0 | 100% |
| **All** | **333** | **62** | **81.38%** |

**81.38% is the maximum possible exact-match score** for a classifier restricted to the 620 observed training strings on this validation split. We trimmed whitespace and kept original spellings. Of those labels, 512 occur once. Review equivalent answers, preserve original references and evaluate open-ended questions separately. Retain unseen answers in the overall denominator.

## 2. Which examples can teach Banglish normalization?

![Filtering BanglaTLit rows and estimating additional distinct BanglaDual inputs](reports/figures/training-pairs.png)

**[BanglaTLit](https://github.com/farhanishmam/BanglaTLit)** provides the first training set. Of 245,727 raw training rows, 42,864 contained both sides. Removing 4,015 held-out matches and 37 duplicate pairs left **38,812 training pairs**, 1,500 validation pairs and 2,499 test pairs. Twenty-five training inputs have multiple target spellings. Review them before scoring acceptable alternatives.

**[BanglaDual v1](https://data.mendeley.com/datasets/pxw2bb4wyt/1)** is a potential augmentation source. Its 1,122,998 merged rows and task-specific files are different views of the release. The supplied training split contains 898,024 rows and 896,352 distinct normalized inputs.

| Comparison against BanglaDual training | Shared distinct inputs |
|---|---:|
| Its own validation or test | 680 |
| Prepared BanglaTLit training | 25,296 |
| Prepared BanglaTLit validation or test | 2,431 |
| BanTMedQA Banglish questions | 0 |

The overlap groups intersect. Subtracting their union leaves **868,091 additional candidate inputs**. This is an estimate before quality review. We have not added them to training. The matching rule uses Unicode NFC, case folding and normalized whitespace. Paraphrases and spelling variants can still cross splits.

## 3. What can the external benchmark measure?

All **196** [BanTMedQA](https://huggingface.co/datasets/FaiyazAbdullah114708/BanTMedQA) posts have parallel Banglish, Bangla and English questions. The 97 distinct attached images decoded successfully and none matched a chest X-ray by pixel hash.

![Most common BanTMedQA categories and availability of reference answers](reports/figures/external-test.png)

| Input | Reference available | Reference absent | Total |
|---|---:|---:|---:|
| Image and question | 37 | 60 | 97 |
| Text only | 88 | 11 | 99 |
| **All** | **125** | **71** | **196** |

Reserve all 196 for external normalization testing after model selection. Only 37 cases support image-and-answer evaluation, so a single case changes the score by 2.7 percentage points. These posts span multiple specialties and include reports and photos. Report them separately from X-ray results. Do not grade the 71 missing references as failures.

## Experiment plan

1. **Build paired questions.** Prepare two independently reviewed Banglish spellings for each original test question. Preserve anatomy, side, numbers, units and negation. Keep all versions with the same image.
2. **Train the normalizer.** Fine-tune ByT5-small on BanglaTLit. Compare with a filtered BanglaDual augmentation run using character and word error rates and clinical meaning checks.
3. **Establish baselines.** Combine 512 ResNet-18 features with 768 XLM-RoBERTa-base features. Compare question-only, image-only and combined models. Report results by question category.
4. **Simulate four hospitals.** Assign disjoint image groups with different language mixes. Compare local, pooled and sample-weighted Flower FedAvg training using matched budgets. Simulation provides no formal privacy guarantee.
5. **Evaluate correctness and consistency.** Compare raw and normalized questions for each regime. Report accuracy, macro F1, per-client results and the fraction correct across all spellings. Track agreement separately because identical predictions can all be wrong.

The [paper comparison](reports/resource_review.md) explains how PuMVR informs cross-script evaluation, X-FLoRA motivates the federated baseline and FediLoRA suggests a later missing-image experiment.

## Reproduce the analysis

The saved notebook and graphs can be read without downloading data. For a local rerun, use Linux with Git, uv, curl and unzip. The project uses Python 3.12 and PyTorch for CUDA 12.6. The EDA runs on CPU.

1. From the repository root run `bash setup.sh --optional` to retrieve public assets including BanglaDual, install [locked dependencies](requirements.lock) and regenerate the prepared splits. The [download script](scripts/fetch.py) pins model and dataset revisions. The [checksums](reports/checksums.sha256) cover the core downloads.
2. Obtain individual research access to BanTMedQA and place its test Parquet file in `data/BanTMedQA/`. Keep the gated data local. Its images may contain identifying details.
3. Run the notebook and refresh the figures.

```bash
source .venv312/bin/activate
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 notebooks/01_eda.ipynb
python scripts/export_figures.py
```

## Updating the team

For each milestone, add a dated entry at the top of the log with the method, result and a link to the relevant artifact. Rerun the notebook when inputs change, check the JSON against the tables and review every saved output before pushing. Keep raw data, patient examples, model weights, credentials and local environments outside Git.

Research use only. This project is not validated for clinical care.
