# bn-medvqa · Federated medical VQA in Bangla and Banglish

**CSE711** · Updated 27 Dec 2026 23:32, Dhaka (UTC+06:00) · **Pooled VQA baselines complete**

Can four simulated hospitals train a model that answers the same chest X-ray question correctly across Bangla and different Banglish spellings?

[VQA notebook](notebooks/03_vqa_baselines.ipynb) · [VQA scores](reports/vqa-summary.csv) · [Normalization notebook](notebooks/02_normalization.ipynb) · [Validation metrics](reports/normalization.csv) · [EDA notebook](notebooks/01_eda.ipynb) · [EDA results](reports/eda.json) · [Paper review](reports/resource_review.md) · [Progress log](#progress-log) · [Reproduce the analysis](#reproduce-the-analysis)

> **Latest result.** ByT5 normalization raised combined-model accuracy from 13.06% to 49.65% on synthetic Banglish. On original Bangla, the question-only model scored 49.35% and the combined model scored 49.15%. We need stronger evidence of visual reasoning before attributing gains to the X-rays.

## Pooled VQA baselines

We trained nine classifiers on the same 3,167 original Bangla training questions. Each model used a fixed 20-epoch budget and three seeds. The image encoder was a frozen ImageNet ResNet-18 and the text encoder was frozen XLM-RoBERTa-base. The combined head used both feature vectors. No category labels were supplied to the classifiers. The test split remains unscored.

| Mean validation accuracy | Original Bangla | Raw Banglish | ByT5-normalized Banglish | Original Bangla macro F1 |
|---|---:|---:|---:|---:|
| Image only | 18.02% | 18.02% | 18.02% | 0.85% |
| Question only | 49.35% | 10.16% | 48.45% | 7.53% |
| Combined | 49.15% | 13.06% | 49.65% | 4.39% |

![Validation accuracy across input forms and original Bangla categories](reports/figures/vqa-baselines.png)

- **Normalization.** The combined model gained 36.59 percentage points on 666 variants of 333 validation questions. Both spellings received the correct answer for 49.45% of questions after normalization, up from 11.11%. The synthetic spelling rules are shared across splits. Performance on naturally written Banglish is unknown.
- **Image use.** Shuffling images 20 times per seed reduced combined accuracy on original Bangla from 49.15% to 45.47%. Correct image pairing helped this classifier. Its difference from question-only was −0.20 points with a paired 95% interval of −3.47 to +2.97. The strongest category gain was on abnormality questions (80.88% versus 70.59%).
- **Rare answers.** The most frequent training answer alone scores 18.92%. Macro F1 weights all 106 validation answer strings equally. The combined model struggles on conditions (9.05% accuracy) and positions (10.58%). Keep the 62 unseen answers in the denominator.
- **Error review.** The [triage](reports/error-triage.csv) covers 132 failed normalizations. Of these, 68 involve imaging or medical terms, 34 common spelling differences, 19 question particles and 11 other wording changes. These are review priorities. Clinical meaning still needs independent review. No scores were adjusted.

![Mean training losses and validation accuracy with one standard deviation across three seeds](reports/figures/vqa-learning.png)

The combined training loss keeps falling after validation accuracy levels off. Before federated simulation, compare regularization and image features on the same splits and preserve the question-only control. [Scores by seed](reports/vqa-seeds.csv) · [Category results](reports/vqa-categories.csv) · [Paired intervals](reports/vqa-intervals.csv) · [Learning curves](reports/vqa-learning.csv). Intervals use 5,000 resamples of 130 validation image groups and are conditional on the fitted models.

> **Normalization pilot.** After medical adaptation, character error rate on synthetic medical validation questions fell from 17.48% to 1.10%. Both spellings normalized exactly for **261 of 333 questions**. These scores measure conversion to Bangla script. Federated training remains pending.

## Banglish variants and normalization

The [variant generator](scripts/variants.py) uses a [270-word spelling table](scripts/lexicon.tsv) to produce two Latin-script forms for each of 3,700 X-ray questions. This gives 6,334 training, 666 validation and 400 test variants. For example, the two generated forms of a training question are *pneumonia kothay obosthito?* and *niumonia kothae obosthito?*

The spellings are synthetic and await fluent-speaker review. The table covers the vocabulary of all splits. Each split uses the same rules, so this pilot tests a familiar spelling system. It cannot establish how well the model handles real patient language.

**Leakage checks.** We found 178 Latin strings with multiple Bangla targets. For medical fine-tuning we excluded ambiguous inputs and any training pair whose complete source or target occurred in medical validation or test. That left [1,309 distinct pairs covering 657 Bangla wordings](reports/variants.json). The test split and BanTMedQA were never scored during this pilot.

### Training on one RTX 3070

| Stage | Examples | Updates | Learning rate |
|---|---|---:|---:|
| General | 3,200 shuffled BanglaTLit pairs from 29,091 length-eligible training rows | 400 | 0.0005 |
| Adapted | 1,309 medical pairs plus 691 general examples repeated from stage one, cycled for 2,400 presentations | 300 | 0.0003 |

Both stages update all ByT5-small parameters with Adafactor, batch size 8, BF16 autocasting and seed 711. The solid lines show 20-step means over per-token training losses. [Run statistics](reports/normalizer.json) · [General trace](reports/loss-general.csv) · [Adaptation trace](reports/loss-adapted.csv)

![Training loss for general and medical stages](reports/figures/byt5-loss.png)

### Validation results

Character error rate (CER) counts insertions, deletions and substitutions per reference Unicode code point. Lower is better. Exact match requires the entire normalized string to match after NFC and whitespace cleanup. Higher is better.

| Validation set | Inputs | General CER | Adapted CER | General exact | Adapted exact |
|---|---:|---:|---:|---:|---:|
| All medical variants | 666 | 17.48% | 1.10% | 1.35% | 80.18% |
| Standard spelling | 333 | 15.66% | 1.25% | 1.80% | 79.28% |
| Alternate spelling | 333 | 19.29% | 0.95% | 0.90% | 81.08% |
| Unique wording × style | 338 | 19.18% | 1.31% | 2.07% | 72.49% |
| BanglaTLit sample | 96 | 20.33% | 20.54% | 5.21% | 8.33% |

![General and adapted checkpoints compared on validation questions](reports/figures/byt5-validation.png)

Medical word error rate fell from 50.28% to 3.78%. Giving each distinct wording and spelling style equal weight produces 72.49% exact match for the adapted model. On a fixed sample of 96 length-eligible BanglaTLit validation pairs, CER rose from 20.33% to 20.54%. The second stage also has more training steps. A matched run continuing only on BanglaTLit would isolate the contribution of medical data.

**[Error review](reports/normalization-categories.csv).** The adapted model matched 60 of 126 position variants (47.62%). These account for 66 of 132 total mismatches. Some errors involve spelling alternatives such as কোনো and কোনও. Other mismatches require individual review. A local queue of all 132 mismatches is available in `runs/byt5-pilot/validation_review.csv`. Greedy generation reached the 256-byte limit on two adapted general examples and zero adapted medical examples. All capped outputs are included.

**Review priority.** Check anatomical terms, negation, laterality and numbers with a fluent reviewer before interpreting the normalized results.

## Progress log

Times are local to Dhaka. The most recent update appears first.

| Date and time | Completed work | Evidence |
|---|---|---|
| 27 Dec 2026 23:32 | Triaged all 132 mismatches, trained nine classifier heads and measured image dependence and normalization effects | [VQA notebook](notebooks/03_vqa_baselines.ipynb) · [Results](reports/vqa-summary.csv) |
| 27 Dec 2026 23:26 | Generated 7,400 variants, trained two ByT5-small stages and evaluated both checkpoints on validation | [Pilot](notebooks/02_normalization.ipynb) · [Metrics](reports/normalization.csv) |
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
2. **Extend the normalization pilot.** Review errors from the initial ByT5-small run. Compare with a filtered BanglaDual augmentation run using character and word error rates and clinical meaning checks.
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

### Rerun normalization

After the core setup, activate the same environment. The second notebook needs a BF16-capable CUDA GPU. Run from the repository root.

```bash
source .venv312/bin/activate
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 notebooks/02_normalization.ipynb
```

The notebook builds `data/processed/medical_variants.csv` and `medical_tune.csv`, then trains or reuses local checkpoints in `runs/byt5-pilot/{general,adapted}`. On a clean clone both stages train. Back up the run directory and set `REUSE=False` before changing data or settings. Generated questions, predictions and weights stay local. The repository contains the generation rules, training code, aggregate results and charts.

### Rerun the pooled baselines

Run notebook 02 first to produce the local validation predictions. Then execute the following from the repository root.

```bash
source .venv312/bin/activate
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 notebooks/03_vqa_baselines.ipynb
```

[Feature extraction](scripts/vqa_features.py) reads only the official training files and caches local features. [Training and evaluation](scripts/vqa_baseline.py) writes the heads, row-level predictions and normalization review queues under `runs/vqa/`. Only aggregate results are published for this phase.

## Updating the team

For each milestone, add a dated entry at the top of the log with the method, result and a link to the relevant artifact. Rerun the notebook when inputs change, check the JSON against the tables and review every saved output before pushing. Keep raw data, patient examples, model weights, credentials and local environments outside Git.

Research use only. This project is not validated for clinical care.
