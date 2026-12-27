# bn-medvqa · Federated medical VQA in Bangla and Banglish

**CSE711** · Updated 27 Dec 2026 23:47, Dhaka (UTC+06:00) · **FedProx, rare answers and external normalization evaluated**

[06 · FedProx](notebooks/06_fedprox.ipynb) · [07 · Rare answers](notebooks/07_rare.ipynb) · [08 · BanTMedQA](notebooks/08_external.ipynb)

[Flower notebook](notebooks/05_flower.ipynb) · [Visual comparison](notebooks/04_visual.ipynb) · [Pooled baselines](notebooks/03_vqa_baselines.ipynb) · [Normalization](notebooks/02_normalization.ipynb) · [EDA](notebooks/01_eda.ipynb) · [Progress log](#progress-log) · [Reproduce](#reproduce-the-analysis)

Can four simulated hospitals train a model that answers chest X-ray questions consistently across Bangla and different Banglish spellings?

## Latest findings

**Keep FedAvg as the baseline.** FedProx reduced the distance that local weights moved, with no clear accuracy advantage. A separate retrieval step recovered more rare answers among five candidates. Real-world normalization remains unreliable, especially for numbers. The official chest X-ray test is still unscored.

### FedAvg versus FedProx

| Input | Method | Accuracy % | Macro F1 % | Mean update norm |
|---|---|---:|---:|---:|
| Normalized | FedAvg | 50.55 | 4.04 | 6.47 |
| Normalized | FedProx | 50.25 | 3.95 | 3.91 |
| Raw | FedAvg | 47.65 | 3.45 | 6.42 |
| Raw | FedProx | 47.75 | 3.47 | 4.22 |

We replayed the same four clients, 20 rounds, three seeds and one local epoch per round. All 120 FedAvg accuracy measurements matched notebook 05. With μ fixed at 0.01, Flower FedProx penalized distance from the incoming classifier weights. On normalized inputs the sample-weighted mean L2 update norm fell by 39.5%. This describes how far each client moved from the global model.

The normalized accuracy difference (FedProx minus FedAvg) was **−0.30 percentage points**, with a paired 95% bootstrap interval of −1.47 to +0.91. The raw difference was +0.10 points (−0.32 to +0.54). Both intervals include zero. These comparisons cover one partition and one penalty strength.

![Validation trajectories and normalized model update size](reports/figures/prox.png)

[Training code](scripts/proximal.py) · [Seeds](reports/prox-seeds.csv) · [Rounds](reports/prox-rounds.csv) · [Hospitals](reports/prox-sites.csv) · [Intervals](reports/prox-intervals.csv)

### Rare answers and candidate retrieval

Of 333 validation questions, 34 had a rare answer (1–10 occurrences in training), 49 had a medium-frequency answer (11–99), 188 had a frequent answer (100 or more) and 62 had an unseen answer. We retained all 333 for overall scores. Unseen answers are outside the classifier vocabulary.

| Normalized inputs | Policy | Overall top-1 % | Overall top-5 % | Rare top-1 % | Rare top-5 % |
|---|---|---:|---:|---:|---:|
| FedAvg | Standard | 50.55 | 70.97 | 0.00 | 1.96 |
| FedAvg | Weighted | 48.25 | 71.17 | 0.00 | 4.90 |
| FedAvg | Rare shortlist | 50.55 | 71.27 | 0.00 | 23.53 |
| FedProx | Standard | 50.25 | 70.77 | 0.00 | 0.00 |
| FedProx | Weighted | 48.95 | 70.77 | 0.00 | 2.94 |
| FedProx | Rare shortlist | 50.25 | 71.37 | 0.00 | 23.53 |

![Accuracy and candidate coverage by training and retrieval policy](reports/figures/rare.png)

- **Class weighting.** We retrained both heads with inverse square root frequency weights. Overall top-1 accuracy fell for both methods and rare top-1 stayed at zero.
- **Rare shortlist.** We retained the standard model's first three candidates and reserved two slots for the nearest distinct rare answer centroids. The correct answer appeared in the five candidates for **8 of 34** rare questions under each strategy. The FedAvg rare top-5 gain was 21.57 points (paired 95% interval +9.09 to +35.48). The overall FedAvg top-5 gain was only 0.30 points (−1.68 to +2.32).
- **Decision.** Use the shortlist only for retrieval experiments. The first answer remains unchanged and all rare first predictions were incorrect. Centroids use training feature sums that can expose singleton examples. They stay inside this simulation.

[Retrieval code](scripts/rare.py) · [Per-seed scores](reports/rare-scores.csv) · [Frequency groups](reports/rare-bins.csv) · [Intervals](reports/rare-intervals.csv)

### External normalization on BanTMedQA

Both frozen ByT5-small checkpoints processed all 196 parallel questions. This evaluation used only the Banglish and Bangla text columns. No answers or images were needed. The gated data, individual predictions and patient text are excluded from Git.

| Checkpoint | Character error % | Word error % | Exact questions | Digit runs preserved | Questions hitting generation cap |
|---|---:|---:|---:|---:|---:|
| General | 40.00 | 67.90 | 0/196 | 44/89 | 10 |
| Medical-adapted | 39.24 | 66.09 | 0/196 | 50/89 | 26 |

![External character error, word error and digit preservation by question length](reports/figures/external-normalization.png)

**Numbers need explicit checks.** The adapted output changed, lost or added digit sequences in 39 of the 89 digit-bearing questions. This metric compares ordered digit runs after mapping decimal scripts to ASCII. It cannot detect all changes to decimal points, doses, units or meaning. These outputs should not be used for clinical decisions.

The adapted model made fewer character errors on 99 questions, tied on 13 and made more on 84. CER changed by −0.76 points (paired 95% interval −1.82 to +0.36). The small difference is inconclusive. The 1.10% synthetic validation CER did not carry over to these real posts. Reference paraphrases and lost context may contribute to the gap.

We split at word boundaries into 565 pieces of up to 90 UTF-8 bytes. Of the 196 posts, 145 required multiple pieces. We rejoined outputs before scoring, including capped generations. Both models were evaluated once under this protocol. Further development should use separate data to avoid tuning to the external test.

[Evaluation code](scripts/external_eval.py) · [Aggregate results](reports/external-normalization.csv)

## Four hospitals with Flower FedAvg

**Round 20.** FedAvg scored 47.65% on raw mixed-script questions and 50.55% with ByT5 normalization. The local and pooled controls used the same fixed input assignments, initial weights and number of passes through the training data. Results average three seeds. We have not evaluated the official test set.

| Training | Raw accuracy % | Normalized accuracy % | Raw macro F1 % | Normalized macro F1 % |
|---|---:|---:|---:|---:|
| Local | 47.15 | 49.25 | 4.10 | 4.51 |
| Pooled | 47.85 | 50.25 | 4.10 | 4.91 |
| FedAvg | 47.65 | 50.55 | 3.45 | 4.04 |

![Validation accuracy by round, with one standard deviation over seeds](reports/figures/fl-rounds.png)

**Paired comparisons.** We resampled the 130 validation X-rays 5,000 times, keeping all questions about an image together. Intervals describe this validation sample, conditional on fitted heads and the chosen client partition.

- ByT5 effect within FedAvg, changing both training and validation inputs, +2.90 points (95% interval +0.53 to +5.31).
- Normalized FedAvg minus independent local models, +1.30 points (95% interval -2.39 to +5.03).
- Normalized FedAvg minus pooled training, +0.30 points (95% interval -2.28 to +2.92).

These are mixed-language results on 333 questions. The earlier normalization pilot scored both synthetic variants of every validation question. Its scores use a different input distribution. Macro F1 weights all 106 validation labels equally, including answers the training vocabulary cannot produce.

### Client results

| Hospital | Local normalized % | Pooled normalized % | FedAvg raw % | FedAvg normalized % |
|---|---:|---:|---:|---:|
| 1 | 39.84 | 41.06 | 36.59 | 37.80 |
| 2 | 51.55 | 53.10 | 55.81 | 56.20 |
| 3 | 57.72 | 57.72 | 50.00 | 57.32 |
| 4 | 47.79 | 49.00 | 47.79 | 50.60 |

![Per-hospital validation scores at the final round](reports/figures/fl-clients.png)

We partitioned 1,175 training X-rays and 130 validation X-rays into four groups with no shared image IDs or decoded pixels. The target shares of synthetic Banglish were 10%, 35%, 65% and 90%. The clients have different images and questions, so differences between sites cannot isolate language effects. Local accuracy pools each hospital's predictions on its own validation rows.

**Simulation scope.** Flower 1.23 runs four NumPyClient adapters sequentially in one process. Each client trains a classifier head for one local epoch per round. All four updates are weighted by question count using Flower FedAvg. Independent checks verified every layer of the first and last aggregates in each run. AdamW state resets each round for all methods. The frozen encoders, ByT5 model, answer vocabulary and feature centers were prepared centrally. This is a simulation without formal privacy guarantees or real hospital deployment.

[Partitions](reports/clients.csv) · [All rounds](reports/fl-rounds.csv) · [Seed scores](reports/fl-scores.csv) · [Per-client scores](reports/fl-clients.csv) · [Intervals](reports/fl-intervals.csv)

## Visual feature comparison

**The new heads did not improve overall validation accuracy.** The bilinear model tied the original ResNet model. We retained ResNet for federation. Question-only accuracy remained slightly higher. The visual comparison used original Bangla, 20 epochs and seeds 711–713.

| Model | Correct pairing % | Shuffled % | Pairing gain in points |
|---|---:|---:|---:|
| ResNet | 49.15 | 44.84 | 4.31 |
| DenseNet | 48.75 | 44.56 | 4.18 |
| Gated | 48.75 | 45.31 | 3.44 |
| Blend | 48.95 | 45.80 | 3.15 |
| Bilinear | 49.15 | 44.74 | 4.41 |
| Question | 49.35 | 49.35 | 0.00 |

![Correct and shuffled image pairing with results by question category](reports/figures/vision.png)

Shuffling images **within question type** 30 times per seed lowered ResNet accuracy by 4.31 points. This supports some use of image features. It does not establish a consistent advantage over text alone. DenseNet raised organ accuracy from 48.76% to 54.73% but reduced abnormality accuracy from 80.88% to 72.55%.

The [TorchXRayVision CheXpert DenseNet-121](https://github.com/mlmed/torchxrayvision) comparison changes both preprocessing and pretraining. Gated adds question-conditioned features and 11 pretrained scores. Blend combines both encoders with stronger dropout. Bilinear modulates question features using the X-ray. These comparisons informed model selection on validation. Confirming generalization requires an independent evaluation.

[Per-seed visual scores](reports/vision-seeds.csv) · [Categories](reports/vision-categories.csv) · [Paired intervals](reports/vision-intervals.csv)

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

The combined training loss keeps falling after validation accuracy levels off. The visual comparison above tests regularization and alternative features on the same splits. [Scores by seed](reports/vqa-seeds.csv) · [Category results](reports/vqa-categories.csv) · [Paired intervals](reports/vqa-intervals.csv) · [Learning curves](reports/vqa-learning.csv). Intervals use 5,000 resamples of 130 validation image groups and are conditional on the fitted models.

> **Normalization pilot.** After medical adaptation, character error rate on synthetic medical validation questions fell from 17.48% to 1.10%. Both spellings normalized exactly for **261 of 333 questions**. These scores measure conversion to Bangla script. Federated results appear above.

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
| 27 Dec 2026 23:47 | Compared FedProx, tested class weighting and rare retrieval, and evaluated two frozen normalizers on 196 posts | [06](notebooks/06_fedprox.ipynb) · [07](notebooks/07_rare.ipynb) · [08](notebooks/08_external.ipynb) |
| 27 Dec 2026 23:41 | Compared six visual and text configurations, then completed 20-round FedAvg simulations with local and pooled controls | [Visual study](notebooks/04_visual.ipynb) · [Flower](notebooks/05_flower.ipynb) |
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

Notebook 08 used all 196 for external normalization evaluation after checkpoint selection. Only 37 cases support image-and-answer evaluation, so a single case changes the score by 2.7 percentage points. These posts span multiple specialties and include reports and photos. Report them separately from X-ray results. Do not grade the 71 missing references as failures.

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

### Reproduce the visual comparison and federation

Run notebooks 02 and 03 first. From the project root, use the same CUDA environment. Notebook 04 downloads the [pinned CheXpert weights](scripts/chest.py) and verifies the digest before loading. Notebook 05 uses the selected visual architecture and trains new heads from scratch. It normalizes the assigned training questions with the local ByT5 checkpoint.

```bash
source .venv312/bin/activate
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 notebooks/04_visual.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 notebooks/05_flower.ipynb
```

[Visual models](scripts/fusion.py) · [Client assignment](scripts/client_data.py) · [Flower driver](scripts/federation.py). Local caches and checkpoints stay in `runs/vision/` and `runs/flower/`.

### Reproduce notebooks 06–08

Run 06 after 05, then 07 using the final logits from 06. The external evaluation in 08 requires the two frozen checkpoints from 02 and your own approved local BanTMedQA file. It runs on a BF16-capable GPU. From the project root run the notebooks you have the inputs for.

```bash
source .venv312/bin/activate
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 notebooks/06_fedprox.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 notebooks/07_rare.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 notebooks/08_external.ipynb
```

## Updating the team

For each milestone, add a dated entry at the top of the log with the method, result and a link to the relevant artifact. Rerun the notebook when inputs change, check the JSON against the tables and review every saved output before pushing. Keep raw data, patient examples, model weights, credentials and local environments outside Git.

Research use only. This project is not validated for clinical care.
