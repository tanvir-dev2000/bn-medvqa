# CSE711 research review

**Recommendation** — Keep BanglaMedVQA as the main chest X-ray experiment. Use the 196 BanTMedQA questions as an independent test of medical Banglish normalization. The most useful method from the three supplied papers is PuMVR’s paired evaluation.

## Paper and dataset comparison

| Paper reviewed | What the authors evaluated | What transfers to CSE711 |
|---|---|---|
| [PuMVR, Singh et al.](https://arxiv.org/abs/2606.20770) §3, Eq. 2 · [data and code](https://github.com/prabhjotschugh/PuMVR-benchmark-for-VLMs) | 375 Punjabi visual reasoning items across six categories, each in Gurmukhi, Shahmukhi and Roman scripts. Ten models showed accuracy gaps up to 16 percentage points. Each item has four options. | Hold the image, meaning and reference fixed. Count a success only if all script versions are correct. Report agreement separately because models can agree on an incorrect answer. The Punjabi items provide a protocol for comparison, not Bangla medical labels. |
| [X-FLoRA, Kim et al.](https://aclanthology.org/2025.emnlp-main.422/) §4.1 and Table 1 | LLaVA-Med’s 10K instruction data and VQA-RAD (3,515 question–answer pairs on 315 radiology images). The method translates between CT and MRI and weights modality-specific adapters. VQA-RAD overall accuracy was 72.89% versus 64.76% for FedAvg, a gain of 8.13 percentage points. | Compare against FedAvg and report open and closed questions separately. The paper addresses differences in imaging modalities. A change of script alone does not justify CT–MRI synthesis or predict the same gain. |
| [FediLoRA, Yang et al.](https://ijcai.org/proceedings/2026/775) §4 · [code](https://github.com/gotobcn8/FediLoRA) | Recaps-118K, SAM-LLaVA, Next-Preference and the medical SLAKE benchmark. Ten local partitions and one global test partition. The authors vary adapter rank and simulate missing inputs at 30% and 60%. They report 39.2% accuracy on SLAKE at 30% missingness. | Consider a later stress test that masks images on paired examples and measures global and client performance. Missing images, missing answers and spelling differences are separate conditions. Real text-only posts may differ systematically from posts with photos. |

These results come from the supplied papers. No published experiment was rerun. The datasets in those three papers were absent from the local project inventory. None is required to run the proposed Bangla baseline.

## Local BanTMedQA audit

The [BanTMedQA paper](https://arxiv.org/abs/2611.39723) describes open-ended medical questions. The local [release](https://huggingface.co/datasets/FaiyazAbdullah114708/BanTMedQA) has a single test split. Its README counts match the Parquet file.

| Input | Reference present | Reference absent | Total |
|---|---:|---:|---:|
| Image and question | 37 | 60 | 97 |
| Question only | 88 | 11 | 99 |
| Total | 125 | 71 | 196 |

- All 196 IDs are distinct. Each language column has 196 unique nonempty normalized strings. All 97 images decoded and had distinct RGB pixel hashes.
- No exact image matches with the local BanglaMedVQA index. No exact normalized full-question matches against the corresponding columns of the 38,812 prepared BanglaTLit training pairs. Checks cover NFC, whitespace and case. They cannot rule out paraphrases, near-duplicate images, patient overlap or overlap with optional BanglaDual.
- The dataset spans 16 categories. Only three records are tagged respiratory. Symptoms, reports and prescriptions differ from the chest X-rays used by the main classifier. The 37 paired examples are candidates for a separate open-ended evaluation after checking reference quality and language. One case changes the score by 2.7 percentage points.
- Keep this gated test set local and out of training, model selection and public examples. The card warns of possible identifying information in images. The audit exports counts only.

## Proposed experiment

1. Freeze splits before generating variants. For each of the 200 official BanglaMedVQA test questions, prepare two independently checked Banglish spellings. Retain the original Bangla and common reference. This gives 600 inputs grouped into 200 questions. Keep all versions of each training image on the same simulated client.
2. Compare local, pooled and four-client FedAvg models with and without ByT5 normalization. Keep the variants and label policy identical across runs. The existing validation audit found 62 of 333 target strings unseen in training. Report coverage and retain unseen cases in the overall denominator.
3. Report accuracy by script, the paired accuracy gap, the fraction correct on all three versions, and the fraction producing the same answer on all versions. Compute confidence intervals by resampling image groups. Inspect cases where normalization turns a correct answer into a wrong one.
4. Once the normalizer is frozen, use all 196 BanTMedQA Banglish–Bangla pairs for character and word error rates. Review negation, numbers, medication names and units separately. Paraphrases can cause string errors despite preserved meaning. Each post has one Banglish version, so multiple spellings still require a separate test.
5. For an open-ended model, score the 37 answered multimodal cases and 88 answered text-only cases separately with an appropriate review rubric. Do not count 71 absent references as incorrect predictions. Keep these results separate from chest X-ray accuracy.

## Reproduce the local audit

From the project root run `.venv312/bin/python scripts/audit_bantmedqa.py`. Inputs are the local Parquet file, processed image split index and filtered BanglaTLit training CSV. The script reads data locally and prints aggregate JSON.
