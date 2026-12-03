# Hinglish Sentiment Analysis Using Deep Learning and Transformer Models: A Robustness Evaluation of Spelling Variations, Slang, and Informal Language

**Status of this document.** This paper records the experiment files present in the project on 13 November 2026. Fine-tuning reports exist for XLM-RoBERTa and MuRIL. No training report and no saved weights exist yet for multilingual BERT. The untouched test set has been counted and hashed, and it has not been scored. A paired robustness set has been built and reviewed, and no model has been scored on it. Numbers below are copied from those files. Where a measurement has not been run, the section says so and does not supply a substitute score.

## Abstract

This study fine-tunes pretrained Transformer encoders for three-class sentiment classification of Roman-script Hindi–English text, commonly called Hinglish. The classes are negative, neutral, and positive. The training corpus combines the Hinglish portion of SemEval-2020 Task 9 (Patwa et al., 2020; Zenodo, 2020), a Mendeley Hinglish sentence set (Adeeb et al., 2026), and a published table of Hinglish YouTube comments. After cleaning and removal of label conflicts, the working collection is divided into a stratified 70/15/15 split. Equivalent sentences are kept inside one split. The test split is not used for training or checkpoint selection.

Two models have completed fine-tuning under a shared recipe: XLM-RoBERTa base (`FacebookAI/xlm-roberta-base`) and MuRIL base (`google/muril-base-cased`). Each model uses its own tokenizer. Training uses three epochs, a learning rate of 2e-5, an effective batch size of 8, a maximum length of 128 tokens, seed 42, and selection of the checkpoint with the lowest validation loss. On that criterion, the selected XLM-RoBERTa checkpoint is epoch 3, with validation loss 0.8509, accuracy 0.6348, and macro F1 0.6371. The selected MuRIL checkpoint is epoch 2, with validation loss 0.8422, accuracy 0.6338, and macro F1 0.6352. These are validation scores. They are not test scores, and they are not comparable with the official SentiMix leaderboard, which used a different split and weighted F1.

A separate robustness set of 120 candidate pairs was drawn only from the untouched test split. Each pair applies one of five edits: spelling variation, informal abbreviation, Hinglish slang, repeated characters, or casual typing. The gold label is copied and is not changed. One reviewer accepted 80 pairs and rejected 40. No second annotator reviewed the pairs, and no model accuracy on the clean or rewritten sentences has been calculated. The third model, `google-bert/bert-base-multilingual-cased`, is part of the planned comparison and has not yet produced a training report.

## 1. Introduction

Speakers of Hindi and English often write both languages in one sentence, using the Latin alphabet for Hindi words. The same sentence can also contain slang, shortened words, and more than one spelling of a Hindi word. A sentiment classifier that has learned one spelling can miss the same opinion written in another spelling.

Shared-task research has already treated this as a sentence classification problem. SemEval-2020 Task 9 asked systems to label code-mixed tweets as positive, negative, or neutral (Patwa et al., 2020). The organizers report that Transformer models were the most common successful approach in that contest. Later multilingual encoders differ in the text they saw before fine-tuning. XLM-RoBERTa was trained on a very large multilingual crawl (Conneau et al., 2020). MuRIL was trained for Indian languages and includes transliterated text in its pretraining design (Khanuja et al., 2021). Multilingual BERT was trained on Wikipedia in 104 languages (Devlin et al., 2019; Pires et al., 2019).

This project asks whether those differences matter for Hinglish sentiment when the labeled data, the split, and the fine-tuning recipe are held fixed. It also asks whether a small, reviewed change in spelling or informal form changes the predicted class. The second question is motivated by work showing that character-level changes can move a sentiment prediction (Pruthi et al., 2019). The robustness scores themselves are not yet available and are not estimated in this paper.

## 2. Problem statement

Given one Roman-script Hinglish sentence, assign exactly one of three labels: negative, neutral, or positive. The decision must come from the sentence text. The model does not receive a language tag at inference time.

The problem has two parts. The first is ordinary classification accuracy on text that was not used to update the weights or to choose the checkpoint. The second is stability under edits that are intended to keep the same claim and the same sentiment. Those edits are spelling variation, informal abbreviation, Hinglish slang, repeated characters, and casual typing. A rewrite that changes negation, or that no longer supports the original gold label, is not a valid robustness item.

The official SentiMix ranking does not answer the second part. Patwa et al. (2020) rank systems by weighted F1 on their own held-out tweets. They do not publish a paired spelling-robustness test of the kind built here.

## 3. Objectives

The study has six objectives.

1. Assemble a traceable three-class Hinglish corpus from published sources, and record which candidate sources were excluded and why.
2. Clean the text without deleting emoji, punctuation, negation, or Romanized Hindi, and split the result so that the test portion is unused during training and model selection.
3. Fine-tune XLM-RoBERTa, MuRIL, and multilingual BERT with the same split, each model’s own tokenizer, and a shared training recipe. Save each model separately.
4. Score every saved model on the untouched test split with accuracy, precision, recall, macro F1, weighted F1, a per-class report, and a confusion matrix.
5. Build a paired robustness set from test sentences only, review each pair, and score the same models on the original sentence and the rewrite without training on either rewrite.
6. Report only measurements that the saved experiment files contain.

Objectives 1 and 2 are complete. Objective 3 is complete for XLM-RoBERTa and MuRIL and incomplete for multilingual BERT. Objectives 4 and 5 are specified in code. Their score files do not exist yet.

## 4. Literature review

Vaswani et al. (2017) replace recurrence with self-attention and introduce the Transformer. The encoder stack used by later pretrained models is that design: multi-head attention, position-wise feed-forward layers, residual connections, and layer normalization. BERT uses the encoder only (Devlin et al., 2019). It is pretrained with a masked-language objective so that each token can use left and right context, and it is then fine-tuned by adding a task-specific output layer. Devlin et al. describe BERT-base as 12 layers, a hidden size of 768, and 12 attention heads.

Multilingual BERT applies that recipe to Wikipedia text from 104 languages with a shared subword vocabulary and no parallel-data objective (Devlin et al., 2019; Pires et al., 2019). Pires, Schlinger, and Garrette (2019) probe the released model and report that it can transfer across languages, including some code-switching settings, while also showing systematic weaknesses for particular language pairs. Patwa et al. (2020) use this model, under the name BERT-Base, Multilingual Cased, as the baseline of SemEval-2020 Task 9.

XLM-RoBERTa keeps a Transformer masked-language-model design and changes the scale and the corpus (Conneau et al., 2020). The authors train on one hundred languages and more than two terabytes of filtered Common Crawl text. They report gains over multilingual BERT on cross-lingual benchmarks, and they discuss the trade-off between sharing capacity across many languages and representing each language well. The checkpoint used here is the base model `FacebookAI/xlm-roberta-base`.

MuRIL is a BERT-base model trained for Indian languages rather than for a hundred-language mixture (Khanuja et al., 2021). The authors train with masked language modeling on monolingual text and with translation language modeling on translated and transliterated pairs. They report stronger XTREME results than multilingual BERT for the Indian languages they study, and they specifically discuss Latin-script transliteration. The checkpoint used here is `google/muril-base-cased`. Its model card states that pretraining covered 17 Indian languages and transliterated counterparts. That design is the reason MuRIL is included beside the broader multilingual models. Inclusion is not evidence that it is more accurate on this project’s test set. That comparison has not been run.

Patwa et al. (2020) define the closest published task. They release about 20,000 Hinglish tweets and about 19,000 Spanish–English tweets, each with a sentence-level sentiment label and word-level language tags. For Hinglish sentiment, two bilingual annotators had to agree or the tweet was discarded. The contest metric is the weighted average of per-class F1 on the official test tweets. Sixty-one teams submitted Hinglish systems. In their Table 3, the highest weighted F1 is 75.0, from the system KK2018, and the organizers’ multilingual-BERT baseline is ranked 45th with weighted F1 65.4. Positive F1 for KK2018 is 79.9, negative F1 is 76.9, and neutral F1 is 68.9, so neutral is the weakest of the three classes for the winning submission. The authors say that BERT-like models and ensembles were the most common successful approaches. Those figures belong to the official contest. They are cited here as prior results. They are not results of the models trained in this repository.

Character noise is a known failure mode for neural text classifiers. Pruthi, Dhingra, and Lipton (2019) show that a small number of character edits can change a sentiment prediction, including for a fine-tuned BERT classifier. Their defense is a word-recognition model placed before the classifier. This project does not implement that defense. It uses their finding only as a reason to measure, rather than assume, stability under spelling and informal edits.

## 5. Existing and proposed systems

### 5.1 Existing system

The published reference system is the SemEval-2020 Task 9 Hinglish baseline (Patwa et al., 2020). The organizers fine-tune BERT-Base, Multilingual Cased separately on the Hinglish and Spanish–English training data and rank every submission by weighted F1. On the official Hinglish test set, that baseline has weighted F1 65.4. Its per-class F1 scores in Table 3 are 70.7 for positive, 58.1 for neutral, and 68.3 for negative. The best published Hinglish submission in that table, KK2018, has weighted F1 75.0.

This repository does not reimplement KK2018, and it does not rerun the organizers’ baseline on the official split. The corpus used here adds two further sources and then draws a new stratified split. A sentence from the original SentiMix test file can therefore fall in this project’s training split. For that reason, a validation score near 0.63 macro F1 is not a claim that the present models are below, equal to, or above the 65.4 or 75.0 weighted-F1 figures.

### 5.2 Proposed system

The proposed system fine-tunes three encoder-only classifiers on the project split:

| Model | Checkpoint | Saved directory |
| --- | --- | --- |
| XLM-RoBERTa | `FacebookAI/xlm-roberta-base` | `models/xlm-roberta-hinglish` |
| MuRIL | `google/muril-base-cased` | `models/muril-hinglish` |
| Multilingual BERT | `google-bert/bert-base-multilingual-cased` | `models/mbert-hinglish` |

Each model keeps its own tokenizer. A linear classification layer maps the encoder output to three logits. The predicted class is the argmax. The checkpoint retained for each model is the epoch with the lowest validation loss, not the epoch with the highest validation F1.

The robustness component is a paired test, not a training augmentation. Original sentences come from `data/processed/splits/test.csv`. Rewrites are stored beside them in `data/robustness/robustness_test_pairs.csv`. They are not written into `train.csv`. Scoring is defined only for pairs whose review status is `pass`, and only after all three saved models exist. That scoring run has not happened.

A local Streamlit page, `app.py`, can score one sentence with the saved XLM-RoBERTa model. It is an interface over the saved checkpoint. It is not an additional experimental condition, and this paper does not report scores from that page.

## 6. Dataset

### 6.1 Sources

Three published sources were combined. Spanglish tweets from the same Zenodo archive were excluded because they are not Hinglish. The collection report also records five other candidate releases that were not used, including a Mendeley corpus whose description says much of the text was generated by language models and which is not a three-class sentiment set.

| Source | What was used | License recorded in the collection report |
| --- | --- | --- |
| SemEval-2020 Task 9 Hinglish (Patwa et al., 2020; Zenodo record 10.5281/zenodo.3974927) | 20,000 labeled tweets. Test labels were joined from the separate label file by tweet id. | CC BY 4.0 |
| `Hinglish_dataset`, Mendeley Data, DOI 10.17632/wtp7htm3ss.1 (Adeeb et al., 2026) | 2,766 Roman-script sentences labeled positive, negative, or neutral. | CC BY 4.0 |
| `shae2977/hinglish-youtube-sentiments-dataset`, Hugging Face revision `84abda5` | 3,190 comments. The publisher states that one annotator labeled them in Label Studio. This project did not scrape YouTube again. | CC BY 4.0 |

The collection script read 25,956 rows and saved 25,893. It removed 61 duplicate rows and 1 row whose text conflicted in label with another copy. No row was removed for an empty string or an unrecognized sentiment. The saved label counts were 7,849 negative, 9,461 neutral, and 8,583 positive. The largest class was 1.205 times the smallest.

By source, the saved counts were:

| Source | Negative | Neutral | Positive |
| --- | --- | --- | --- |
| SentiMix Hinglish | 5,891 | 7,492 | 6,615 |
| YouTube comments | 1,421 | 767 | 992 |
| Mendeley sentences | 537 | 1,202 | 976 |

SentiMix dominates the collection. YouTube comments are shorter: the exploratory report gives a mean of 13.39 letter-tokens for YouTube, 18.7 for SentiMix, and 18.5 for Mendeley, using tokens of at least two letters after dropping URL debris and the token `rt`. Across the combined file, the mean is 18.03 and the median is 19.0. Three hundred and twelve sentences exceed 40 such words.

### 6.2 What the exploratory counts do and do not show

On the combined file of 25,893 sentences, a closed word list marked 11,950 sentences as containing at least one listed Roman-Hindi word and one listed English word. Another 8,890 matched the Hindi list only, 4,582 the English list only, and 471 neither list. Ambiguous spellings were not allowed to decide the language. This is a coverage count for those lists. It is not the code-mixing index reported by Patwa et al. (2020), and it is not a claim about every token in the sentence.

The same exploratory pass found Unicode emoji in 4,618 sentences, more often in positive sentences (22.98 percent) than in negative (15.96 percent) or neutral sentences (14.72 percent). A fixed slang list, plus laughter strings made only from `h`/`a` or `h`/`e`, matched 2,665 sentences. Those rates are descriptive. They were not used as features.

### 6.3 Cleaning and the working split

Cleaning removed URLs, real HTML tags, control characters, and repeated spaces. It left emoji, punctuation, negation, and Romanized Hindi in the text. The cleaner read 25,893 rows, removed 112 exact duplicate rows and 73 conflicting texts, and saved 25,627 rows. None became empty. The label counts after cleaning were 7,776 negative, 9,366 neutral, and 8,485 positive.

The split uses seed 42 and target fractions 0.70, 0.15, and 0.15, stratified by sentiment. Sentences that match after case-folding and removal of emoji and punctuation are kept in the same split. The saved text still contains emoji and punctuation. Seventy-five equivalence groups, containing 154 rows, had conflicting labels and were held out of all three splits. The resulting files are:

| Split | Rows | Negative | Neutral | Positive |
| --- | --- | --- | --- | --- |
| Train | 17,821 | 5,409 (30.35%) | 6,512 (36.54%) | 5,900 (33.11%) |
| Validation | 3,820 | 1,160 (30.37%) | 1,393 (36.47%) | 1,267 (33.17%) |
| Test | 3,832 | 1,170 (30.53%) | 1,394 (36.38%) | 1,268 (33.09%) |

The row fractions are 0.6996, 0.1500, and 0.1504. Both completed training reports record `test_used_for_training_or_tuning` as false, and both record the same SHA-256 digests: train `d26f38749ddd5ae15319f5174ecf20bf79b6433bb8f5a24e06cffbd86044f592`, validation `2cc19cca05cb96bcef8f6cde6257234a7b26b60c2dff83793c47404bbd3c5c5a`, and test `2ab0256415902f5246eb58bfa47ce2a8ca08dc957727a2c97d023aa7f33e3595`. The test file was loaded far enough to count and hash it. It was not used to compute a selection metric.

## 7. Methodology

### 7.1 Classification

Each sentence is tokenized by the tokenizer shipped with that model, truncated at 128 tokens, and passed through the pretrained encoder. A randomly initialized classification layer produces three logits. Training minimizes the classification loss supplied by the Hugging Face sequence-classification head. The predicted label is the class with the largest logit. Validation accuracy and macro F1 are computed with scikit-learn from those argmax labels. Macro F1 gives each class the same weight. It is recorded at every epoch, and it is not the quantity used to choose the checkpoint.

The checkpoint rule is the lowest validation loss. This choice matters for MuRIL. Its third epoch has a higher validation accuracy and a higher validation macro F1 than its second epoch, and a worse validation loss. The saved MuRIL weights are the second epoch.

### 7.2 Robustness set

The robustness candidates are sampled from the test split only, with seed 42. A sentence is eligible when it has 4 to 28 words, at least 20 letters, and a letter ratio of at least 0.55. The sampler draws up to eight sentences for each of five phenomena and three gold labels, giving 120 candidates. A sentence is not reused across pairs. The five phenomena are spelling variation, informal abbreviation, Hinglish slang, repeated characters, and casual typing. The gold label is copied from the test row and is never edited. A candidate is rejected automatically if the rewrite is empty, if its length ratio falls outside 0.6 to 1.6, or if the negation lemmas change. Negation forms that share a lemma, including `nahi`, `nahin`, and `nhi`, are treated as the same lemma.

Spelling edits are a fixed alternation list, including `achha`/`accha`, `acchi`/`achi`, `theek`/`thik`, and several variants of `bahut`, `zyada`, `shayad`, and `zaroor`. Abbreviations include forms such as `bahut` to `bhut`, `pasand` to `psnd`, and `nahi` to `nhi`. Slang edits are likewise a fixed list, including `yaar`/`yrr` to `yr`. Repeated-character edits double the last letter of the last alphabetic word of length at least four, twice, so the word gains two characters. Casual typing lowercases the sentence, strips a fixed set of punctuation, replaces a few English forms such as `you` to `u`, and collapses whitespace.

Every candidate then received one human review. The checklist was: same test row, gold label copied unchanged, edit stays inside the named type, and the proposition and sentiment are unchanged. Eighty pairs passed and forty failed. The failures include pairs whose gold label was not a plausible reading of the sentence, along with other review exclusions. Failed pairs remain in the file so the review can be audited. They are not in the set that the scorer would use. Passed pairs use 80 distinct original sentences, and none of the accepted rewrites is identical to its original.

Passed pairs by phenomenon and gold label:

| Phenomenon | Negative | Neutral | Positive | Passed |
| --- | ---: | ---: | ---: | ---: |
| Casual typing | 6 | 6 | 6 | 18 |
| Repeated characters | 8 | 6 | 5 | 19 |
| Informal abbreviation | 7 | 5 | 5 | 17 |
| Hinglish slang | 7 | 1 | 7 | 15 |
| Spelling variation | 4 | 5 | 2 | 11 |
| Total | 32 | 23 | 25 | 80 |

There was no independent second annotator. The slang-neutral cell contains one accepted pair, so that cell cannot support a stable per-cell conclusion even after scoring.

The planned score, which has not been computed, uses the same gold label for the original and the rewrite. For each model it records clean accuracy, noisy accuracy, clean macro F1, noisy macro F1, and the drop from clean to noisy. The planned rule names the most robust model as the one with the smallest macro-F1 drop. A tie within floating-point tolerance would list every tied model. The scorer refuses to name a winner until XLM-RoBERTa, MuRIL, and multilingual BERT all have saved weights and completed training reports.

## 8. Transformer architecture

All three planned models are encoder-only Transformers in the BERT-base size family: 12 hidden layers, hidden size 768, 12 attention heads, and an intermediate size of 3,072 (Devlin et al., 2019; Vaswani et al., 2017). A classification layer maps the pooled encoder state to three logits. Softmax converts those logits to class probabilities at inference. Dropout in the released configurations is 0.1 on attention probabilities and on hidden states.

The measured architectures of the two finished runs are:

| | XLM-RoBERTa | MuRIL |
| --- | --- | --- |
| Runtime classifier | `XLMRobertaForSequenceClassification` | `BertForSequenceClassification` |
| Tokenizer class | `XLMRobertaTokenizer` | `BertTokenizer` |
| Vocabulary size | 250,002 | 197,285 |
| Maximum position embeddings | 514 | 512 |
| Parameters, including the classification layer | 278,045,955 | 237,558,531 |
| Trainable parameters | 278,045,955 | 237,558,531 |
| Saved weight file | 1,112,208,084 bytes | 950,257,668 bytes |

XLM-RoBERTa’s larger vocabulary accounts for most of the parameter gap. Both models were fine-tuned with every parameter trainable. The multilingual BERT parameter count is not reported here because that run has not written a training report. Its planned checkpoint is the cased base model, which uses the same 12-layer BERT-base shape (Devlin et al., 2019; Pires et al., 2019).

Sentences longer than 128 tokens are truncated. With the XLM-RoBERTa tokenizer, 33 training sentences and 10 validation sentences exceed that length. With the MuRIL tokenizer, the counts are 25 and 8. The test-set truncation count has not been written, because the test file was not tokenized for scoring.

## 9. Experimental setup

The shared recipe, recorded in both training reports, is:

| Setting | Value |
| --- | --- |
| Epochs | 3 |
| Learning rate | 2e-5 |
| Optimizer | `adamw_torch` |
| Learning-rate schedule | linear |
| Warmup steps | 0 |
| Weight decay | 0 |
| Requested batch size | 8 |
| Seed | 42 |
| Maximum length | 128 |
| Selection metric | validation loss |
| Reported validation metrics | accuracy and macro F1 |

The machine used for the completed runs was an Apple GPU through MPS, with 16 GB of memory shared with the operating system. The memory plan therefore used a physical batch of 4, gradient accumulation of 2, bfloat16, and gradient checkpointing. The effective batch remains 8. Pin memory was off. This is a hardware accommodation. It is not a change to the requested batch size or the learning rate.

XLM-RoBERTa was resumed from a checkpoint at epoch 1, global step 2,228. Its report states that the validation history includes the earlier epoch, while the wall-clock time covers only the continuation process. That continuation ran from 2026-11-13T02:46:16Z to 2026-11-13T03:24:37Z, which the report records as 38.3 minutes and 2,294.6 seconds inside the training loop. MuRIL was not resumed. Its full run went from 2026-11-13T03:24:42Z to 2026-11-13T05:14:57Z, recorded as 110.2 minutes and 6,609.0 seconds inside the training loop. Because one clock is partial and the other is complete, this paper does not rank the models by training time.

Checkpoints were deleted after the selected model and its tokenizer were saved. There are 2,228 optimizer steps per epoch and 6,684 steps in three epochs, which matches both reports.

The planned test evaluation, not yet run, loads only `test.csv`, checks that each training report says the test split was unused and that the test hash matches, and predicts with the saved tokenizer at a batch size of 16. It computes accuracy, macro and weighted precision, recall, and F1, a per-class report, and a confusion matrix, and it checks that the accuracy matches the trace of that matrix. The hardest class is defined in that script as the class with the lowest mean per-class F1 across the scored models. No such mean exists yet.

## 10. Performance evaluation

This section reports the validation measurements that were used to monitor training. It does not report test precision, test recall, test F1, or a test confusion matrix. Those files are absent from `outputs/evaluation/`.

Validation history:

| Model | Epoch | Steps | Validation loss | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| XLM-RoBERTa | 1 | 2,228 | 0.9143 | 0.5751 | 0.5732 |
| XLM-RoBERTa | 2 | 4,456 | 0.8585 | 0.6165 | 0.6171 |
| XLM-RoBERTa | 3 | 6,684 | 0.8509 | 0.6348 | 0.6371 |
| MuRIL | 1 | 2,228 | 0.8861 | 0.5924 | 0.5874 |
| MuRIL | 2 | 4,456 | 0.8422 | 0.6338 | 0.6352 |
| MuRIL | 3 | 6,684 | 0.8480 | 0.6450 | 0.6488 |

The values are rounded to four decimal places from the training reports. The unrounded selected losses are 0.8508889675140381 for XLM-RoBERTa and 0.8422099947929382 for MuRIL.

Selected checkpoints, which are the weights saved for later evaluation:

| Model | Selected epoch | Validation loss | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| XLM-RoBERTa | 3 | 0.8509 | 0.6348 | 0.6371 |
| MuRIL | 2 | 0.8422 | 0.6338 | 0.6352 |

Both selected runs reach roughly 0.63 to 0.64 accuracy and macro F1 on the same 3,820 validation sentences. MuRIL’s selected checkpoint has the lower validation loss. XLM-RoBERTa’s selected checkpoint has a slightly higher validation accuracy and macro F1. The gap is small, and it is measured on the split that chose the checkpoint. It is not a test result.

MuRIL’s unsaved third epoch is a useful caution. Its validation accuracy is 0.6450 and its macro F1 is 0.6488, both higher than epoch 2, while its loss rises from 0.8422 to 0.8480. Under the declared rule, epoch 2 is the model that will be evaluated. Quoting the epoch-3 F1 as the MuRIL result would describe a checkpoint that was not kept.

No per-class validation precision or recall was stored in the training reports, so this paper does not identify a hardest class. The official SentiMix table does show a weaker neutral F1 for the winning system and for the baseline (Patwa et al., 2020). That published pattern is not evidence about these two checkpoints.

## 11. Robustness analysis

The robustness analysis that can be reported now is the construction and review of the paired set. Model behavior on that set cannot be reported.

The set was built from untouched test sentences. One hundred and twenty candidates were proposed, eight for each phenomenon and gold label. Review accepted 80 and rejected 40. Accepted rewrites differ from their originals, keep the copied gold label, and are excluded from training by construction. The scorer also checks that an accepted original or rewrite does not occur in `train.csv` before it will score the set. That check has not yet been executed as part of a scoring run. The proposal script’s own checks rejected negation changes before review.

The review is a single pass. The report field specified for the future scoring file sets `independent_second_annotator` to false. Several gold labels in the source corpus are noisy enough that a rewrite had to be rejected because the label was not a plausible reading of the original sentence. Those pairs were not relabeled. Remaining label noise can still affect the 80 accepted pairs. The slang-neutral cell has one pair, so a future per-phenomenon table should not be read as equally precise in every cell.

No clean accuracy, noisy accuracy, macro-F1 drop, or ranking of robustness has been calculated for XLM-RoBERTa, MuRIL, or multilingual BERT. The implementation withholds that ranking until the third model is saved. This paper therefore does not name a most robust model.

A separate file of hand-built example pairs, including motivating spelling pairs such as `Bahut achha hai` beside `Bahut accha h`, exists for illustration. It is not the evaluation set. Its pairs were not drawn from the test split, and this paper does not treat them as measured robustness.

## 12. Results

The completed results are the corpus counts in Section 6, the validation numbers in Section 10, and the robustness-set counts in Section 11.

On the validation split that selected the checkpoints, XLM-RoBERTa improves at every epoch, and epoch 3 is both the lowest-loss epoch and the highest macro-F1 epoch. MuRIL’s loss is lowest at epoch 2. Its accuracy and macro F1 continue to rise at epoch 3, so the saved model is not the MuRIL epoch with the best validation F1. The two saved models are close on validation loss, accuracy, and macro F1. Neither result is a test-set result.

The robustness review produced a scored-candidate size of 80 pairs from 3,832 test sentences. That is a designed probe, not a sample large enough to replace the full test evaluation. Forty of 120 candidates failed review, which is evidence that automatic rewriting plus the original gold label does not automatically preserve a usable sentiment item.

The following results were requested by the study design and are not available in the experiment files on 13 November 2026:

- multilingual BERT training time, validation loss, validation accuracy, and validation macro F1
- test accuracy, precision, recall, macro F1, weighted F1, per-class scores, and confusion matrices for any model
- the hardest sentiment class under the test-set rule
- clean and noisy accuracy, clean and noisy macro F1, and performance drop for any model
- the most robust model

## 13. Limitations

The validation scores are optimistic relative to a final estimate because the same validation split selected the epoch. The test split was protected from that choice, and it has not yet been used to publish an unbiased estimate.

The working split is not the official SentiMix split. Sources were pooled, cleaned, and restratified. Official test tweets may appear in this project’s training file. Comparison with the published 65.4 and 75.0 weighted-F1 numbers would mix different data, different metrics, and different selection procedures.

SentiMix supplies most of the rows. YouTube comments were labeled by one annotator, according to the publisher’s description recorded in the collection report. The Mendeley sentences include formal and religious prose as well as short comments, according to the same report. A single accuracy therefore mixes registers.

Label noise is visible in the pipeline itself: 1 conflicting text at collection, 73 conflicting texts at cleaning, and 154 rows held out of the split because equivalent sentences disagreed. The robustness review rejected further pairs whose labels were not a plausible reading. Accepted pairs can still contain a doubtful label. There was no second robustness reviewer.

The code-mixing, emoji, and slang figures come from closed lists. They undercount forms outside those lists and can misclassify ambiguous words by refusing to count them. They should not be quoted as linguistic population rates.

XLM-RoBERTa’s recorded duration excludes the work already stored in the epoch-1 checkpoint. Training-time comparison is therefore not available. Both finished runs used bfloat16 and gradient checkpointing on a shared-memory Apple GPU. A later run on another device can differ even with the same seed and recipe.

Truncation at 128 tokens drops the tail of a small number of training and validation sentences. The robustness edits are also narrow: they apply fixed lists or one mechanical change. They do not represent every informal spelling a writer might use. The accepted slang-neutral cell has one sentence.

Multilingual BERT was part of the design because it is the architecture family of the published SentiMix baseline. Until its report and weights exist, any three-way conclusion would be incomplete. The scoring code is written to refuse that conclusion rather than rank the two finished models alone.

## 14. Future scope

The next measurement is to finish fine-tuning `google-bert/bert-base-multilingual-cased` under the same recipe, then run the test evaluation and the verified robustness scorer. Those runs should write the CSV and figure files the scripts already name, and the tables in Sections 10 and 11 should be replaced with those outputs rather than extended by hand.

After the three test reports exist, the hardest class can be identified from per-class F1. After the robustness report exists, the most robust model can be identified from the macro-F1 drop, including a tie if the values match within the script’s tolerance. Phenomenon-level numbers should be read with the cell counts in Section 7, especially the single slang-neutral pair.

A second reviewer for the 80 accepted pairs would test whether the single review is stable. Pairs that fail because the gold label is implausible could be studied as label noise. They should not be relabeled and then quietly added to the scored set without a new recorded review.

The present design does not train on the rewrites. A later experiment could compare that choice with a training augmentation, using a new split so that the current test pairs remain unused. That experiment is not part of the evidence in this paper. The official SentiMix split could also be scored separately, without the Mendeley and YouTube rows, if the goal is a number that can sit beside Table 3 of Patwa et al. (2020). The present validation scores cannot.

## 15. Conclusion

The project has a traceable three-class Hinglish corpus, a stratified split that keeps the test file out of training and checkpoint selection, and two fine-tuned Transformer classifiers saved with their own tokenizers. On the validation split, the selected XLM-RoBERTa model reaches loss 0.8509, accuracy 0.6348, and macro F1 0.6371 at epoch 3. The selected MuRIL model reaches loss 0.8422, accuracy 0.6338, and macro F1 0.6352 at epoch 2. MuRIL’s later epoch scores higher on accuracy and macro F1 and is not the saved model, because validation loss is the selection rule.

The robustness contribution that is finished is the paired test set: 120 candidates from the untouched test split, 80 accepted by one reviewer, and 40 rejected, with gold labels copied rather than rewritten. The contribution that is not finished is the measurement. Multilingual BERT has no saved result, the 3,832 test sentences have not been scored, and no model has been compared on the 80 clean–noisy pairs. Until those files exist, the study can support a description of the method and the validation behavior of two models. It cannot support a test-set ranking or a claim about which model is more robust to spelling, slang, or informal writing.

## References

Adeeb, A. K., Roshan, J., Malakji, R., Shinde, G. R., Bobhate, G., and Fantangare, S. (2026). *Hinglish_dataset* (version 1). Mendeley Data. https://doi.org/10.17632/wtp7htm3ss.1

Conneau, A., Khandelwal, K., Goyal, N., Chaudhary, V., Wenzek, G., Guzmán, F., Grave, E., Ott, M., Zettlemoyer, L., and Stoyanov, V. (2020). Unsupervised cross-lingual representation learning at scale. In *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics* (pp. 8440–8451). Association for Computational Linguistics. https://doi.org/10.18653/v1/2020.acl-main.747

Devlin, J., Chang, M.-W., Lee, K., and Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. In *Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies* (pp. 4171–4186). Association for Computational Linguistics.

Khanuja, S., Bansal, D., Mehtani, S., Khosla, S., Dey, A., Gopalan, B., Margam, D. K., Aggarwal, P., Nagipogu, R. T., Dave, S., Gupta, S., Gali, S. C. B., Subramanian, V., and Talukdar, P. (2021). MuRIL: Multilingual representations for Indian languages. arXiv:2103.10730. https://arxiv.org/abs/2103.10730

Patwa, P., Aguilar, G., Kar, S., Pandey, S., PYKL, S., Gambäck, B., Chakraborty, T., Solorio, T., and Das, A. (2020). SemEval-2020 task 9: Overview of sentiment analysis of code-mixed tweets. In *Proceedings of the Fourteenth Workshop on Semantic Evaluation* (pp. 774–790). International Committee for Computational Linguistics. https://doi.org/10.18653/v1/2020.semeval-1.100

Patwa, P., Aguilar, G., Kar, S., Pandey, S., PYKL, S., Gambäck, B., Chakraborty, T., Solorio, T., and Das, A. (2020). *SemEval-2020 task 9: Overview of sentiment analysis of code-mixed tweets* [Data set]. Zenodo. https://doi.org/10.5281/zenodo.3974927

Pires, T., Schlinger, E., and Garrette, D. (2019). How multilingual is multilingual BERT? In *Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics* (pp. 4996–5001). Association for Computational Linguistics.

Pruthi, D., Dhingra, B., and Lipton, Z. C. (2019). Combating adversarial misspellings with robust word recognition. In *Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics* (pp. 5582–5591). Association for Computational Linguistics. https://doi.org/10.18653/v1/P19-1561

shae2977. (n.d.). *Hinglish YouTube comments sentiment dataset* (revision 84abda5e30d082a66c251fc46513cb89ce866cbb) [Data set]. Hugging Face. https://huggingface.co/datasets/shae2977/hinglish-youtube-sentiments-dataset

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., and Polosukhin, I. (2017). Attention is all you need. In *Advances in Neural Information Processing Systems 30*. https://papers.neurips.cc/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html

### Model checkpoints cited as software, not as experimental scores

`FacebookAI/xlm-roberta-base`, `google/muril-base-cased`, and `google-bert/bert-base-multilingual-cased`, as named in the project configuration and in the completed training reports.

### Project files that supply the numbers in this paper

`data/processed/collection_report.json`, `data/processed/preprocess_report.json`, `data/processed/splits/split_report.json`, `outputs/eda/eda_summary.json`, `outputs/training/xlmr_training_report.json`, `outputs/training/muril_training_report.json`, and `data/robustness/robustness_test_pairs.csv`.
