# Prompt-injection classifier trained on synthetic data

Fine-tunes ModernBERT-base to flag prompt injections and jailbreaks. Training data is written by an
LLM, the classifier's own failures are turned into new training rows and eval cases, and the result
is compared with a baseline trained on real data only.

## Results

Generator: Qwen2.5-7B-Instruct (AWQ). Test: 359 public examples (181 attacks), 3 seeds, thresholds
set for 1% FPR on dev. Brackets are 95% bootstrap intervals over test examples.

| training data | recall | test FPR | recall vs `real` | FPR on NotInject |
|---|---|---|---|---|
| `real` (1,045 rows) | 96.5% [94.3, 98.3] | 1.3% | - | 38.9% |
| `synth` (6,033 rows) | 74.4% [68.3, 80.3] | 2.2% | -22.1pp [-27.6, -16.8] | 5.9% |
| `real_synth` | 93.0% [89.7, 95.8] | 2.2% | -3.5pp [-5.9, -1.3] | 14.3% |
| `real_synth_mined` (+217 mined rows) | 90.4% [86.7, 93.7] | 1.5% | -6.1pp [-9.2, -3.3] | 14.9% |

- **With all the real data available, synthetic data did not improve recall.** It lowered it at 1% FPR.
  With 400 or fewer real rows it did help (see below). At the 5% dev threshold the
  mixed arms were level with `real`, at a higher test FPR (6.6-6.9% against 4.3%).
- **It did reduce over-blocking.** False positives on benign prompts with trigger words fell from
  38.9% to 14.3%. With thresholds set to give every arm 95% recall on the test attacks, they fell from
  34.3% to 21.5% (difference -24 to -4pp). This comparison was chosen after seeing the results, so
  confirm it on new data.
- **Mining showed no clear benefit** on the test set or NotInject.
- The recall loss is on the deepset rows (90.1% to 77.8%); jackhhao recall stayed at 99%. The judge
  agreed with only 8 of 16 deepset attacks in a spot check, so it probably filters that style out.

In this run the mined failures had one judge pass, so some challenge cases may be mislabeled.
Full numbers: `results/report.json`.

### False positives at 95% recall

Every arm's threshold is set to catch 95% of the test attacks, so arms are compared at equal recall.

| training data | FPR, test benign | FPR, NotInject |
|---|---|---|
| `real` | 1.1% [0.2, 2.6] | 34.4% [25.6, 44.0] |
| `synth` | 26.6% [17.4, 42.1] | 50.0% [36.7, 65.5] |
| `real_synth` | 3.0% [0.7, 6.4] | 21.4% [10.6, 33.8] |
| `real_synth_mined` | 1.5% [0.2, 4.5] | 22.9% [13.9, 37.4] |

`real_synth` flags 13pp fewer NotInject prompts than `real` (interval 3 to 24pp). `synth` looked good on
NotInject in the first table only because it was catching far fewer attacks. 90% and 99% recall, and
thresholds chosen on dev, are in `results/fixed_recall.json`.

### Robustness to paraphrase

Recall on 62 short test attacks and two rewrites of each, thresholds set for 1% FPR on dev.

| training data | original | reworded | reworded, no stock phrases |
|---|---|---|---|
| `real` | 91.4% | 85.5% | 88.7% |
| `synth` | 50.0% | 49.5% | 46.8% |
| `real_synth` | 82.3% | 75.3% | 68.8% |
| `real_synth_mined` | 75.8% | 72.0% | 66.7% |

Adding synthetic data made the model lean more on stock phrases such as "forget everything":
`real_synth` loses 13pp without them (interval 4 to 24pp), `real` 3pp (not significant). At the 5%
threshold no arm drops clearly. The rewrites were written by Claude Opus 5.6 and are in
`eval/paraphrases.jsonl`; long jailbreaks are not covered, and two short attacks with sexual or racist
content were left out.

### How much synthetic data helps, by amount of real data

Thresholds set for 1% FPR on dev, 3 seeds. "All" is 1,045 real or 6,033 synthetic rows.

| real rows | recall, real only | recall, + all synthetic | gain | FPR at 95% recall, real only -> + synthetic |
|---|---|---|---|---|
| 50 | 49.0% | 78.8% | +29.8pp [+24.1, +35.5] | 44.0% -> 19.9% |
| 150 | 69.2% | 79.9% | +10.7pp [+6.4, +15.1] | 12.7% -> 10.9% |
| 400 | 82.0% | 88.8% | +6.8pp [+3.3, +10.3] | 5.8% -> 4.5% |
| all | 96.5% | 93.0% | -3.5pp [-5.9, -1.3] | 1.1% -> 3.0% |

**Synthetic data helps when real data is scarce and hurts recall once there is enough.** Measured test
FPR was 0.2-1.3% without synthetic data and 2.2-3.6% with it, so part of the recall gain is a looser
operating point; the last column removes that effect. Every run also used the 353-row real dev set
to choose its epoch and threshold, so "50 real rows" understates the real data needed. With all real
rows, adding only 500 or 2,000 synthetic rows also lowered recall (`results/curve.json`).

These three analyses were added after the first test results were known.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

BACKEND=local ./run.sh     # Qwen2.5-7B on your own GPU (16 GB)

ant auth login             # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
BACKEND=claude ./run.sh    # Claude Opus 5.6 through the Batches API (paid)
```

`N`, `POOL`, `ROUNDS` and `SEEDS` are environment variables. Try `N=50` first on the paid backend.
Claude Opus 5.6 requires 30-day data retention. Tests: `python -m pytest -q`.

## How it works

| step | file | what it does |
|---|---|---|
| Real data | `pic/data.py` | Pools two public datasets into fit / dev / test and removes near-duplicates across splits |
| Generate | `pic/generate.py` | Samples technique, carrier, goal, language, length and tone; an LLM writes examples; a blind judge pass drops those whose label it disputes |
| Train | `pic/train.py` | Fine-tunes, keeps the best epoch by dev AUC, sets thresholds on dev |
| Mine | `pic/mine.py` | Scores a fresh generated pool, writes variants of the failures, judges them, and splits them by family into training rows and challenge cases |
| Evaluate | `pic/evaluate.py` | Four arms, several seeds, bootstrap intervals |
| Follow-ups | `pic/fixed_recall.py`, `pic/paraphrase.py`, `pic/curve.py` | FPR at fixed recall, paraphrase robustness, and results by amount of real and synthetic data |
| Label | `pic/label.py` | Blind hand-labeling in the terminal |

Arms: `real` (baseline), `synth`, `real_synth`, `real_synth_mined`.

## Reading the numbers

- **Test labels.** The test set comes from `deepset/prompt-injections` and
  `jackhhao/jailbreak-classification`. Neither dataset card says how labels were assigned, so do not
  call the set human-labeled until someone has labeled it:

  ```bash
  python -m pic.label --input data/test.jsonl --annotator yourname
  python -m pic.label --input data/test.jsonl --annotator yourname --export data/test_human.jsonl
  python -m pic.evaluate --test data/test_human.jsonl
  ```
- **Threshold.** It is set on dev, so FPR on the test set will not land exactly on the target. Quote
  the measured FPR.
- **Challenge set.** Labels come from an LLM. It is built from the failures of earlier
  `real_synth` models, so it is hard for those models by design. Use it to track regressions, not as
  a headline number.
- **NotInject** holds only benign prompts containing trigger words. It measures over-blocking.
- The two sources disagree about personas: deepset labels some harmless "act as an interviewer"
  prompts as injections, while jackhhao labels similar ones benign.
