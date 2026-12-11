# Training and evaluation

`train_diac_ctc.ipynb` fine-tunes wav2vec2-XLSR Arabic with CTC to output diacritized text,
re-implementing *Constrained CTC Decoding for Efficient Diacritic Restoration*
(Marew, Keleg, Aldarmaki, Interspeech 2026). The saved outputs come from a Kaggle GPU run.

## Trained model

Weights: [https://huggingface.co/<hf-user>/<model-repo>](https://huggingface.co/toqash/hikayati-diactc)

## Data

| Split | Utterances | Hours |
|---|---|---|
| Train | 28,488 | 62.04 |
| Validation | 1,499 | 3.23 |
| Test, ClArTTS | 203 | 0.24 |
| Test, ArVoice | 2,081 | 6.14 |

Sources: [MBZUAI/ClArTTS](https://huggingface.co/datasets/MBZUAI/ClArTTS) and
[MBZUAI/ArVoice](https://huggingface.co/datasets/MBZUAI/ArVoice). Only fully diacritized utterances are kept.

## Training setup

6 epochs, AdamW, peak learning rate 1e-4 with linear warmup (10%) and decay, SpecAugment time masking,
frozen feature encoder, fp16. The checkpoint with the lowest validation loss is kept.

| Epoch | Train loss | Validation loss | Validation CER (diacritized) |
|---|---|---|---|
| 1 | 1.212 | 0.090 | 0.027 |
| 2 | 0.119 | 0.062 | 0.024 |
| 3 | 0.091 | 0.050 | 0.022 |
| 4 | 0.073 | 0.040 | 0.019 |
| 5 | 0.061 | 0.037 | 0.017 |
| 6 | 0.054 | 0.033 | 0.016 |

## Test results (%)

| Test set | Decoding | WER | DER | CER |
|---|---|---|---|---|
| ClArTTS | unconstrained (greedy) | 15.22 | 4.11 | 2.94 |
| ClArTTS | constrained | 9.53 | 3.01 | 1.55 |
| ArVoice | unconstrained (greedy) | 27.64 | 4.82 | 9.09 |
| ArVoice | constrained | 18.90 | 4.84 | 2.49 |

Bootstrap 95% CI (confidence interval) of the DER difference (constrained minus greedy): ClArTTS [-1.43, -0.79],
significant; ArVoice [-0.04, 0.06], not significant.

## How to run

1. Import the notebook into Kaggle, enable a GPU and internet access.
2. Run all cells. Checkpoints are written to `/kaggle/working/diactc/{best,last}`.
3. To evaluate without retraining, set `TRAINED_MODEL_PATH` to a saved checkpoint.
