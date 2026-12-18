# English-to-Hindi Transformer

**[Translate a sentence in your browser](https://en-hi-transformer.streamlit.app/)** · [Hugging Face Space](https://huggingface.co/spaces/dhirajbhosale/en-hi-transformer) · [Model card and weights](https://huggingface.co/dhirajbhosale/en-hi-transformer) · [Download code and weights](https://github.com/dhiraj-satish-bhosale/en-hi-transformer/archive/refs/heads/main.zip)

A 19.7M-parameter encoder–decoder Transformer trained from scratch on the IIT Bombay English–Hindi parallel corpus. This repository includes the PyTorch implementation, a trained model, both tokenizers and the full training log.

| IITB test BLEU | IITB test chrF | Training pairs |
| ---: | ---: | ---: |
| **11.95** | **37.44** | 1,384,868 |

Scores use greedy decoding on all 2,507 official test pairs.

[Run the model](#run-the-model) · [Results](#results) · [Reproduce the evaluation](#reproduce-the-evaluation) · [Train from scratch](#train-from-scratch)

## Run the model

For a quick test, open [Streamlit](https://en-hi-transformer.streamlit.app/) and compare “He attended the meeting.” with “He did not attend the meeting.” Does the Hindi keep the negation? The app defaults to beam width 4. Set it to 1 to use the decoding method behind the test scores.

Use Python 3.11 and Git. The [82 MB model file](weights/iitb-en-hi.pt) includes both tokenizers. A CPU is enough for inference. The first translation needs no dataset download.

**1. Clone the repository and create a virtual environment.**

```bash
git clone https://github.com/dhiraj-satish-bhosale/en-hi-transformer.git
cd en-hi-transformer
python -m venv .venv
```

**2. Activate it.** In Windows PowerShell run `.\.venv\Scripts\Activate.ps1`. On Linux or macOS run `source .venv/bin/activate`. If PowerShell blocks activation, replace `python` below with `.\.venv\Scripts\python.exe`.

**3. Install the inference dependencies and translate a sentence.**

```bash
python -m pip install -r requirements-inference.txt
python translate.py --text "India is a beautiful country."
```

```text
भारत एक सुंदर देश है।
```

The CLI uses CUDA when available and falls back to CPU. It translates one sentence at a time. The default is beam search with width 4 and length penalty 0.6. Use `--beam-size 1` for greedy decoding.

### What the model gets right and wrong

I ran these prompts with the bundled weights and the default beam width. The Hindi outputs are unedited. These are selected demonstrations, separate from the test set scores.

| English input | Model output |
| --- | --- |
| The children are playing in the park. | बच्चे पार्क में खेल रहे हैं। |
| The government has announced a new policy. | सरकार ने एक नई नीति की घोषणा की है। |
| He did not attend the meeting. | उसने बैठक में भाग नहीं लिया। |
| The price of petrol has increased. | पेट्रोल की कीमत बढ़ गई है। |
| The meeting will be held on Monday. | यह बैठक मेण्डे पर आयोजित की जाएगी। |
| The train arrived two hours late. | रेल दो घंटे बाद पहुंच गया। |

The model kept the negation in the meeting example. It also turned *Monday* into a rough transliteration instead of सोमवार. In the train example, दो घंटे बाद means “two hours later”, which loses the fact that the train was late. Names, dates, quantities and fluent-looking paraphrases deserve a human check.

If a translation changes the meaning, [share a minimal example](https://github.com/dhiraj-satish-bhosale/en-hi-transformer/issues/new) with the English input, beam width, prediction and suggested Hindi. Use a made-up sentence and leave out personal information.

## Results

I selected **epoch 8, update 173,045** before evaluating the test split. It had the highest greedy validation BLEU recorded during training. The lowest validation loss came 19,455 updates later.

| Split | Pairs | BLEU ↑ | chrF ↑ |
| --- | ---: | ---: | ---: |
| Validation, selected checkpoint | 520 | 11.41 | 37.55 |
| Test, selected checkpoint | 2,507 | 11.95 | 37.44 |

In a [follow-up comparison](results/research-note.md), the later checkpoint changed 452 of 520 validation translations. Its BLEU gain was small (+0.15, 95% paired bootstrap interval −0.40 to +0.66). The released weights and test scores are unchanged.

![Training and validation loss across 198,000 updates, with a close-up of the final 48,000 updates](results/loss.png)

Training loss is averaged over non-padding target tokens since the previous check. Validation uses teacher forcing on the full validation split with dropout disabled. Both use label smoothing of 0.1. The minimum validation loss was **4.0594 at step 192,500**. Training stopped at step 198,000 during epoch 10 after 12 checks without improvement.

![Greedy validation BLEU and chrF by optimizer update](results/quality.png)

The last point is the early-stopping evaluation. BLEU peaked at epoch 8, while chrF continued to improve. This is a single training run. Small differences between checkpoints on 520 validation sentences may be noise.

[Full dashboard](results/training_dashboard.png) · [Raw training CSV](results/training_history.csv) · [Test scores and SacreBLEU signatures](results/test.json) · [Preprocessing counts](results/manifest.json)

### Test performance by source length

Each row is a separate corpus score. Length counts whitespace-separated English words before BPE.

| Words | Pairs | BLEU | chrF |
| --- | ---: | ---: | ---: |
| 1–10 | 404 | 10.29 | 34.84 |
| 11–20 | 1,091 | 12.63 | 38.05 |
| 21–30 | 668 | 11.90 | 37.59 |
| 31+ | 344 | 11.54 | 37.15 |

The shortest group scored lowest on both metrics. Sentence length alone cannot explain the difference. Short inputs also give BLEU fewer opportunities for matching long word sequences.

## Reproduce the evaluation

From the activated environment, install the remaining dependencies and prepare the official evaluation splits. The preparation step reuses existing local files. It skips tokenizer fitting and training-cache construction.

```bash
python -m pip install -r requirements.txt
python preprocess.py --evaluation-only
python evaluate.py --split test --beam-size 1 --output predictions.json
python score.py predictions.json
```

The evaluator sorts by source length and restores original split order before scoring. It uses the bundled tokenizers and normalized Hindi references, with one reference per input. SacreBLEU 2.6.0 uses mixed case, tokenizer `13a` and exponential smoothing for BLEU. chrF uses character orders 1–6, β = 2 and excludes spaces. Scores are on a 0–100 scale. Hardware and floating-point differences can change decoding.

To rerun validation, use `python evaluate.py --split validation --beam-size 1`. To redraw the published figures from the archived CSV, run `python results/figures.py`.

## Train from scratch

The original run used Windows, Python 3.11 and PyTorch 2.7.1 with CUDA 11.8. For GPU training, install the compatible CUDA build of PyTorch 2.7.1 before the other dependencies. Check that the first command prints `True`.

```bash
python -c "import torch; print(torch.cuda.is_available())"
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python preprocess.py
python -u train.py --run-name iitb_en_hi --batch-size 32 --grad-accumulation 2 --epochs 10 --warmup 2000
```

The explicit batch settings reproduce the recorded run. The conservative defaults in [config.py](config.py) use 8 × 8 instead of 32 × 2. Both target 64 pairs per update, but the batches and resulting weights can differ. The training seed is 42. Bitwise reproduction is not guaranteed.

### Data and architecture

- **Corpus.** [IITB English–Hindi, pinned revision](https://huggingface.co/datasets/cfilt/iitb-english-hindi/tree/321516f50bdcc1214fa75164c545478976ed84bd). The training split started with 1,659,083 pairs. After normalization, script checks, evaluation-source exclusion, deduplication and length filtering, 1,384,868 remained. The largest removal was 235,526 duplicate pairs. Script filters can discard valid code-mixed text.
- **Tokenization.** Separate English and Hindi byte-level BPE vocabularies of 16,000 entries each. A deterministic hash of the English source selects approximately 18.75% of cleaned pairs for tokenizer fitting. Training uses the full retained set. Training sequences are capped at 128 positions including special tokens.
- **Network.** [model.py](model.py) implements four pre-normalized encoder and four decoder blocks, width 256, four heads, feed-forward width 1,024, sinusoidal positions and dropout 0.1. Source embeddings, target embeddings and the output projection have separate weights. Total parameter count is 19,665,536.
- **Optimization.** AdamW with β = (0.9, 0.98), weight decay 0.01, peak learning rate 0.0003, linear warmup for 2,000 updates and inverse-square-root decay. Gradient norm clipping at 1.0, FP16 autocast and gradient scaling.
- **Memory.** [dataset.py](dataset.py) reads memory-mapped token IDs, buckets examples by length and pads each batch dynamically. [model.py](model.py) uses scaled dot-product attention by default. Pass `--manual-attention` to use the explicit implementation.

### Monitor, resume and export

Run TensorBoard in a second activated terminal and open [localhost:6006](http://localhost:6006).

```bash
python -m tensorboard.main --logdir runs --port 6006
```

Validation runs every 500 optimizer updates and at epoch end. [train.py](train.py) writes a CSV under `logs/<run>/`, images under `plots/<run>/` and checkpoints under `checkpoints/<run>/`. The progress bar shows the last validation result next to the running training loss.

```bash
python -u train.py --resume checkpoints/iitb_en_hi/latest.pt
python export_model.py checkpoints/iitb_en_hi/best_bleu.pt --output checkpoints/my-model.pt
python translate.py --checkpoint checkpoints/my-model.pt --text "Water is essential for life."
```

Use `latest.pt` to resume an interrupted local run, `best.pt` for minimum validation loss and `best_bleu.pt` for maximum measured validation BLEU. Keep your matching data cache. The bundled inference file omits optimizer state and cannot resume training.

## Provenance

The implementation follows the encoder–decoder architecture of [Vaswani et al., 2017](https://arxiv.org/abs/1706.03762). The parallel data comes from [Kunchukuttan, Mehta and Bhattacharyya, 2018](https://aclanthology.org/L18-1548/). The repository contains the trained model and aggregate results. Obtain the corpus from [CFILT](https://huggingface.co/datasets/cfilt/iitb-english-hindi) and review its terms for your use.

Inference file SHA-256: `358a847fd09dcccc016e28e8782f5fd7154df59ff8944b44860c672f4d08078f`.

## License

The [MIT license](LICENSE) applies only to Dhiraj Bhosale’s original source code. It excludes the trained model, tokenizers, datasets, results and third-party material. See the [IITB corpus page](https://huggingface.co/datasets/cfilt/iitb-english-hindi) for the data source.
