# 452 translations changed. BLEU moved by 0.15.

I went back to two decisions I made while training an English-to-Hindi Transformer and a chess bot. Both times, I had kept an older model. In one case, I was missing a measurement.

## 19,455 updates between two choices

I trained a 19.7M-parameter encoder–decoder on 1,384,868 cleaned IIT Bombay sentence pairs. My laptop has a 4 GB RTX 2050. A batch of 32 sentence pairs, two gradient accumulation steps, dynamic padding and FP16 made the run practical.

I checked teacher-forced loss every 500 optimizer steps and at epoch boundaries. Generating translations was slower, so I evaluated greedy BLEU and chrF at epoch ends and early stopping. I filled the gap at update 192,500 by rerunning the saved checkpoint. Losses and the final row come from the [training log](https://github.com/dhiraj-satish-bhosale/en-hi-transformer/blob/main/results/training_history.csv).

| Update | Validation loss | BLEU | chrF |
| ---: | ---: | ---: | ---: |
| 173,045 | 4.0990 | 11.41 | 37.55 |
| 192,500 | 4.0594 | 11.56 | 38.40 |
| 198,000 | 4.0687 | 11.39 | 38.28 |

The checkpoint at 173,045 had the highest BLEU recorded during training. I later decoded both saved models on the same 520 validation pairs. They produced different strings on 452 inputs. That counts any change, even punctuation.

I sampled 520 sentence indices with replacement 2,000 times, using the same indices for both models. The later checkpoint gained 0.15 BLEU (95% paired percentile interval −0.40 to +0.66) and 0.84 chrF (+0.38 to +1.29). The BLEU interval spans zero. The chrF result favors the later model on these examples. These intervals reflect sentence sampling only. They don't account for checkpoint selection, correlated sentences or training randomness.

The [released epoch 8 checkpoint](https://huggingface.co/dhirajbhosale/en-hi-transformer) remains unchanged. With greedy decoding it scored 11.95 BLEU and 37.44 chrF on 2,507 test pairs.

[Try the translator](https://en-hi-transformer.streamlit.app/) with “The train arrived two hours late.” At the default beam width of 4, I got “रेल दो घंटे बाद पहुंच गया।” The phrase दो घंटे बाद says “two hours later.” The delay relative to a schedule has disappeared. A fluent-looking output can still lose the fact someone cared about.

[Model and evaluation code](https://github.com/dhiraj-satish-bhosale/en-hi-transformer) · [Hugging Face Space](https://huggingface.co/spaces/dhirajbhosale/en-hi-transformer)

## Seven fewer repeat mistakes in training

For my chess bot I compared moves from lost games with alternatives found by deeper analysis. I updated the move predictor while keeping the shared layers and position evaluator frozen. At 512 simulations per move, the older version repeated 22 of 36 mistakes from training. The newer version repeated 15.

On 11 positions from games set aside before training, both repeated four mistakes. Both found Stockfish's first choice three times. Eleven positions tell me very little about generalization, so I also played the new version against the production baseline. With 12 openings played in both colors at 128 simulations per move, it scored 7 wins, 5 draws and 12 losses. I kept Phase 5 in play.

[Try this position](https://dhiraj-satish-bhosale.github.io/chess-bot/#JJKk1) before revealing the network's choice. The board shows a **different** sample of 128 training puzzles and the Phase 5 network's rankings before search. The [match protocol and held-out results](https://github.com/dhiraj-satish-bhosale/chess-bot/blob/main/METHODS.md) describe the separate evaluation.

Next I’d ask Hindi speakers to compare the changed outputs blind, especially for numbers and dates. For chess, I’d reserve more games and count errors by game as well as position. Several mistakes from one bad game can make a small test look larger than it is.

## Running the paired comparison

The [aggregate results](checkpoint-comparison.json) include metric signatures, the random seed and both intervals. The [comparison script](../compare_validation.py) takes two JSON arrays of translations in the same order as the validation file, which contains English–Hindi pairs. From the repository root with SacreBLEU 2.6.0 and NumPy installed, run

```sh
python compare_validation.py earlier.json later.json --validation data/iitb_en_hi/validation.json
```

You can use your own predictions. Recreating the exact comparison requires both sets of greedy outputs. The public release includes only the earlier checkpoint.

I used AI assistance to prepare this write-up from my training logs and match records.
