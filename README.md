# Twitter Sentiment Analysis: BiGRU vs Transformer

Neural sentiment classification of tweets (negative / neutral / positive). The project compares a Bidirectional GRU and a lightweight Transformer encoder, both trained from scratch on RoBERTa subword tokens, and benchmarks them against classical baselines (Naive Bayes and Logistic Regression).

The full analysis is in `sentiment_analysis_NLP.ipynb`.

## Dataset
- `train.csv`: 27,480 labelled tweets, split 70/15/15 into train, validation and test
- `test.csv`: 3,534 labelled tweets, used as a separate held-out evaluation
- The data files are not included in this repo.

## Project structure
| Task | What it covers |
|---|---|
| 1. Preprocessing | Emoji handling, contraction expansion, subword tokenisation, padding and truncation |
| 2. Embeddings | Trainable embeddings vs pretrained contextual embeddings (RoBERTa) |
| 3. Models | BiGRU vs Transformer encoder, regularisation, evaluation on `test.csv` |
| 4. Error analysis | Shared failures and the strengths of each architecture |

## Preprocessing choices
Neural models read text sequentially and in context, so preprocessing is deliberately light compared with a bag-of-words pipeline.

- **Emojis** are converted to text with `emoji.demojize()` so their sentiment signal is kept.
- **Contractions** are expanded (e.g. "don't" to "do not") so negations are isolated as separate tokens.
- **Casing and punctuation** are kept, since ALL CAPS and exclamation marks act as intensity signals on Twitter. Only URLs and @mentions are removed.
- **Tokenisation** uses the RoBERTa subword tokenizer (vocabulary of 50,265), which copes with slang and typos by splitting unknown words into known pieces.
- **Padding** is to a maximum length of 64 tokens. The Transformer uses the attention mask to ignore padded positions (in attention and in pooling).

## Embeddings
| Property | Trainable (from scratch) | RoBERTa (pretrained) |
|---|---|---|
| Dimension | 128 | 768 |
| Context-aware | No (static) | Yes |
| Pretrained | No | Yes |
| Resource needs | Low | High |

Both Task 3 models use trainable 128-dimensional embeddings. RoBERTa is demonstrated in Task 2 for comparison only and is not used in Task 3.

## Models and hyperparameters
| | BiGRU | Transformer encoder |
|---|---|---|
| Parameters | 8.2M | 6.8M |
| Embedding dim | 128 | 128 |
| Layers | 2 | 3 |
| Hidden / feed-forward dim | 256 | 256 |
| Attention heads | n/a | 4 |
| Dropout | 0.4 | 0.3 |
| Learning rate (Adam) | 1e-3 | 5e-4 |

**Shared settings:** batch size 64, sequence length 64, weight decay 1e-4, gradient clipping at norm 1.0, up to 10 epochs, early stopping (patience 3) on validation accuracy, and a ReduceLROnPlateau scheduler (factor 0.5, patience 2).

## Results (`test.csv`)
| Model | Features | Accuracy | F1 (weighted) |
|---|---|---|---|
| Naive Bayes | Bag of Words | 65.96% | 0.661 |
| Naive Bayes | TF-IDF | 64.35% | 0.642 |
| Logistic Regression | Bag of Words | 69.41% | 0.695 |
| Logistic Regression | TF-IDF | 69.04% | 0.692 |
| **BiGRU** | Trainable subword embeddings | **72.35%** | **0.725** |
| Transformer encoder | Trainable subword embeddings | 63.84% | 0.634 |

The classical baselines come from a separate notebook. They were trained on an 80% split of `train.csv` and the neural models on a 70% split, so the comparison is approximate.

## Discussion
- The BiGRU beat the best classical model (Logistic Regression with Bag of Words) by roughly 3 percentage points of accuracy.
- The Transformer scored below even the classical baselines. A likely reason is that it was trained from scratch on only about 19k training tweets, which is small for an attention-based model.
- The Transformer leaned towards the majority neutral class (neutral recall 0.79) and missed many negative tweets (negative recall 0.44).

## Error analysis
- Both models were wrong on the same 703 of the 3,534 test tweets.
- The BiGRU was correct where the Transformer was wrong on 575 tweets, and the Transformer was correct where the BiGRU was wrong on 274.
- **Shared failure patterns:** text-speak and misspellings that split into unhelpful subword fragments, and implicit sentiment that needs world knowledge (informal words such as "yucky").
- **BiGRU strength:** its sequential bias helps with multi-clause tweets that mix positive and negative cues.
- **Transformer strength:** its tendency to predict neutral avoided some over-confident BiGRU errors on ambiguous tweets.

## Limitations and future work
- Static embeddings cannot represent context, which makes negation hard to model.
- Fine-tuning a full pretrained model such as RoBERTa would likely improve performance, but it changes the embedding strategy and was outside the scope of this comparison.

## How to run
```bash
pip install pandas torch transformers scikit-learn emoji matplotlib seaborn
```
Place `train.csv` and `test.csv` next to the notebook, then run all cells in `sentiment_analysis_NLP.ipynb`. A GPU is recommended but not required.

## References
- Cho et al. (2014). Learning phrase representations using RNN encoder-decoder for statistical machine translation. EMNLP.
- Devlin et al. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. NAACL.
- Liu et al. (2019). RoBERTa: A robustly optimized BERT pretraining approach. arXiv:1907.11692.
- Sennrich, Haddow and Birch (2016). Neural machine translation of rare words with subword units. ACL.
- Tang, Qin and Liu (2015). Document modeling with gated recurrent neural network for sentiment classification. EMNLP.
- Vaswani et al. (2017). Attention is all you need. NeurIPS.
