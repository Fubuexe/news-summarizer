# News summarizer

Two ways to shorten a news article, compared on CNN/DailyMail:

- **Extractive:** TF-IDF picks the three most informative sentences. Runs anywhere, in milliseconds.
- **Abstractive:** T5-small, fine-tuned on 5,000 articles, writes a new summary.

[![tests](https://github.com/Fubuexe/news-summarizer/actions/workflows/tests.yml/badge.svg)](https://github.com/Fubuexe/news-summarizer/actions/workflows/tests.yml)

## Results

ROUGE F1 on 200 test articles, higher is better:

| Method | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|
| TF-IDF, 3 sentences | 31.20 | 10.90 | 18.97 |
| **T5-small, fine-tuned** | **40.83** | **18.24** | **28.08** |
| *First 3 sentences, full test set ([See et al., 2017](https://arxiv.org/abs/1704.04368))* | *40.34* | *17.70* | *36.57* |

The first two rows come from [my Colab run](notebooks/colab_run.ipynb) on a T4 GPU. The last row is a published number, measured on all test articles with a different ROUGE setup, so only compare it roughly.

### What this shows

- **T5 clearly beats TF-IDF**, by almost 10 points of ROUGE-1.
- **It does not clearly beat copying the first three sentences.** Journalists put the key facts first, so that simple baseline is hard to beat on news. My run did not measure it on the same 200 articles. `train_t5.py` now does.
- **TF-IDF does badly because it ignores position.** It rewards long sentences full of rare words, wherever they are.
- **More training did not help.** Validation ROUGE-1 was 40.44, 40.31 and 40.85 over three epochs while validation loss stayed at 1.80. T5-small had already seen this task before its release, which probably explains why.
- **ROUGE only counts shared words.** It does not check whether a summary is true.

## Use it

```bash
git clone https://github.com/Fubuexe/news-summarizer
cd news-summarizer
pip install -e .
python -m summarizer article.txt -k 3
```

```python
from summarizer import lead, summarize

summarize(article, k=3)   # most informative sentences
lead(article, k=3)        # first sentences
```

## Train T5

Needs a GPU. Training took about 18 minutes on a free Colab T4.

```bash
pip install -e ".[t5]"
python train_t5.py
```

The script is a cleaned-up version of the notebook, with the first-three-sentences baseline added and a better sentence splitter. I have not rerun the full training since, so expect small differences from the table.

## Files

| File | What it does |
|---|---|
| `summarizer/extractive.py` | Cleaning, sentence splitting, TF-IDF and first-sentences summaries |
| `train_t5.py` | Fine-tunes T5 and scores all three methods |
| `notebooks/colab_run.ipynb` | The original run. Outputs containing full articles were removed |
| `results/rouge.json` | The numbers above |

This began as my NLP course project.

## License

Code: MIT. The CNN/DailyMail articles belong to their publishers and are not included.
