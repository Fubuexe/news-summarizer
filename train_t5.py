"""Fine-tune t5-small on CNN/DailyMail and compare it with the extractive baselines.

Needs a GPU; about 18 minutes of training on a free Colab T4.

    pip install -e ".[t5]"
    python train_t5.py --train 5000 --test 200
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import evaluate
import numpy as np
from datasets import load_dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

from summarizer import lead, summarize
from summarizer.extractive import clean

PREFIX, MAX_INPUT, MAX_TARGET = "summarize: ", 512, 128


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=5000)
    parser.add_argument("--test", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("t5-small-news"))
    args = parser.parse_args()

    data = load_dataset("abisee/cnn_dailymail", "3.0.0")
    train = data["train"].shuffle(seed=42).select(range(args.train))
    valid = data["validation"].shuffle(seed=42).select(range(500))
    test = data["test"].shuffle(seed=42).select(range(args.test))

    tokenizer = AutoTokenizer.from_pretrained("t5-small")
    model = AutoModelForSeq2SeqLM.from_pretrained("t5-small")
    rouge = evaluate.load("rouge")

    def encode(batch):
        out = tokenizer([PREFIX + clean(a) for a in batch["article"]],
                        max_length=MAX_INPUT, truncation=True)
        out["labels"] = tokenizer(text_target=batch["highlights"], max_length=MAX_TARGET,
                                  truncation=True)["input_ids"]
        return out

    def score(predictions, references):
        result = rouge.compute(predictions=predictions, references=references, use_stemmer=True)
        return {k: round(100 * float(v), 2) for k, v in result.items()}

    def metrics(pair):
        pad = tokenizer.pad_token_id
        texts = [tokenizer.batch_decode(np.where(np.asarray(x) < 0, pad, x),
                                        skip_special_tokens=True) for x in pair]
        return score(*texts)

    trainer = Seq2SeqTrainer(
        model=model,
        args=Seq2SeqTrainingArguments(
            output_dir=str(args.out), eval_strategy="epoch", learning_rate=3e-4,
            per_device_train_batch_size=8, per_device_eval_batch_size=8, weight_decay=0.01,
            num_train_epochs=args.epochs, save_total_limit=1, predict_with_generate=True,
            generation_max_length=MAX_TARGET, logging_steps=100, report_to="none", seed=42),
        train_dataset=train.map(encode, batched=True, remove_columns=train.column_names),
        eval_dataset=valid.map(encode, batched=True, remove_columns=valid.column_names),
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
        processing_class=tokenizer,
        compute_metrics=metrics,
    )
    trainer.train()
    trainer.save_model(str(args.out))

    def generate(article: str) -> str:
        batch = tokenizer(PREFIX + clean(article), return_tensors="pt", max_length=MAX_INPUT,
                          truncation=True).to(model.device)
        ids = model.generate(**batch, max_length=MAX_TARGET, num_beams=4, length_penalty=2.0,
                             early_stopping=True)
        return tokenizer.decode(ids[0], skip_special_tokens=True)

    articles, references = test["article"], test["highlights"]
    systems = {"first three sentences": lead, "TF-IDF": summarize, "T5": generate}
    results = {name: score([f(a) for a in articles], references) for name, f in systems.items()}
    print(json.dumps(results, indent=2))
    (args.out / "rouge.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
