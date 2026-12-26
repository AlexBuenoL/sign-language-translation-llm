import json
import logging
import sys
import numpy as np
import torch
import evaluate
from datasets import Dataset
from sklearn.model_selection import train_test_split
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    EarlyStoppingCallback
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

torch.manual_seed(42)

def load_dataset(dataset_path):
    texts, glosses = [], []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            texts.append(data["translation"]["ca"])
            glosses.append(data["translation"]["lsc"])
    return texts, glosses

def preprocess_function(examples, tokenizer):
    prefix = "tradueix català a LSC: "
    inputs = [prefix + text for text in examples["ca"]]
    targets = [gloss for gloss in examples["lsc"]]
    
    model_inputs = tokenizer(
        inputs, max_length=512, truncation=True, padding=False
    )
    
    labels = tokenizer(
        text_target=targets, max_length=512, truncation=True, padding=False
    )
    
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

if __name__ == "__main__":
    logger.info("Script started. Loading dataset...")
    
    # 1. Load dataset
    JSONL_PATH = "/home/usuaris.new/alex.bueno/stitching/data/t2g_dataset.jsonl"
    OUTPUT_DIR = "/home/usuaris.new/alex.bueno/stitching/models/byt5_t2g"
    
    texts, glosses = load_dataset(JSONL_PATH)
    logger.info(f"Loaded {len(texts)} sentence pairs. Splitting data...")
    
    # 2. Train / Val / Test Split (80 / 10 / 10)
    train_texts, test_texts, train_glosses, test_glosses = train_test_split(
        texts, glosses, test_size=0.2, random_state=42
    )
    val_texts, test_texts, val_glosses, test_glosses = train_test_split(
        test_texts, test_glosses, test_size=0.5, random_state=42
    )
    
    raw_datasets = {
        "train": Dataset.from_dict({"ca": train_texts, "lsc": train_glosses}),
        "validation": Dataset.from_dict({"ca": val_texts, "lsc": val_glosses}),
        "test": Dataset.from_dict({"ca": test_texts, "lsc": test_glosses}),
    }
    
    logger.info("Initializing ByT5 model and tokenizer...")
    
    # 3. Initialize model and tokenizer
    MODEL_NAME = "google/byt5-base"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    
    # 4. Tokenization
    logger.info("Tokenizing datasets...")
    tokenized_datasets = {
        split: raw_datasets[split].map(
            preprocess_function, 
            batched=True, 
            remove_columns=["ca", "lsc"],
            fn_kwargs={"tokenizer": tokenizer}
        )
        for split in raw_datasets
    }
    
    # 5. Evaluation Metrics
    logger.info("Loading evaluation metrics...")
    sacrebleu_metric = evaluate.load("sacrebleu")
    chrf_metric = evaluate.load("chrf")
    
    def compute_metrics(eval_preds):
        preds, labels = eval_preds
        if isinstance(preds, tuple):
            preds = preds[0]

        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        # Sanitize predictions to prevent out-of-range character decoding errors.
        # Clip any hallucinated IDs to 0 (pad token).
        preds = np.where((preds >= 0) & (preds < len(tokenizer)), preds, tokenizer.pad_token_id)
        
        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

        decoded_preds = [pred.strip() for pred in decoded_preds]
        decoded_labels = [[label.strip()] for label in decoded_labels]

        bleu_res = sacrebleu_metric.compute(
            predictions=decoded_preds, references=decoded_labels
        )
        chrf_res = chrf_metric.compute(
            predictions=decoded_preds, references=decoded_labels
        )

        # Calculate Exact Sentence Match
        exact_matches = sum(
            p == l[0] for p, l in zip(decoded_preds, decoded_labels)
        ) / len(decoded_preds)

        return {
            "bleu": round(bleu_res["score"], 4),
            "chrf": round(chrf_res["score"], 4),
            "exact_match": round(exact_matches * 100, 4),
        }
    
    # 6. Training arguments config
    logger.info("Configuring training arguments...")
    training_args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=3e-4,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=4,
        weight_decay=0.01,
        save_total_limit=2,
        num_train_epochs=50,
        predict_with_generate=True,
        generation_max_length=512,
        generation_num_beams=8,
        fp16=False, 
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=10,
        load_best_model_at_end=True,
        metric_for_best_model="bleu",
        greater_is_better=True,
        report_to="none"
    )
    
    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)
    
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=5)]
    )
    
    # 7. Model training
    logger.info("Starting ByT5 training loop...")
    trainer.train()
    
    # 8. Test set eval
    logger.info("Evaluating on test set...")
    test_results = trainer.predict(tokenized_datasets["test"])
    logger.info(f"Test metrics: {test_results.metrics}")