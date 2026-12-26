import json
import os
import evaluate
import numpy as np
import torch
import logging
import sys
from datasets import Dataset
from sklearn.model_selection import train_test_split
from transformers import (
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
)
from torch.utils.data import DataLoader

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
    tokenizer.src_lang = "ca"
    inputs = [text for text in examples["ca"]]
    targets = [gloss.lower() for gloss in examples["lsc"]]
    
    model_inputs = tokenizer(
        inputs, max_length=128, truncation=True, padding=False
    )
    
    # Setup target tokenizer
    tokenizer.tgt_lang = "ca"
    labels = tokenizer(
        text_target=targets, max_length=128, truncation=True, padding=False
    )
    
    # Manually swap the forced Catalan BOS token for the new LSC token ID in the labels
    lsc_lang_id = tokenizer.convert_tokens_to_ids('__lsc__')
    for seq in labels["input_ids"]:
        seq[0] = lsc_lang_id
    
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

if __name__ == "__main__":
    print("Script started. Loading dataset...")
    
    # 1. Load dataset and gloss vocabulary mapping
    JSONL_PATH = "/home/usuaris.new/alex.bueno/stitching/data/t2g_dataset.jsonl"
    MODEL_PATH = "/home/usuaris.new/alex.bueno/stitching/models/m2m_t2g/checkpoint-3640"
    
    texts, glosses = load_dataset(JSONL_PATH)
    print(f"Loaded {len(texts)} sentence pairs. Splitting data...")
    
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
    
    print("Initializing M2M model and tokenizer...")
    
    # 3. Initialize model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH)
    model.generation_config.forced_bos_token_id = None
    
    # 4. Tokenization
    print("Tokenizing datasets...")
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
    print("Loading evaluation metrics...")
    sacrebleu_metric = evaluate.load("sacrebleu")
    chrf_metric = evaluate.load("chrf")
    
    def compute_metrics(eval_preds):
        preds, labels = eval_preds
        if isinstance(preds, tuple):
            preds = preds[0]

        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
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
    
    # 8. Test set eval
    print("Evaluating on test set...")
    
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True
    )

    test_dataloader = DataLoader(
        tokenized_datasets["test"],
        batch_size=8,
        collate_fn=data_collator
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.to(device)
    model.eval()

    all_predictions = []

    with torch.no_grad():

        for batch_idx, batch in enumerate(test_dataloader):

            batch = {
                k: v.to(device)
                for k, v in batch.items()
            }

            generated_tokens = model.generate(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                max_new_tokens=128,
                num_beams=4
            )

            predictions = tokenizer.batch_decode(
                generated_tokens,
                skip_special_tokens=True
            )

            references = tokenizer.batch_decode(
                batch["labels"].masked_fill(
                    batch["labels"] == -100,
                    tokenizer.pad_token_id
                ),
                skip_special_tokens=True
            )

            print(f"\n========== BATCH {batch_idx + 1} ==========")

            for i, (pred, ref) in enumerate(zip(predictions, references)):

                print(f"\nSample {i + 1}")
                print("Predicted:", pred)
                print("Reference:", ref)

                # Inspect generated token IDs
                print("Token IDs:", generated_tokens[i].tolist())

                # Inspect individual tokenizer tokens
                print(
                    "Tokens:",
                    tokenizer.convert_ids_to_tokens(
                        generated_tokens[i].tolist()
                    )
                )

            all_predictions.extend(predictions)
