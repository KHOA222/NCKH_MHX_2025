import os
import torch
import pandas as pd
import matplotlib.pyplot as plt
import json
import random
from datasets import load_dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    EarlyStoppingCallback
)
from rouge_score import rouge_scorer
import numpy as np

# 1. Configuration
MODEL_NAME = "vinai/bartpho-syllable"
DATA_DIR = "finetune_data"
OUTPUT_DIR = "bartpho_finetuned"
LOG_DIR = "logs"
MAX_INPUT_LENGTH = 1024
MAX_TARGET_LENGTH = 256

def train(smoke_test=False):
    # 2. Load Datasets
    print("Loading datasets...")
    data_files = {
        "train": f"{DATA_DIR}/train.json",
        "validation": f"{DATA_DIR}/val.json",
        "test": f"{DATA_DIR}/test.json"
    }
    dataset = load_dataset("json", data_files=data_files)

    if smoke_test:
        print("!!! SMOKE TEST MODE ENABLED: Using tiny subset of data !!!")
        dataset["train"] = dataset["train"].select(range(min(20, len(dataset["train"]))))
        dataset["validation"] = dataset["validation"].select(range(min(10, len(dataset["validation"]))))
        dataset["test"] = dataset["test"].select(range(min(10, len(dataset["test"]))))

    # 3. Load Tokenizer and Model
    print(f"Loading tokenizer and model: {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

    # 4. Preprocessing
    def preprocess_function(examples):
        inputs = examples["document"]
        targets = examples["summary"]
        
        # Tokenize documents
        model_inputs = tokenizer(inputs, max_length=MAX_INPUT_LENGTH, truncation=True, padding=False)

        # Tokenize targets (Using modern text_target parameter)
        labels = tokenizer(text_target=targets, max_length=MAX_TARGET_LENGTH, truncation=True, padding=False)

        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    print("Tokenizing datasets...")
    tokenized_datasets = dataset.map(
        preprocess_function, 
        batched=True, 
        remove_columns=dataset["train"].column_names,
        desc="Tokenizing"
    )

    # 5. Metrics (ROUGE)
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=False)

    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        # Replace -100 in labels as we can't decode them
        predictions = np.where(predictions != -100, predictions, tokenizer.pad_token_id)
        decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
        
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

        # Compute ROUGE scores
        results = {'rouge1': 0, 'rouge2': 0, 'rougeL': 0}
        for p, l in zip(decoded_preds, decoded_labels):
            score = scorer.score(l, p)
            results['rouge1'] += score['rouge1'].fmeasure
            results['rouge2'] += score['rouge2'].fmeasure
            results['rougeL'] += score['rougeL'].fmeasure
        
        n = len(decoded_preds)
        results = {k: v / n for k, v in results.items()}
        return results

    # 6. Training Arguments
    print("Setting up trainer...")
    
    # Smoke test specific args
    train_epochs = 1 if smoke_test else 5
    max_steps = 5 if smoke_test else -1
    
    training_args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,
        eval_strategy="steps" if smoke_test else "epoch",
        eval_steps=5 if smoke_test else None,
        save_strategy="steps" if smoke_test else "epoch",
        save_steps=5 if smoke_test else None,
        learning_rate=2e-5,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        weight_decay=0.01,
        save_total_limit=3,
        num_train_epochs=train_epochs,
        max_steps=max_steps,
        predict_with_generate=True,
        fp16=torch.cuda.is_available(),
        logging_dir=LOG_DIR,  # Reverting to logging_dir as tensorboard_logging_dir failed
        logging_steps=1 if smoke_test else 50,
        load_best_model_at_end=True,
        metric_for_best_model="rougeL",
        gradient_accumulation_steps=1 if smoke_test else 4,
        report_to="none"
    )

    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    # In Transformers v5.x, 'tokenizer' is likely 'processing_class'
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)] if not smoke_test else []
    )

    # 7. Start Training
    print("Starting training...")
    trainer.train()

    # 8. Evaluation on Test Set
    print("Evaluating on test set...")
    test_results = trainer.evaluate(tokenized_datasets["test"])
    print(f"\nFinal Test Results: {test_results}")

    # 9. Save Best Model and History
    trainer.save_model(f"{OUTPUT_DIR}/best_model")
    tokenizer.save_pretrained(f"{OUTPUT_DIR}/best_model")
    
    # Save log history for plotting
    history_df = pd.DataFrame([log for log in trainer.state.log_history if 'loss' in log or 'eval_loss' in log])
    history_df.to_csv(f"{OUTPUT_DIR}/train_history.csv", index=False)
    print(f"Training history saved to {OUTPUT_DIR}/train_history.csv")
    
    # Plot results
    plot_history(f"{OUTPUT_DIR}/train_history.csv")
    
    # Run Inference on some samples
    run_inference(f"{OUTPUT_DIR}/best_model", num_samples=2 if smoke_test else 10)

def run_inference(model_path, num_samples=10):
    print(f"\n--- Running Inference on {num_samples} Samples ---")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path).to("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load test dataset
    dataset = load_dataset("json", data_files={"test": f"{DATA_DIR}/test.json"})["test"]
    
    # Take random samples
    indices = random.sample(range(len(dataset)), min(num_samples, len(dataset)))
    
    results = []
    model.eval()
    with torch.no_grad():
        for idx in indices:
            document = dataset[idx]["document"]
            reference = dataset[idx]["summary"]
            
            # Tokenize and Generate
            inputs = tokenizer(document, max_length=MAX_INPUT_LENGTH, truncation=True, return_tensors="pt").to(model.device)
            summary_ids = model.generate(
                inputs["input_ids"], 
                max_length=MAX_TARGET_LENGTH, 
                num_beams=4, 
                early_stopping=True,
                no_repeat_ngram_size=3
            )
            prediction = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
            
            print(f"\n[Sample {idx}]")
            print(f"SOURCE: {document[:150]}...")
            print(f"REF: {reference}")
            print(f"AI:  {prediction}")
            print("-" * 50)
            
            results.append({
                "id": idx,
                "document": document,
                "reference": reference,
                "prediction": prediction
            })
    
    # Save results to file
    with open(f"{OUTPUT_DIR}/test_inference_samples.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nDetailed inference results saved to {OUTPUT_DIR}/test_inference_samples.json")

def plot_history(csv_path):
    if not os.path.exists(csv_path):
        print(f"History file {csv_path} not found.")
        return
        
    df = pd.read_csv(csv_path)
    
    train_logs = df[df['loss'].notna()]
    eval_logs = df[df['eval_loss'].notna()]

    plt.figure(figsize=(15, 6))

    plt.subplot(1, 2, 1)
    if not train_logs.empty:
        plt.plot(train_logs['step'], train_logs['loss'], label='Train Loss', alpha=0.6)
    if not eval_logs.empty:
        plt.plot(eval_logs['step'], eval_logs['eval_loss'], label='Val Loss', marker='o')
    plt.title('Loss over Steps')
    plt.xlabel('Step')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    if not eval_logs.empty:
        if 'eval_rougeL' in eval_logs.columns:
            plt.plot(eval_logs['step'], eval_logs['eval_rougeL'], label='ROUGE-L', marker='s')
        if 'eval_rouge1' in eval_logs.columns:
            plt.plot(eval_logs['step'], eval_logs['eval_rouge1'], label='ROUGE-1', marker='x')
    plt.title('ROUGE Scores on Validation Set')
    plt.xlabel('Step')
    plt.ylabel('Score')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('training_plots.png')
    print("Plots saved to training_plots.png")

if __name__ == "__main__":
    import sys
    smoke_test = "--smoke-test" in sys.argv
    run_training = "--run" in sys.argv or smoke_test
    
    if torch.cuda.is_available():
        print(f"GPU detected: {torch.cuda.get_device_name(0)}")
        if run_training:
            train(smoke_test=smoke_test)
        else:
            print("To start training, run: python train_bartpho.py --run")
            print("To run a smoke test (fast check), run: python train_bartpho.py --smoke-test")
    else:
        print("Warning: GPU not detected. Training on CPU will be extremely slow.")
        if run_training:
            train(smoke_test=smoke_test)
