import os
import torch
import pandas as pd
import matplotlib.pyplot as plt
import json
import random
import argparse
from datasets import load_dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    EarlyStoppingCallback,
    set_seed
)
from rouge_score import rouge_scorer
import numpy as np

# Tự động định vị đường dẫn tuyệt đối theo thư mục của tệp script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# 1. Configuration
MODEL_NAME = "vinai/bartpho-syllable"
DATA_DIR = os.path.join(SCRIPT_DIR, "final_dataset")
DEFAULT_OUTPUT_DIR = os.path.join(SCRIPT_DIR, "bartpho_finetuned_improved")
MAX_INPUT_LENGTH = 512
MAX_TARGET_LENGTH = 128

def train(
    smoke_test=False,
    epochs=5,
    train_batch_size=2,
    eval_batch_size=2,
    gradient_accumulation_steps=8,
    output_dir=DEFAULT_OUTPUT_DIR,
    learning_rate=2e-5,
    warmup_ratio=0.06,
    lr_scheduler_type="cosine",
    label_smoothing_factor=0.1,
    max_grad_norm=1.0,
    generation_min_length=20,
    generation_length_penalty=0.9,
    generation_no_repeat_ngram_size=3,
    seed=42,
    resume_from_checkpoint=None
):
    set_seed(seed)
    log_dir = os.path.join(output_dir, "logs")

    # 2. Load Datasets
    print("Loading datasets...")
    data_files = {
        "train": os.path.join(DATA_DIR, "train.json"),
        "validation": os.path.join(DATA_DIR, "val.json"),
        "test": os.path.join(DATA_DIR, "test.json")
    }
    
    # Check if files exist
    for split, path in data_files.items():
        if not os.path.exists(path):
            print(f"❌ Error: {split} data not found at {path}. Please create final_dataset first.")
            return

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
    model.generation_config.min_length = generation_min_length
    model.generation_config.max_length = MAX_TARGET_LENGTH
    model.generation_config.num_beams = 4
    model.generation_config.length_penalty = generation_length_penalty
    model.generation_config.no_repeat_ngram_size = generation_no_repeat_ngram_size
    model.generation_config.early_stopping = True

    # 4. Preprocessing
    def preprocess_function(examples):
        inputs = examples["original_text"]
        targets = examples["final_summary"]
        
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
    train_epochs = 1 if smoke_test else epochs
    max_steps = 5 if smoke_test else -1
    
    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        eval_strategy="steps" if smoke_test else "epoch",
        eval_steps=5 if smoke_test else None,
        save_strategy="steps" if smoke_test else "epoch",
        save_steps=5 if smoke_test else None,
        learning_rate=learning_rate,
        lr_scheduler_type=lr_scheduler_type,
        warmup_ratio=warmup_ratio,
        per_device_train_batch_size=train_batch_size,
        per_device_eval_batch_size=eval_batch_size,
        weight_decay=0.01,
        label_smoothing_factor=label_smoothing_factor,
        max_grad_norm=max_grad_norm,
        save_total_limit=3,
        num_train_epochs=train_epochs,
        max_steps=max_steps,
        predict_with_generate=True,
        generation_max_length=MAX_TARGET_LENGTH,
        generation_num_beams=4,
        fp16=torch.cuda.is_available(),
        logging_dir=log_dir,
        logging_steps=1 if smoke_test else 50,
        load_best_model_at_end=True,
        metric_for_best_model="rougeL",
        gradient_accumulation_steps=1 if smoke_test else gradient_accumulation_steps,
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
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)] if not smoke_test else []
    )

    # 7. Start Training
    print("Starting training...")
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    # 8. Evaluation on Test Set
    print("Evaluating on test set...")
    test_results = trainer.evaluate(tokenized_datasets["test"])
    print(f"\nFinal Test Results: {test_results}")

    # 9. Save Best Model and History
    best_model_dir = os.path.join(output_dir, "best_model")
    trainer.save_model(best_model_dir)
    tokenizer.save_pretrained(best_model_dir)
    
    # Save log history for plotting
    history_df = pd.DataFrame([log for log in trainer.state.log_history if 'loss' in log or 'eval_loss' in log])
    history_path = os.path.join(output_dir, "train_history.csv")
    history_df.to_csv(history_path, index=False)
    print(f"Training history saved to {history_path}")
    
    # Plot results
    plot_history(history_path, output_dir=output_dir)
    
    # Run Inference on some samples
    run_inference(
        best_model_dir,
        output_dir=output_dir,
        num_samples=2 if smoke_test else 10,
        generation_min_length=generation_min_length,
        generation_length_penalty=generation_length_penalty,
        generation_no_repeat_ngram_size=generation_no_repeat_ngram_size,
        seed=seed
    )

def run_inference(
    model_path,
    output_dir=DEFAULT_OUTPUT_DIR,
    num_samples=10,
    generation_min_length=20,
    generation_length_penalty=0.9,
    generation_no_repeat_ngram_size=3,
    seed=42
):
    print(f"\n--- Running Inference on {num_samples} Samples ---")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path).to("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load test dataset
    test_json_path = os.path.join(DATA_DIR, "test.json")
    dataset = load_dataset("json", data_files={"test": test_json_path})["test"]
    
    # Take random samples
    random.seed(seed)
    indices = random.sample(range(len(dataset)), min(num_samples, len(dataset)))
    
    results = []
    model.eval()
    with torch.no_grad():
        for idx in indices:
            document = dataset[idx]["original_text"]
            reference = dataset[idx]["final_summary"]
            
            # Tokenize and Generate with strict penalty and short lengths
            inputs = tokenizer(document, max_length=MAX_INPUT_LENGTH, truncation=True, return_tensors="pt").to(model.device)
            summary_ids = model.generate(
                inputs["input_ids"], 
                max_length=MAX_TARGET_LENGTH,
                min_length=generation_min_length,
                num_beams=4, 
                length_penalty=generation_length_penalty,
                early_stopping=True,
                no_repeat_ngram_size=generation_no_repeat_ngram_size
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
    samples_path = os.path.join(output_dir, "test_inference_samples.json")
    with open(samples_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nDetailed inference results saved to {samples_path}")

def plot_history(csv_path, output_dir=DEFAULT_OUTPUT_DIR):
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
    plots_path = os.path.join(output_dir, 'training_plots.png')
    plt.savefig(plots_path)
    print(f"Plots saved to {plots_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true", help="Start full training")
    parser.add_argument("--smoke-test", action="store_true", help="Run a tiny training job to verify the pipeline")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--train_batch_size", type=int, default=2)
    parser.add_argument("--eval_batch_size", type=int, default=2)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--warmup_ratio", type=float, default=0.06)
    parser.add_argument("--lr_scheduler_type", type=str, default="cosine")
    parser.add_argument("--label_smoothing_factor", type=float, default=0.1)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--generation_min_length", type=int, default=20)
    parser.add_argument("--generation_length_penalty", type=float, default=0.9)
    parser.add_argument("--generation_no_repeat_ngram_size", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    args = parser.parse_args()

    smoke_test = args.smoke_test
    run_training = args.run or smoke_test
    
    if torch.cuda.is_available():
        print(f"GPU detected: {torch.cuda.get_device_name(0)}")
        if run_training:
            train(
                smoke_test=smoke_test,
                epochs=args.epochs,
                train_batch_size=args.train_batch_size,
                eval_batch_size=args.eval_batch_size,
                gradient_accumulation_steps=args.gradient_accumulation_steps,
                output_dir=args.output_dir,
                learning_rate=args.learning_rate,
                warmup_ratio=args.warmup_ratio,
                lr_scheduler_type=args.lr_scheduler_type,
                label_smoothing_factor=args.label_smoothing_factor,
                max_grad_norm=args.max_grad_norm,
                generation_min_length=args.generation_min_length,
                generation_length_penalty=args.generation_length_penalty,
                generation_no_repeat_ngram_size=args.generation_no_repeat_ngram_size,
                seed=args.seed,
                resume_from_checkpoint=args.resume_from_checkpoint
            )
        else:
            print("To start training, run: python train_bartpho.py --run")
            print("To run a smoke test (fast check), run: python train_bartpho.py --smoke-test")
    else:
        print("Warning: GPU not detected. Training on CPU will be extremely slow.")
        if run_training:
            train(
                smoke_test=smoke_test,
                epochs=args.epochs,
                train_batch_size=args.train_batch_size,
                eval_batch_size=args.eval_batch_size,
                gradient_accumulation_steps=args.gradient_accumulation_steps,
                output_dir=args.output_dir,
                learning_rate=args.learning_rate,
                warmup_ratio=args.warmup_ratio,
                lr_scheduler_type=args.lr_scheduler_type,
                label_smoothing_factor=args.label_smoothing_factor,
                max_grad_norm=args.max_grad_norm,
                generation_min_length=args.generation_min_length,
                generation_length_penalty=args.generation_length_penalty,
                generation_no_repeat_ngram_size=args.generation_no_repeat_ngram_size,
                seed=args.seed,
                resume_from_checkpoint=args.resume_from_checkpoint
            )
