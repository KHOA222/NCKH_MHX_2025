import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from rouge_score import rouge_scorer
from rank_bm25 import BM25Okapi
import re
import os
from tqdm import tqdm

# Constants
SOURCE_FILE = 'processed/vn_master_cleaned.json'
OUTPUT_CSV = 'vn_eda_metrics_report.csv'
PLOT_DIR = 'vn_eda_plots'

if not os.path.exists(PLOT_DIR):
    os.makedirs(PLOT_DIR)

def tokenize(text):
    """Simple tokenizer for Vietnamese text."""
    if not isinstance(text, str):
        return []
    # Lowercase and remove punctuation
    text = text.lower()
    tokens = re.findall(r'\w+', text)
    return tokens

def load_data():
    print(f"Loading and processing data from {SOURCE_FILE}...")
    
    with open(SOURCE_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    processed_data = []
    for item in tqdm(data, desc="Processing JSON"):
        # Check if required fields exist and are not None
        if item.get('original_content') and item.get('original_summary'):
            processed_data.append({
                'id': item.get('id', 'unknown'),
                'category': item.get('category', 'unknown'),
                'title': item.get('title', ''),
                'original_content': item['original_content'],
                'original_summary': item['original_summary']
            })
    
    print(f"Loaded {len(processed_data)} valid records.")
    return pd.DataFrame(processed_data)

def calculate_metrics(df):
    print("Calculating metrics...")
    
    # 1. Length Metrics
    df['src_word_count'] = df['original_content'].apply(lambda x: len(tokenize(x)))
    df['sum_word_count'] = df['original_summary'].apply(lambda x: len(tokenize(x)))
    # Avoid division by zero
    df['compression_ratio'] = df.apply(lambda row: row['sum_word_count'] / row['src_word_count'] if row['src_word_count'] > 0 else 0, axis=1)
    
    # 2. ROUGE Scores
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=False)
    rouge1, rouge2, rougeL = [], [], []
    
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Calculating ROUGE"):
        scores = scorer.score(row['original_content'], row['original_summary'])
        rouge1.append(scores['rouge1'].fmeasure)
        rouge2.append(scores['rouge2'].fmeasure)
        rougeL.append(scores['rougeL'].fmeasure)
    
    df['rouge1'] = rouge1
    df['rouge2'] = rouge2
    df['rougeL'] = rougeL
    
    # 3. BM25 Similarity (Pairwise)
    print("Preparing BM25 corpus...")
    corpus_tokens = [tokenize(doc) for doc in df['original_content']]
    bm25 = BM25Okapi(corpus_tokens)
    
    bm25_scores = []
    for i, row in tqdm(df.iterrows(), total=len(df), desc="Calculating BM25"):
        query = tokenize(row['original_summary'])
        # Get score of this summary against its own original content
        score = bm25.get_batch_scores(query, [i])[0]
        bm25_scores.append(score)
        
    df['bm25_score'] = bm25_scores
    
    return df

def generate_visualizations(df):
    print("Generating visualizations...")
    sns.set(style="whitegrid")
    
    # 1. Distribution of Scores
    plt.figure(figsize=(15, 5))
    plt.subplot(1, 3, 1)
    sns.histplot(df['rougeL'], kde=True, color='skyblue')
    plt.title('Distribution of ROUGE-L Scores')
    
    plt.subplot(1, 3, 2)
    sns.histplot(df['bm25_score'], kde=True, color='salmon')
    plt.title('Distribution of BM25 Scores')
    
    plt.subplot(1, 3, 3)
    sns.histplot(df['compression_ratio'], kde=True, color='green')
    plt.title('Distribution of Compression Ratio')
    plt.savefig(f"{PLOT_DIR}/vn_score_distributions.png")
    plt.close()
    
    # 2. Length Correlation
    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=df, x='src_word_count', y='sum_word_count', alpha=0.5)
    plt.title('Source vs Summary Length Correlation (VNExpress)')
    plt.xlabel('Source Word Count')
    plt.ylabel('Summary Word Count')
    plt.savefig(f"{PLOT_DIR}/vn_length_correlation.png")
    plt.close()
    
    # 3. Category Boxplot (Only if categories are diverse)
    if df['category'].nunique() > 1 and (df['category'] != 'unknown').any():
        plt.figure(figsize=(12, 6))
        # Top 10 categories if too many
        top_cats = df[df['category'] != 'unknown']['category'].value_counts().nlargest(10).index
        if len(top_cats) > 0:
            subset = df[df['category'].isin(top_cats)]
            sns.boxplot(data=subset, x='category', y='rougeL')
            plt.xticks(rotation=45)
            plt.title('ROUGE-L Score by Category (Top 10)')
            plt.tight_layout()
            plt.savefig(f"{PLOT_DIR}/vn_scores_by_category.png")
            plt.close()
    
    # 4. Correlation Heatmap
    plt.figure(figsize=(10, 8))
    corr = df[['src_word_count', 'sum_word_count', 'compression_ratio', 'rouge1', 'rouge2', 'rougeL', 'bm25_score']].corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Metric Correlation Heatmap (VNExpress)')
    plt.savefig(f"{PLOT_DIR}/vn_correlation_heatmap.png")
    plt.close()

def main():
    try:
        df = load_data()
        if df.empty:
            print("No data found to analyze.")
            return
            
        df = calculate_metrics(df)
        df.to_csv(OUTPUT_CSV, index=False)
        generate_visualizations(df)
        
        print("\n=== VNEXPRESS EDA SUMMARY STATISTICS ===")
        print(df[['src_word_count', 'sum_word_count', 'compression_ratio', 'rougeL', 'bm25_score']].describe())
        print(f"\nResults saved to {OUTPUT_CSV}")
        print(f"Visualizations saved in {PLOT_DIR}/")
        
    except Exception as e:
        print(f"Error during EDA: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
