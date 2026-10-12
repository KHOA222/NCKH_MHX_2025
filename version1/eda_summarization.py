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
SOURCE_FILE = 'wiki_master_cleaned.json'
SUMMARY_FILE = 'wiki_final_summary_3080.json'
OUTPUT_CSV = 'eda_metrics_report.csv'
PLOT_DIR = 'eda_plots'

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

def load_and_align_data():
    print("Loading summaries...")
    with open(SUMMARY_FILE, 'r', encoding='utf-8') as f:
        summaries = json.load(f)
    
    summary_ids = {item['id'] for item in summaries}
    summary_dict = {item['id']: item for item in summaries}
    
    print(f"Loading and filtering source content from {SOURCE_FILE}...")
    aligned_data = []
    
    # Using streaming approach to handle large file
    with open(SOURCE_FILE, 'r', encoding='utf-8') as f:
        # Since it's a JSON array, we can't easily stream with standard json lib 
        # without full load, but 201MB should fit in RAM for a filtered list.
        # If RAM is tight, ijson would be better, but we'll try standard load first 
        # as it is usually okay for ~200MB.
        source_content = json.load(f)
        
        for item in tqdm(source_content, desc="Aligning data"):
            if item['id'] in summary_ids:
                s_item = summary_dict[item['id']]
                aligned_data.append({
                    'id': item['id'],
                    'category': item.get('category', 'unknown'),
                    'title': item.get('title', ''),
                    'original_content': item['original_content'],
                    'final_summary': s_item['final_summary']
                })
    
    return pd.DataFrame(aligned_data)

def calculate_metrics(df):
    print("Calculating metrics...")
    
    # 1. Length Metrics
    df['src_word_count'] = df['original_content'].apply(lambda x: len(tokenize(x)))
    df['sum_word_count'] = df['final_summary'].apply(lambda x: len(tokenize(x)))
    df['compression_ratio'] = df['sum_word_count'] / df['src_word_count']
    
    # 2. ROUGE Scores
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=False)
    rouge1, rouge2, rougeL = [], [], []
    
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Calculating ROUGE"):
        scores = scorer.score(row['original_content'], row['final_summary'])
        rouge1.append(scores['rouge1'].fmeasure)
        rouge2.append(scores['rouge2'].fmeasure)
        rougeL.append(scores['rougeL'].fmeasure)
    
    df['rouge1'] = rouge1
    df['rouge2'] = rouge2
    df['rougeL'] = rougeL
    
    # 3. BM25 Similarity (Pairwise)
    # We treat original_content as the "document" and final_summary as the "query"
    # To make it meaningful, we calculate BM25 score of summary relative to its own content
    # normalized by self-relevance or using a small local corpus context.
    
    bm25_scores = []
    # For efficiency and relevance, we'll calculate a localized similarity.
    # A true BM25 needs a corpus. We'll use the current batch as a mini-corpus.
    corpus_tokens = [tokenize(doc) for doc in df['original_content']]
    bm25 = BM25Okapi(corpus_tokens)
    
    for i, row in tqdm(df.iterrows(), total=len(df), desc="Calculating BM25"):
        query = tokenize(row['final_summary'])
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
    plt.savefig(f"{PLOT_DIR}/score_distributions.png")
    plt.close()
    
    # 2. Length Correlation
    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=df, x='src_word_count', y='sum_word_count', alpha=0.5)
    plt.title('Source vs Summary Length Correlation')
    plt.xlabel('Source Word Count')
    plt.ylabel('Summary Word Count')
    plt.savefig(f"{PLOT_DIR}/length_correlation.png")
    plt.close()
    
    # 3. Category Boxplot (Only if categories are diverse)
    if df['category'].nunique() > 1:
        plt.figure(figsize=(12, 6))
        # Top 10 categories if too many
        top_cats = df['category'].value_counts().nlargest(10).index
        subset = df[df['category'].isin(top_cats)]
        sns.boxplot(data=subset, x='category', y='rougeL')
        plt.xticks(rotation=45)
        plt.title('ROUGE-L Score by Category (Top 10)')
        plt.tight_layout()
        plt.savefig(f"{PLOT_DIR}/scores_by_category.png")
        plt.close()
    
    # 4. Correlation Heatmap
    plt.figure(figsize=(10, 8))
    corr = df[['src_word_count', 'sum_word_count', 'compression_ratio', 'rouge1', 'rouge2', 'rougeL', 'bm25_score']].corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Metric Correlation Heatmap')
    plt.savefig(f"{PLOT_DIR}/correlation_heatmap.png")
    plt.close()

def main():
    try:
        df = load_and_align_data()
        df = calculate_metrics(df)
        df.to_csv(OUTPUT_CSV, index=False)
        generate_visualizations(df)
        
        print("\n=== EDA SUMMARY STATISTICS ===")
        print(df[['src_word_count', 'sum_word_count', 'compression_ratio', 'rougeL', 'bm25_score']].describe())
        print(f"\nResults saved to {OUTPUT_CSV}")
        print(f"Visualizations saved in {PLOT_DIR}/")
        
    except Exception as e:
        print(f"Error during EDA: {e}")

if __name__ == "__main__":
    main()
