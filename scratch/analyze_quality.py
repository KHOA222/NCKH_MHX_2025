import json
import pandas as pd
import numpy as np
import re

def analyze_wiki():
    print("--- ANALYZING WIKI DATA ---")
    wiki_summary_file = 'wiki_final_summary_3080.json'
    wiki_master_file = 'wiki_master_cleaned.json'
    
    with open(wiki_summary_file, 'r', encoding='utf-8') as f:
        wiki_sums = json.load(f)
    print(f"Loaded {len(wiki_sums)} summaries from {wiki_summary_file}")
    
    # Check structure of wiki summaries
    print("Keys in wiki summary object:", list(wiki_sums[0].keys()))
    
    # Check if there are duplicates in summaries
    sums_text = [item['final_summary'] for item in wiki_sums]
    unique_sums = set(sums_text)
    print(f"Unique summaries: {len(unique_sums)} / {len(sums_text)}")
    
    # Check for empty or extremely short summaries
    short_sums = [item for item in wiki_sums if len(item['final_summary'].split()) < 10]
    print(f"Summaries with < 10 words: {len(short_sums)}")
    
    # Check for truncation or incomplete sentences at the end of wiki summaries
    # E.g. not ending with a period or ending with an incomplete word
    incomplete_sums = []
    for item in wiki_sums:
        fs = item['final_summary'].strip()
        if not fs.endswith(('.', '!', '?', '"', '”')):
            incomplete_sums.append(item)
    print(f"Summaries that do not end with a sentence-ending punctuation: {len(incomplete_sums)}")
    if incomplete_sums:
        print("Example incomplete summary:")
        print(f"ID: {incomplete_sums[0]['id']}")
        print(f"Summary: {incomplete_sums[0]['final_summary'][-100:]}")
        
    print("\nLoading wiki master...")
    with open(wiki_master_file, 'r', encoding='utf-8') as f:
        wiki_master = json.load(f)
    print(f"Loaded {len(wiki_master)} original documents from {wiki_master_file}")
    
    # Check alignment and duplication inside original content
    wiki_df = pd.read_csv('eda_metrics_report.csv')
    print("Wiki EDA Report Stats:")
    print(wiki_df[['src_word_count', 'sum_word_count', 'compression_ratio', 'rougeL', 'bm25_score']].describe())
    
    # Check for paragraph duplication inside original_content
    duplicated_content_count = 0
    for item in wiki_master[:1000]: # Sample 1000 to check
        content = item['original_content']
        paras = [p.strip() for p in content.split('\n') if len(p.strip()) > 30]
        if len(paras) != len(set(paras)):
            duplicated_content_count += 1
    print(f"Sampled 1000 wiki docs: {duplicated_content_count} have duplicated paragraphs/lines")

def analyze_vnexpress():
    print("\n--- ANALYZING VNEXPRESS DATA ---")
    vn_file = 'processed/vn_master_cleaned.json'
    
    with open(vn_file, 'r', encoding='utf-8') as f:
        vn_data = json.load(f)
    print(f"Loaded {len(vn_data)} records from {vn_file}")
    
    # Check keys
    print("Keys in VNExpress object:", list(vn_data[0].keys()))
    
    # Check URL duplicates (e.g. comment box duplicates)
    ids = [item['id'] for item in vn_data]
    unique_ids = set(ids)
    print(f"Total IDs: {len(ids)}, Unique IDs: {len(unique_ids)}")
    
    box_comments = [item for item in ids if '#box_comment_vne' in item]
    print(f"IDs with #box_comment_vne: {len(box_comments)}")
    
    # Filter out box comment URLs to see how many unique base URLs we have
    base_urls = [url.split('#')[0] for url in ids]
    unique_base_urls = set(base_urls)
    print(f"Unique base URLs: {len(unique_base_urls)}")
    
    # Check exact content and summary duplication
    contents = [item['original_content'] for item in vn_data]
    summaries = [item['original_summary'] for item in vn_data if item.get('original_summary')]
    
    print(f"Unique original contents: {len(set(contents))} / {len(contents)}")
    print(f"Unique original summaries: {len(set(summaries))} / {len(summaries)}")
    
    # Check for duplication inside original content (e.g., duplicated paragraphs)
    print("\nChecking for inner duplication (duplicated text within a single article)...")
    inner_dupes = 0
    sampled_records = vn_data[:1000]
    for item in sampled_records:
        content = item['original_content']
        if not content:
            continue
        # Split by periods or custom delimiters to check for repeated sentences
        sentences = [s.strip() for s in re.split(r'[.\n]', content) if len(s.strip()) > 30]
        if len(sentences) > 3 and len(sentences) != len(set(sentences)):
            # Check if there is actual large duplication
            for s in set(sentences):
                if sentences.count(s) >= 2:
                    inner_dupes += 1
                    break
    print(f"Sampled 1000 VNExpress docs: {inner_dupes} have duplicated sentences/paragraphs inside them")
    
    # Let's show an example of inner duplication
    for item in vn_data[:100]:
        content = item['original_content']
        if not content:
            continue
        sentences = [s.strip() for s in re.split(r'[.\n]', content) if len(s.strip()) > 30]
        if len(sentences) > 3 and len(sentences) != len(set(sentences)):
            for s in set(sentences):
                if sentences.count(s) >= 2:
                    print(f"\nExample of inner duplication in article: {item['title']}")
                    print(f"Duplicate sentence: \"{s[:100]}...\"")
                    print(f"Snippet of original content:\n{content[:500]}...")
                    break
            break

    # Load vn_eda_metrics_report.csv if it exists
    try:
        vn_df = pd.read_csv('vn_eda_metrics_report.csv')
        print("\nVNExpress EDA Report Stats:")
        print(vn_df[['src_word_count', 'sum_word_count', 'compression_ratio', 'rougeL', 'bm25_score']].describe())
        
        # Outliers in compression ratio
        very_high_comp = vn_df[vn_df['compression_ratio'] > 0.5]
        print(f"VNExpress records with compression ratio > 0.5: {len(very_high_comp)} (Summaries are very long compared to source)")
        very_low_comp = vn_df[vn_df['compression_ratio'] < 0.02]
        print(f"VNExpress records with compression ratio < 0.02: {len(very_low_comp)} (Summaries are extremely short compared to source)")
    except Exception as e:
        print(f"Could not load vn_eda_metrics_report.csv: {e}")

if __name__ == "__main__":
    analyze_wiki()
    analyze_vnexpress()
