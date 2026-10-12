import json
import pandas as pd

def detailed_wiki():
    print("=== WIKI DETAILED ANOMALIES ===")
    wiki_summary_file = 'wiki_final_summary_3080.json'
    
    with open(wiki_summary_file, 'r', encoding='utf-8') as f:
        wiki_sums = json.load(f)
        
    print("\n1. Examples of Extremely Short Wiki Summaries (< 10 words):")
    short_sums = [item for item in wiki_sums if len(item['final_summary'].split()) < 10]
    for item in short_sums[:5]:
        print(f"ID: {item['id']} | Word Count: {len(item['final_summary'].split())}")
        print(f"Summary: {item['final_summary']}")
        print(f"Pseudo: {item.get('pseudo_summary', '')[:100]}...\n")
        
    print("\n2. Examples of Incomplete / Truncated Wiki Summaries:")
    incomplete_sums = []
    for item in wiki_sums:
        fs = item['final_summary'].strip()
        if not fs.endswith(('.', '!', '?', '"', '”')):
            incomplete_sums.append(item)
    for item in incomplete_sums[:3]:
        print(f"ID: {item['id']}")
        print(f"End of Summary: ... {item['final_summary'][-150:]}\n")

def detailed_vn():
    print("\n=== VNEXPRESS DETAILED ANOMALIES ===")
    vn_file = 'processed/vn_master_cleaned.json'
    
    with open(vn_file, 'r', encoding='utf-8') as f:
        vn_data = json.load(f)
        
    vn_df = pd.DataFrame(vn_data)
    
    # Simple word count
    vn_df['word_count'] = vn_df['original_content'].apply(lambda x: len(str(x).split()) if pd.notna(x) else 0)
    vn_df['sum_word_count'] = vn_df['original_summary'].apply(lambda x: len(str(x).split()) if pd.notna(x) else 0)
    vn_df['compression_ratio'] = vn_df['sum_word_count'] / vn_df['word_count']
    
    print("\n1. Extremely Short Articles (word count < 10):")
    short_docs = vn_df[vn_df['word_count'] < 10]
    for idx, row in short_docs.head(5).iterrows():
        print(f"URL: {row['id']}")
        print(f"Title: {row['title']}")
        print(f"Content: {row['original_content']}")
        print(f"Summary: {row['original_summary']}\n")
        
    print("\n2. Extremely high compression ratio (> 0.5) examples:")
    high_comp = vn_df[vn_df['compression_ratio'] > 0.5].sort_values(by='compression_ratio', ascending=False)
    for idx, row in high_comp.head(3).iterrows():
        print(f"URL: {row['id']} | Ratio: {row['compression_ratio']:.2f}")
        print(f"Title: {row['title']}")
        print(f"Content (length {row['word_count']}): {row['original_content']}")
        print(f"Summary (length {row['sum_word_count']}): {row['original_summary']}\n")

    print("\n3. Empty/Null/NaN values in content or summary:")
    print("Null in Content:", vn_df['original_content'].isna().sum())
    print("Null in Summary:", vn_df['original_summary'].isna().sum())
    empty_content = vn_df[vn_df['original_content'].apply(lambda x: str(x).strip() == '')]
    empty_summary = vn_df[vn_df['original_summary'].apply(lambda x: str(x).strip() == '')]
    print("Empty string in Content:", len(empty_content))
    print("Empty string in Summary:", len(empty_summary))

if __name__ == "__main__":
    detailed_wiki()
    detailed_vn()
