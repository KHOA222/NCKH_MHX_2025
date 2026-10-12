import pandas as pd
from sklearn.model_selection import train_test_split
import json
import os
import re

# Tự động định vị đường dẫn tuyệt đối theo thư mục của tệp script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

def clean_inner_duplication(text):
    if not isinstance(text, str):
        return text
    # Deduplicate consecutive paragraphs
    paragraphs = [p.strip() for p in text.split('\n') if p.strip()]
    cleaned_paragraphs = []
    for p in paragraphs:
        if not cleaned_paragraphs or p != cleaned_paragraphs[-1]:
            cleaned_paragraphs.append(p)
            
    # Deduplicate consecutive sentences within each paragraph
    sentence_endings = re.compile(r'(?<=[.!?])\s+')
    final_paragraphs = []
    for para in cleaned_paragraphs:
        sentences = sentence_endings.split(para)
        cleaned_sentences = []
        for s in sentences:
            s = s.strip()
            if not s:
                continue
            if not cleaned_sentences or s != cleaned_sentences[-1]:
                cleaned_sentences.append(s)
        final_paragraphs.append(" ".join(cleaned_sentences))
    return "\n".join(final_paragraphs)

def count_words(text):
    if not isinstance(text, str):
        return 0
    return len(text.split())

def has_chinese_chars(text):
    if not isinstance(text, str):
        return False
    # Regex to detect Chinese characters: [\u4e00-\u9fff]
    return bool(re.search(r'[\u4e00-\u9fff]', text))

def has_llm_meta_comments(text):
    if not isinstance(text, str):
        return False
    # Common LLM meta comments / chat structures in Vietnamese and Chinese
    patterns = [
        r'请注意', r'以下是', r'如果您', r'确认是否', r'根据现有的信息',
        r'tóm tắt của bạn', r'dưới đây là', r'đây là tóm tắt',
        r'tôi đã tóm tắt', r'cung cấp thông tin', r'tóm tắt kết hợp'
    ]
    for pattern in patterns:
        if re.search(pattern, text, re.IGNORECASE):
            return True
    return False

def ends_with_valid_punctuation(text):
    if not isinstance(text, str) or not text.strip():
        return False
    text = text.strip()
    return text[-1] in ['.', '!', '?', '"', '»', '\'']

def prepare_data():
    csv_wiki_path = os.path.join(SCRIPT_DIR, '../version1/eda_metrics_report.csv')
    csv_vn_path = os.path.join(SCRIPT_DIR, '../version1/vn_eda_metrics_report.csv')
    new_wiki_json_path = os.path.join(SCRIPT_DIR, 'wiki_final_summary_3080.json')
    
    print("Reading EDA reports...")
    try:
        df_wiki_base = pd.read_csv(csv_wiki_path)
        df_vn = pd.read_csv(csv_vn_path)
    except Exception as e:
        print(f"Error reading CSV files: {e}")
        return

    # Check if newly generated Wikipedia summaries exist in version2
    use_new_summaries = False
    if os.path.exists(new_wiki_json_path):
        print(f"✨ Found newly generated Wikipedia summaries at {new_wiki_json_path}!")
        try:
            with open(new_wiki_json_path, "r", encoding="utf-8") as f:
                new_wiki_data = json.load(f)
            df_new_wiki = pd.DataFrame(new_wiki_data)
            # Merge with base report to get original_content
            df_wiki = pd.merge(
                df_wiki_base[['id', 'original_content']], 
                df_new_wiki[['id', 'final_summary']], 
                on='id', 
                how='inner'
            )
            use_new_summaries = True
            print(f"   Successfully matched {len(df_wiki)} newly generated summaries.")
        except Exception as e:
            print(f"⚠️ Error reading new summaries: {e}. Falling back to old summaries.")
            df_wiki = df_wiki_base
    else:
        print(f"⚠️ Warning: {new_wiki_json_path} not found.")
        print(f"   Please run 'python version2/generate_final_summary_3080.py' to generate new summaries first.")
        print(f"   Falling back to using older summaries from version 1 for now.")
        df_wiki = df_wiki_base

    print("Aligning and tagging data...")
    # Prepare Wikipedia clean
    df_wiki_clean = pd.DataFrame({
        'document': df_wiki['original_content'].astype(str),
        'summary': df_wiki['final_summary'].astype(str),
        'source': 'Wiki'
    })
    
    # Prepare News clean
    df_vn_clean = pd.DataFrame({
        'document': df_vn['original_content'].astype(str),
        'summary': df_vn['original_summary'].astype(str),
        'source': 'News'
    })
    
    df_merged = pd.concat([df_wiki_clean, df_vn_clean], ignore_index=True)
    initial_count = len(df_merged)
    print(f"Initial merged count: {initial_count}")

    # 1. Clean Inner Duplications in documents
    print("Cleaning inner sentence/paragraph duplicates in documents...")
    df_merged['document'] = df_merged['document'].apply(clean_inner_duplication)

    # 2. Add Source Tagging (Wiki: / News: )
    df_merged['document'] = df_merged.apply(
        lambda r: f"Wiki: {r['document']}" if r['source'] == 'Wiki' else f"News: {r['document']}",
        axis=1
    )

    # 3. Clean and Post-process summaries (Strip LLM generic intros)
    print("Post-processing summaries...")
    df_merged['summary'] = df_merged['summary'].apply(
        lambda s: re.sub(r'^(dưới đây là|tóm tắt|đoạn tóm tắt kết hợp|đây là).*?:\s*', '', s.strip(), flags=re.IGNORECASE)
    )

    # 4. Filter Quality Rows
    print("Filtering datasets for quality...")
    
    # Check word counts
    df_merged['src_len'] = df_merged['document'].apply(count_words)
    df_merged['sum_len'] = df_merged['summary'].apply(count_words)
    
    # Filters
    # - Chinese filter
    no_chinese_mask = ~df_merged['summary'].apply(has_chinese_chars) & ~df_merged['document'].apply(has_chinese_chars)
    # - Meta comment filter
    no_meta_mask = ~df_merged['summary'].apply(has_llm_meta_comments)
    # - Ends with valid punctuation
    valid_punct_mask = df_merged['summary'].apply(ends_with_valid_punctuation)
    
    # - Length constraints:
    # If using new summaries (which naturally target 80-100 words), we relax limit to 110 words to avoid dropping correct summaries.
    # Otherwise, if using old summaries (where many are long), we use relaxed limit of 120 words to keep data size high per user instruction!
    max_sum_len = 110 if use_new_summaries else 120
    
    len_mask = (df_merged['sum_len'] >= 15) & (df_merged['sum_len'] <= max_sum_len) & (df_merged['src_len'] >= 50) & (df_merged['src_len'] > df_merged['sum_len'])

    filtered_df = df_merged[no_chinese_mask & no_meta_mask & valid_punct_mask & len_mask]
    final_count = len(filtered_df)
    
    print(f"Dropped {initial_count - final_count} records due to quality filtering:")
    print(f"- Chinese character leaks dropped: {sum(~no_chinese_mask)}")
    print(f"- Meta comments dropped: {sum(~no_meta_mask)}")
    print(f"- Missing ending punctuation dropped: {sum(~valid_punct_mask)}")
    print(f"- Length/Constraint mismatches dropped: {sum(~len_mask)}")
    
    # 5. Split datasets (80% Train, 10% Val, 10% Test)
    print("Splitting datasets...")
    train_df, temp_df = train_test_split(filtered_df, test_size=0.2, random_state=42)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)

    # 6. Save outputs
    output_dir = os.path.join(SCRIPT_DIR, 'finetune_data')
    os.makedirs(output_dir, exist_ok=True)

    print(f"Saving files to {output_dir}/...")
    train_df[['document', 'summary']].to_json(os.path.join(output_dir, 'train.json'), orient='records', force_ascii=False, indent=2)
    val_df[['document', 'summary']].to_json(os.path.join(output_dir, 'val.json'), orient='records', force_ascii=False, indent=2)
    test_df[['document', 'summary']].to_json(os.path.join(output_dir, 'test.json'), orient='records', force_ascii=False, indent=2)

    print(f"\nSuccessfully prepared data:")
    print(f"- Total records: {len(filtered_df)}")
    print(f"- Train: {len(train_df)} samples")
    print(f"- Val: {len(val_df)} samples")
    print(f"- Test: {len(test_df)} samples")
    print(f"Files saved in: {output_dir}/")

if __name__ == "__main__":
    prepare_data()
