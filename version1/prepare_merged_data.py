import pandas as pd
from sklearn.model_selection import train_test_split
import json
import os

def prepare_data():
    print("Reading EDA reports...")
    # Tải dữ liệu từ các báo cáo EDA đã có
    try:
        df_wiki = pd.read_csv('eda_metrics_report.csv')
        df_vn = pd.read_csv('vn_eda_metrics_report.csv')
    except Exception as e:
        print(f"Error reading CSV files: {e}")
        return

    print("Aligning and tagging data...")
    # 1. Chuẩn hóa tên cột và thêm Source Tag
    # Wiki: original_content -> document, final_summary -> summary
    df_wiki_clean = pd.DataFrame({
        'document': "Wiki: " + df_wiki['original_content'].astype(str),
        'summary': df_wiki['final_summary'].astype(str),
        'src_len': df_wiki['src_word_count'],
        'sum_len': df_wiki['sum_word_count']
    })

    # News: original_content -> document, original_summary -> summary
    df_vn_clean = pd.DataFrame({
        'document': "News: " + df_vn['original_content'].astype(str),
        'summary': df_vn['original_summary'].astype(str),
        'src_len': df_vn['src_word_count'],
        'sum_len': df_vn['sum_word_count']
    })

    # 2. Gộp dữ liệu
    df_merged = pd.concat([df_wiki_clean, df_vn_clean], ignore_index=True)
    initial_count = len(df_merged)

    # 3. Lọc thông minh (Smart Filtering)
    # - Loại bỏ nội dung gốc < 50 từ
    # - Loại bỏ tóm tắt < 10 từ
    # - Loại bỏ trường hợp tóm tắt dài hơn nội dung (outliers)
    df_merged = df_merged[
        (df_merged['src_len'] >= 50) & 
        (df_merged['sum_len'] >= 10) & 
        (df_merged['src_len'] > df_merged['sum_len'])
    ]
    
    # Optional: Filter out records with very high compression ratio if they look like noise
    # In VNExpress EDA we saw some compression_ratio > 20, let's keep it reasonable
    # For summarization, a ratio > 0.8 is usually not a summary, but let's be conservative
    # Actually, BARTpho can handle it, but for training "summarization", we want lower ratios.
    
    final_count = len(df_merged)
    print(f"Filtered out {initial_count - final_count} low-quality records.")

    # 4. Chia tập dữ liệu (80% Train, 10% Val, 10% Test)
    print("Splitting datasets...")
    train_df, temp_df = train_test_split(df_merged, test_size=0.2, random_state=42)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)

    # 5. Lưu kết quả
    output_dir = 'finetune_data'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print(f"Saving files to {output_dir}/...")
    train_df[['document', 'summary']].to_json(f'{output_dir}/train.json', orient='records', force_ascii=False, indent=2)
    val_df[['document', 'summary']].to_json(f'{output_dir}/val.json', orient='records', force_ascii=False, indent=2)
    test_df[['document', 'summary']].to_json(f'{output_dir}/test.json', orient='records', force_ascii=False, indent=2)

    print(f"\nSuccessfully prepared data:")
    print(f"- Total records: {len(df_merged)}")
    print(f"- Train: {len(train_df)} samples")
    print(f"- Val: {len(val_df)} samples")
    print(f"- Test: {len(test_df)} samples")
    print(f"Files saved in: {output_dir}/")

if __name__ == "__main__":
    prepare_data()
