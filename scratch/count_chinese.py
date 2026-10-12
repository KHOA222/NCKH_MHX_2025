import json
import re

def count_chinese():
    wiki_summary_file = 'wiki_final_summary_3080.json'
    with open(wiki_summary_file, 'r', encoding='utf-8') as f:
        wiki_sums = json.load(f)
        
    chinese_pattern = re.compile(r'[\u4e00-\u9fff]')
    
    chinese_count = 0
    corrupted_samples = []
    for item in wiki_sums:
        text = item['final_summary']
        if chinese_pattern.search(text):
            chinese_count += 1
            if len(corrupted_samples) < 5:
                corrupted_samples.append((item['id'], text))
                
    print(f"Total summaries: {len(wiki_sums)}")
    print(f"Summaries containing Chinese characters: {chinese_count} ({chinese_count / len(wiki_sums) * 100:.2f}%)")
    print("\nExamples of Chinese leakage:")
    for idx, (id_, text) in enumerate(corrupted_samples):
        print(f"[{idx+1}] ID: {id_}\nSummary (truncated): {text[:300]}...\n")

if __name__ == "__main__":
    count_chinese()
