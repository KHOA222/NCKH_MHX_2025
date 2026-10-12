import json
import re

def check_meta_comments():
    wiki_summary_file = 'wiki_final_summary_3080.json'
    with open(wiki_summary_file, 'r', encoding='utf-8') as f:
        wiki_sums = json.load(f)
        
    meta_keywords = ["请", "注意", "翻译", "文本", "英文", "中文", "提供", "这里", "以下是"]
    
    meta_count = 0
    meta_samples = []
    for item in wiki_sums:
        text = item['final_summary']
        found = []
        for kw in meta_keywords:
            if kw in text:
                found.append(kw)
        if len(found) >= 3:  # high probability of meta commentary or Chinese translation instructions
            meta_count += 1
            meta_samples.append((item['id'], text))
            
    print(f"Summaries with potential LLM meta-comments/instructions: {meta_count}")
    print("\nExamples of meta-commentary leakage:")
    for idx, (id_, text) in enumerate(meta_samples[:5]):
        print(f"[{idx+1}] ID: {id_}\nSummary: {text}\n")

if __name__ == "__main__":
    check_meta_comments()
