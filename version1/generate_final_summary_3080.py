import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from tqdm import tqdm
import os
import argparse

def get_model_and_tokenizer(model_id="Qwen/Qwen2.5-7B-Instruct"):
    print(f"🚀 [OPTIMIZED FOR RTX 3080] Loading model {model_id} in 4-bit...")
    
    # Cấu hình 4-bit tối ưu cho 10GB VRAM
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16
    )
    
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        # RTX 3080 hỗ trợ flash_attention_2, nếu cài đặt thư viện flash-attn thì có thể bật
        # attn_implementation="flash_attention_2" 
    )
    return model, tokenizer

def truncate_words(text, max_words=175):
    words = text.split()
    return " ".join(words[:max_words]) if len(words) > max_words else text

def generate_summaries_batch(batch_data, model, tokenizer):
    prompts = []
    for item in batch_data:
        p_summary = item['pseudo_summary']
        f_text = item['filter_text']
        
        prompt_system = "Bạn là một biên tập viên xuất sắc. Nhiệm vụ của bạn là bổ sung thông tin từ [THÔNG TIN BỔ SUNG] vào [TÓM TẮT CHÍNH] để tạo ra một đoạn văn bản tóm tắt duy nhất, hoàn chỉnh, tự nhiên và chuyên nghiệp. Hãy khéo léo lồng ghép các ý mới vào mạch văn của [TÓM TÁT CHÍNH]. Tuyệt đối KHÔNG sử dụng danh sách liệt kê, KHÔNG dùng gạch đầu dòng hay đánh số thứ tự. Kết quả trả về phải là một hoặc vài đoạn văn bản liền mạch."
        user_content = f"[TÓM TẮT CHÍNH]: {p_summary}\n\n[THÔNG TIN BỔ SUNG]: {truncate_words(f_text, 200)}\n\nHãy viết lại đoạn tóm tắt kết hợp cả hai:"
        
        messages = [
            {"role": "system", "content": prompt_system},
            {"role": "user", "content": user_content}
        ]
        
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompts.append(text)
    
    # Batch encoding
    model_inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    
    with torch.no_grad():
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=512,
            temperature=0.3,
            top_p=0.9,
            repetition_penalty=1.1,
            do_sample=True
        )
    
    # Cắt phần input để lấy phần sinh ra
    responses = []
    for i in range(len(batch_data)):
        input_len = model_inputs.input_ids[i].shape[0]
        output_ids = generated_ids[i][input_len:]
        response = tokenizer.decode(output_ids, skip_special_tokens=True)
        responses.append(response.strip())
        
    return responses

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="Limit number of articles to process for testing")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size for RTX 3080")
    args = parser.parse_args()

    input_path = "data/processed/wiki_filtered_advanced.json"
    output_path = "data/processed/wiki_final_summary_3080.json"

    model, tokenizer = get_model_and_tokenizer()
    # Tokenizer của Qwen cần padding_side='left' để batch generation chính xác
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token

    print(f"📂 Loading data from {input_path}...")
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if args.limit:
        data = data[:args.limit]
        print(f"Test mode: Processing first {args.limit} articles.")

    # Resume: load kết quả đã có
    results = []
    processed_ids = set()
    if os.path.exists(output_path):
        with open(output_path, "r", encoding="utf-8") as f:
            results = json.load(f)
        processed_ids = {r["id"] for r in results}
        print(f"▶️  Resuming: found {len(results)} already processed items.")

    data = [item for item in data if item.get("id", "") not in processed_ids]

    print(f"✨ Generating final summaries (Batch Size: {args.batch_size}, Remaining: {len(data)})...")
    for i in tqdm(range(0, len(data), args.batch_size)):
        batch = data[i : i + args.batch_size]
        
        # Chuẩn bị dữ liệu cho batch
        batch_items = []
        for item in batch:
            p_summary_obj = item.get("pseudo_summary", {})
            p_text = p_summary_obj.get("text", "") if isinstance(p_summary_obj, dict) else p_summary_obj
            f_text = item.get("filter_text", "")
            batch_items.append({"id": item.get("id", ""), "pseudo_summary": p_text, "filter_text": f_text})
        
        try:
            batch_responses = generate_summaries_batch(batch_items, model, tokenizer)
            
            for idx, response in enumerate(batch_responses):
                results.append({
                    "id": batch_items[idx]["id"],
                    "pseudo_summary": batch_items[idx]["pseudo_summary"],
                    "filter_text": batch_items[idx]["filter_text"],
                    "final_summary": response
                })
        except Exception as e:
            print(f"Error processing batch at index {i}: {e}")
            continue
        
        # Save mỗi 20 bài (5 batches)
        if len(results) % 20 == 0:
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"💾 Saving final results to {output_path}...")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"✅ Done! Output saved to {output_path}")

if __name__ == "__main__":
    main()
