import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, LogitsProcessorList, SuppressTokensLogitsProcessor
from tqdm import tqdm
import os
import argparse
import re

# Tự động định vị đường dẫn tuyệt đối theo thư mục của tệp script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CHINESE_CHAR_PATTERN = re.compile(r"[\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef]")

def get_model_and_tokenizer(model_id="Qwen/Qwen2.5-7B-Instruct"):
    print(f"🚀 [OPTIMIZED FOR RTX 3080] Loading model {model_id} in 4-bit...")
    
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
        trust_remote_code=True
    )
    return model, tokenizer

def truncate_words(text, max_words=150):
    words = text.split()
    return " ".join(words[:max_words]) if len(words) > max_words else text

def contains_chinese_chars(text):
    return bool(CHINESE_CHAR_PATTERN.search(text or ""))

def remove_chinese_chars(text):
    return CHINESE_CHAR_PATTERN.sub("", text or "").strip()

def get_cjk_suppress_token_ids(tokenizer):
    special_token_ids = set(tokenizer.all_special_ids or [])
    suppressed = []
    for token_id in range(len(tokenizer)):
        if token_id in special_token_ids:
            continue
        token_text = tokenizer.decode([token_id], clean_up_tokenization_spaces=False)
        if contains_chinese_chars(token_text):
            suppressed.append(token_id)
    return suppressed

def generate_summaries_batch(batch_data, model, tokenizer, suppress_cjk_token_ids=None, repair_mode=False):
    prompts = []
    for item in batch_data:
        if repair_mode:
            cleaned_content = remove_chinese_chars(item["original_content"])
            prompt_system = (
                "Bạn là một biên tập viên tiếng Việt. Hãy viết một đoạn tóm tắt mới hoàn toàn bằng Tiếng Việt chữ Quốc ngữ từ [NỘI DUNG ĐÃ LÀM SẠCH].\n"
                "Yêu cầu bắt buộc:\n"
                "1. Chỉ dùng Tiếng Việt và chữ Latin/Quốc ngữ.\n"
                "2. Không dùng ký tự Hán, chữ Trung Quốc, chữ Nhật hoặc chữ Hàn.\n"
                "3. Không dịch sang tiếng nước ngoài, không giải thích, không dùng danh sách.\n"
                "4. Chỉ trả về một đoạn văn 2 - 3 câu ngắn."
            )
            user_content = f"[NỘI DUNG ĐÃ LÀM SẠCH]: {truncate_words(cleaned_content, 700)}\n\nHãy viết đoạn tóm tắt mới bằng Tiếng Việt chữ Quốc ngữ:"
        else:
            original_content = item["original_content"]

            # Tóm tắt trực tiếp từ nội dung gốc, không qua pseudo_summary/filter_text.
            prompt_system = (
                "Bạn là một biên tập viên chuyên nghiệp. Nhiệm vụ của bạn là viết một đoạn văn tóm tắt ngắn gọn, đơn giản từ [NỘI DUNG GỐC].\n"
                "Yêu cầu bắt buộc:\n"
                "1. Độ dài tối ưu: Chỉ viết trong khoảng 2 - 3 câu ngắn (tối đa 80 - 100 từ).\n"
                "2. Ngôn ngữ: Chỉ sử dụng Tiếng Việt phổ thông, chữ Quốc ngữ, giản dị, dễ hiểu với người đọc đại chúng.\n"
                "3. Tuyệt đối KHÔNG dùng ký tự Hán, chữ Trung Quốc, chữ Nhật, chữ Hàn hoặc bất kỳ ngôn ngữ nào khác ngoài Tiếng Việt.\n"
                "4. Nếu nội dung gốc có ký tự nước ngoài, hãy diễn đạt lại bằng Tiếng Việt, không sao chép nguyên ký tự đó.\n"
                "5. Định dạng: Một đoạn văn duy nhất, không dùng gạch đầu dòng hay danh sách."
            )
            user_content = f"[NỘI DUNG GỐC]: {truncate_words(original_content, 700)}\n\nHãy viết đoạn tóm tắt cuối cùng bằng Tiếng Việt chữ Quốc ngữ:"
        
        messages = [
            {"role": "system", "content": prompt_system},
            {"role": "user", "content": user_content}
        ]
        
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompts.append(text)
    
    model_inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    
    generation_kwargs = {
        "max_new_tokens": 150,  # Đủ cho tóm tắt 80-100 từ, tránh sinh quá dài
        "repetition_penalty": 1.1,
        "do_sample": False
    }
    if suppress_cjk_token_ids:
        generation_kwargs["logits_processor"] = LogitsProcessorList([
            SuppressTokensLogitsProcessor(suppress_cjk_token_ids, device=str(model.device))
        ])

    with torch.no_grad():
        generated_ids = model.generate(**model_inputs, **generation_kwargs)
    
    responses = []
    for i in range(len(batch_data)):
        input_len = model_inputs.input_ids[i].shape[0]
        output_ids = generated_ids[i][input_len:]
        response = tokenizer.decode(output_ids, skip_special_tokens=True)
        
        # Hậu xử lý loại bỏ một số meta comment nếu vô tình lọt lưới
        clean_resp = response.strip()
        # Loại bỏ các đoạn như "Dưới đây là...", "Tóm tắt của bạn..."
        clean_resp = re.sub(r'^(dưới đây là|tóm tắt|đoạn tóm tắt kết hợp|đây là).*?:\s*', '', clean_resp, flags=re.IGNORECASE)
        responses.append(clean_resp.strip())
        
    return responses

def build_batch_item(item):
    return {
        "id": item.get("id", ""),
        "source": item.get("source", ""),
        "category": item.get("category", ""),
        "title": item.get("title", ""),
        "url": item.get("url", ""),
        "original_content": item.get("original_content", "")
    }

def build_result(batch_item, response):
    return {
        "id": batch_item["id"],
        "source": batch_item["source"],
        "category": batch_item["category"],
        "title": batch_item["title"],
        "url": batch_item["url"],
        "original_content": batch_item["original_content"],
        "final_summary": response
    }

def save_results(output_path, results):
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

def repair_invalid_summaries(results, item_by_id, model, tokenizer, output_path, suppress_cjk_token_ids=None, max_attempts=2):
    invalid_ids = [
        item["id"] for item in results
        if contains_chinese_chars(item.get("final_summary", ""))
    ]

    if not invalid_ids:
        print("✅ Validation: no Chinese characters found in final summaries.")
        return results

    if suppress_cjk_token_ids is None:
        suppress_cjk_token_ids = get_cjk_suppress_token_ids(tokenizer)
        print(f"🚫 Repair mode: suppressing {len(suppress_cjk_token_ids)} CJK tokens.")

    print(f"🛠️  Validation: found {len(invalid_ids)} summaries with Chinese characters. Regenerating...")
    result_index = {item["id"]: idx for idx, item in enumerate(results)}

    for item_id in tqdm(invalid_ids, desc="Repairing invalid summaries"):
        source_item = item_by_id.get(item_id)
        if not source_item:
            print(f"⚠️  Cannot repair {item_id}: source item not found.")
            continue

        batch_item = build_batch_item(source_item)
        repaired = None
        for attempt in range(1, max_attempts + 1):
            response = generate_summaries_batch(
                [batch_item],
                model,
                tokenizer,
                suppress_cjk_token_ids=suppress_cjk_token_ids,
                repair_mode=True
            )[0]
            if not contains_chinese_chars(response):
                repaired = response
                break
            print(f"⚠️  {item_id}: retry {attempt}/{max_attempts} still contains Chinese characters.")

        if repaired is None:
            print(f"❌ {item_id}: fallback removed remaining Chinese characters from latest regenerated summary.")
            repaired = remove_chinese_chars(response)

        results[result_index[item_id]] = build_result(batch_item, repaired)
        save_results(output_path, results)

    remaining_invalid = sum(
        1 for item in results
        if contains_chinese_chars(item.get("final_summary", ""))
    )
    print(f"✅ Validation finished. Remaining invalid summaries: {remaining_invalid}")
    return results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="Limit number of articles to process for testing")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size for RTX 3080")
    parser.add_argument("--repair_attempts", type=int, default=2, help="Retry count for summaries containing Chinese characters")
    parser.add_argument("--block_cjk_tokens", action="store_true", help="Hard-block CJK tokens during generation. Safer, but much slower.")
    args = parser.parse_args()

    # Đọc trực tiếp nội dung gốc, không qua pseudo_summary/filter_text.
    input_path = os.path.join(SCRIPT_DIR, "../version1/wiki_master_cleaned.json")
    output_path = os.path.join(SCRIPT_DIR, "wiki_final_summary_from_original_3080.json")

    # Tạo thư mục chứa output nếu chưa có
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    model, tokenizer = get_model_and_tokenizer()
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token
    suppress_cjk_token_ids = None
    if args.block_cjk_tokens:
        suppress_cjk_token_ids = get_cjk_suppress_token_ids(tokenizer)
        print(f"🚫 Suppressing {len(suppress_cjk_token_ids)} CJK tokens during generation.")

    print(f"📂 Loading data from {input_path}...")
    if not os.path.exists(input_path):
        print(f"❌ Error: Input file not found at {input_path}")
        return

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if args.limit:
        data = data[:args.limit]
        print(f"Test mode: Processing first {args.limit} articles.")

    item_by_id = {item.get("id", ""): item for item in data}
    results = []
    processed_ids = set()
    if os.path.exists(output_path):
        with open(output_path, "r", encoding="utf-8") as f:
            results = json.load(f)
        invalid_results = [
            r for r in results
            if contains_chinese_chars(r.get("final_summary", ""))
        ]
        if invalid_results:
            invalid_ids = {r["id"] for r in invalid_results}
            results = [r for r in results if r.get("id", "") not in invalid_ids]
            save_results(output_path, results)
            print(f"⚠️  Resume validation: removed {len(invalid_results)} invalid summaries for regeneration.")

        processed_ids = {r["id"] for r in results}
        print(f"▶️  Resuming: found {len(results)} valid already processed items.")

    data = [item for item in data if item.get("id", "") not in processed_ids]

    print(f"✨ Generating final summaries (Batch Size: {args.batch_size}, Remaining: {len(data)})...")
    for i in tqdm(range(0, len(data), args.batch_size)):
        batch = data[i : i + args.batch_size]
        
        batch_items = []
        for item in batch:
            batch_items.append(build_batch_item(item))
        
        try:
            batch_responses = generate_summaries_batch(
                batch_items,
                model,
                tokenizer,
                suppress_cjk_token_ids=suppress_cjk_token_ids
            )
            
            for idx, response in enumerate(batch_responses):
                results.append(build_result(batch_items[idx], response))
        except Exception as e:
            print(f"Error processing batch at index {i}: {e}")
            continue
        
        # Lưu sau mỗi batch để resume không bị mất nhiều tiến độ nếu dừng giữa chừng.
        save_results(output_path, results)

    results = repair_invalid_summaries(
        results,
        item_by_id,
        model,
        tokenizer,
        output_path,
        suppress_cjk_token_ids=suppress_cjk_token_ids,
        max_attempts=args.repair_attempts
    )

    print(f"💾 Saving final results to {output_path}...")
    save_results(output_path, results)

    print(f"✅ Done! Output saved to {output_path}")

if __name__ == "__main__":
    main()
