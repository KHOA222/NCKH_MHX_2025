import argparse
import os

import gradio as gr
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
DEFAULT_MODEL_DIR = os.path.join(PROJECT_DIR, "version2", "bartpho_finetuned_tuned_v2", "best_model")
MAX_INPUT_LENGTH = 512
MAX_TARGET_LENGTH = 128


def load_model(model_dir):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir).to(device)
    model.eval()
    return tokenizer, model, device


def build_summarizer(tokenizer, model, device):
    def summarize(text, min_length, max_length, num_beams, length_penalty, no_repeat_ngram_size):
        text = (text or "").strip()
        if not text:
            return ""

        inputs = tokenizer(
            text,
            max_length=MAX_INPUT_LENGTH,
            truncation=True,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            output_ids = model.generate(
                inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
                min_length=int(min_length),
                max_length=int(max_length),
                num_beams=int(num_beams),
                length_penalty=float(length_penalty),
                no_repeat_ngram_size=int(no_repeat_ngram_size),
                early_stopping=True,
            )

        return tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()

    return summarize


def create_app(summarize_fn):
    with gr.Blocks(title="Vietnamese Text Summarizer") as demo:
        gr.Markdown("# Vietnamese Text Summarizer")
        gr.Markdown("BARTPho fine-tuned on Wikipedia and VNExpress summaries.")

        with gr.Row():
            with gr.Column(scale=2):
                text_input = gr.Textbox(
                    label="Original text",
                    lines=14,
                    placeholder="Nhập văn bản tiếng Việt cần tóm tắt...",
                )
                submit = gr.Button("Summarize", variant="primary")
            with gr.Column(scale=1):
                summary_output = gr.Textbox(label="Final summary", lines=8)
                min_length = gr.Slider(5, 80, value=20, step=1, label="Min length")
                max_length = gr.Slider(32, 160, value=128, step=1, label="Max length")
                num_beams = gr.Slider(1, 8, value=4, step=1, label="Num beams")
                length_penalty = gr.Slider(0.3, 2.0, value=0.9, step=0.1, label="Length penalty")
                no_repeat_ngram_size = gr.Slider(0, 6, value=3, step=1, label="No repeat n-gram size")

        submit.click(
            summarize_fn,
            inputs=[text_input, min_length, max_length, num_beams, length_penalty, no_repeat_ngram_size],
            outputs=summary_output,
        )

        gr.Examples(
            examples=[
                [
                    "TP HCM dự kiến mở rộng nhiều tuyến đường cửa ngõ nhằm giảm ùn tắc, tăng kết nối với các tỉnh lân cận. "
                    "Các dự án được triển khai theo nhiều hình thức đầu tư, trong đó ưu tiên các trục có lưu lượng xe lớn."
                ],
                [
                    "Trí tuệ nhân tạo đang được ứng dụng trong nhiều lĩnh vực như y tế, giáo dục, tài chính và giao thông. "
                    "Công nghệ này giúp tự động hóa quy trình, phân tích dữ liệu lớn và hỗ trợ con người ra quyết định nhanh hơn."
                ],
            ],
            inputs=text_input,
        )

    return demo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    if not os.path.exists(args.model_dir):
        raise FileNotFoundError(f"Model directory not found: {args.model_dir}")

    tokenizer, model, device = load_model(args.model_dir)
    print(f"Loaded model from {args.model_dir}")
    print(f"Device: {device}")

    demo = create_app(build_summarizer(tokenizer, model, device))
    demo.queue().launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
    )


if __name__ == "__main__":
    main()
