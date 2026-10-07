#!/usr/bin/env python3
"""Clean CXR instruction data before Phi-3.5 QLoRA fine-tuning."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path


ROOT = Path("/home/vu/PyCharmMiscProject/MIMIC")
SRC = ROOT / "outputs/phase4_llm/instruction_dataset.json"
OUT = ROOT / "outputs/phase4_llm/instruction_dataset_phi_clean.json"
STATS = ROOT / "outputs/phase4_llm/instruction_dataset_phi_clean_stats.json"


def unwrap_maybe_list_string(value):
    text = "" if value is None else str(value)
    text = text.strip()
    if not text:
        return ""
    if (text.startswith("[") and text.endswith("]")) or ("', '" in text) or ('", "' in text):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, (list, tuple)):
                return " ".join(str(x) for x in parsed if str(x).strip())
        except Exception:
            pass
    return text


def clean_text(value):
    text = unwrap_maybe_list_string(value)
    text = text.replace("\\n", " ").replace("\\t", " ")
    text = re.sub(r"_{2,}", " ", text)
    text = re.sub(r"\s*['\"],?\s*$", "", text)
    text = re.sub(r"\s+", " ", text).strip(" '\"[],")
    return text.strip()


def extract_sections(output):
    text = clean_text(output)
    findings = ""
    impression = ""
    m = re.search(r"\bfindings\s*:\s*(.*?)(?=\bimpression\s*:|$)", text, flags=re.I | re.S)
    if m:
        findings = clean_text(m.group(1))
    m = re.search(r"\bimpression\s*:\s*(.*)$", text, flags=re.I | re.S)
    if m:
        impression = clean_text(m.group(1))
    if not findings and not impression:
        # Some records are impression-only after cleaning.
        impression = text
    return findings, impression


def looks_noisy(text):
    lowered = text.lower()
    if not text or len(text.split()) < 4:
        return True
    noisy_terms = ["notification:", "telephone", "discussed with", "m.d.", "___"]
    return any(term in lowered for term in noisy_terms)


def main():
    records = json.loads(SRC.read_text())
    cleaned = []
    counters = {
        "source_records": len(records),
        "kept": 0,
        "drop_empty": 0,
        "drop_noisy": 0,
        "fixed_trailing_artifacts": 0,
    }

    seen = set()
    for rec in records:
        raw_instruction = rec.get("instruction", "")
        raw_output = rec.get("output", "")
        if ("', '" in raw_output) or ("']" in raw_output) or ("['" in raw_output):
            counters["fixed_trailing_artifacts"] += 1

        instruction = clean_text(raw_instruction)
        findings, impression = extract_sections(raw_output)
        if looks_noisy(instruction) and not instruction.lower().startswith("predicted pathologies"):
            counters["drop_noisy"] += 1
            continue
        if looks_noisy(findings) and looks_noisy(impression):
            counters["drop_noisy"] += 1
            continue
        if not findings and not impression:
            counters["drop_empty"] += 1
            continue

        output = f"FINDINGS: {findings}\n\nIMPRESSION: {impression}".strip()
        key = (instruction.lower(), output.lower())
        if key in seen:
            continue
        seen.add(key)
        cleaned.append({"instruction": instruction, "output": output})

    counters["kept"] = len(cleaned)
    OUT.write_text(json.dumps(cleaned, ensure_ascii=False, indent=2))
    STATS.write_text(json.dumps(counters, indent=2))
    print("source:", SRC)
    print("output:", OUT)
    print("stats:", counters)
    if cleaned:
        print("\nSample cleaned record:")
        print(json.dumps(cleaned[0], ensure_ascii=False, indent=2)[:1200])


if __name__ == "__main__":
    main()
