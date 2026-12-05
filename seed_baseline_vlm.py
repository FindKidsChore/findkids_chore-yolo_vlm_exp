import json
from pathlib import Path

SRC = Path("exp_outputs/tier2_routed_tau085.jsonl")
DST = Path("exp_outputs/baseline_vlm_full.jsonl")

existing = set()
if DST.exists():
    for line in DST.read_text(encoding="utf-8").splitlines():
        if line.strip():
            existing.add(json.loads(line)["image_id"])

copied = 0
with DST.open("a", encoding="utf-8") as out_f:
    for line in SRC.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if not rec.get("used_roi", True) and rec["image_id"] not in existing:
            rec["mode"] = "baseline_vlm"
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            existing.add(rec["image_id"])
            copied += 1

print(f"Đã chép {copied} ảnh toàn cảnh (used_roi=False) sang {DST}. Tổng đã có: {len(existing)}/600.")