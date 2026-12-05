import csv
import json
import random
from pathlib import Path

MANIFEST = Path("exp_outputs/test_manifest.csv")
TIER2_JSONL = Path("exp_outputs/tier2_routed_tau085.jsonl")

random.seed(42)

with MANIFEST.open("r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    fieldnames = reader.fieldnames
    rows = list(reader)

used_paths = {str(Path(r["image_path"]).resolve()) for r in rows}

# Lấy thư mục chứa ảnh gốc từ các dòng wrong_object hiện có
sample_dir = Path(next(r["image_path"] for r in rows if r["group"] == "wrong_object")).parent

# Nguồn thay thế an toàn (không chứa phòng/bàn cho tidy_room, không chứa bát cho clean_dishes)
SAFE_PREFIXES_TIDY = ("costume-12212", "shirts-apparel", "folded-clothes", "dog-food", "pet-flnst", "beppe-pet-bowl")
SAFE_PREFIXES_DISHES = ("costume-12212", "shirts-apparel", "folded-clothes", "bed-made-unmade", "office-desk")

all_imgs = [p for p in sample_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
pool_tidy = [p for p in all_imgs if p.name.startswith(SAFE_PREFIXES_TIDY) and str(p.resolve()) not in used_paths]
pool_dishes = [p for p in all_imgs if p.name.startswith(SAFE_PREFIXES_DISHES) and str(p.resolve()) not in used_paths]
random.shuffle(pool_tidy)
random.shuffle(pool_dishes)

patched_ids = set()
for r in rows:
    if r["group"] != "wrong_object":
        continue
    fname = Path(r["image_path"]).name
    if r["task"] == "tidy_room" and fname.startswith("office-desk"):
        new_p = pool_tidy.pop()
        r["image_path"] = str(new_p)
        patched_ids.add(r["image_id"])
    elif r["task"] == "clean_dishes" and fname.startswith("pet-flnst"):
        new_p = pool_dishes.pop()
        r["image_path"] = str(new_p)
        patched_ids.add(r["image_id"])

with MANIFEST.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

# Xóa riêng các ID vừa thay khỏi tier2_routed_tau085.jsonl để script chỉ chạy lại đúng những ảnh này
if TIER2_JSONL.exists():
    kept_lines = []
    for line in TIER2_JSONL.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec["image_id"] not in patched_ids:
            kept_lines.append(line)
    TIER2_JSONL.write_text("\n".join(kept_lines) + "\n", encoding="utf-8")

print(f"Đã thay {len(patched_ids)} ảnh trùng ngữ nghĩa: {sorted(patched_ids)}")