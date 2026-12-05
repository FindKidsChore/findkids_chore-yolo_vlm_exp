import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

TIER1_CSV = Path("exp_outputs/tier1_results.csv")
TIER2_JSONL = Path("exp_outputs/tier2_routed_tau085.jsonl")

with TIER1_CSV.open("r", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

t2_map = {}
for line in TIER2_JSONL.read_text(encoding="utf-8").splitlines():
    if line.strip():
        rec = json.loads(line)
        t2_map[rec["image_id"]] = rec

print("=== 1. NGUỒN ẢNH TRONG NHÓM CLEAN_DISHES (approved / messy / conflict) ===")
src_stats = defaultdict(lambda: Counter())
for r in rows:
    if r["task"] != "clean_dishes" or r["group"] in ("wrong_object", "low_light"):
        continue
    name = Path(r["image_path"]).name
    m = re.search(r"vKakaoTalk_\d+_(\d+)_", name)
    if m:
        src = f"vKakaoTalk_{m.group(1)}"
    else:
        src = name.split("_")[0]

    rec = t2_map.get(r["image_id"])
    vlm_str = f"vlm={rec['vlm_pred']}" if rec else "not_routed"
    src_stats[(src, r["group"], f"gt={r['ground_truth']}")][vlm_str] += 1

for (src, grp, gt), cnt in sorted(src_stats.items()):
    tot = sum(cnt.values())
    print(f"  {src:<26} | {grp:<8} | {gt} | tổng={tot:3d} | {dict(cnt)}")

print("\n=== 2. NGUỒN ẢNH TRONG WRONG_OBJECT (70 ẢNH) ===")
wo_stats = defaultdict(Counter)
for r in rows:
    if r["group"] == "wrong_object":
        prefix = Path(r["image_path"]).name.split("_")[0]
        rec = t2_map.get(r["image_id"])
        fp_tag = "FP" if (rec and int(rec["vlm_pred"]) == 1) else "OK"
        wo_stats[r["task"]][(prefix, fp_tag)] += 1

for task, cnt in sorted(wo_stats.items()):
    print(f"  [{task}]: {dict(cnt)}")