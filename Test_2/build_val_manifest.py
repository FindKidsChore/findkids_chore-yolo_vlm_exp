import csv
import random
from collections import Counter
from datetime import datetime
from pathlib import Path
import cv2
import os

SCRIPT_DIR = Path(__file__).resolve().parent   # .../Yolo_data_filter/Test_2
ROOT_DIR = SCRIPT_DIR.parent                   # .../Yolo_data_filter
os.chdir(ROOT_DIR)

# === CẤU HÌNH ĐƯỜNG DẪN ===
VAL_IMAGES_DIR = Path("merged_dataset/valid/images")
VAL_LABELS_DIR = Path("merged_dataset/valid/labels")
OUT_DIR = Path("Test_2/outputs")
DARK_OUT_DIR = OUT_DIR / "dark_images"
MANIFEST_PATH = OUT_DIR / "val_manifest.csv"
LOG_PATH = OUT_DIR / "build_val_manifest.log"

SEED = 42
random.seed(SEED)
DARK_OUT_DIR.mkdir(parents=True, exist_ok=True)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
TARGET_CLASSES = {2, 3, 10, 11, 12, 13}

log_lines = []
def log(msg=""):
    print(msg)
    log_lines.append(msg)

log(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Bắt đầu tạo val_manifest.csv (SEED={SEED})")
log(f"Nguồn ảnh: {VAL_IMAGES_DIR}")

# 1. Đọc nhãn toàn bộ ảnh trong valid/
records = []
for img_path in sorted(VAL_IMAGES_DIR.iterdir()):
    if img_path.suffix.lower() not in IMG_EXTS:
        continue
    lbl_path = VAL_LABELS_DIR / f"{img_path.stem}.txt"
    classes = set()
    if lbl_path.exists():
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if parts:
                classes.add(int(parts[0]))
    records.append((img_path, classes))

log(f"Tổng số ảnh quét được trong valid/: {len(records)}")

# 2. Phân nhóm ảnh theo 3 nhiệm vụ và nhóm ngoài (other)
used = set()

def pick(pool, k):
    available = [p for p in pool if p not in used]
    random.shuffle(available)
    chosen = available[:max(0, k)]
    used.update(chosen)
    return chosen

dishes_conflict = [p for p, c in records if 10 in c and 11 in c]
dishes_pos_pool = [p for p, c in records if 10 in c and 11 not in c]
dishes_neg_pool = [p for p, c in records if 11 in c and 10 not in c]

trash_pos_pool = [p for p, c in records if 12 in c and 13 not in c]
trash_neg_pool = [p for p, c in records if 13 in c]

room_pos_pool = [p for p, c in records if 2 in c and 3 not in c]
room_neg_pool = [p for p, c in records if 3 in c]

other_pool = [p for p, c in records if c and c.isdisjoint(TARGET_CLASSES)]

log(
    f"Kích thước pool trong valid/: "
    f"dish_pos={len(dishes_pos_pool)}, dish_neg={len(dishes_neg_pool)}, dish_conf={len(dishes_conflict)}, "
    f"trash_pos={len(trash_pos_pool)}, trash_neg={len(trash_neg_pool)}, "
    f"room_pos={len(room_pos_pool)}, room_neg={len(room_neg_pool)}, other={len(other_pool)}"
)

rows = []

def add_rows(paths, task, gt, group, make_dark=False):
    for p in paths:
        out_path = p
        if make_dark:
            img = cv2.imread(str(p))
            if img is not None:
                dark_img = cv2.convertScaleAbs(img, alpha=0.25, beta=0)
                out_path = DARK_OUT_DIR / f"dark_{p.name}"
                cv2.imwrite(str(out_path), dark_img)
        rows.append({
            "image_path": str(out_path.as_posix()),
            "task": task,
            "ground_truth": gt,
            "group": group,
        })

# 3. Lấy 100 ảnh Đạt (tỷ lệ 1/3 so với tập test 600 ảnh)
c_room_pos = pick(room_pos_pool, 7)
c_dish_pos = pick(dishes_pos_pool, 43)
c_trash_pos = pick(trash_pos_pool, 100 - len(c_room_pos) - len(c_dish_pos))
# Bù nếu trash_pos không đủ
rem_pos = 100 - (len(c_room_pos) + len(c_dish_pos) + len(c_trash_pos))
if rem_pos > 0:
    c_dish_pos += pick(dishes_pos_pool, rem_pos)

add_rows(c_dish_pos, "clean_dishes", 1, "approved")
add_rows(c_trash_pos, "take_out_trash", 1, "approved")
add_rows(c_room_pos, "tidy_room", 1, "approved")

# 4. Lấy 67 ảnh Chưa đạt - Bừa bộn / Xung đột
c_dish_conf = pick(dishes_conflict, min(len(dishes_conflict), 10))
c_room_neg = pick(room_neg_pool, 12)
c_trash_neg = pick(trash_neg_pool, 5)
c_dish_neg = pick(dishes_neg_pool, 67 - len(c_dish_conf) - len(c_room_neg) - len(c_trash_neg))
# Bù nếu dish_neg không đủ
rem_neg = 67 - (len(c_dish_conf) + len(c_room_neg) + len(c_trash_neg) + len(c_dish_neg))
if rem_neg > 0:
    c_room_neg += pick(room_neg_pool, rem_neg)

add_rows(c_dish_conf, "clean_dishes", 0, "conflict")
add_rows(c_dish_neg, "clean_dishes", 0, "messy")
add_rows(c_room_neg, "tidy_room", 0, "messy")
add_rows(c_trash_neg, "take_out_trash", 0, "messy")

# 5. Lấy 33 ảnh Sai đối tượng (24) + Thiếu sáng (9)
wrong_quotas = [
    ("clean_dishes", 8, 3),
    ("take_out_trash", 8, 3),
    ("tidy_room", 8, 3),
]
for task, n_wrong, n_dark in wrong_quotas:
    add_rows(pick(other_pool, n_wrong), task, 0, "wrong_object", make_dark=False)
    add_rows(pick(other_pool, n_dark), task, 0, "low_light", make_dark=True)

# 6. Đánh mã VAL_0001.. và xuất CSV
random.shuffle(rows)
with MANIFEST_PATH.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["image_id", "image_path", "task", "ground_truth", "group"])
    writer.writeheader()
    for idx, r in enumerate(rows, start=1):
        r["image_id"] = f"VAL_{idx:04d}"
        writer.writerow(r)

log(f"\nĐã tạo thành công: {MANIFEST_PATH} (Tổng: {len(rows)} ảnh)")
log(f"Theo ground_truth: {dict(Counter(r['ground_truth'] for r in rows))}")
log(f"Theo group       : {dict(Counter(r['group'] for r in rows))}")
log(f"Theo task        : {dict(Counter(r['task'] for r in rows))}")
log("\nChi tiết (task, ground_truth, group):")
for k, v in sorted(Counter((r["task"], r["ground_truth"], r["group"]) for r in rows).items()):
    log(f"  {k[0]:<15} | gt={k[1]} | {k[2]:<13} : {v:3d}")

LOG_PATH.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
print(f"\nĐã lưu nhật ký tại: {LOG_PATH}")