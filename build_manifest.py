import csv
import random
from pathlib import Path
import cv2

# === CẤU HÌNH ĐƯỜNG DẪN ===
TEST_IMAGES_DIR = Path("merged_dataset/test/images")   # sửa lại đường dẫn của bạn
TEST_LABELS_DIR = Path("merged_dataset/test/labels")   # sửa lại đường dẫn của bạn
DARK_OUT_DIR = Path("exp_outputs/dark_images")
MANIFEST_PATH = Path("exp_outputs/test_manifest.csv")

SEED = 42
random.seed(SEED)
DARK_OUT_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
TARGET_CLASSES = {2, 3, 10, 11, 12, 13}

# 1. Đọc nhãn của toàn bộ ảnh trong test/
records = []
for img_path in sorted(TEST_IMAGES_DIR.iterdir()):
    if img_path.suffix.lower() not in IMG_EXTS:
        continue
    lbl_path = TEST_LABELS_DIR / f"{img_path.stem}.txt"
    classes = set()
    if lbl_path.exists():
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if parts:
                classes.add(int(parts[0]))
    records.append((img_path, classes))

# 2. Phân nhóm ảnh theo 3 nhiệm vụ và nhóm ngoài (other)
used = set()

def pick(pool, k):
    available = [p for p in pool if p not in used]
    random.shuffle(available)
    chosen = available[:k]
    used.update(chosen)
    return chosen

# --- Dọn bát đĩa (10: washed, 11: unwashed) ---
dishes_conflict = [p for p, c in records if 10 in c and 11 in c]
dishes_pos_pool = [p for p, c in records if 10 in c and 11 not in c]
dishes_neg_pool = [p for p, c in records if 11 in c and 10 not in c]

# --- Đổ rác (12: taken_out, 13: not_taken_out) ---
trash_pos_pool = [p for p, c in records if 12 in c and 13 not in c]
trash_neg_pool = [p for p, c in records if 13 in c]

# --- Dọn phòng (2: tidy_room, 3: messy_room) ---
room_pos_pool = [p for p, c in records if 2 in c and 3 not in c]
room_neg_pool = [p for p, c in records if 3 in c]

# --- Nhóm ảnh việc khác (không chứa bất kỳ nhãn nào trong 3 nhiệm vụ chính) ---
other_pool = [p for p, c in records if c and c.isdisjoint(TARGET_CLASSES)]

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

# Lấy đủ ảnh Đạt (mục tiêu 300)
c_room_pos = pick(room_pos_pool, 19)
c_dish_pos = pick(dishes_pos_pool, 128)
c_trash_pos = pick(trash_pos_pool, 300 - len(c_room_pos) - len(c_dish_pos))

add_rows(c_dish_pos, "clean_dishes", 1, "approved")
add_rows(c_trash_pos, "take_out_trash", 1, "approved")
add_rows(c_room_pos, "tidy_room", 1, "approved")

# Lấy đủ ảnh Chưa đạt - Bừa bộn / Xung đột (mục tiêu 200)
c_dish_conf = pick(dishes_conflict, len(dishes_conflict))
c_room_neg = pick(room_neg_pool, 37)
c_trash_neg = pick(trash_neg_pool, 13)
c_dish_neg = pick(dishes_neg_pool, 200 - len(c_dish_conf) - len(c_room_neg) - len(c_trash_neg))

add_rows(c_dish_conf, "clean_dishes", 0, "conflict")
add_rows(c_dish_neg, "clean_dishes", 0, "messy")
add_rows(c_room_neg, "tidy_room", 0, "messy")
add_rows(c_trash_neg, "take_out_trash", 0, "messy")

# Lấy 100 ảnh Sai đối tượng / Thiếu sáng (70 sai phòng + 30 thiếu sáng)
wrong_quotas = [
    ("clean_dishes", 22, 10),   # 22 sai đối tượng + 10 thiếu sáng = 32
    ("take_out_trash", 24, 10), # 24 sai đối tượng + 10 thiếu sáng = 34
    ("tidy_room", 24, 10),      # 24 sai đối tượng + 10 thiếu sáng = 34
]
for task, n_wrong, n_dark in wrong_quotas:
    add_rows(pick(other_pool, n_wrong), task, 0, "wrong_object", make_dark=False)
    add_rows(pick(other_pool, n_dark), task, 0, "low_light", make_dark=True)

# Đánh mã image_id và xuất CSV
random.shuffle(rows)
with MANIFEST_PATH.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["image_id", "image_path", "task", "ground_truth", "group"])
    writer.writeheader()
    for idx, r in enumerate(rows, start=1):
        r["image_id"] = f"IMG_{idx:04d}"
        writer.writerow(r)

# In bảng kiểm tra nhanh
from collections import Counter
print(f"Đã tạo thành công: {MANIFEST_PATH} (Tổng: {len(rows)} ảnh)\n")
print("Theo ground_truth:", Counter(r["ground_truth"] for r in rows))
print("Theo group       :", Counter(r["group"] for r in rows))
print("Theo task        :", Counter(r["task"] for r in rows))
print("\nChi tiết (task, ground_truth, group):")
for k, v in sorted(Counter((r["task"], r["ground_truth"], r["group"]) for r in rows).items()):
    print(f"  {k[0]:<15} | gt={k[1]} | {k[2]:<13} : {v:3d}")