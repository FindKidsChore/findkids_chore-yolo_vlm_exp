from pathlib import Path
from collections import Counter

TEST_IMAGES_DIR = Path("merged_dataset/test/images")  # sửa lại đường dẫn của bạn
TEST_LABELS_DIR = Path("merged_dataset/test/labels")  # sửa lại đường dẫn của bạn

NAMES = {
    0: "bed_made", 1: "bed_unmade",
    2: "tidy_room", 3: "messy_room",
    4: "folded_clothes", 5: "unfolded_clothes",
    6: "tidy_desk", 7: "messy_desk",
    8: "pet_bowl_full", 9: "pet_bowl_empty",
    10: "washed_dishes", 11: "unwashed_dishes",
    12: "trash_taken_out", 13: "trash_not_taken_out",
}

img_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
images = [p for p in TEST_IMAGES_DIR.iterdir() if p.suffix.lower() in img_exts]

counts = Counter()
empty_imgs = 0
conflict_pairs = Counter()
target_pairs = [(0, 1), (6, 7), (10, 11)]

for img_path in images:
    lbl_path = TEST_LABELS_DIR / f"{img_path.stem}.txt"
    if not lbl_path.exists() or lbl_path.stat().st_size == 0:
        empty_imgs += 1
        continue

    classes = {
        int(line.split()[0])
        for line in lbl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    if not classes:
        empty_imgs += 1
        continue

    for c in classes:
        counts[c] += 1
    for pos, neg in target_pairs:
        if pos in classes and neg in classes:
            conflict_pairs[(pos, neg)] += 1

print(f"Tổng số ảnh test: {len(images)}")
print(f"Ảnh không nhãn (background): {empty_imgs}")
print(f"Ảnh xung đột nhãn đạt/chưa đạt trong ground truth: {dict(conflict_pairs)}\n")

for cid, name in NAMES.items():
    mark = " <-- 3 nhiệm vụ chính" if cid in {0, 1, 6, 7, 10, 11} else ""
    print(f"[{cid:2d}] {name:<22s}: {counts[cid]:4d} ảnh{mark}")