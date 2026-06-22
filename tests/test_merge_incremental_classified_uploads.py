import csv
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from train.data.merge_classified_uploads import (  # noqa: E402
    MergeConfig,
    merge_incremental_uploads,
)


class MergeIncrementalClassifiedUploadsTest(unittest.TestCase):
    def test_merges_recursive_classified_images_and_skips_existing_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            uploads = root / "uploads"
            data = root / "data" / "processed" / "forage-v1"
            metadata_csv = data / "metadata_split.csv"

            (uploads / "G").mkdir(parents=True)
            (uploads / "GA" / "nested").mkdir(parents=True)
            (uploads / "WD1").mkdir(parents=True)
            (uploads / "WD2").mkdir(parents=True)
            (data / "train" / "G").mkdir(parents=True)

            existing_source = uploads / "G" / "already.JPG"
            existing_source.write_bytes(b"old image")
            new_g = uploads / "G" / "new image.JPG"
            new_ga = uploads / "GA" / "nested" / "photo.png"
            ignored = uploads / "WD1" / "note.txt"
            new_g.write_bytes(b"new g image")
            new_ga.write_bytes(b"new ga image")
            ignored.write_text("not an image", encoding="utf-8")

            with metadata_csv.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=["split", "label", "sample_id", "image_id", "source_path", "target_rel_path"],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "split": "train",
                        "label": "G",
                        "sample_id": "10",
                        "image_id": "20",
                        "source_path": str(existing_source.resolve()),
                        "target_rel_path": "data/processed/forage-v1/train/G/existing.jpg",
                    }
                )

            result = merge_incremental_uploads(
                MergeConfig(
                    project_root=root,
                    uploads_dir=uploads,
                    data_dir=data,
                    metadata_csv=metadata_csv,
                    dry_run=False,
                    backup_metadata=True,
                )
            )

            self.assertEqual(result.discovered_images, 3)
            self.assertEqual(result.skipped_existing, 1)
            self.assertEqual(result.ignored_non_images, 1)
            self.assertEqual(result.merged_images, 2)
            self.assertEqual(result.merged_by_label, {"G": 1, "GA": 1})
            self.assertIsNotNone(result.backup_path)
            self.assertTrue(result.backup_path.exists())

            with metadata_csv.open(newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))

            self.assertEqual(len(rows), 3)
            new_rows = rows[1:]
            self.assertEqual([row["sample_id"] for row in new_rows], ["11", "12"])
            self.assertEqual([row["image_id"] for row in new_rows], ["21", "22"])
            self.assertEqual({row["label"] for row in new_rows}, {"G", "GA"})
            self.assertTrue(all(row["split"] == "train" for row in new_rows))
            self.assertTrue(all((root / row["target_rel_path"]).exists() for row in new_rows))

            second_result = merge_incremental_uploads(
                MergeConfig(
                    project_root=root,
                    uploads_dir=uploads,
                    data_dir=data,
                    metadata_csv=metadata_csv,
                    dry_run=False,
                    backup_metadata=True,
                )
            )

            self.assertEqual(second_result.merged_images, 0)
            self.assertEqual(second_result.skipped_existing, 3)

            with metadata_csv.open(newline="", encoding="utf-8") as f:
                rows_after_second_run = list(csv.DictReader(f))
            self.assertEqual(len(rows_after_second_run), 3)

    def test_dry_run_does_not_copy_or_modify_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            uploads = root / "uploads"
            data = root / "data" / "processed" / "forage-v1"
            metadata_csv = data / "metadata_split.csv"

            (uploads / "WD2").mkdir(parents=True)
            (data / "train").mkdir(parents=True)
            image_path = uploads / "WD2" / "sample.jpg"
            image_path.write_bytes(b"wd2 image")

            original_metadata = "split,label,sample_id,image_id,source_path,target_rel_path\n"
            metadata_csv.write_text(original_metadata, encoding="utf-8")

            result = merge_incremental_uploads(
                MergeConfig(
                    project_root=root,
                    uploads_dir=uploads,
                    data_dir=data,
                    metadata_csv=metadata_csv,
                    dry_run=True,
                    backup_metadata=True,
                )
            )

            self.assertEqual(result.merged_images, 1)
            self.assertEqual(result.merged_by_label, {"WD2": 1})
            self.assertIsNone(result.backup_path)
            self.assertEqual(metadata_csv.read_text(encoding="utf-8"), original_metadata)
            self.assertFalse((data / "train" / "WD2").exists())


if __name__ == "__main__":
    unittest.main()
