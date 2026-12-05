import copy
import os
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

import gid


class ProgressTests(unittest.TestCase):
    def test_rows_are_reported_as_they_are_reserved_and_described(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ("b.png", "a.png"):
                Image.new("RGB", (8, 8), name[0] == "a" and "red" or "blue").save(os.path.join(folder, name))
            config = copy.deepcopy(gid.Config.DEFAULT_CONFIG)
            config["api"]["api_key"] = "sk-test"
            config["processing"]["no_copy"] = True
            config["processing"]["max_workers"] = 1
            processor = gid.ImageProcessor(folder_path=folder, config=config)

            def describe(task):
                filename, image_path, file_hash, context = task
                return gid.ImageResult(filename, image_path, file_hash, f"Short {filename}",
                                       f"Long description of {filename}.", context)

            snapshots = []
            processor.on_progress = lambda: snapshots.append(
                [(entry.original_filename, entry.short_desc) for entry in processor.store.entries])
            with patch.object(processor, "process_image", side_effect=describe):
                processor.process_all()

        # First every image is listed as waiting, in name order; then each fills in once described.
        self.assertEqual(snapshots[0], [("a.png", ""), ("b.png", "")])
        self.assertEqual(len(snapshots), 3)
        self.assertEqual(sum(bool(short) for _name, short in snapshots[1]), 1)
        self.assertEqual(snapshots[-1], [("a.png", "Short a.png"), ("b.png", "Short b.png")])


if __name__ == "__main__":
    unittest.main()
