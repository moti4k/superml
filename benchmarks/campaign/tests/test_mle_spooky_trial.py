from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmarks.campaign.mle_spooky_trial import verified_board


class BenchmarkBoardTests(unittest.TestCase):
    def test_pinned_lfs_pointer_cannot_be_graded_or_replaced_with_another_board(self):
        payload = b"score\n0.1\n0.2\n"
        checksum = sha256(payload).hexdigest()
        pointer = (
            f"version https://git-lfs.github.com/spec/v1\noid sha256:{checksum}\nsize {len(payload)}\n"
        ).encode()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            task = "spooky-author-identification"
            path = root / "mlebench" / "competitions" / task / "leaderboard.csv"
            path.parent.mkdir(parents=True)
            path.write_bytes(pointer)
            board = root / "payload.csv"
            board.write_bytes(payload)
            spec = {"task": task, "mlebench_commit": "pinned"}
            with patch("benchmarks.campaign.mle_spooky_trial.subprocess.check_output", return_value=pointer):
                self.assertEqual(verified_board(root, spec, board), board)
                with self.assertRaisesRegex(ValueError, "Git LFS"):
                    verified_board(root, spec, None)
                board.write_bytes(payload.replace(b"0.2", b"0.3"))
                with self.assertRaisesRegex(ValueError, "Git LFS"):
                    verified_board(root, spec, board)
