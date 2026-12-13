"""CPU-only tests of the pending-category boundary. No BFCL generation."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from mt_protocol import ARMS, CATS
from mt_deferred import HELD, READY, copy_complete, pending
import queue_bfcl_full as queue


class TestHold(unittest.TestCase):
    def test_all_unfinished_ids_remain_pending(self):
        counts = dict(zip(CATS, [200, 103, 1, 1]))
        self.assertEqual(pending(counts, True), list(CATS[2:]))
        self.assertEqual(pending(counts, False), list(CATS[1:]))
        counts[CATS[2]] = counts[CATS[3]] = 200
        self.assertEqual(pending(counts, True), [])
        self.assertEqual(pending(counts, False), [HELD])
        with self.assertRaises(ValueError):
            pending(dict.fromkeys(CATS, 0), True)
        self.assertEqual(pending(dict.fromkeys(CATS, 0), False), list(CATS))

    def test_no_gpu_for_held_only(self):
        def fake(root, cat):
            n = 103 if cat == HELD else 200
            if root.name == ARMS[0] and cat in CATS[2:]:
                n = 1
            return [None]*n
        with TemporaryDirectory() as tmp, patch.object(queue, "ROOT", Path(tmp)), \
             patch.object(queue, "records", fake), patch.object(queue, "schedule") as schedule, \
             patch.dict(queue.os.environ, {"BFCL_V19_HOLD_LONG": "1"}):
            queue.dispatch(ARMS)
            self.assertEqual([t[0] for t in schedule.call_args.args[0]], [ARMS[0]])

    def test_complete_snapshot_only(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, dst = root/"original", root/"snapshot"
            names = src/"result"/"model"
            names.mkdir(parents=True)
            for c in CATS:
                f = names/("BFCL_v4_"+c+"_result.json")
                f.write_text("".join(json.dumps(dict(id=c+"_"+str(i), result=[[]]))+"\n"
                                     for i in range(103 if c == HELD else 200)))
            self.assertEqual(set(copy_complete(src, dst)), set(READY))
            self.assertFalse(list(dst.rglob("*long_context*")))
            (names/("BFCL_v4_"+READY[-1]+"_result.json")).write_text("")
            with self.assertRaises(ValueError):
                copy_complete(src, root/"another")


if __name__ == "__main__":
    unittest.main()
