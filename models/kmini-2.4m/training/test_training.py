"""Offline checks for the menu sampler, calibration, gradients and C file format."""
import json
import struct
import tempfile
import unittest
import zlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import corpus
import numpy as np
import torch
from data import TrainSet, check_split
from export_int8 import calibrate, pack_file
from model import Student, Vocab, pack, probabilities, task_loss
from student import soft_loss


class TrainingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_sampler_and_overlap(self):
        path = self.root / "train.jsonl"
        rows = [{"key": k, "unit": "one", "labels": [k], "utterances": [f"choose {k}"]}
                for k in ("one", "two", "three")]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        data = TrainSet(path, np.random.default_rng(1))
        for key in [None, *data.keys] * 30:
            options, target = data.menu(key)
            self.assertTrue(2 <= len(options) <= 6)
            self.assertEqual(len(set(options)), len(options))
            if target == -1:
                self.assertNotIn(key, options)
            else:
                self.assertEqual(options[target], key)
        val = self.root / "val.jsonl"
        val.write_text('{"text":"Choose ONE!","options":["one","two"],"target":0}\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "overlap|also occurs"):
            check_split(data, val)

    def test_corpus_filters_held_out_text(self):
        val = self.root / "exclude.jsonl"
        val.write_text('{"text":"hold out"}\n', encoding="utf-8")
        args = SimpleNamespace(exclude=[val], out=self.root, gooaq=5, c4=0, shards=1, spans=0)
        with patch.object(corpus, "gooaq", return_value=["Hold out!", "keep me", "Keep ME", "one"]):
            corpus.build(args)
        self.assertEqual((self.root / "corpus.txt").read_text(encoding="utf-8"), "keep me\n")

    def test_threshold_ties(self):
        def row(score, target):
            return {"score": score, "choice": 0, "target": target, "core": True}
        preds = [row(0.9, 0), row(0.7, 0), row(0.7, None), row(0.5, None)]
        self.assertEqual(calibrate(preds), {"accuracy": 0.75, "threshold": 0.9})
        self.assertEqual(calibrate([row(0.7, None)]), {"accuracy": 1.0, "threshold": 1.0})

    def test_loss_and_export(self):
        torch.manual_seed(1)
        model, vocab = Student(), Vocab()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 2399011)
        fields = pack(vocab, ["read", "lights off"], [["book", "lamp"], ["book", "lamp", "door"]], "cpu")
        model.set_tables(vocab.tables("cpu"))
        logits = model(*fields)
        self.assertEqual(probabilities(logits)[0, 2].item(), 0.0)
        loss = task_loss(logits, torch.tensor([-1, 1]), fields[2])
        loss += soft_loss(logits, torch.zeros_like(logits), fields[2])
        loss.backward()
        self.assertTrue(torch.isfinite(model.table.weight.grad).all())
        blob, shipped = pack_file(model.state_dict(), 0.375)
        self.assertEqual(struct.unpack_from("<4sIII", blob), (b"KMN1", 1, len(blob), zlib.crc32(blob[64:])))
        self.assertEqual(struct.unpack_from("<fI", blob, 60), (0.375, 35))
        self.assertEqual(len(blob), 2547200)
        model.load_state_dict(shipped)
        self.assertTrue(torch.isfinite(model(*fields)).all())


if __name__ == "__main__":
    unittest.main()
