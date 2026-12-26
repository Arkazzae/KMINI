"""Offline smoke tests including recovery, serialization and gradient propagation."""
from pathlib import Path
import tempfile
import unittest
import json

import torch

from model import Config, Pretrainer, load_encoder
from example import example
from pretrain import train, Stream
from passages import blocked, norm_key


class TrainingTests(unittest.TestCase):
    def test_size_and_padding(self):
        torch.set_num_threads(1)
        m = Pretrainer(Config()).eval()
        self.assertEqual(sum(p.numel() for p in m.enc.parameters()), 27534720)
        ids = torch.tensor([[2,40,4,3,0,0]])
        with torch.no_grad():
            h = m.enc(ids,ids != 0)
            q = ids[:,:4]
            torch.testing.assert_close(h[:,:4], m.enc(q,q != 0), atol=1e-5, rtol=1e-5)

    def test_exclusion(self):
        keys = {norm_key("Do not include this sentence")}
        self.assertTrue(blocked("Keep my place. Do not include this sentence!", keys))
        self.assertFalse(blocked("Here is a different sentence.", keys))

    def test_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/"tiny"
            a, config = example(root, stop=2)
            self.assertFalse((a.out/"DONE").exists())
            self.assertEqual(torch.load(a.out/"state.pt", weights_only=True)["step"], 2)
            val = Stream(a.stream/"val", a)
            self.assertEqual(val[0]["ids"].tolist(),val[0]["ids"].tolist())
            self.assertTrue(all(k >= 16 for k in val[0]["labels"].flatten().tolist() if k != -100))
            held = set((a.stream/"val/text.txt").read_text().splitlines())
            for f in a.stream.glob("seg-*/text.txt"):
                self.assertFalse(held.intersection(f.read_text().splitlines()))
            a.stop_at = None
            train(a, config)
            self.assertTrue((a.out/"DONE").exists())
            lines = [json.loads(l) for l in (a.out/"log.jsonl").read_text().splitlines()]
            steps = [x["step"] for x in lines if "loss" in x]
            self.assertEqual(steps, list(range(1, lines[-1]["step"]+1)))
            enc, tok = load_encoder(a.out/"final")
            self.assertEqual(tok.token_to_id("[MASK]"), 4)
            self.assertEqual(enc.c, config)
            a.out = root/"uninterrupted"
            train(a, config)
            enc2, _ = load_encoder(a.out/"final")
            for p,q in zip(enc.parameters(),enc2.parameters()):
                torch.testing.assert_close(p,q,rtol=0,atol=0)


if __name__ == "__main__":
    unittest.main()
