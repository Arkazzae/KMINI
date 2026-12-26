"""Small offline checks of the extraction comparison. No external dataset is needed."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch

import data
import reference as ref
import probe
import run
from model import Config, Pretrainer, save_folder
from tokenizer import train as fit_tokenizer


def write(folder, name, rows):
    path = folder / name
    path.mkdir()
    with (path / "data.jsonl").open("w") as f:
        for r in rows:
            print(json.dumps(r), file=f)


def sources(folder):
    write(folder,"snips",(
        dict(split="train_full",intent=i,meta=dict(annotated=f"choose {i} [{k} : item {n}]"))
        for i,schema in ref.SNIPS.items() for n in range(310) for k in [next(iter(schema))]))
    write(folder,"massive_en",(
        dict(split="train", intent="schedule",meta=dict(annot_utt=f"remind me [{k} : value {n}]"))
        for k in ["time","date","person"] for n in range(6)))
    write(folder,"presto_en",(
        dict(split="train", text=f"remember item {n}",meta=dict(top_level="list",parse=f"{k} « item {n} »"))
        for k in ["event","time","date"] for n in range(6)))


class Checks(unittest.TestCase):
    def test_offsets(self):
        self.assertEqual(ref.norm_text("Don’t"),"don't")
        row = dict(text="Near Lisbon tomorrow", label="city", spans=[[5,11]])
        self.assertEqual(data.marked_pair(row)[2], [(1,2)])
        self.assertIsNone(data.marked_pair(dict(row,spans=[[6,11]])))

    def test_exact(self):
        class Oracle:
            def eval(self): pass
            def batch(self,x): return x
            def __call__(self,x):
                return torch.nn.functional.one_hot(torch.tensor(self.tags),3)
        rows = [dict(intent="AddToPlaylist",words=["add","Z","here"],spans=[("artist",1,2)])]
        m = Oracle()
        m.tags = [[0,0,0],[0,1,0],[0,0,0]]
        self.assertEqual(probe.evaluate(m,rows,data.questions(rows))[0]["whole_json"],100)
        m.tags[0][1] = 1
        self.assertEqual(probe.evaluate(m,rows,data.questions(rows))[0]["whole_json"],0)

    def test_comparison(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            sources(root)
            for name in ("fwedu","fw","short"):
                (root/f"{name}-000.txt").write_text("choose an item to add to the list\n"*6)
            fit_tokenizer(root,root/"tok",lines=10,skip=0,example=True)
            tk = root/"tok/tokenizer.json"
            meta = dict(step=1,steps=1,stream_meta=dict(tokenizer_sha256=data.digest(tk)))
            save_folder(Pretrainer(Config(dim=16,layers=1,heads=2,ff=24)),str(root/"final"),tk,meta)
            (root/"about.json").write_text(json.dumps(meta))
            ds = data.Dataset(root)
            ds.check(run.SEEDS)
            ds.dev = ds.dev[::70]
            ds.dev_questions = data.questions(ds.dev)
            marks = root/"marks.jsonl"
            marks.write_text('{"text":"Near Lisbon tomorrow","label":"city","spans":[[5,11]]}\n'
                             '{"text":"Near Lisbon tomorrow","label":"country","spans":[]}\n')
            m = data.Marks(marks,ds.protected)
            def tiny(*a, **kw):
                return probe.trial(*a, **kw, steps=(3,2),n=8)
            out = root/"reports"
            with patch.object(run,"trial",side_effect=tiny) as counter:
                for _ in range(2):
                    run.run_jobs(["final"], ds, m, out, root, run.source_id(root), "cpu")
                self.assertEqual(counter.call_count, 15)
            def get(arm):
                return run.load(out/"final"/arm/"s1/score.json")
            self.assertEqual(get("base")["before"],get("more")["before"])
            self.assertEqual(get("frozen")["trainable"],51)
            self.assertEqual(len((out/"paired.csv").read_text().splitlines()),16)
            self.assertIn("more", (out/"report.md").read_text())


if __name__ == "__main__":
    unittest.main()
