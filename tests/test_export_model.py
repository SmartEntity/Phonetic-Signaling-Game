import base64
import json
import tempfile
from pathlib import Path

import numpy as np

import export_model
from train import train
from world.config import Config

SMALL = {"shape": ["a", "b", "c"], "colour": ["x", "y", "z"]}


def tiny_run(run_dir: str) -> None:
    train(Config(attributes=SMALL, held_out=0.0, steps=2, batch=4, report_every=2, save_every=2, hidden=16, run_dir=run_dir, run_name="tiny"), log=lambda _: None)


def test_export_writes_the_settings_and_every_weight():
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as out:
        tiny_run(tmp)
        export_model.RUNS = Path(tmp)

        export_model.export(["tiny"], Path(out))

        index = json.loads((Path(out) / "index.json").read_text())
        assert index["format"] == export_model.FORMAT and [run["name"] for run in index["runs"]] == ["tiny"]
        model = json.loads((Path(out) / "tiny.json").read_text())
        assert set(model["settings"]) == set(export_model.SETTINGS)
        weights = np.frombuffer(base64.b64decode(model["weights"]), dtype="<f4")
        assert sum(int(np.prod(t["shape"])) for t in model["layout"].values()) == len(weights)
        assert {"listener.head.shape.weight", "listener.head.colour.bias", "speaker.cell.weight_ih", "speaker.out.weight"} <= set(model["layout"])

        run = export_model.load("tiny")
        at = model["layout"]["speaker.out.weight"]
        saved = weights[at["offset"]:at["offset"] + int(np.prod(at["shape"]))].reshape(at["shape"])
        assert np.allclose(saved, run.speaker.out.weight.detach().numpy())


def test_check_rounds_record_every_draw():
    with tempfile.TemporaryDirectory() as tmp:
        tiny_run(tmp)
        export_model.RUNS = Path(tmp)

        check = export_model.check_rounds("tiny", repeats=1, seed=0)

        assert len(check["rounds"]) == 9
        for r in check["rounds"]:
            json.dumps(r)
            # the wobble is 5 draws per target, the line at least 3 more plus one per value of noise
            assert len(r["draws"]) >= 5 * 10 + 3 + 8 * len(r["heard"])
            assert len(r["beliefs"]) == 2 and all(abs(sum(b) - 1) < 1e-4 for b in r["beliefs"])
