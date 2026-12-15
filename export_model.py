"""Put trained pairs on the personal site, where the demo runs them live in the visitor's browser.

    uv run python export_model.py --list
    uv run python export_model.py choose1 choose3 --out ../PersonalSite/shom-site/public/demos/signaling-game

For each run this writes <run>.json: the settings a round needs and the speaker's and listener's weights,
as little-endian float32 in base64. index.json lists the runs; the first is the one the demo starts with.

The site's copy of the game (shom-site/components/demos/signaling/engine.ts) has to stay the same maths as
world/. --check writes rounds played here, with every random draw recorded, so the site can replay the same
draws and compare (npm run check:signaling in shom-site).
"""

import argparse
import base64
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from util.checkpoint import Run, exists, load_run
from util.ipa import to_ipa
from world.game import Game

RUNS = Path("runs")
FORMAT = 1  # bump when the file layout changes, so the site can refuse files it doesn't understand

# What a round needs from the config, as the site names it.
SETTINGS = ["max_slots", "wobble", "tolerance", "max_tolerance", "max_travel", "silence_frames", "silence_level",
            "noise", "max_delay", "rate", "gain", "hidden", "pool"]


def runs() -> list[dict]:
    """Every run in runs/, newest first, and whether the current code can load it."""
    out = []
    folders = sorted((p for p in RUNS.iterdir() if exists(p)), key=lambda p: (p / "run.json").stat().st_mtime, reverse=True) if RUNS.is_dir() else []
    for folder in folders:
        try:
            run = load_run(folder)
            log = json.loads((folder / "log.json").read_text())
        except Exception as problem:  # an old run the current code can't open
            out.append({"name": folder.name, "playable": False, "why": str(problem)})
            continue
        if run.config.arch != "gru":
            out.append({"name": folder.name, "playable": False, "why": f"the site only runs GRU pairs, this one is {run.config.arch}"})
            continue
        out.append({"name": folder.name, "playable": True, "step": run.step, "accuracy": log[-1]["seen"] if log else 0.0})
    return out


def load(name: str) -> Run:
    folder = RUNS / name
    if folder.parent != RUNS or not exists(folder):
        raise ValueError(f"there is no run called {name!r}")
    run = load_run(folder)
    run.speaker.exploring = False  # on the site the speaker says its best word; only the wobble and the line are random
    return run


def gru(cell: nn.GRUCell) -> dict[str, torch.Tensor]:
    return {"weight_ih": cell.weight_ih, "weight_hh": cell.weight_hh, "bias_ih": cell.bias_ih, "bias_hh": cell.bias_hh}


def linear(layer: nn.Linear) -> dict[str, torch.Tensor]:
    return {"weight": layer.weight, "bias": layer.bias}


def pack(tensors: dict[str, torch.Tensor]) -> tuple[str, dict[str, dict]]:
    """All tensors as one base64 float32 blob, and where each one sits in it."""
    parts, layout, offset = [], {}, 0
    for name, tensor in tensors.items():
        values = tensor.detach().to(torch.float32).contiguous().numpy().astype("<f4")
        layout[name] = {"offset": offset, "shape": list(values.shape)}
        parts.append(values.ravel())
        offset += values.size
    return base64.b64encode(np.concatenate(parts).tobytes()).decode("ascii"), layout


def model(name: str, info: dict) -> dict:
    run = load(name)
    speaker, listener = run.speaker, run.listener
    tensors = {**{f"speaker.cell.{k}": v for k, v in gru(speaker.cell).items()},
               **{f"speaker.out.{k}": v for k, v in linear(speaker.out).items()},
               **{f"listener.cell.{k}": v for k, v in gru(listener.cell).items()}}
    for attribute, head in zip(run.world.space.attributes, listener.heads):
        tensors.update({f"listener.head.{attribute}.{k}": v for k, v in linear(head).items()})
    weights, layout = pack(tensors)
    config = asdict(run.config)
    return {
        "format": FORMAT,
        "name": name,
        "step": run.step,
        "accuracy": round(info["accuracy"], 4),
        "attributes": run.world.space.attributes,
        "settings": {key: config[key] for key in SETTINGS},
        "speaker_outputs": speaker.outputs,
        "layout": layout,
        "weights": weights,
    }


def export(names: list[str], out: Path) -> list[dict]:
    known = {run["name"]: run for run in runs()}
    out.mkdir(parents=True, exist_ok=True)
    index = []
    for name in names:
        info = known.get(name)
        if info is None or not info["playable"]:
            raise ValueError(f"{name!r} can't be exported: {info['why'] if info else 'there is no run by that name'}")
        data = model(name, info)
        (out / f"{name}.json").write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False))
        index.append({key: data[key] for key in ("name", "step", "accuracy", "attributes")})
    (out / "index.json").write_text(json.dumps({"format": FORMAT, "runs": index}, indent=1, ensure_ascii=False))
    return index


class Recorder:
    """Stands in for a numpy Generator and writes down every number it hands out, in order."""

    def __init__(self, rng: np.random.Generator, draws: list[float]) -> None:
        self.rng, self.draws = rng, draws

    def _keep(self, value):
        self.draws.extend(np.asarray(value, dtype=float).ravel().tolist())
        return value

    def standard_normal(self, size=None):
        return self._keep(self.rng.standard_normal(size))

    def uniform(self, low=0.0, high=1.0, size=None):
        return self._keep(self.rng.uniform(low, high, size))

    def integers(self, low, high=None, size=None):
        return self._keep(self.rng.integers(low, high, size))


def check_rounds(name: str, repeats: int, seed: int) -> dict:
    """Every object played `repeats` times, with the draws that made each round and what came out."""
    run = load(name)
    speaker, listener, channel = run.speaker, run.listener, run.world.channel
    rng = np.random.default_rng(seed)
    rounds = []
    for _ in range(repeats):
        for obj in run.world.space.all_objects():
            draws: list[float] = []
            speaker.rng, channel.rng = Recorder(rng, draws), Recorder(rng, draws)
            with torch.no_grad():
                r = Game(speaker, listener, channel).play_rnd(obj)
                beliefs = [torch.softmax(scores, 0).tolist() for scores in listener.scores]
            rounds.append({
                "values": list(obj.values),
                "draws": draws,
                "sound": [list(s.f) for s in r.spoken],
                "heard": [list(s.f) for s in r.heard],
                "said_ipa": to_ipa(speaker.get_postures(), speaker.mouth),
                "effort": r.effort,
                "guess": list(r.guess.values),
                "beliefs": beliefs,
            })
    return {"run": name, "rounds": rounds}


def main():
    parser = argparse.ArgumentParser(description="Put trained pairs on the personal site.")
    parser.add_argument("runs", nargs="*", help="runs in runs/ to export; the demo starts with the first")
    parser.add_argument("--out", type=Path, help="e.g. ../PersonalSite/shom-site/public/demos/signaling-game")
    parser.add_argument("--list", action="store_true", help="list the runs and stop")
    parser.add_argument("--check", type=Path, help="also write recorded rounds of the first run here, for the site's check")
    parser.add_argument("--repeats", type=int, default=2, help="rounds per object in the check file (default 2)")
    args = parser.parse_args()

    if args.list or not args.runs:
        for run in runs():
            print(f"{run['name']:20} step {run['step']:>7,}  {run['accuracy']:.0%} right" if run["playable"] else f"{run['name']:20} can't load: {run['why'].splitlines()[0]}")
        return
    if args.out is None:
        parser.error("give --out, the folder the site serves the models from")
    for run in export(args.runs, args.out):
        print(f"exported {run['name']} (step {run['step']:,})")
    if args.check:
        args.check.write_text(json.dumps(check_rounds(args.runs[0], args.repeats, seed=0), separators=(",", ":"), ensure_ascii=False))
        print(f"wrote check rounds to {args.check}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
