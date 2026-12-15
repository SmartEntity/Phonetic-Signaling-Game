"""
Play rounds with trained pairs and save them as JSON for the demo on the personal site.

The site can't run PyTorch, so it plays rounds that were played here ahead of time: every object,
a few times each (the channel is noisy, so the same object can come out differently).

    uv run python export_rounds.py choose1 --out ../PersonalSite/shom-site/public/demos/signaling-game
    uv run python export_rounds.py --list          the runs in runs/ and whether they can be played

Writes, in --out:
    index.json                    the exported runs: name, step, accuracy, attributes, samples per object
    <run>/<i>-<j>-<k>.json        a list of rounds for the object with those attribute indices
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from util.checkpoint import Run, exists, load_run
from util.ipa import explain, plan_to_ipa, to_ipa
from world.game import Game
from world.players.base import ArticulatedSpeaker

RUNS = Path("runs")
ARTICULATORS = ["jaw", "lift", "place", "breath", "voice"]

loaded: dict[str, Run] = {}
picker = np.random.default_rng()


def describe_runs() -> list[dict]:
    """Every run in runs/, newest first, and whether the current code can load it."""
    out = []
    folders = sorted((p for p in RUNS.iterdir() if exists(p)), key=lambda p: (p / "run.json").stat().st_mtime, reverse=True) if RUNS.is_dir() else []
    for folder in folders:
        try:
            meta = json.loads((folder / "run.json").read_text())
            log = json.loads((folder / "log.json").read_text())
            get_run(folder.name)
        except Exception as problem:  # an old run the current code can't open
            out.append({"name": folder.name, "playable": False, "why": str(problem)})
            continue
        out.append({"name": folder.name, "playable": True, "step": meta["step"], "accuracy": log[-1]["seen"] if log else 0.0,
                    "attributes": meta["config"]["attributes"]})
    return out


def get_run(name: str) -> Run:
    if name not in loaded:
        folder = RUNS / name
        if folder.parent != RUNS or not exists(folder):
            raise ValueError(f"there is no run called {name!r}")
        run = load_run(folder)
        run.speaker.exploring = False
        loaded[name] = run
    return loaded[name]


def describe_object(obj) -> dict:
    return {"name": str(obj), "values": list(obj.values), "attributes": {a: obj.space.value(obj, a) for a in obj.space.attributes}}


def play_round(name: str, values: list[int] | None) -> dict:
    """One whole round, everything the demo shows. values picks the object by attribute index; None picks one at random."""
    run = get_run(name)
    world, speaker, listener = run.world, run.speaker, run.listener
    assert isinstance(speaker, ArticulatedSpeaker)
    objects = world.space.all_objects()
    obj = world.space.from_indices(values) if values is not None else objects[int(picker.integers(len(objects)))]

    with torch.no_grad():
        r = Game(speaker, listener, world.channel).play_rnd(obj)
        beliefs = [torch.softmax(scores, 0).tolist() for scores in listener.scores]

    postures, holds = speaker.get_postures(), speaker.get_holds()
    tolerances = speaker.get_tolerances() or [speaker.tolerance] * len(holds)
    start, end = speaker.span
    targets, frame = [], 0
    for target, frames, tolerance in zip(r.planned, holds, tolerances):
        targets.append({"position": target.position.tolist(), "frames": frames, "tolerance": tolerance, "starts_at": frame, "heard": frame < end})
        frame += frames

    return {
        "run": name,
        "step": run.step,
        "object": {**describe_object(obj), "held_out": obj in world.held},
        "speaker": {
            "meant": plan_to_ipa(r.planned, speaker.mouth, holds, simple=True),
            "meant_ipa": plan_to_ipa(r.planned, speaker.mouth, holds),
            "said": to_ipa(postures, speaker.mouth, simple=True),
            "said_ipa": to_ipa(postures, speaker.mouth),
            "in_words": explain(postures, speaker.mouth),
            "effort": r.effort,
            "word_starts_at": start,
            "sound": [list(s.f) for s in r.spoken],
            "mouth": [p.position.tolist() for p in postures],
            "articulators": ARTICULATORS,
            "targets": targets,
            "tightest": speaker.tolerance,
            "loosest": speaker.max_tolerance,
        },
        "listener": {
            "heard": [list(s.f) for s in r.heard],
            "guess": describe_object(r.guess),
            "beliefs": [{"attribute": a, "options": [{"value": v, "chance": p} for v, p in zip(options, chances)]}
                        for (a, options), chances in zip(world.space.attributes.items(), beliefs)],
            "right": r.acc == 1.0,
            "share_right": r.acc,
        },
    }


def trim(value, places: int = 3):
    """The same data with every float rounded, so the files stay small."""
    if isinstance(value, float):
        return round(value, places)
    if isinstance(value, list):
        return [trim(v, places) for v in value]
    if isinstance(value, dict):
        return {k: trim(v, places) for k, v in value.items()}
    return value


def export(names: list[str], out: Path, samples: int = 4, seed: int = 0) -> list[dict]:
    """Play every object `samples` times with each run and write the files the demo reads."""
    runs = {run["name"]: run for run in describe_runs()}
    index = []
    for name in names:
        info = runs.get(name)
        if info is None or not info["playable"]:
            raise ValueError(f"{name!r} can't be exported: {info['why'] if info else 'there is no run by that name'}")
        torch.manual_seed(seed)
        folder = out / name
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        for obj in get_run(name).world.space.all_objects():
            rounds = [trim(play_round(name, list(obj.values))) for _ in range(samples)]
            (folder / f"{'-'.join(map(str, obj.values))}.json").write_text(json.dumps(rounds, separators=(",", ":"), ensure_ascii=False))
        index.append({"name": name, "step": info["step"], "accuracy": round(info["accuracy"], 4), "attributes": info["attributes"], "samples": samples})
    (out / "index.json").write_text(json.dumps({"runs": index}, indent=1, ensure_ascii=False))
    return index


def main():
    parser = argparse.ArgumentParser(description="Save rounds for the demo on the personal site.")
    parser.add_argument("runs", nargs="*", help="runs in runs/ to export, the first is shown first")
    parser.add_argument("--out", type=Path, help="folder to write to, e.g. ../PersonalSite/shom-site/public/demos/signaling-game")
    parser.add_argument("--samples", type=int, default=4, help="rounds per object (default 4)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--list", action="store_true", help="list the runs and stop")
    args = parser.parse_args()

    if args.list or not args.runs:
        for run in describe_runs():
            print(f"{run['name']:20} step {run['step']:>7,}  {run['accuracy']:.0%} right" if run["playable"] else f"{run['name']:20} can't load: {run['why'].splitlines()[0]}")
        return
    if args.out is None:
        parser.error("give --out, the folder the site serves the rounds from")
    for run in export(args.runs, args.out, args.samples, args.seed):
        print(f"exported {run['name']}: {np.prod([len(v) for v in run['attributes'].values()])} objects × {run['samples']} rounds")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
