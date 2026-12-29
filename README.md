# Phonetic Signaling Game

A side project where two neural networks try to invent a spoken language from scratch.

## The idea

There is no defined language at the start. The networks have to develop them. One network is the **speaker** and one is the **listener**.

1. The speaker gets shown an object with a size attr, color attr, and s(like a "big red triangle").
2. It has to say a "word" for it, but it can only do that by moving a fake mouth.
3. The sound goes through a noisy channel (like a bad phone line).
4. The listener hears it and guesses what the object was.
5. If the guess is right, both of them get rewarded.

**Why do this:** Find out if a mouth with real-ish physics and effort cost lead to things like syllables, vowels and consonants?

## How the fake mouth works

The mouth has 5 parts, each one a weight on a spring:

- **jaw**: how open the mouth is
- **lift**: how high the tongue goes
- **place**: how far back in the mouth the tongue is
- **breath**: air pushing out
- **voice**: vocal cords on or off

The speaker doesn't control the parts directly. It picks target positions, and the springs pull each part toward its target. Springs take time to move and can overshoot, so some sounds are harder than others. Holding a part away from its resting spot costs effort, and resting is free.

Some sounds fall out of the physics. If the jaw closes while air is building up and then opens, you get a burst, which works like a `p` or `b`.

## The objects

Each object has a color (8), a shape (3) and a size (4), so there are 96 objects total. The speaker has to describe all three things in one word.

## How they learn

- The speaker uses **REINFORCE**, a basic reinforcement learning method. Words that got guessed right become more likely.
- Reward = how much the listener believed the right answer, minus effort and time costs.
- The costs only count in proportion to how often the listener is already right. Early on, nobody understands anybody, so the speaker isn't punished for trying.
- Saying nothing always scores worse than saying something, so it can't just stay silent.
- It explores a lot at the start and less later.

## Running it

You need [uv](https://docs.astral.sh/uv/). Run everything from this folder.

**Train**
```bash
uv sync
uv run python train.py pool=1 wobble=0.05 noise=0.1 run_name=first
```
Any setting in `world/config.py` can be changed like `name=value`. Results are saved in `runs/first/`.

**Play in the terminal**
```bash
uv run python play.py runs/first
```

**Put a trained pair on the website**

The demo lives on the personal site (`PersonalSite/shom-site`, at /projects/signaling-game) and runs the trained pair live in the visitor's browser, so every round gets new noise. The browser can't run PyTorch, so the site has a TypeScript copy of a round (`components/demos/signaling/engine.ts`), and this writes the weights it needs (about 175 KB a pair):
```bash
uv run python export_model.py --list                  # which runs can be played (GRU runs only)
uv run python export_model.py choose1 choose3 --out ../PersonalSite/shom-site/public/demos/signaling-game
```
The demo starts with the first run named, unless the site's MDX picks one with `<Demo pair="…">`.

If you change how a round works (`world/`, or `to_ipa` in `util/ipa.py`), change `engine.ts` to match, then check the two agree. `--check` records rounds played here, with every random draw, and the site replays them:
```bash
uv run python export_model.py choose1 --out ../PersonalSite/shom-site/public/demos/signaling-game --check /tmp/signaling-check.json
cd ../PersonalSite/shom-site && npm run check:signaling -- /tmp/signaling-check.json
```

**Scripted mouth, no training**
```bash
uv run python main.py
```

**Tests**
```bash
uv run --with pytest python -m pytest tests --ignore=tests/test_gru.py
```

## Folders

```
world/          config, objects, the mouth (anatomy/), the channel, the players, one round of the game
util/           saving and loading runs, reading mouth movements as IPA
tests/
train.py        training
play.py         a round in the terminal
export_model.py   trained pairs for the website demo
main.py         the mouth with a scripted speaker
experiments/    old scripts from the fixed-hold mouth
archive/        the fixed-hold code, for opening old runs
runs/           trained runs (not in git)
```

## Settings that matter

| setting | default | what it does |
|---|---|---|
| `wobble` | 0.05 | how shaky the mouth is |
| `noise` | 0.1 | how noisy the channel is |
| `effort_cost` | 0.05 | price of moving the mouth |
| `time_cost` | 0.01 | price of taking longer |
| `max_slots` | 10 | how many mouth positions per word |
| `pool` | 4 | how many objects per training round |
| `reward_floor` | false | never score worse than a blind guess |

Experimental changes in the code are marked `# EXPERIMENT: name` so they're easy to find and remove.

## Results so far

Only one seed per run, so take these as hints and not proof.

- With a gentle mouth (`wobble=0.05`, `noise=0.1`) it reached about 92% accuracy on all 96 objects with 49 different words.
- Size got learned first, then shape, then color.
- It mostly used two stops (a `b` and a back-of-throat one) and two vowels.
- More wobble and noise made learning much slower and the words collapsed into long vowels.
- Two loopholes showed up and I patched them: staying silent, and mumbling too quietly to hear.

## Known issues

- `tests/test_gru.py` is broken (it imports a class that was removed).
- `experiments/` is old and may not run on the current code.
- A saved run in `runs/` may stop loading if the network's input size changes. Runs aren't in git.
- The quiet-mumble loophole isn't fully closed yet.

## AI use

I designed the game, the mouth physics and the experiments. I used Claude for the IPA reader, some of the tests, and the export script that runs trained pairs on my website.
