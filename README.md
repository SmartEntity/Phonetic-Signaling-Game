# Phonetic Signaling Game

A side project where two neural networks try to invent a spoken language from scratch.

**[Try it in your browser](https://www.shomt.dev/projects/signaling-game)**

## The idea

1. The **speaker** gets shown an object, like a big red triangle.
2. It has to say a "word" for it, but only by moving a fake mouth.
3. The sound goes through a noisy channel, like a bad phone line.
4. The **listener** hears it and guesses what the object was.
5. If the guess is right, both of them get rewarded.

There are 96 objects (8 colors, 3 shapes, 4 sizes), and each one has to fit in a single word.

**Why do this:** I want to find out if a mouth with real-ish physics and effort costs leads to things like syllables, vowels and consonants.

## The fake mouth

The mouth has 5 parts, each one a weight on a spring:

- **jaw**: how open the mouth is
- **lift**: how high the tongue goes
- **place**: how far back the tongue is
- **breath**: air pushing out
- **voice**: vocal cords on or off

The speaker picks target positions and the springs pull toward them. Springs take time and can overshoot, so some sounds are harder than others. Holding a part away from its resting spot costs effort.

Some sounds fall out of the physics. If the jaw closes while air builds up and then opens, you get a burst, like a `p` or `b`.

## How they learn

- Both networks are small GRUs. The speaker learns with **REINFORCE**, so words that got guessed right become more likely.
- Reward = how much the listener believed the right answer, minus effort and time.
- Effort and time cost less while the listener is still bad at guessing, so the speaker isn't punished for trying early on.

## Results so far

I only ran one seed per setup, so these are hints and not proof.

- The best run got about 92% right on all 96 objects, using 49 different words.
- It learned size first, then shape, then color.
- It mostly used two stops (a `b` and a back-of-throat one) and two vowels.
- With more wobble and noise it learned much slower, and the words turned into long vowels.
- The networks found two loopholes: staying silent, and mumbling too quietly to hear. I patched the first one. The second isn't fully closed yet.

## Running it

You need [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python train.py pool=1 run_name=first     # train, saves to runs/first/
uv run python play.py runs/first                 # play a round in the terminal
uv run python main.py                            # just the mouth, no training
uv run --with pytest python -m pytest tests      # tests
uv run python export_model.py first --out DIR    # export a trained pair for my website
```

You can change any setting in `world/config.py` by adding `name=value`. The main ones:

| setting | default | what it does |
|---|---|---|
| `wobble` | 0.05 | how shaky the mouth is |
| `noise` | 0.1 | how noisy the channel is |
| `effort_cost` | 0.05 | price of moving the mouth |
| `time_cost` | 0.01 | price of taking longer |
| `max_slots` | 10 | most mouth positions per word |
| `pool` | 4 | how many sound frames the listener averages together |

## Folders

- `world/`: the mouth, the channel, the players and one round of the game
- `util/`: saving runs, and reading mouth movements as IPA
- `experiments/` and `archive/`: old code that may not run anymore

## AI use

I designed the game, the mouth physics and the experiments. I used Claude for the IPA reader, some of the tests, and the export script that runs trained pairs on my website.
