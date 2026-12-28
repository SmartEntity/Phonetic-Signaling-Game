import torch

from world.config import Config, build
from world.game import Game
from world.players.GRUagents import GRUListener, GRUSpeaker


def test_gru_players_run_and_learn():
    config = Config()
    torch.manual_seed(0)
    world = build(config)
    speaker = GRUSpeaker(world.space, config.hidden, config.speaker_lr, config.explore, **world.speaker_args())
    listener = GRUListener(world.space, config.hidden, config.listener_lr, pool=1)
    game = Game(speaker, listener, world.channel)
    before = [p.detach().clone() for p in [*speaker.cell.parameters(), *listener.cell.parameters()]]
    for obj in world.seen[:8]:
        summary = game.play_rnd(obj)
        assert 0 <= listener.confidence(obj) <= 1 and summary.guess.space == world.space
        listener.learn(obj)
        speaker.learn(obj, listener.confidence(obj))
    speaker.update()
    listener.update()
    after = [*speaker.cell.parameters(), *listener.cell.parameters()]
    assert all(not torch.equal(a, b) for a, b in zip(before, after))


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok  ", name)
