from itertools import pairwise, permutations

import pytest
import torch

from so101_stacking.rewards import RewardConfig, StackReward, StackState, potential, tower_height

CFG = RewardConfig()
S = CFG.size
FAR = (0.1, 0.1, 0.2)


def state(cubes, pinch=FAR, gripped=None, speed=0.0, rot=None):
    held = torch.zeros(1, 3, dtype=torch.bool)
    if gripped is not None:
        held[0, gripped] = True
    rotation = torch.eye(3).expand(1, 3, 3, 3) if rot is None else rot
    return StackState(torch.tensor([cubes], dtype=torch.float), rotation, torch.full((1, 3), speed),
                      torch.tensor([pinch], dtype=torch.float), held, 0.0)


def at(level, x=0.2, y=0.0):
    return (x, y, S / 2 + S * level)


APART = [at(0), at(0, 0.25), at(0, 0.2, 0.08)]
TWO = [at(0), at(1), at(0, 0.2, 0.08)]
THREE = [at(0), at(1), at(2)]
STILL = torch.zeros(1, 6)


def total(states, cfg=CFG, discount=False):
    reward = StackReward(1, cfg)
    reward.reset(states[0], torch.tensor([True]))
    return sum((cfg.gamma**i if discount else 1) * reward.step(s, STILL)[0].item() for i, s in enumerate(states[1:]))


@pytest.mark.parametrize("cubes", [APART, TWO, THREE])
def test_every_labelling_scores_the_same(cubes):
    values = []
    for order in permutations(range(3)):
        for held in (None, 0, 1, 2):
            shuffled = state([cubes[i] for i in order], gripped=None if held is None else order.index(held))
            values.append((held, potential(shuffled, CFG).item(), tower_height(shuffled, CFG).item()))
    assert len(set(values)) == len({held for held, *_ in values})


def test_random_states_are_invariant():
    torch.manual_seed(0)
    n = 4000
    pos = torch.rand(n, 3, 3) * torch.tensor([0.05, 0.05, 0.08])
    rot = torch.linalg.qr(torch.randn(n, 3, 3, 3))[0]
    grip = torch.rand(n, 3) < 0.3
    pinch = torch.rand(n, 3) * 0.1
    base = potential(StackState(pos, rot, torch.zeros(n, 3), pinch, grip, 0.0), CFG)
    for order in permutations(range(3)):
        p = list(order)
        other = potential(StackState(pos[:, p], rot[:, p], torch.zeros(n, 3), pinch, grip[:, p], 0.0), CFG)
        assert torch.allclose(base, other)


def test_progress_is_ordered():
    lifted = [at(0), at(1.6, 0.25), at(0, 0.2, 0.08)]
    aligned = [at(0), at(1.6), at(0, 0.2, 0.08)]
    stages = [state(APART), state(APART, pinch=at(0, 0.25)), state(APART, pinch=at(0, 0.25), gripped=1),
              state(lifted, pinch=lifted[1], gripped=1), state(aligned, pinch=aligned[1], gripped=1),
              state(TWO, pinch=TWO[1], gripped=1), state(TWO), state(THREE, pinch=THREE[2], gripped=2), state(THREE)]
    values = [potential(s, CFG).item() for s in stages]
    assert values == sorted(values) and len(set(values)) == len(values), values


@pytest.mark.parametrize("tower", [1, 2])
def test_every_centimetre_of_the_way_pays(tower):
    """Raise beside the tower, carry it 25 cm sideways, lower it from 18 cm: no flat stretch to get stuck on."""
    size, bottom = CFG.size, [at(level) for level in range(tower)]
    rest = [at(0, 0.2, -0.3)] * (2 - tower)
    top = S * (tower + 0.5)

    def value(x, z):
        cube = (0.2 + x, 0.0, z)
        return potential(state([*bottom, cube, *rest], pinch=cube, gripped=2 if tower == 2 else 1), CFG).item()
    high = top + CFG.carry_clearance
    raising = [value(0.25, z) for z in torch.arange(size / 2, high, 0.01).tolist()]
    carrying = [value(x, high) for x in torch.arange(0.25, -0.001, -0.01).tolist()]
    lowering = [value(0.0, z) for z in torch.arange(top + 0.18, top - 0.001, -0.01).tolist()]
    for name, path in (("raising", raising), ("carrying", carrying), ("lowering", lowering)):
        assert all(CFG.potential_scale * (b - a) > 0.02 for a, b in pairwise(path)), (name, path)


def test_tipping_a_cube_is_not_lifting():
    flat, tipped = torch.eye(3).expand(1, 3, 3, 3), torch.eye(3).repeat(1, 3, 1, 1)
    c = s = 0.5**0.5
    tipped[0, 1] = torch.tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    on_edge = [at(0), (0.2, 0.25, S * c), at(0, 0.2, 0.08)]
    lying = potential(state(APART, pinch=APART[1], gripped=1, rot=flat), CFG)
    assert potential(state(on_edge, pinch=on_edge[1], gripped=1, rot=tipped), CFG) <= lying + 1e-6


@pytest.mark.parametrize(("goal", "cubes"), [(2, TWO), (3, THREE)])
def test_backing_away_from_the_finished_tower_pays_until_success(goal, cubes):
    cfg = RewardConfig(goal_height=goal)
    top = cubes[goal - 1]
    path = [state(cubes, pinch=(top[0], top[1], top[2] + d)) for d in (0.0, 0.01, 0.02, 0.03, 0.041)]
    values = [potential(s, cfg).item() for s in path]
    assert all(b - a > 0.05 for a, b in pairwise(values)), values
    reward = StackReward(1, cfg)
    reward.reset(path[0], torch.tensor([True]))
    assert not any(reward.step(path[3], STILL)[1].item() for _ in range(30))
    assert [reward.step(path[4], STILL)[1].item() for _ in range(cfg.hold_steps)] == [False] * (cfg.hold_steps - 1) + [True]


@pytest.mark.parametrize("loop", [
    [state(APART), state(APART, pinch=APART[1]), state(APART, pinch=APART[1], gripped=1)],
    [state(APART), state(TWO, pinch=TWO[1], gripped=1), state(TWO)],
    [state(TWO), state(THREE, pinch=THREE[2], gripped=2), state(THREE)],
])
def test_loops_never_pay(loop):
    cycle = loop + loop[-2:0:-1]
    assert total((cycle * 10) + [loop[0]]) <= 0
    # Discounting favours early gains, so a loop may score above zero. Keeping the progress must score more.
    keep = loop + [loop[-1]] * (len(cycle) * 10)
    assert total((cycle * 10) + [loop[0]], discount=True) < total(keep, discount=True) - 0.1


def test_collapse_costs_more_than_the_stack_earned():
    earned = total([state(APART), state(TWO)])
    assert total([state(APART), state(TWO), state(APART)]) < -CFG.collapse_penalty + 0.5
    assert earned > 0


def test_success_needs_release_clearance_and_time():
    def run(s, steps):
        reward = StackReward(1)
        reward.reset(state(TWO), torch.tensor([True]))
        return [bool(reward.step(s, STILL)[1]) for _ in range(steps)]
    assert run(state(THREE), CFG.hold_steps) == [False] * (CFG.hold_steps - 1) + [True]
    assert not any(run(state(THREE, pinch=THREE[2], gripped=2), 40))
    assert not any(run(state(THREE, pinch=THREE[2]), 40))
    assert not any(run(state(THREE, speed=0.1), 40))


def test_fake_towers_do_not_count():
    hovering = [at(0), at(1.5), at(2.5)]
    edge = [at(0), at(1, 0.2115), at(2, 0.2115)]
    floating = [at(1), at(2), at(3)]
    tilted = torch.eye(3).repeat(1, 3, 1, 1)
    tilted[0, 1] = torch.linalg.matrix_exp(torch.tensor([[0, 0, 0.4], [0, 0, 0], [-0.4, 0, 0.0]]))
    assert tower_height(state(hovering), CFG).item() == 1
    assert tower_height(state(edge), CFG).item() == 1       # 11.5 mm overhang is beyond max_offset
    assert potential(state(floating), CFG).item() == 0
    assert tower_height(state(THREE, rot=tilted), CFG).item() == 1


def test_fingertips_need_room_on_the_way_down():
    cfg = RewardConfig(finger_cost=1.0, finger_room=0.004)

    def cost(side, down=True, gripped=None):
        """Lowers a fingertip `side` metres from a cube's face past its top, the other one far away."""
        heights = [S + 0.02 - 0.003 * i for i in range(10)]
        reward, sum_ = StackReward(1, cfg), 0.0
        for number, height in enumerate(heights if down else heights[::-1]):
            place = state(APART, gripped=gripped)
            place.tips = torch.tensor([[[0.2 - S / 2 - side, 0.0, height], [0.5, 0.5, height]]])
            if number:
                sum_ -= reward.step(place, STILL)[2]["finger"].item()
            else:
                reward.reset(place, torch.tensor([True]))
        return sum_
    assert cost(0.006) == 0 and cost(0.004, down=False) == 0
    assert 0 < cost(0.003) < cost(0.001) < cost(-0.006)               # the last one lands on top
    assert cost(0.001, down=False) == 0 and cost(0.001, gripped=2) == 0


def test_the_rigid_finger_has_a_favourite_distance():
    reward = StackReward(1, RewardConfig(finger_cost=1.0, finger_target=0.006))

    def cost(side):
        places = [state(APART), state(APART)]
        for place, height in zip(places, (S + 0.004, S + 0.001), strict=True):
            place.tips = torch.tensor([[[0.2 - S / 2 - side - 0.0008, 0.0, height], [0.5, 0.5, height]]])
        reward.reset(places[0], torch.tensor([True]))
        return -reward.step(places[1], STILL)[2]["finger"].item()
    assert cost(0.006) == pytest.approx(0, abs=1e-4)
    assert cost(0.002) > cost(0.005) > 0 and cost(0.011) > cost(0.008) > 0
    assert cost(0.05) == 0                                            # another cube, not the one it goes for
