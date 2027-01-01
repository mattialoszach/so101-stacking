# Zero-shot Sim2Real cube stacking with the SO-101

A low-cost robot arm that stacks three cubes from camera images. The policy was trained only in simulation and runs on the real arm **zero-shot**: it never saw a real image during training and was not fine-tuned afterwards.

| ![Three cubes stacked at the first try](docs/media/demo-1.gif) | ![Another start layout](docs/media/demo-3.gif) |
|:---:|:---:|
| first try | different start layout |

<p align="center"><img src="docs/media/demo-2.gif" width="840" alt="A hand steals a cube and the arm starts again"><br>we steal a cube, it recovers</p>

<p align="center"><i>Real arm, real time. The small picture is the wrist camera.</i></p>

**On the real arm, 19 of 20 runs ended with a tower of three.** 16 worked at the first try. In the other 3 something fell over and the arm picked the cubes up and placed them again.

The trained policy is on Hugging Face: [0xMattia/so101-stacking](https://huggingface.co/0xMattia/so101-stacking)

## The task

Three identical 25 mm cubes lie somewhere in front of an [SO-101](https://github.com/TheRobotStudio/SO-ARM100). The policy gets one top-down camera, one wrist camera and the joint angles, and decides 15 times per second how to move the gripper. Nobody tells it where the cubes are. A run counts when all three cubes are stacked and released.

## How it works

<p align="center"><img src="docs/media/sim.gif" width="560" alt="The policy stacking three cubes in simulation"></p>

**1. Build a digital twin.** We calibrated both cameras and measured how the servos react (delay, stiffness, play), then rebuilt the setup in MuJoCo.

**2. Train a teacher with RL.** The teacher is a small MLP that cheats: it knows the exact cube positions. PPO from scratch never learned to stack from scattered cubes, so the teacher first imitates a simple scripted policy and is then improved with PPO. The reward does not care which cube goes where, and it punishes pushing or knocking over other cubes. The final teacher stacks 99.8 % of the scenes in simulation.

**3. Distill it into a student that sees.** On the real arm nobody knows the exact positions, so a second network has to do the same job from images. We use DAgger: the student drives 1024 simulated arms, and in every state it gets into, the teacher says what it would have done. This way the student also sees its own mistakes and learns to recover from them, which is what happens in the video where we steal a cube. As an extra loss it predicts where the cubes are. That took about 2 hours on one GPU and 1.8 million time steps.

## The policy

<p align="center"><img src="docs/media/architecture.png" width="850" alt="Policy architecture"></p>

We call this design **"both"**, because the actor gets both the image features and the estimated cube positions. Each camera has its own ResNet-18 (pretrained on ImageNet). The network has 7.5 M parameters.

The gripper pose at the moment each picture was taken is also an input. Camera images arrive about 56 ms late, and without this the policy would have to guess how far the arm has moved since.

To pick a design, we trained five variants for a quarter of the usual time and tested each on 200 new scenes:

| Design | Success | Harder images |
|---|---:|---:|
| **both** | **87.5 %** | **74.0 %** |
| cube positions only | 80.5 % | 55.0 % |
| image features only | 78.5 % | 62.5 % |
| both, small CNN from scratch | 78.0 % | 53.5 % |
| both + memory (GRU) | 69.5 % | 46.0 % |

Each variant was trained only once, so take small differences with a grain of salt. We later trained the memory version again, starting from the finished "both" policy. It ended up about equally good, so we kept the simpler one.

## Getting from sim to real

<p align="center"><img src="docs/media/training_worlds.gif" width="840" alt="Twelve randomized training worlds"></p>

Every simulated arm lives in a slightly different world:

- **Images:** lamps, shadows, colours, table textures, clutter, cables, camera position, exposure, blur and noise
- **Physics:** servo stiffness, damping and delay, joint play, friction, cube size and mass
- **Timing:** camera delay

The goal is that the real setup looks like just one more variation. Below, the policy stacks the same layout on the real arm and in simulation. These are the images it actually works with:

<p align="center"><img src="docs/media/real_vs_sim.gif" width="644" alt="The same start layout on the real arm and in simulation"></p>

Randomization alone was not enough. Three things we only found out on the real arm:

- **Light.** Our first student had 97 % success in simulation but was shaky on the real arm. In simulation the top of a cube was almost always its brightest side, while our real lamp often made it the darkest, and the student then lost the cube. We added this kind of light to the training.

  ![Cubes on the real table (top) and in our old simulation (bottom)](docs/media/cube_shading.png)
  *Real (top) and our first simulation (bottom).*

- **Speed.** The first policy moved as fast as it could and pushed cubes around. The current one takes twice as long, but is much more careful.
- **Trembling.** Each of the 15 decisions per second reached the servos as a small jump. Now the goals in between are interpolated at about 100 Hz, which cut the vibration in elbow and wrist by about 70 %.

## Results

**Real arm**, 20 runs:

| | Runs |
|---|---:|
| Tower at the first try | 16 |
| Tower after recovering | 3 |
| Failed | 1 |

A clean run takes about 9 seconds.

**Simulation**, 200 new scenes per row:

| | First student | **both** | both + memory |
|---|---:|---:|---:|
| Same randomization as in training | 97.0 % | **98.5 %** | 98.5 % |
| Harder images than in training | 86.5 % | **96.0 %** | 95.0 % |
| Light from the front | 87.0 % | **98.5 %** | 97.0 % |
| One cube hidden in half of the top-down images | 93.0 % | **97.5 %** | 96.5 % |
| Stiffer servos than in training | 89.5 % | **98.5 %** | 97.5 % |
| Median time | 5.4 s | 9.6 s | 9.7 s |
| Scenes with a cube pushed around | 44.0 % | 21.5 % | 10.5 % |

As a sanity check we also combined the teacher with classical colour detection. It gets 93.5 % when the scene looks like our table, but only 42 % with random looks.

**What still goes wrong:** the third cube is sometimes placed close to the edge. In simulation the policy also hesitates sometimes when two cubes are equally far away.

## Try it

You need [uv](https://docs.astral.sh/uv/). Everything except the last block runs without a robot.

```sh
uv sync --all-extras
uvx --from huggingface_hub hf download 0xMattia/so101-stacking best.pt --local-dir runs/careful-both-s0

# watch the policy in simulation (on Linux use python instead of mjpython)
uv run mjpython -m so101_stacking.demo runs/careful-both-s0/best.pt

# test it on 200 scenes
uv run python -m so101_stacking.evaluate_student runs/careful-both-s0/best.pt --scenes 200
```

Train your own:

```sh
uv run python -m so101_stacking.imitate configs/train/careful.yaml --name imitation
uv run python -m so101_stacking.train configs/train/careful.yaml --name teacher --start runs/imitation/best.pt
uv run python -m so101_stacking.student configs/train/student.yaml --name student --set distill.teacher=runs/teacher/best.pt
```

Our final teacher had four more short PPO runs, listed in [`fingers.yaml`](configs/train/fingers.yaml). For the student you want a big GPU; we used [Modal](scripts/modal_student.py).

On the real arm:

```sh
uv run python -m so101_stacking.hardware.panel --sim    # same window with a simulated arm
uv run python -m so101_stacking.hardware.panel          # the real thing, keep a hand near the power switch
```

The calibration in [`assets/calibration`](assets/calibration) belongs to our arm and cameras. For another setup you have to calibrate again and retrain the student, because it only knows our camera position.

## Code

| | |
|---|---|
| [`env.py`](src/so101_stacking/env.py), [`rewards.py`](src/so101_stacking/rewards.py) | simulation environment and reward |
| [`expert.py`](src/so101_stacking/expert.py), [`imitate.py`](src/so101_stacking/imitate.py), [`train.py`](src/so101_stacking/train.py) | scripted policy, imitation, PPO |
| [`eyes.py`](src/so101_stacking/eyes.py), [`student.py`](src/so101_stacking/student.py) | the camera policy and DAgger |
| [`render.py`](src/so101_stacking/render.py) | randomized images |
| [`twin/`](src/so101_stacking/twin) | camera and servo calibration, MuJoCo scene |
| [`hardware/`](src/so101_stacking/hardware) | everything that talks to the real arm |

## License

[MIT](LICENSE). The arm model in [`assets/so101`](assets/so101) comes from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) and keeps its own license (Apache 2.0).
