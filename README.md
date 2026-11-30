# vla-test

An end-to-end example of training a vision-language-action policy on an [SO-101](https://github.com/TheRobotStudio/SO-ARM100): oracle, demonstration collection, fine-tuning, evaluation, reinforcement learning, hardware.

The demonstrations and the trained checkpoints are on the Hub: [so101_block_stack_sim](https://huggingface.co/datasets/drwahl/so101_block_stack_sim), [so101_block_stack_hw](https://huggingface.co/datasets/drwahl/so101_block_stack_hw) and [so101_block_stack](https://huggingface.co/datasets/drwahl/so101_block_stack), [pi05_so101_block_stack_sim](https://huggingface.co/drwahl/pi05_so101_block_stack_sim) and [pi05_so101_block_stack](https://huggingface.co/drwahl/pi05_so101_block_stack), and the sim checkpoints of the nine policies compared against pi0.5: [pi0_so101_block_stack_sim](https://huggingface.co/drwahl/pi0_so101_block_stack_sim), [smolvla_so101_block_stack_sim](https://huggingface.co/drwahl/smolvla_so101_block_stack_sim), [lawam_so101_block_stack_sim](https://huggingface.co/drwahl/lawam_so101_block_stack_sim), [vla_jepa_so101_block_stack_sim](https://huggingface.co/drwahl/vla_jepa_so101_block_stack_sim), [dm05_so101_block_stack_sim](https://huggingface.co/drwahl/dm05_so101_block_stack_sim), [g05_so101_block_stack_sim](https://huggingface.co/drwahl/g05_so101_block_stack_sim), [wall_oss_05_so101_block_stack_sim](https://huggingface.co/drwahl/wall_oss_05_so101_block_stack_sim), [xvla_so101_block_stack_sim](https://huggingface.co/drwahl/xvla_so101_block_stack_sim), [nat_vla_so101_block_stack_sim](https://huggingface.co/drwahl/nat_vla_so101_block_stack_sim).

## Sim

A [ManiSkill3](https://github.com/haosulab/ManiSkill) cell, with the arm under absolute joint-position control, three 30 mm colour blocks on a table, and two cameras on the intrinsic calibrated from the physical arm's InnoMaker U20CAM.

```bash
uv sync
uv run pytest
uv run python sim/scripts/render.py    # writes wrist/top/inspect PNGs
```

Rendering needs a GPU with Vulkan.

## Demonstrations

A scripted oracle plans the pick-and-stack in closed form and drives every parallel environment at once. Layouts are screened on state alone and only the ones it stacks get rendered, so every episode is a success.

An episode starts where a cycle leaves the arm, jaws open or shut, and its first move is out to a stand-off above the block the prompt names. A pick that closed on nothing leaves the arm among those poses, so recovering from one is in the demonstrations.

```bash
uv run python sim/scripts/collect.py OUT
```

360 episodes in [LeRobot](https://github.com/huggingface/lerobot) v3.0 format at 10 Hz, 60 for each of the six colour orderings: the five arm joints and the gripper as `observation.state` and `action`, and 480x480 H.264 from the wrist and top cameras. `meta/train_layouts.jsonl` records the spawn and the opening pose each episode started from, and `meta/eval_layouts.jsonl` 150 more, held out, to measure a policy on. An episode is as long as its own arm was moving. Both are what `reset` takes back, so an eval sets off from where a demonstration did.

`meta/stats.json` gives `observation.state` and `action` the arm's joint travel as their normalization range. pi0.5 spells the state out in its prompt as one of 256 bins across that range and does not clip, so the range has to hold every pose the arm can reach.

## Fine-tuning

`train/pi05_so101_lora_backbone.yaml` is the recipe: LoRA on pi0.5's gemma_2b language backbone, the action expert and the projection heads dense, SigLIP frozen.

```bash
uv run lerobot-train --config_path=train/pi05_so101_lora_backbone.yaml \
                     --output_dir=/data/checkpoints/pi05_so101_block_stack_sim \
                     --job_name=pi05_so101_block_stack_sim
```

`uv sync --package vla-test-train` installs this without the sim.

`train/merge.py` folds the adapter into the base weights, for a checkpoint that loads without one:

```bash
uv run python train/merge.py \
    /data/checkpoints/pi05_so101_block_stack_sim/checkpoints/last/pretrained_model \
    /data/checkpoints/pi05_so101_block_stack_sim/merged
```

## Evaluation

The checkpoint is rolled out on the 150 held-out layouts and scored by the gates that screened the oracle. Chunks are stitched with [Real-Time Chunking](https://www.physicalintelligence.company/research/real_time_chunking).

![sixteen held-out layouts](docs/sim_eval.gif)

Sixteen of those it stacks.

Each chunk is then read back off a shape-preserving cubic through a few of its own steps before it is executed. A chunk carries the motion the policy intends and a step-to-step wobble on top of it. The run reports the second difference left in the commands. `--no-smooth` executes the chunk as it arrives.

```bash
uv run python sim/scripts/eval.py \
    /data/checkpoints/pi05_so101_block_stack_sim/checkpoints/last/pretrained_model
```

`--video DIR` records each batch, and `--no-rtc` denoises each chunk on its own. `--layouts FILE` scores the checkpoint on another dataset's held-out layouts; the normalization travels with the checkpoint, so only the spawns change. The run reports what the checkpoint costs to run beside what it scores: the weights it loads, the peak it reaches rolling out, and the median time a chunk takes to denoise.

`sim/scripts/eval.py` takes a checkpoint of any policy the repo trains, dispatching on what the checkpoint carries: a policy with no stitching of its own is asked for a chunk and executes it, at the horizon `--horizon` sets or its own `n_action_steps`. NAT VLA stitches through its action tokens instead: each chunk opens with the tokens of the previous chunk's next 8 steps, so its horizon runs from 9 to 24 steps, and `--no-rtc` leaves it unstitched. `--blend N` eases each chunk onto the previous one over its first N steps, which is the seam stitching would otherwise remove.

`train/` holds a recipe for each of pi0.5, pi0, SmolVLA, LaWAM, VLA-JEPA, DM0.5, G0.5, Wall-OSS-0.5, X-VLA and NAT VLA on one protocol: the same demonstrations, 20k steps at batch 4, r=32 LoRA on the language backbone, the action head trained outright and vision frozen. Normalization, learning rate and chunk length stay each checkpoint's own, with one exception: G0.5's base trains on joint deltas, and it trains here on absolute joints normalized to the arm's travel, as the others see them. G0.5 also keeps its own constant learning rate after warmup and its 20% state dropout. Wall-OSS-0.5 reaches batch 4 by accumulating two micro-batches of 2, and X-VLA's own optimizer trains its LoRA at a tenth of the learning rate. Each policy is scored at the horizon, and with or without stitching, that stacks most on one seed of the held-out layouts, then on three fresh seeds:

| Policy | Executes | Stacked of 150 | Lifted |
|---|---|---|---|
| pi0.5 | 10 steps, stitched | 138.0 | 147.7 |
| pi0 | 10 steps | 114.7 | 132.7 |
| LaWAM | 10 steps | 110.7 | 123.3 |
| DM0.5 | 25 steps | 106.3 | 137.0 |
| VLA-JEPA | 7 steps, its whole chunk | 91.7 | 105.7 |
| G0.5 | 32 steps, its whole chunk | 91.3 | 126.7 |
| Wall-OSS-0.5 | 20 steps | 58.0 | 83.0 |
| X-VLA | 15 steps | 28.7 | 75.3 |
| NAT VLA | 32 steps, its whole chunk | 3.0 | 27.0 |
| SmolVLA | 50 steps, its whole chunk | 0.3 | 11.3 |

Unstitched at 10 steps, pi0.5 stacks 122.7, so stitching is 15 layouts of its lead. Each policy's own chunk length costs it: executed whole, pi0.5 stacks 80.0 and pi0 48.7. SmolVLA predicts the demonstrations' actions on their own frames as closely as the others do, and does not recover from its own errors once it drives the arm. NAT VLA decodes its action tokens greedily, so every seed scores the same.

`--int8` holds the weights that read the observation at eight bits, five sevenths of what a policy holds: the language backbone and the vision tower. The action expert and the projections that emit the commands keep the precision they were trained at. It roughly halves what the weights occupy. Scored over three seeds of the held-out layouts the two sit within each other's spread, and the layouts they disagree on are ones neither takes on all three seeds, so the flag moves layouts that were already close either way.

## Reinforcement learning

The fine-tuned checkpoint is the warm start for PPO in [RLinf](https://github.com/RLinf/RLinf), which drives the same env in parallel and scores the task and nothing else: a step is worth 1 while the commanded block is seated on its target and out of the jaws, and 0 otherwise. RLinf differences that level, so an episode's rewards sum to 1 if the stack is still standing at the end and 0 if it is not, which makes the return the same number the policy is graded on.

`sim/scripts/rl_layouts.py` screens a pool of spawns the oracle stacks, cycling the colour pairs so all six are covered evenly:

```bash
uv run python sim/scripts/rl_layouts.py rl_layouts.jsonl --count 5000
```

The env takes `layouts=PATH` and draws each reset from the file, which keeps the spawns the oracle cannot stack out of the reward. Training draws from the pool at random; the periodic eval takes `sample=False` and the dataset's held-out layouts, so every check scores the same episodes as `sim/scripts/eval.py`.

`rl/to_openpi.py` rewrites a merged checkpoint into the layout RLinf's openpi actor loads:

```bash
uv run python rl/to_openpi.py \
    /data/checkpoints/pi05_so101_block_stack_sim/merged \
    /data/checkpoints/pi05_so101_block_stack_sim/openpi
```

`rl/Dockerfile` builds the environment a run happens in on top of RLinf's `rlinf/rlinf:agentic-rlinf0.4-maniskill_libero` image, which has a venv per embodiment: the openpi one includes ManiSkill, openpi, a CUDA torch and the packages RLinf imports. The build adds sshd, a clone of [RLinf](https://github.com/RLinf/RLinf) at `RLINF_COMMIT`, and a profile script that selects the venv and sources `rl/profile.sh` from the copied repository, so a login shell on the machine has the paths a run reads.

```bash
docker build -f rl/Dockerfile -t danwahl/vla-test-rl .
docker push danwahl/vla-test-rl
```

The image contains the base RLinf code, and the repository is copied onto a machine running it, so a config change needs only an rsync. `rl/patch.py` adds the arm to that clone:

```bash
cp /data/datasets/so101_block_stack_sim/meta/eval_layouts.jsonl .
rsync -a --exclude .venv --exclude .git . root@HOST:$VLA_TEST_DIR/
python $VLA_TEST_DIR/rl/patch.py $RLINF_DIR
```

Then, with `WANDB_API_KEY` and `HF_TOKEN` in the environment:

```bash
# score the warm start, then PPO from it
python $RLINF_DIR/evaluations/eval_embodied_agent.py \
    --config-path $VLA_TEST_DIR/rl --config-name pi05_so101_ppo
python $EMBODIED_PATH/train_embodied_agent.py \
    --config-path $VLA_TEST_DIR/rl --config-name pi05_so101_ppo
```

The run config stays here; its `searchpath` picks up RLinf's own config tree for the pieces it builds on.

`rl/pi05_so101_grpo.yaml` runs the same warm start without a critic. A group of rollouts shares a spawn and is scored against its own mean, so layout difficulty cancels rather than having to be learned, and the reward is the level `evaluate()` returns: a point for seating the stack, and a step's worth for every step it stands. That level only rises, so no step scores below zero.

```bash
python $EMBODIED_PATH/train_embodied_agent.py \
    --config-path $VLA_TEST_DIR/rl --config-name pi05_so101_grpo
```

`rl/to_lerobot.py` takes a checkpoint back the other way, into a directory `sim/scripts/eval.py` and the rest of lerobot read:

```bash
uv run python rl/to_lerobot.py \
    RESULTS/checkpoints/global_step_60/actor/model_state_dict/full_weights.pt \
    /data/checkpoints/pi05_so101_block_stack_sim/merged \
    /data/checkpoints/pi05_so101_block_stack_rl/global_step_60
```

## Hardware

`hw/` runs the same task on the physical arm through [LeRobot](https://github.com/huggingface/lerobot)'s `SO101Follower`. `hw/robot.py` holds the processor steps that make the arm look like the simulator: degrees to radians, `<joint>.pos` to the sim's bare joint names, and each lens undistorted and reprojected onto `K_SIM` as a 480x480 frame. Episodes are written with `sim/src/sim/dataset.py`, the schema `sim/scripts/collect.py` writes, so hardware and sim episodes are interchangeable.

`uv sync --package vla-test-hw` installs this without the trainer. `hw/robot.py` holds the rig's serial port and the USB port each camera sits in, and `hw/calibration/` each lens's charuco intrinsic.

The table is read from the sim rather than perceived. `hw/oracle_replay.py` plans a layout there, `hw/overlay.py` blends that layout's camera view with the live one so the blocks can be moved onto their sim positions, and then the oracle's joint commands go out open loop, recording the arm's own states and frames against them:

```bash
uv run python -m hw.oracle_replay OUT --indices 0 1 2
```

`--layouts` defaults to the spawns the sim demonstrations were collected on, so a policy trained on either set is still scored against layouts it has not seen.

lerobot trains on one dataset, so learning from sim and hardware together means writing both into one. `sim/scripts/combine.py` copies the sim dataset and appends the hardware episodes to the copy, repeated `--repeat` times, which is what sets how much of a batch comes off the arm. `train/pi05_so101_mix.yaml` trains on the result from `lerobot/pi05_base`, at the sim recipe and budget, with each frame jittered for brightness, contrast, saturation and hue over ranges the size of what separates a rendered frame from one off the arm:

```bash
uv run python sim/scripts/combine.py /data/datasets/so101_block_stack

uv run lerobot-train --config_path=train/pi05_so101_mix.yaml \
                     --output_dir=/data/checkpoints/pi05_so101_block_stack \
                     --job_name=pi05_so101_block_stack
```

`hw/rollout.py` is the evaluation, with the arm where the simulator was. Each layout is planned in sim, the console shows where its blocks belong, and the arm opens in the pose that layout carries, which is the state `sim/scripts/eval.py` hands the same policy. Whether it stacked is the operator's call:

```bash
uv run python -m hw.rollout CHECKPOINT --indices 0 1 2
```

![the arm placing a block](docs/hw_rollout.gif)

The end of one rollout.

`--freehand` takes the blocks wherever they are put and opens from rest, and `--steps` runs past the sim episode limit so the policy can have another go at a pick it missed. Chunks are stitched and smoothed the way `sim/scripts/eval.py` does. Denoising the next one takes long enough to see, so the arm runs on the chunk it already has while that happens, and RTC is told how many steps that will take so the two join.
