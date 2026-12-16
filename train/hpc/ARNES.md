# Training on the Arnes cluster (SLING)

This guide trains the Yule Jostle network on one GPU of the Arnes cluster with
one command. It follows the SLING course "Osnove superračunalništva"
(https://doc.sling.si/workshops/supercomputing-essentials/) and the SLING
guides at https://doc.sling.si/navodila/.

What runs where:
- **The login node** (`hpc-login.arnes.si`): you type
  `bash train/hpc/arnes.sh` there, but it does no work there itself. It only
  checks which files exist, then calls `srun` and `sbatch`.
- **A compute node, through `srun`** (the first time only): the setup
  (`arnes.sh --setup`) downloads Node 24, pulls the PyTorch container image
  and builds its `.sif` file, and installs pytest. This is the only step that
  needs the internet.
- **A GPU node, through `sbatch`** (partition `gpu`, one H100): `train/hpc/arnes.sbatch` does
  the work in four steps:
  1. It checks that the Python rules match the TypeScript ones.
  2. It plays 6,000 head-start games with the alpha-beta engine (depth 3).
  3. It pre-trains on them, then trains by self-play (`python -m yule.run`
     with `train/configs/arnes.json`).
  4. It plays a final match against depth-3 alpha-beta and `timed:1000`.

## 1. Once: an account and SSH access

1. **Get a SLING account.** Access to Arnes is open to eligible users, such as
   Slovenian research and education institutions and their students. See
   https://doc.sling.si/navodila/upravicenci/. The username and password come
   from SLING's sign-in service.
2. **Set the password** at https://fido.sling.si: log in with the username and
   the initial password, then choose a new one.
3. **Set up two-factor authentication.** The Arnes cluster requires it. Follow
   https://www.sling.si/dvostopenjska-avtentikacija-za-dostop-do-arnesove-racunske-gruce/.
4. **Add an SSH key.** On your own computer:
   ```sh
   ssh-keygen -t ed25519 -C "arnes"
   cat ~/.ssh/id_ed25519.pub
   ```
   On https://fido.sling.si, open Account Settings and then *SSH public keys*.
   Paste the key, then click *Add*, *Set* and *Save*.
5. **Log in:**
   ```sh
   ssh <username>@hpc-login.arnes.si
   ```

## 2. Once: get the code onto the cluster

The repository is private, so the account that clones it needs access:
- **Simplest:** the owner adds your GitHub account as a collaborator. On
  GitHub, the repository's Settings → Collaborators → Add people.
- **Clone with HTTPS** and a personal access token as the password. Create one
  at https://github.com/settings/tokens (fine-grained, read-only "Contents"
  access to this repository only).
- **Or** add an SSH key made on the cluster (`ssh-keygen` there) to your
  GitHub account, and clone with `git@github.com:...`.

On the login node:
```sh
git clone https://github.com/Lopeji/yule-jostle.git
cd yule-jostle
```

**Or copy it from your own computer**, if you cloned it there (e.g. on
Windows, in `cmd`, from the folder that holds `yule-jostle`):
```bat
cd yule-jostle
git archive --format=tar.gz -o ..\yule.tar.gz --prefix=yule-jostle/ main
cd ..
scp yule.tar.gz <username>@hpc-login.arnes.si:
ssh <username>@hpc-login.arnes.si "tar xzf yule.tar.gz"
```

## 3. Train: one command

```sh
bash train/hpc/arnes.sh
```

The first time, it runs the setup on a compute node with `srun` (8 cores,
32 GB, at most 2 hours). The setup downloads about 30 MB of Node and pulls a
PyTorch image of a few GB. The step "Creating SIF file" takes a while and
prints nothing; leave it running. Keep the terminal open until the setup is
done: closing it stops `srun`. Later runs skip the setup. Then it submits the
GPU job with `sbatch` and prints the commands to watch it.

If you start the script inside a Slurm allocation that you already have
(e.g. `srun ... bash train/hpc/arnes.sh pilot`), it runs the setup right
there instead of calling `srun` again.

The default is a 24-hour run named `arnes`. Shorter or named runs:
```sh
HOURS=2 bash train/hpc/arnes.sh pilot     # a 2-hour pilot run named "pilot"
```

| Setting | Default | What it does |
| --- | --- | --- |
| `HOURS` | 24 | Training time. The `gpu` partition allows up to 4 days; the job asks for one extra hour for the setup steps and the final match. |
| `CPUS` | 32 | Cores to ask for. Self-play uses `CPUS − 2` worker processes. |
| `IMAGE` | `docker://pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime` | The container. |
| `TEACHER_GAMES` | 6000 | Head-start games (depth 3) for pre-training. Played once per checkout, into `train/data/`. |
| `CONFIG` | `arnes.json` | The run's settings: network size, simulations, games per iteration, evaluation. A file in `train/configs/`. |
| `SBATCH_EXTRA` | — | Extra Slurm options for the GPU job, e.g. `"--reservation=<name>"` or `"--constraint=h100"`. |
| `SETUP_CPUS` | 8 | Cores for the setup step. |
| `SETUP_EXTRA` | — | Extra `srun` options for the setup step, e.g. `"--partition=<name>"`. |
| `YULE_CACHE` | `~/.cache/yule-jostle` | Where Node, the image and pytest are kept. |

## 4. Watch it

```sh
squeue --me                                   # waiting (PD) or running (R)
tail -f train/runs/arnes-<jobid>.out          # the job's output
tail -f train/runs/arnes/log.jsonl            # one line per training round
```

What to look for in `log.jsonl`:
- **`"event": "iteration"` lines:** the losses (`policy` and `value` should
  fall slowly), `turns_per_game`, `reasons` (how games were won),
  `first_player_score` and the self-play speed.
- **`"event": "eval"` lines, every 10 iterations:** the score against
  two-turn alpha-beta (`minimax:2`) at 128 simulations. It should climb
  towards 90%+ within the first hours.

## 5. Stop, resume, collect the results

- **Stop:** `scancel <jobid>`.
- **Resume:** run the same command again (`bash train/hpc/arnes.sh`, or with
  the same run name). It carries on from `train/runs/<name>/latest.pt`.
  `HOURS` counts from each start, so a resumed run trains `HOURS` more. Runs
  longer than 4 days work the same way, one job after another.
- **Results** are all in `train/runs/<name>/`:
  - `latest.pt`: the most recent network, with the optimiser state for resuming;
  - `net-NNNNN.pt`: the network at each checkpoint (every 5 iterations);
  - `log.jsonl`: the training log;
  - `final-eval.txt`: the final match against alpha-beta.

  Copy them to your computer with:
  ```sh
  scp -r <username>@hpc-login.arnes.si:yule-jostle/train/runs/arnes ./arnes-run
  ```
- **Test a network** on the cluster (in a short GPU job):
  ```sh
  export APPTAINERENV_PREPEND_PATH=$HOME/.cache/yule-jostle/node/bin   # Node, for the alpha-beta players
  srun --partition=gpu --gpus=1 --cpus-per-task=4 --time=01:00:00 \
    apptainer exec --nv --pwd "$PWD/train" ~/.cache/yule-jostle/pytorch.sif \
    python -m yule.opponent --net runs/arnes/latest.pt --opponent minimax:3 --games 100 --simulations 128 --device cuda
  ```
- **Use it in the browser** (the master level and the coach): export it on
  your own computer, with the repository's Python set up as in
  `train/README.md`:
  ```sh
  cd train
  python -m yule.export --net ../arnes-run/latest.pt --out ../models/arnes.ynet --fixtures ../test/fixtures/net-golden.json
  ```

## If something goes wrong

- **The job waits for a long time** (`PD` in `squeue`): the GPU nodes are
  busy. `sinfo -p gpu` shows how many are free. A smaller `CPUS` (e.g. 16)
  can start sooner.
- **`torch ... cuda False`** at the top of the output, or a CUDA driver
  error: the image's CUDA is newer than the node's driver. The output shows
  the driver version from `nvidia-smi`. Pick an older image, e.g.
  `IMAGE=docker://pytorch/pytorch:2.1.2-cuda11.8-cudnn8-runtime`, delete
  `~/.cache/yule-jostle/pytorch.sif`, and run the command again.
- **Disk quota exceeded** while pulling the image: the home folder has a
  quota. Put the cache somewhere with more room, e.g.
  `YULE_CACHE=/path/with/space bash train/hpc/arnes.sh`. The job then binds
  that folder into the container.
- **`apptainer: command not found`** in the setup: try
  `module load apptainer`, or `singularity` in its place. Ask SLING support
  (https://www.sling.si/tehnicna-podpora) if neither exists.
- **The setup can't download anything** (a `curl` or `apptainer pull`
  network error on the compute node): that node has no internet. Don't fall
  back to the login node; ask SLING support where downloads and image builds
  should run, and pass the partition they name with
  `SETUP_EXTRA="--partition=<name>"`.
- **The setup was stopped** (time limit, Ctrl+C, a closed terminal): run the
  same command again. A half-built image is left as `*.sif.part` and is
  rebuilt from scratch.
- **The rules check fails** (pytest errors at the start): don't train. The
  Python and TypeScript rules disagree; report it with the output file.
- **A workshop reservation:** add
  `SBATCH_EXTRA="--reservation=<name>"` in front of the command.

## What has been tested, and what hasn't

- **Tested off the cluster:**
  - `arnes.sh`: the Node download and its checksum check, the setup through
    `srun` (and directly, inside an allocation), a failed image pull stopping
    before `sbatch`, and the `sbatch` options it builds. Apptainer, `srun` and
    `sbatch` were stand-ins.
  - The whole job script, with a tiny config on CPU, through a stand-in for
    `apptainer exec` that binds the folders: the rules check, the head-start
    games, pre-training, self-play and the final match.
- **Not tested yet:** a real Arnes login, whether compute nodes can reach the
  internet for the setup, the image pull, GPU access in the
  container, and the speed on an H100. The first run should be a short pilot
  (`HOURS=2`) to check them.
