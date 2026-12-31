# Chapter 27b Compose lab

Run from `~/file.transformer`. These services demonstrate networking on CPU;
`train` sleeps, `api` serves a directory, and TensorBoard starts with no events.
The `gpu` profile selects the same services until you explicitly replace the
commented image/command/reservation block. It does not enable GPU use by itself.

```bash
mkdir -p work/chapters/ch27b/compose
# Important: --project-directory code/nvidia makes ../../ the repository root.
docker compose --project-directory code/nvidia -f code/nvidia/compose/compose.yaml --env-file code/nvidia/compose/.env.example config
docker compose --project-directory code/nvidia -f code/nvidia/compose/compose.yaml --env-file code/nvidia/compose/.env.example up -d
docker compose --project-directory code/nvidia -f code/nvidia/compose/compose.yaml --env-file code/nvidia/compose/.env.example ps
docker compose --project-directory code/nvidia -f code/nvidia/compose/compose.yaml --env-file code/nvidia/compose/.env.example logs --tail 5 api
curl http://127.0.0.1:8000/
docker compose --project-directory code/nvidia -f code/nvidia/compose/compose.yaml --env-file code/nvidia/compose/.env.example exec train python -c 'import os; print(os.listdir("/workspace")[:5])'
docker compose --project-directory code/nvidia -f code/nvidia/compose/compose.yaml --env-file code/nvidia/compose/.env.example down
```

Only `python:3.12-slim` is used. Installation of TensorBoard happens inside the
container with package/cache files under `work/chapters/ch27b/compose/`; it does not modify
the shared host `.venv`. Container users default to UID/GID 1000; substitute
`id -u`/`id -g` if different. The source mount is read-only; `/runs` is writable.
To mount another folder, export an absolute
`RUNS_DIR` first (`export RUNS_DIR=$PWD/work/scratch/compose-test; mkdir -p $RUNS_DIR/compose`);
the file mounts `${RUNS_DIR:-../../work/chapters/ch27b}/compose`, and a relative value
would resolve from `code/nvidia`. The author's recorded run mounted `runs/27b/compose`. No named volumes are created. `down` removes only this project's containers and
network, retaining logs and the approved image. The startup dependency waits for
the API's HTTP health check; it does not guarantee ongoing training health.

On the laptop, use the demo mapping:

```bash
ssh -N -o ExitOnForwardFailure=yes -L 6006:127.0.0.1:8606 -L 8000:127.0.0.1:8000 spark-batch
```

For the normal TensorBoard host port, override `TENSORBOARD_PORT=6006` before
`up -d` and forward `6006:localhost:6006` instead. The supplied `spark` SSH alias
already forwards 6006 in Chapter 27; use `spark-batch` with explicit forwards to
avoid duplicate listeners. Do not use this demo directory server to serve secrets.
