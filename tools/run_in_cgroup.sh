#!/bin/sh
# Run the runner for one arm or stage, one GPU job at a time, in a memory cgroup when there is one.
#
#   tools/run_in_cgroup.sh configs/coco.toml --method repair [--stage pairing] [--resume]
#   tools/run_in_cgroup.sh configs/coco.toml --method sync --dry-run
#
# Without --stage the runner plans every stage the arm needs (pairing, training, evaluation) and
# skips the stages that are complete. The audit is a stage of the source, not of an arm:
#   tools/run_in_cgroup.sh configs/coco.toml --stage audit
# runs it once every arm of [audit] arms is evaluated (a plan that names all of them ends with it).
#
# Environment: PYTHON (default: python of the active environment), MEMORY_CGROUP (default: ccjob,
# a cgroup v2 directory under /sys/fs/cgroup; without a writable one the job runs without a
# cgroup and says so), CPU_ONLY=1 (a stage that needs no GPU, for example the flows of a pairing
# arm whose front end exists, beside a GPU job: the GPU check is skipped and the job is started
# with CUDA_VISIBLE_DEVICES empty, so that it cannot create a CUDA context), LEFTOVER_OK=1 (start
# although a process of caption_curation.stages.training_fits is alive, for a deliberate second
# job; without it the script refuses, because the fit children of an interrupted step run in
# sessions of their own and keep the GPU).
set -eu
cd "$(dirname "$0")/.."
[ "$#" -ge 1 ] || { echo "usage: $0 CONFIG [runner options]" >&2; exit 2; }
config="$1"
shift
python="${PYTHON:-python}"
group="/sys/fs/cgroup/${MEMORY_CGROUP:-ccjob}/cgroup.procs"
if [ "${LEFTOVER_OK:-0}" != "1" ]; then
    leftover="$(pgrep -f 'caption_curation\.stages\.training_fits' | tr '\n' ' ' || true)"
    if [ -n "$leftover" ]; then
        echo "fit processes alive (pids: $leftover)" >&2
        echo "leftover fit processes of an earlier step: wait for them or end them by pid," \
            "then start again" >&2
        exit 1
    fi
fi
if [ "${CPU_ONLY:-0}" = "1" ]; then
    export CUDA_VISIBLE_DEVICES=
elif command -v nvidia-smi >/dev/null 2>&1; then
    used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n1)"
    if [ "${used:-0}" -gt 1024 ]; then
        echo "the GPU holds more than 1 GiB: one GPU job at a time" >&2
        exit 1
    fi
fi
if [ -w "$group" ]; then
    echo $$ > "$group"
else
    echo "no writable memory cgroup at $group: running without one" >&2
fi
exec env PYTHONPATH=src "$python" -m caption_curation.run --config "$config" "$@"
