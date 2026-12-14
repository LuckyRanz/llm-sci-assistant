#!/usr/bin/env bash
# Resume the migrated SciGraph experiment on its assigned GPU.

run_stage4_autodl() (
    project=$1
    py=$2
    base=$3
    system_py=${4:-/root/miniconda3/bin/python}
    cd -- "$project" || exit 1
    mkdir -p runs/stage4 || exit 1
    exec 9>>runs/stage4-resume.lock || exit 1
    flock -n 9 || { echo '已有续跑任务在等待或训练。'; exit 75; }
    if ! flock -n runs/stage4/pipeline.lock true; then
        echo '训练入口已被另一个任务占用。'
        exit 75
    fi
    if [[ ! -x "$system_py" || ! -f scripts/resume_stage4.py || ! -f scripts/select_stage4_env.py ]]; then
        echo '请检查基础解释器和续跑补丁。' >&2
        exit 1
    fi
    export HF_HOME="${HF_HOME:-/root/autodl-tmp/hf-cache}" HF_HUB_OFFLINE=1
    printf '%s 正在检查续跑环境。\n' "$(date -Is)"
    "$system_py" -u scripts/select_stage4_env.py && "$py" -u scripts/resume_stage4.py --base "$base" </dev/null
    rc=$?
    result=failed
    if (( rc == 0 )); then
        if [[ -s runs/stage4/eval/comparison.json && -s runs/stage4/eval/agentbench_comparison.json ]]; then
            archive="$(dirname "$project")/scigraph-stage4-results.zip"
            "$py" scripts/verify_stage4_results.py export --base "$base" --out "$archive"
            rc=$?
            if (( rc == 0 )) && [[ -s "$archive" ]]; then
                result=results_verified
                printf '训练和评测结果已核验，文件位于 %s\n' "$archive"
            else
                result=verification_failed
                if (( rc == 0 )); then rc=1; fi
            fi
        else
            result=missing_reports
            rc=1
        fi
    fi
    printf '%s\texit=%d\tresult=%s\t实例保持开机\n' "$(date -Is)" "$rc" "$result" | tee -a runs/stage4-resume.status
    exit "$rc"
)

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    actual_host=$(hostname -s)
    if [[ ${1:-} != autodl-container-382140b255-f310ae46 || $actual_host != "$1" ]]; then
        echo '请在西北 B 区 132 机的 JupyterLab 终端启动。' >&2
        exit 64
    fi
    run_stage4_autodl /root/autodl-tmp/scigraph-stage4 /root/scigraph-venv/bin/python \
        /root/autodl-tmp/models/Qwen2.5-7B-Instruct
fi
