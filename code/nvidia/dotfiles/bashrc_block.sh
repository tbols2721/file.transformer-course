# Source in an interactive shell. The installer embeds only SAFE-BEGIN/END by
# default; --full is an explicit choice for the additional interactive settings.
# SAFE-BEGIN
# PATH is searched left to right. Avoid duplicate entries on repeated sourcing.
for spark_path in "$HOME/.local/bin" /snap/bin /usr/local/cuda/bin; do
    case ":$PATH:" in *":$spark_path:"*) ;; *) PATH="$spark_path:$PATH" ;; esac
done
export PATH
if [[ -d /usr/local/cuda ]]; then export CUDA_HOME=/usr/local/cuda; fi
unset spark_path
alias ll='ls -alF'
alias gpu='nvidia-smi --query-gpu=name,temperature.gpu,power.draw,clocks.sm,utilization.gpu --format=csv'
alias gpuw='watch -n 2 nvidia-smi'
alias venv='source .venv/bin/activate'
alias tl='tmux ls'
# Loopback plus the default token. Reach through an SSH local forward.
alias jl='jupyter lab --no-browser --ip=127.0.0.1 --port=8888 --ServerApp.port_retries=0'
mkcd() { [[ $# == 1 ]] || return 2; mkdir -p -- "$1" && cd -- "$1"; }
runlog() (
    set -o pipefail
    local name=${1:?Usage: runlog NAME COMMAND [ARG ...]}; shift
    [[ "$name" =~ ^[a-zA-Z0-9_-]+$ && $# -gt 0 ]] || exit 2
    local out="${SPARK_PROJECT:-$HOME/file.transformer}/runs/$name"
    mkdir -p -- "$out"
    printf '%q ' "$@" >> "$out/command.txt"; printf '\n' >> "$out/command.txt"
    "$@" 2>&1 | tee -a "$out/stdout.log"
)
gpulock() {
    [[ $# -gt 0 ]] || { echo 'Usage: gpulock COMMAND [ARG ...]' >&2; return 2; }
    flock "${SPARK_PROJECT:-$HOME/file.transformer}/.gpu.lock" timeout 600 "$@"
}
# Explicit opt-in; sourcing .envrc executes code with your permissions.
projectenv() {
    [[ -f .envrc && ! -L .envrc ]] || { echo 'No regular .envrc here' >&2; return 1; }
    printf 'Sourcing trusted project file: %s/.envrc\n' "$PWD"
    source ./.envrc
}
# SAFE-END

# Keep more commands, append rather than overwrite, suppress common duplicates.
HISTSIZE=20000
HISTFILESIZE=100000
HISTCONTROL=ignoreboth:erasedups
shopt -s histappend
# History is convenience, not a credential protection mechanism.
spark_git_branch() { git symbolic-ref --short HEAD 2>/dev/null || true; }
# Single quotes defer expansion until Bash draws each prompt. Host + venv + git.
PS1='\u@\h ${VIRTUAL_ENV:+($(basename "$VIRTUAL_ENV")) }\w $(spark_git_branch)\$ '
# Optional vi-style command editing; use set -o emacs to switch back.
# set -o vi
# Ubuntu bash-completion may already provide git/docker completion.
if ! declare -F _init_completion >/dev/null && [[ -r /usr/share/bash-completion/bash_completion ]]; then
    source /usr/share/bash-completion/bash_completion
fi
for spark_completion in "${SPARK_PROJECT:-$HOME/file.transformer}"/work/chapters/ch28b/completion/*.bash; do
    [[ ! -r "$spark_completion" ]] || source "$spark_completion"
done
unset spark_completion
# Ubuntu normally sources ~/.bash_aliases itself. Keep personal aliases there.
