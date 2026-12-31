#!/bin/bash
# Trusted Bash 5.2 / GNU utility lab; see README.md for assumptions and limits.
export LC_ALL=C
umask 077

usage() {
    printf '%s\n' 'usage: inventory.sh --work-dir DIR -- ROOT' \
        'Write sorted NUL-framed path/size/device/inode observations to stdout.' \
        'DIR must be an existing trusted directory outside ROOT.'
}
fail() { printf 'inventory: %s\n' "$2" >&2; exit "$1"; }
if (( $# == 1 )) && [[ $1 == --help ]]; then usage; exit; fi
if (( $# != 4 )) || [[ $1 != --work-dir || $3 != -- || ! $2 || ! $4 ]]; then
    usage >&2; exit 64
fi

# The sentinel prevents command substitution from deleting pathname newlines.
# realpath writes exactly one additional newline, removed separately afterward.
resolve() {
    local captured
    captured=$(/usr/bin/realpath -e -- "$1" 2>/dev/null && printf '.') || return
    captured=${captured%.}
    REPLY=${captured%$'\n'}
}
resolve "$2" || fail 74 'cannot resolve work directory'
work_parent=$REPLY
resolve "$4" || fail 74 'cannot resolve root'
root=$REPLY
[[ -d $work_parent && -d $root ]] || fail 64 'root and work directory must be directories'
# Quoted pattern prefix is literal even when the root contains glob characters.
if [[ $root == / || $work_parent == "$root" || $work_parent == "$root/"* ]]; then
    fail 64 'work directory must be outside root'
fi

temporary=$(/usr/bin/mktemp -d -- "$work_parent/inventory.XXXXXXXX" 2>/dev/null) ||
    fail 74 'cannot create staging directory'
cleanup() {
    local rc=$?
    trap - EXIT
    if ! /usr/bin/rm -rf -- "$temporary"; then
        printf 'inventory: staging cleanup failed\n' >&2
        if (( rc == 0 )); then rc=74; fi
    fi
    exit "$rc"
}
trap cleanup EXIT

# No source file is opened for contents. -P applies to encountered links;
# realpath above intentionally resolved the caller-supplied root first.
/usr/bin/find -P "$root" -type f -printf '%P\0' 2> "$temporary/find.err" |
    /usr/bin/sort -T "$temporary" -z > "$temporary/paths" 2> "$temporary/sort.err"
stages=("${PIPESTATUS[@]}")
if (( stages[0] != 0 || stages[1] != 0 )); then
    printf 'inventory: traversal failed find=%s sort=%s\n' "${stages[@]}" >&2
    exit 74
fi

# These are acceptance bounds, not limits on find/sort allocation or runtime.
size=$(/usr/bin/stat -c '%s' -- "$temporary/paths" 2>/dev/null) ||
    fail 74 'cannot inspect staged paths'
[[ $size =~ ^[0-9]{1,18}$ ]] || fail 65 'invalid staged size'
(( 10#$size <= 16777216 )) || fail 65 'staged paths exceed 16 MiB'
count=0
path=''
while IFS= read -r -d '' path; do
    (( count += 1 ))
    (( count <= 10000 && ${#path} <= 4095 )) || fail 65 'record limit exceeded'
    [[ -n $path ]] || fail 65 'empty pathname record'
done < "$temporary/paths"
validation_status=$?
(( validation_status == 0 )) || fail 74 'path staging I/O failed'
[[ -z $path ]] || fail 65 'unterminated pathname record'

while IFS= read -r -d '' path; do
    # No stat output contains source-controlled text. The final-component link
    # policy is stat's default no-dereference; ancestors can still be replaced.
    metadata=$(/usr/bin/stat --printf '%s:%d:%i:%f' -- "$root/$path" 2>/dev/null) ||
        fail 74 'metadata lookup failed'
    if [[ ! $metadata =~ ^(0|[1-9][0-9]{0,19}):(0|[1-9][0-9]{0,19}):(0|[1-9][0-9]{0,19}):([0-9a-f]{1,8})$ ]]; then
        fail 65 'invalid metadata record'
    fi
    observed_size=${BASH_REMATCH[1]}
    device=${BASH_REMATCH[2]}
    inode=${BASH_REMATCH[3]}
    mode=${BASH_REMATCH[4]}
    (( (16#$mode & 0170000) == 0100000 )) || fail 74 'entry is no longer regular'
    printf '%s\0%s\0%s\0%s\0' "$path" "$observed_size" "$device" "$inode" ||
        fail 74 'cannot write candidate'
done < "$temporary/paths" > "$temporary/report"
loop_status=$?
(( loop_status == 0 )) || fail 74 'candidate I/O failed'
[[ -z $path ]] || fail 65 'unterminated pathname record'

# A final stream write can fail after a prefix. Callers must check this status.
/usr/bin/cat -- "$temporary/report" || fail 74 'report delivery failed'
