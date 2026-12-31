#!/bin/bash
# Read-only TSV audit. Contract and limits are in README.md.
# Deliberately use explicit status checks, not automatic errexit propagation.
export LC_ALL=C

usage() {
    printf '%s\n' \
        'Usage: record_audit.sh [--] FILE' \
        '       record_audit.sh --help' \
        'Use - as FILE to read standard input.' \
        'Input: exact id<TAB>status<TAB>bytes header; 1..10000 records.' \
        'ID: 1..32 ASCII letters/digits/underscore/dot/hyphen; starts alphanumeric.' \
        'Status: ok or fail. Bytes: 1..9 ASCII decimal digits, including leading zeros.' \
        'Limits: 47 bytes per record; 480016 input bytes. NUL and CR are rejected.' \
        'Output after full validation: records=, ok=, fail=, bytes= on four lines.' \
        'Exit: 0 success/help; 64 usage; 65 malformed input; 74 I/O/runtime failure.'
}

diagnostic() {
    printf 'record_audit: %s\n' "$1" >&2
}

parse_records() {
    local chunk='' pending='' line='' rest='' identifier='' state='' digits=''
    local read_status=0 eof=0 total_input=0 line_number=0 records=0 ok=0 failed=0 total_bytes=0 number=0
    local chunk_limit=4096 input_limit=480016 record_limit=10000 line_limit=47

    while :; do
        chunk=''
        # With delimiter NUL, read does NOT silently discard NUL bytes.
        # -n stops after this many bytes in LC_ALL=C, or at a NUL delimiter.
        if IFS= read -r -d '' -n "$chunk_limit" chunk; then
            if ((${#chunk} < chunk_limit)); then
                diagnostic 'NUL byte is not permitted'
                return 65
            fi
            eof=0
        else
            read_status=$?
            if ((read_status != 1)); then
                diagnostic 'parser input read failed'
                return 74
            fi
            # read status 1 can mean EOF or a read error. The outer GNU cat
            # stage must also succeed before any summary is published.
            eof=1
        fi
        total_input=$((total_input + ${#chunk}))
        if ((total_input > input_limit)); then
            diagnostic 'input exceeds 480016 bytes'
            return 65
        fi
        pending+=$chunk
        # At EOF, route an unterminated final record through the same parser.
        if ((eof)) && [[ -n $pending && $pending != *$'\n' ]]; then
            pending+=$'\n'
        fi
        while [[ $pending == *$'\n'* ]]; do
            line=${pending%%$'\n'*}
            pending=${pending#*$'\n'}
            line_number=$((line_number + 1))
            if ((line_number == 1)); then
                if [[ $line != $'id\tstatus\tbytes' ]]; then
                    diagnostic 'line 1 must be the exact TSV header'
                    return 65
                fi
                continue
            fi
            if ((${#line} > line_limit)); then
                diagnostic "line $line_number exceeds 47 bytes"
                return 65
            fi
            if [[ $line == *$'\r'* ]]; then
                diagnostic "line $line_number contains CR; CRLF is not accepted"
                return 65
            fi
            if [[ $line != *$'\t'* ]]; then
                diagnostic "line $line_number must contain exactly three TSV fields"
                return 65
            fi
            identifier=${line%%$'\t'*}
            rest=${line#*$'\t'}
            if [[ $rest != *$'\t'* ]]; then
                diagnostic "line $line_number must contain exactly three TSV fields"
                return 65
            fi
            state=${rest%%$'\t'*}
            digits=${rest#*$'\t'}
            if [[ $digits == *$'\t'* ]]; then
                diagnostic "line $line_number has extra TSV fields"
                return 65
            fi
            if [[ ! $identifier =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,31}$ ]]; then
                diagnostic "line $line_number has an invalid identifier"
                return 65
            fi
            if [[ $state != ok && $state != fail ]]; then
                diagnostic "line $line_number has an invalid status"
                return 65
            fi
            if [[ ! $digits =~ ^[0-9]{1,9}$ ]]; then
                diagnostic "line $line_number has invalid decimal byte text"
                return 65
            fi
            # All arithmetic involving input is after the lexical/length gate.
            number=$((10#$digits))
            records=$((records + 1))
            if ((records > record_limit)); then
                diagnostic 'input exceeds 10000 records'
                return 65
            fi
            total_bytes=$((total_bytes + number))
            if [[ $state == ok ]]; then
                ok=$((ok + 1))
            else
                failed=$((failed + 1))
            fi
        done
        if ((${#pending} > line_limit)); then
            diagnostic 'unterminated record exceeds 47 bytes'
            return 65
        fi
        if ((eof)); then
            break
        fi
    done
    if ((line_number == 0)); then
        diagnostic 'input is empty; header and records are required'
        return 65
    fi
    if ((records == 0)); then
        diagnostic 'at least one record is required'
        return 65
    fi
    printf 'records=%s\nok=%s\nfail=%s\nbytes=%s\n' "$records" "$ok" "$failed" "$total_bytes"
}

collect_checked() {
    local -a observed
    # cat's status distinguishes a source read failure from clean EOF. Its
    # stdout carries bytes only, and parser output stays in command substitution.
    /bin/cat <&"$1" | parse_records
    observed=("${PIPESTATUS[@]}")
    if ((observed[1] != 0)); then
        # Parser failure wins if both stages fail: early rejection can make
        # the producer receive SIGPIPE. Neither outcome publishes a summary.
        return "${observed[1]}"
    fi
    if ((observed[0] != 0)); then
        diagnostic 'input producer did not finish successfully'
        return 74
    fi
    return 0
}

main() {
    local source='' input_fd summary='' status=0
    if (($# == 1)) && [[ $1 == --help ]]; then
        if usage; then
            return 0
        fi
        diagnostic 'cannot write help'
        return 74
    fi
    if (($# > 0)) && [[ $1 == -- ]]; then
        shift
    elif (($# > 0)) && [[ $1 == -* && $1 != - ]]; then
        diagnostic 'unknown option; use -- before a filename beginning with -'
        return 64
    fi
    if (($# != 1)); then
        diagnostic 'exactly one FILE argument is required; see --help'
        return 64
    fi
    source=$1
    # Compare as strings: a wrapping arithmetic implementation must not pass
    # merely because both sides of an arithmetic equality wrap identically.
    if [[ $((999999999 * 10000)) != 9999999990000 ]]; then
        diagnostic 'Bash arithmetic cannot represent the maximum declared total'
        return 74
    fi
    if [[ $source == - ]]; then
        if ! { exec {input_fd}<&0; } 2>/dev/null; then
            diagnostic 'cannot open standard input'
            return 74
        fi
    else
        if [[ ! -f $source ]]; then
            diagnostic 'FILE must resolve to a regular file'
            return 74
        fi
        if ! { exec {input_fd}< "$source"; } 2>/dev/null; then
            diagnostic 'cannot open input file'
            return 74
        fi
    fi
    if summary=$(collect_checked "$input_fd"); then
        status=0
    else
        status=$?
    fi
    if ! exec {input_fd}<&-; then
        diagnostic 'cannot close input descriptor'
        return 74
    fi
    if ((status != 0)); then
        return "$status"
    fi
    if ! printf '%s\n' "$summary"; then
        diagnostic 'cannot write summary'
        return 74
    fi
}

main "$@"
