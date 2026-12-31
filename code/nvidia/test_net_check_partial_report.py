"""Exercise network-report failures without opening sockets or querying real networks."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest

SCRIPT = Path(__file__).with_name("net_check.sh")
HEADINGS = ("NETWORK CHECK", "INTERFACES", "ROUTES", "DNS", "LISTENING PORTS", "REACHABILITY")


@pytest.fixture
def report_tools(tmp_path):
    binary = tmp_path / "bin"
    binary.mkdir()
    calls = tmp_path / "calls.txt"
    # A closed PATH makes every diagnostic an explicit test double.
    for name in ("bash", "awk", "hostname", "id"):
        (binary / name).symlink_to(shutil.which(name))

    def tool(name, body):
        path = binary / name
        path.write_text('#!/bin/bash\nprintf "%s %s\\n" "' + name + '" "$*" >> "$NET_CHECK_CALLS"\n' + body)
        path.chmod(0o755)

    tool("timeout", '''if [[ "${1-}" == --kill-after=1 ]]; then shift; fi
if [[ "${2-}" == "${NET_CHECK_TIMEOUT_COMMAND-}" ]]; then exit 124; fi
shift
exec "$@"
''')
    tool("ip", '''if [[ "${NET_CHECK_IP_FAIL-0}" != 0 ]]; then
    printf 'mock ip: permission denied\\n' >&2; exit "$NET_CHECK_IP_FAIL"
fi
printf 'mock ip details: %s\\n' "$*"
''')
    tool("ss", '''if [[ "${NET_CHECK_SS_FAIL-0}" != 0 ]]; then
    printf 'mock ss: permission denied\\n' >&2; exit "$NET_CHECK_SS_FAIL"
fi
for ((i=0; i<10000; i++)); do printf 'LISTENER %s\\n' "$i"; done
''')
    tool("getent", '''if [[ "${NET_CHECK_DNS_FAIL-0}" != 0 ]]; then exit "$NET_CHECK_DNS_FAIL"; fi
for ((i=0; i<10000; i++)); do printf '192.0.2.%s STREAM example.invalid\\n' "$((i % 3 + 1))"; done
''')
    tool("nc", 'exit "${NET_CHECK_NC_FAIL-0}"\n')
    env = {**os.environ, "PATH": str(binary), "NET_CHECK_CALLS": str(calls)}

    def run(*args, **overrides):
        return subprocess.run([str(SCRIPT), *args], env={**env, **overrides},
                              text=True, capture_output=True, timeout=10)

    return binary, calls, run


@pytest.mark.parametrize("bad", ["bad", "127.0.0.1:0", "127.0.0.1:65536", "host:", ":80", "host:no",
                                 # A host nc would read as an option, whitespace, malformed brackets.
                                 "-h:80", "--help:80", "-:1", "[-h]:80", "a b:80", "a\tb:80", "a\nb:80",
                                 "[::1]x:80", "x[::1]:80", "[::1:80", "::1]:80", "[]:80", "[[::1]]:80"])
def test_invalid_targets_rejected_before_any_diagnostics_or_probes(report_tools, bad):
    _, calls, run = report_tools
    result = run("127.0.0.1:80", bad, NET_CHECK_IP_FAIL="1")
    assert result.returncode == 2
    assert "invalid HOST:PORT" in result.stderr
    assert result.stdout == ""
    assert not calls.exists(), "Invalid input must not trigger even an earlier valid target"


@pytest.mark.parametrize("tool_name,setting,marker", [
    ("ip", "NET_CHECK_IP_FAIL", "Interface details unavailable"),
    ("ss", "NET_CHECK_SS_FAIL", "Listening-port details unavailable"),
    ("getent", "NET_CHECK_DNS_FAIL", "resolution unavailable"),
])
def test_failed_section_preserves_later_sections_and_diagnostics(report_tools, tool_name, setting, marker):
    _, calls, run = report_tools
    result = run(**{setting: "1"})
    assert result.returncode == 0
    assert all(heading in result.stdout for heading in HEADINGS)
    assert marker in result.stdout
    assert "Supply HOST:PORT" in result.stdout
    if tool_name != "getent":
        assert f"mock {tool_name}: permission denied" in result.stderr
    if tool_name == "ip":
        assert "Route details unavailable" in result.stdout
    assert "getent ahostsv4 example.com" in calls.read_text()
    assert "ss -ltn" in calls.read_text()


@pytest.mark.parametrize("tool_name,marker", [("ip", "Interface details unavailable"),
                                           ("ss", "Listening-port details unavailable"),
                                           ("getent", "resolution unavailable")])
def test_missing_diagnostic_binary_still_produces_complete_report(report_tools, tool_name, marker):
    binary, _, run = report_tools
    (binary / tool_name).unlink()
    result = run()
    assert result.returncode == 0
    assert all(heading in result.stdout for heading in HEADINGS)
    assert marker in result.stdout


@pytest.mark.parametrize("tool_name,marker", [("ip", "Route details unavailable"),
                                           ("ss", "Listening-port details unavailable"),
                                           ("getent", "resolution unavailable")])
def test_diagnostic_timeouts_are_bounded_and_do_not_abort_report(report_tools, tool_name, marker):
    _, calls, run = report_tools
    result = run(NET_CHECK_TIMEOUT_COMMAND=tool_name)
    assert result.returncode == 0
    assert all(heading in result.stdout for heading in HEADINGS)
    assert marker in result.stdout
    text = calls.read_text()
    for command in ("ip -br addr", "ip -4 route", "getent ahostsv4 example.com", "ss -ltn"):
        assert f"timeout --kill-after=1 5 {command}" in text


def test_healthy_large_streams_keep_display_limits_without_sigpipe(report_tools):
    _, _, run = report_tools
    result = run()
    assert result.returncode == 0
    assert result.stderr == ""
    assert "unavailable" not in result.stdout
    listeners = [line for line in result.stdout.splitlines() if line.startswith("LISTENER ")]
    assert listeners == [f"LISTENER {i}" for i in range(13)]
    dns = result.stdout.split("\nDNS\n", 1)[1].split("\nLISTENING PORTS", 1)[0]
    assert dns.splitlines() == ["192.0.2.1", "192.0.2.2"]


@pytest.mark.parametrize("target,host,port", [("127.0.0.1:1", "127.0.0.1", "1"),
                                          ("example.invalid:65535", "example.invalid", "65535"),
                                          ("[::1]:8888", "::1", "8888")])
def test_valid_targets_preserve_tcp_probe_contract(report_tools, target, host, port):
    _, calls, run = report_tools
    result = run(target)
    assert result.returncode == 0
    assert f"{target}: TCP reachable" in result.stdout
    # "--" ends nc option parsing, so the host can never be read as an option.
    assert f"timeout --kill-after=1 4 nc -z -w 3 -- {host} {port}" in calls.read_text()


def test_unavailable_probe_is_reported_without_claiming_reachability(report_tools):
    binary, calls, run = report_tools
    result = run("example.invalid:80", NET_CHECK_NC_FAIL="1")
    assert result.returncode == 0
    assert "TCP unavailable" in result.stdout
    assert "TCP reachable" not in result.stdout
    (binary / "nc").unlink()
    calls.unlink()
    result = run("example.invalid:80")
    assert result.returncode == 0
    assert "nc unavailable; no probe attempted" in result.stdout
    assert "nc -z" not in calls.read_text()


def test_term_ignoring_query_is_killed_without_losing_later_sections(report_tools, tmp_path):
    import signal
    import sys
    binary, calls, _ = report_tools
    marker = tmp_path / 'query.pid'
    (binary / 'timeout').unlink()
    (binary / 'timeout').symlink_to(shutil.which('timeout'))
    query = binary / 'getent'
    query.write_text(
        f'#!{sys.executable}\nimport os, signal, time\n'
        'signal.signal(signal.SIGTERM, signal.SIG_IGN)\n'
        f'with open({str(marker)!r}, "w") as f: f.write(str(os.getpid()))\n'
        'time.sleep(60)\n'
    )
    query.chmod(0o755)
    process = subprocess.Popen(
        [str(SCRIPT)], env={**os.environ, 'PATH': str(binary), 'NET_CHECK_CALLS': str(calls)},
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=12)
    except subprocess.TimeoutExpired:
        # This stub has no descendants; release inherited pipes even if the shell exits.
        if marker.exists():
            try:
                os.kill(int(marker.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass
        if process.poll() is None:
            process.kill()
        process.communicate(timeout=3)
        raise
    assert marker.exists(), 'the real stalled query must have started'
    assert process.returncode == 0, stderr
    assert all(heading in stdout for heading in HEADINGS)
    assert 'resolution unavailable' in stdout
    assert 'Supply HOST:PORT' in stdout


def stub(binary, name, body):
    path = binary / name
    path.write_text('#!/bin/bash\nprintf "%s %s\\n" "' + name + '" "$*" >> "$NET_CHECK_CALLS"\n' + body)
    path.chmod(0o755)


def section(stdout, heading, following):
    return stdout.split(f"\n{heading}", 1)[1].split(f"\n{following}", 1)[0]


def test_missing_timeout_reports_that_nothing_was_probed(report_tools):
    binary, calls, run = report_tools
    (binary / "timeout").unlink()
    result = run("example.invalid:80")
    assert result.returncode == 0
    assert all(heading in result.stdout for heading in HEADINGS)
    assert result.stdout.count("Not run: timeout (coreutils) is not installed") == 4
    assert "example.invalid:80: timeout unavailable; no probe attempted" in result.stdout
    # No claim about a target or a tool that was never queried.
    assert "TCP unavailable" not in result.stdout
    assert "TCP reachable" not in result.stdout
    assert "failed, timed out, or is not installed" not in result.stdout
    assert "resolution unavailable" not in result.stdout
    assert "command not found" not in result.stderr
    assert not calls.exists(), "without the bounding tool no diagnostic and no probe may run"


def test_empty_dns_answer_prints_one_line(report_tools):
    binary, _, run = report_tools
    stub(binary, "getent", "exit 0\n")
    result = run()
    assert result.returncode == 0
    dns = section(result.stdout, "DNS\n", "LISTENING PORTS")
    assert dns.splitlines() == ["example.com: resolver returned no IPv4 address"]


@pytest.mark.parametrize("tool_name,body,heading,following,rows,partial,unavailable", [
    ("ss", "printf 'ROW 1\\nROW 2\\n'; exit 1\n", "LISTENING PORTS (first 12 rows)\n", "REACHABILITY",
     ["ROW 1", "ROW 2"], "Partial listening-port list (ss then failed or timed out).",
     "Listening-port details unavailable"),
    ("getent", "printf '192.0.2.7 STREAM x\\n'; exit 2\n", "DNS\n", "LISTENING PORTS",
     ["192.0.2.7"], "example.com: partial answer (getent then failed or timed out)",
     "resolution unavailable"),
    ("ip", "printf 'lo UNKNOWN\\n'; exit 1\n", "INTERFACES\n", "ROUTES",
     ["lo UNKNOWN"], "Partial interface list (ip then failed or timed out).",
     "Interface details unavailable"),
])
def test_rows_followed_by_failure_are_labelled_partial(report_tools, tool_name, body, heading, following,
                                                       rows, partial, unavailable):
    binary, _, run = report_tools
    stub(binary, tool_name, body)
    result = run()
    assert result.returncode == 0
    assert all(h in result.stdout for h in HEADINGS)
    assert section(result.stdout, heading, following).splitlines() == [*rows, partial]
    assert unavailable not in result.stdout


@pytest.mark.parametrize("missing", ["hostname", "id"])
def test_missing_identity_tool_does_not_leave_an_empty_header(report_tools, missing):
    import re
    binary, _, run = report_tools
    (binary / missing).unlink()
    result = run(HOSTNAME="", USER="")
    assert result.returncode == 0
    assert re.fullmatch(r"NETWORK CHECK — \S+ \(\S+\)", result.stdout.splitlines()[0])
    assert "command not found" not in result.stderr
    assert all(heading in result.stdout for heading in HEADINGS)
