"""Archived telemetry must reproduce independently of the analysis host clock."""
import os
from pathlib import Path
import subprocess
import sys

import pytest

HERE = Path(__file__).parent
ROOT = HERE.parents[1]


@pytest.mark.parametrize('host_timezone', ['UTC', 'Asia/Tokyo', 'America/Los_Angeles'])
def test_archive_summary_is_independent_of_host_timezone(host_timezone):
    script = (
        'import json,summarize; '
        'print(json.dumps(summarize.summarize(summarize.parse_args('
        '["--labels","dspark-followup,none-01,dspark-01"])),indent=2))'
    )
    result = subprocess.run(
        [sys.executable, '-c', script], cwd=HERE,
        env={**os.environ, 'TZ': host_timezone}, text=True, capture_output=True,
        check=True, timeout=30,
    )
    assert result.stdout == (ROOT / 'runs/57/summary.json').read_text()


def test_custom_power_timezone_selects_actual_window(tmp_path):
    import summarize
    path = tmp_path / 'power.csv'
    path.write_text('timestamp, power.draw [W]\n2026/10/06 21:45:25.000, 12.5 W\n')
    timezone = summarize.parse_args(['--power-timezone', 'UTC']).power_timezone
    assert summarize.power(path, 1791323124, 1791323126, False, timezone) == [12.5]


@pytest.mark.parametrize('name', [
    'Not/A_Timezone', '/etc/localtime', '../UTC',
    # Names that follow the analysis machine or are not Area/Location keys.
    'localtime', 'posixrules', 'Factory', 'EST', 'CST6CDT', 'GMT', 'posix/UTC', 'right/UTC',
    # Directories of the zone database: the lookup raises OSError, not ZoneInfoNotFoundError.
    'America', 'Etc', 'America/Argentina', 'America/', '', 'america/chicago'])
def test_unknown_power_timezone_is_rejected(name):
    import summarize
    with pytest.raises(SystemExit) as error:
        summarize.parse_args(['--power-timezone', name])
    assert error.value.code == 2


@pytest.mark.parametrize('name', ['UTC', 'America/Chicago', 'Etc/GMT+6', 'America/Argentina/Buenos_Aires'])
def test_area_location_keys_are_accepted(name):
    import summarize
    assert summarize.parse_args(['--power-timezone', name]).power_timezone.key == name


def run_script(*args):
    return subprocess.run([sys.executable, str(HERE / 'summarize.py'), *args], text=True,
                          capture_output=True, timeout=30, env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})


def test_help_states_the_timezone_rule_and_the_repeated_hour():
    text = ' '.join(run_script('--help').stdout.split())
    assert 'UTC or an Area/Location key' in text
    assert 'localtime' in text and 'rejected' in text
    assert 'first occurrence' in text


@pytest.mark.parametrize('labels', ['none-01,dspark-01', 'dspark-01', 'none-01', 'dspark-followup',
                                    'dspark-followup,none-01,dspark-01'])
def test_window_without_samples_stops_and_names_the_timezone(labels, tmp_path):
    """A wrong zone must never give a silent `samples: 0` or a raw StatisticsError."""
    out = tmp_path / 'summary.json'
    result = run_script('--labels', labels, '--power-timezone', 'Asia/Tokyo', '--out', str(out))
    assert result.returncode == 1
    assert 'No power sample' in result.stderr
    assert '--power-timezone Asia/Tokyo' in result.stderr
    assert 'Traceback' not in result.stderr and 'StatisticsError' not in result.stderr
    assert result.stdout == '' and not out.exists()


def test_default_zone_reproduces_the_archive_as_a_command(tmp_path):
    out = tmp_path / 'summary.json'
    result = run_script('--labels', 'dspark-followup,none-01,dspark-01', '--out', str(out))
    assert result.returncode == 0, result.stderr
    assert out.read_bytes() == (ROOT / 'runs/57/summary.json').read_bytes()


@pytest.mark.parametrize('tolerant', [True, False])
def test_power_reports_why_the_window_is_empty(tmp_path, tolerant):
    import summarize
    zone = summarize.parse_args(['--power-timezone', 'UTC']).power_timezone
    path = tmp_path / 'power.csv'
    path.write_text('timestamp, power.draw [W]\n2026/10/06 21:45:25.000, 12.5 W\n')
    with pytest.raises(SystemExit) as error:
        summarize.power(path, 1791323124 + 3600, 1791323126 + 3600, tolerant, zone)
    message = str(error.value)
    assert '--power-timezone UTC' in message
    assert 'the file covers 2026/10/06 21:45:25 to 2026/10/06 21:45:25' in message
    assert '2026/10/06 22:45:24 to 2026/10/06 22:45:26' in message
    path.write_text('timestamp, power.draw [W]\n')
    with pytest.raises(SystemExit, match='no rows'):
        summarize.power(path, 0, 1, tolerant, zone)


def test_unreadable_values_inside_the_window_are_not_a_silent_zero(tmp_path):
    import summarize
    zone = summarize.parse_args(['--power-timezone', 'UTC']).power_timezone
    path = tmp_path / 'power.csv'
    path.write_text('timestamp, power.draw [W]\n2026/10/06 21:45:25.000, [N/A]\n')
    with pytest.raises(SystemExit, match='1 rows are inside the window but none holds a numeric'):
        summarize.power(path, 1791323124, 1791323126, True, zone)
