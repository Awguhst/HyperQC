"""The machine-state rules of the benchmark tooling (benchmarks/), without running a case."""
from __future__ import annotations

import json
import os
import sys
import time

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "benchmarks"))

import machine_state  # noqa: E402
import report  # noqa: E402
import run_suite  # noqa: E402


def _samples(ends, percent=3.0, interval=30.0, busiest=""):
    return [(float(e), interval, percent, busiest) for e in ends]


def test_host_load_file_is_parsed(tmp_path):
    path = tmp_path / "host.txt"
    path.write_text("# host_load.ps1 started\n"
                    "1000 30 2.50 code:12.0,dwm:4.1\n"
                    "not a sample\n"
                    "1030 30 12.00 msmpeng:80.0,chrome:15.2\n"
                    "1060 30\n", encoding="ascii")
    got = machine_state.read_host_load(str(path))
    assert [s[:3] for s in got] == [(1000.0, 30.0, 2.5), (1030.0, 30.0, 12.0)]
    assert got[1][3] == "msmpeng:80.0,chrome:15.2"
    assert machine_state.read_host_load(str(tmp_path / "missing.txt")) == []


def test_samples_that_overlap_a_case():
    samples = _samples(range(1000, 1180, 30))      # intervals (970, 1000], (1000, 1030], ...
    got = machine_state.host_load_during(samples, 1010.0, 1065.0)
    assert [s[0] for s in got] == [1030.0, 1060.0, 1090.0]


def test_quiet_host_needs_recent_samples_below_the_limit():
    now = 1215.0
    quiet = _samples(range(1000, 1211, 30))
    assert machine_state.host_quiet(quiet, now, 8.0, 180.0) == (True, "")
    ok, why = machine_state.host_quiet(quiet, now + 600, 8.0, 180.0)
    assert not ok and "old" in why                  # the monitor stopped
    ok, why = machine_state.host_quiet(quiet[-2:], now, 8.0, 180.0)
    assert not ok and "fewer" in why                # it has only just started
    loud = quiet[:-3] + _samples([1150], 17.4, busiest="chrome:71.0") + quiet[-2:]
    ok, why = machine_state.host_quiet(loud, now, 8.0, 180.0)
    assert not ok and "17.4 %" in why and "chrome" in why
    ok, why = machine_state.host_quiet([], now, 8.0, 180.0)
    assert not ok and "host_load.ps1" in why
    assert machine_state.host_quiet(loud, now, 8.0, 0.0) == (True, "")   # start at once
    assert not machine_state.host_quiet(loud, now + 600, 8.0, 0.0)[0]


def test_waiting_for_a_quiet_host(tmp_path):
    path = tmp_path / "host.txt"
    now = time.time()
    lines = [f"{now - 30 * k:.0f} 30 2.00 code:9.0" for k in range(8, -1, -1)]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    assert machine_state.wait_for_quiet_host(str(path), 8.0, 180.0, 1.0, log=lambda m: None) < 1.0
    path.write_text("\n".join(lines[:-1] + [f"{now:.0f} 30 30.00 chrome:240.0"]) + "\n",
                    encoding="ascii")
    with pytest.raises(TimeoutError, match="chrome"):
        machine_state.wait_for_quiet_host(str(path), 8.0, 180.0, 0.05, poll_s=0.01,
                                          log=lambda m: None)


def test_host_load_record_summarises_the_samples_of_the_case(tmp_path):
    path = tmp_path / "host.txt"
    path.write_text("1000 30 2.00 code:9.0\n1030 30 6.00 msmpeng:40.0\n1060 30 3.00 code:8.0\n",
                    encoding="ascii")
    rec = machine_state.host_load_record(str(path), 1005.0, 1050.0, 8.0, wait_s=0.0)
    assert rec["samples"] == 2 and rec["max_percent"] == 6.0 and rec["mean_percent"] == 4.5
    assert rec["busiest"] == "msmpeng:40.0" and rec["limit_percent"] == 8.0 and rec["complete"]
    assert machine_state.host_load_record(str(path), 2000.0, 2050.0, 8.0, wait_s=0.0) is None


def _record(tmp_path, machine):
    path = tmp_path / "case.json"
    path.write_text(json.dumps({"runs": [{}], "machine": machine}), encoding="utf-8")
    return str(path)


def test_runner_repeats_a_case_measured_on_a_busy_host(tmp_path):
    busy = {"valid": True, "host_load": {"max_percent": 17.4, "limit_percent": 8.0,
                                         "busiest": "chrome:71.0"}}
    kind, why = run_suite._invalid_machine_state(_record(tmp_path, busy))
    assert kind == "host" and "17 %" in why and "chrome" in why
    busy["host_load"]["max_percent"] = 5.0
    assert run_suite._invalid_machine_state(_record(tmp_path, busy)) is None
    assert run_suite._invalid_machine_state(_record(tmp_path, {"valid": True})) is None
    slept = {"valid": False, "suspended_s": 40.0}
    assert run_suite._invalid_machine_state(_record(tmp_path, slept))[0] == "suspend"
    unplugged = {"valid": False, "suspended_s": 0.0}
    assert run_suite._invalid_machine_state(_record(tmp_path, unplugged))[0] == "battery"


def test_report_marks_a_case_measured_on_a_busy_host():
    row = {"machine_valid": True, "host_load_max": 9.5, "host_load_limit": 8.0,
           "host_load_busiest": "msmpeng:70.0"}
    assert "10 %" in report.not_comparable(row) and "msmpeng" in report.not_comparable(row)
    row["host_load_max"] = 4.0
    assert report.not_comparable(row) is None
    assert report.not_comparable({"machine_valid": False, "suspended_s": 0}) == "on battery"
