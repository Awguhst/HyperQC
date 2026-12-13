"""The command-line interface: every sub-command runs and reports honestly."""
from __future__ import annotations

import json
import os

import pytest

from hyperqc import cli

# `hyperqc report` runs benchmarks/report.py from the source repository; an installed
# package (not an editable install) has no benchmarks/ next to it.
_IN_SOURCE_CHECKOUT = os.path.isfile(os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(cli.__file__)))),
    "benchmarks", "report.py"))
needs_source_checkout = pytest.mark.skipif(
    not _IN_SOURCE_CHECKOUT, reason="`hyperqc report` needs the source repository")


def test_doctor_reports_the_installation(capsys):
    code = cli.main(["doctor"])
    out = capsys.readouterr().out
    assert code in (0, 1)
    assert "HyperQC" in out and "Thread pools" in out
    assert ("OK" in out) == (code == 0)
    assert "pyscf      not installed" not in out


def test_hardware_json_and_files(capsys, tmp_path):
    assert cli.main(["hardware", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["cpu"]["physical_cores"] >= 1
    assert cli.main(["hardware", "--write", str(tmp_path), "--tag", "t"]) == 0
    assert (tmp_path / "hardware_profile_t.json").is_file()
    assert (tmp_path / "hardware_profile_t.md").read_text(encoding="utf-8").startswith("#")


def test_compatibility_output(capsys):
    assert cli.main(["compatibility", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert any(m["id"] == "df-rmp2" and m["status"] == "fully_accelerated" for m in data["methods"])
    assert cli.main(["compatibility"]) == 0
    assert "| Family | Method | Status |" in capsys.readouterr().out


def test_validate_passes(capsys):
    code = cli.main(["validate"])
    out = capsys.readouterr().out
    assert code == 0, out
    assert "all checks passed" in out and "FAILED" not in out


def test_quick_benchmark_runs(capsys):
    atom = "O 0 0 0.117; H 0 0.757 -0.47; H 0 -0.757 -0.47"
    assert cli.main(["benchmark", "--atom", atom, "--basis", "cc-pvdz", "--repeats", "1"]) == 0
    out = capsys.readouterr().out
    assert "PySCF" in out and "HyperQC cpu" in out and "vs PySCF" in out


@needs_source_checkout
def test_report_needs_records(tmp_path, capsys):
    assert cli.main(["report", str(tmp_path), "--no-figures"]) == 1
    assert "no case records" in capsys.readouterr().err


@pytest.mark.skipif(_IN_SOURCE_CHECKOUT, reason="checks an installed package")
def test_report_outside_a_source_checkout_says_so(tmp_path, capsys):
    assert cli.main(["report", str(tmp_path), "--no-figures"]) == 1
    assert "needs the source repository" in capsys.readouterr().err


@needs_source_checkout
def test_report_from_a_record(tmp_path, capsys):
    rec = {"case": {"system": "water", "basis": "cc-pvdz", "method": "df-mp2", "engine": "pyscf",
                    "frozen_core": True},
           "mol": {"nao": 24, "nocc": 4, "nvir": 19, "naux": 84}, "cold_s": 0.02,
           "warm": {"n": 2, "median_s": 0.01, "min_s": 0.009, "max_s": 0.011, "stdev_s": 0.001},
           "runs": [{"wall_s": 0.02, "energy": -76.2, "e_corr": -0.2}], "energy": -76.2,
           "resources": {}, "versions": {"pyscf": "2.15.1"}, "started": "2026-12-11T00:00:00"}
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "case.json").write_text(json.dumps(rec), encoding="utf-8")
    out = tmp_path / "out"
    assert cli.main(["report", str(raw), "--name", "t", "--out", str(out), "--no-figures"]) == 0
    text = (out / "t.md").read_text(encoding="utf-8")
    assert "water / cc-pvdz" in text and "0.010" in text
    assert (out / "t.csv").is_file() and json.loads((out / "t.json").read_text())["rows"]


def test_unknown_command_is_an_error():
    with pytest.raises(SystemExit):
        cli.main(["no-such-command"])
