# adapted from rnoro/deployment:deployment/deploy/tests/test_cli.py @ 91b178b
# changes: command name policy_deploy; the default station is deployment/policy_deploy/station.yaml; a station error
# is the failing station.yaml row(s) of the table; the namespace-shadowing cases are gone; 2026-11-29: check and
# run need --regular or --teleop (the gripper map), passed to the Launcher as gripper=.
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

import policy_deploy.launcher.cli as cli
from policy_deploy.contracts import paths


@pytest.mark.parametrize("command", ["check", "run"])
def test_commands_parse(command):
    args = cli.parse_args([command, "--station", "s.yaml", "--mock", "--teleop"])
    assert (args.command, args.station, args.mock, args.gripper) == (command, Path("s.yaml"), True, "teleop")
    args = cli.parse_args([command, "--regular"])
    assert (args.station, args.mock, args.gripper) == (None, False, "regular")


@pytest.mark.parametrize("argv", [[], ["start"], ["check", "--verbose", "--regular"],
                                  ["run", "--session", "x", "--regular"], ["check", "extra", "--regular"],
                                  ["check"], ["run", "--mock"], ["run", "--regular", "--teleop"]])
def test_only_check_run_station_and_mock(argv):
    with pytest.raises(SystemExit) as info:
        cli.parse_args(argv)
    assert info.value.code == 2


def test_station_defaults_to_policy_deploy_station_yaml(monkeypatch):
    seen = {}

    class FakeLauncher:
        def __init__(self, station, mock, gripper=None):
            seen["path"], seen["mock"], seen["gripper"] = station.path, mock, gripper

        def check(self):
            return 0

    monkeypatch.setattr(cli, "Launcher", FakeLauncher)
    assert cli.main(["check", "--mock", "--regular"]) == 0
    assert seen == {"path": paths.default_station(), "mock": True, "gripper": "regular"}


@pytest.mark.parametrize("command,last", [("run", "policy_deploy: not started: 2 check(s) failed (see above)"),
                                          ("check", "policy_deploy check: 2 check(s) failed")])
def test_station_error_is_the_failing_station_row(make_station, capsys, command, last):
    path = make_station(station_version=3, bogus=1)
    assert cli.main([command, "--regular", "--station", str(path)]) == 2
    out = capsys.readouterr().out.splitlines()
    assert out[-1] == last
    rows = [line for line in out[2:-1]]
    assert all(line.split()[:3] == ["station", "station.yaml", "FAIL"] for line in rows)
    text = "\n".join(rows)
    assert "station_version: expected 1, got 3" in text and "bogus: unknown key" in text


def test_run_dispatches(monkeypatch):
    class FakeLauncher:
        def __init__(self, station, mock, gripper=None):
            assert mock and gripper == "teleop"

        def run(self):
            return 130

    monkeypatch.setattr(cli, "Launcher", FakeLauncher)
    assert cli.main(["run", "--mock", "--teleop"]) == 130


def test_python_dash_m_policy_deploy(tmp_path):
    done = subprocess.run([sys.executable, "-m", "policy_deploy", "check", "--regular", "--station", str(tmp_path / "nope.yaml")],
                          capture_output=True, text=True, timeout=60, cwd=tmp_path)
    assert done.returncode == 2 and "nope.yaml: not found" in done.stdout


def test_console_script(tmp_path):
    script = Path(sys.executable).parent / "policy_deploy"
    if not script.exists():
        pytest.skip("the policy_deploy console script is not installed in this environment")
    done = subprocess.run([str(script), "check", "--regular", "--station", str(tmp_path / "nope.yaml")], cwd=paths.folder(),
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 2 and "nope.yaml: not found" in done.stdout
