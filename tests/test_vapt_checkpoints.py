"""VAPT checkpoints: configuration verification, typed column validation of CSV input, and exit codes that are 0 only
after a complete run.

Run:  python -m pytest tests/test_vapt_checkpoints.py -q
"""
import json
import socket
import sys
from datetime import datetime

import pytest


# ------------------------------------------------------------------------------------------ configuration file
def test_shipped_config_is_valid():
    from vision_platform.config import DEFAULT_CONFIG, verify_config_file
    data, problems = verify_config_file(DEFAULT_CONFIG)
    assert problems == [] and data["inspection_engine"]


@pytest.mark.parametrize("text,needle", [
    (None, "not found"), ("", "empty"), ("   \n# only a comment\n", "empty"), ("- a\n- b\n", "mapping"),
    ("engine_root: [x\n", "not valid YAML"), ("engine_root: engine\n", "required section 'workspace'")])
def test_missing_empty_or_malformed_config_is_refused(tmp_path, text, needle):
    from vision_platform.config import ConfigError, load_config, verify_config_file
    p = tmp_path / "platform_config.yaml"
    if text is not None:
        p.write_text(text, encoding="utf-8")
    _, problems = verify_config_file(p)
    assert problems and any(needle in x for x in problems), problems
    with pytest.raises(ConfigError):
        load_config(p)                                   # never silently replaced by defaults


def test_config_value_types_are_checked(tmp_path):
    import yaml
    from vision_platform.config import DEFAULT_CONFIG, verify_config_file
    data = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8-sig"))
    data["inference"]["imgsz"] = "big"
    data["camera"]["default_index"] = -1
    data["inspection_engine"]["reset_pin_sha256"] = 1234
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(data), encoding="utf-8")
    msgs = " | ".join(verify_config_file(p)[1])
    assert "inference.imgsz must be int" in msgs and "camera.default_index = -1" in msgs and "reset_pin_sha256 must be str" in msgs


def test_exe_refuses_an_empty_settings_file(tmp_path):
    import run_exe
    (tmp_path / "settings.json").write_text("", encoding="utf-8")
    assert any("empty" in p for p in run_exe.verify_installation(tmp_path))
    (tmp_path / "settings.json").write_text('{"values": {"training.epochs": 100}}', encoding="utf-8")
    assert run_exe.verify_installation(tmp_path) == []


# ------------------------------------------------------------------------------------------ typed columns
def test_column_types():
    from vision_platform.tabular import Column, ColumnError, convert
    assert convert(Column("n", "int"), " 7 ") == 7
    assert convert(Column("x", "float", lo=0, hi=1), "0.5") == 0.5
    assert convert(Column("b", "bool"), "Yes") is True
    assert convert(Column("t", "datetime"), "2026-11-06 10:00:00") == datetime(2026, 11, 6, 10)
    assert convert(Column("o", "int"), "") is None
    for col, raw in [(Column("n", "int"), "7.5"), (Column("n", "int"), "abc"), (Column("x", "float"), "nan"),
                     (Column("x", "float", lo=0, hi=1), "2"), (Column("p", "path"), "../secret.txt"),
                     (Column("p", "path"), "C:/Windows/x"), (Column("r", "str", choices=("OK", "NG")), "MAYBE"),
                     (Column("r", "str", required=True), ""), (Column("s", "str", max_len=5), "toolong")]:
        with pytest.raises(ColumnError):
            convert(col, raw)


def test_cycle_results_rows_with_wrong_types_are_not_counted(tmp_path):
    from vision_platform.services.cycle_log import COLUMNS, CycleResultLog
    log = CycleResultLog(tmp_path)
    good = {k: "" for k in COLUMNS} | {"Cycle ID": "c1", "Result": "OK", "Duration (s)": "12.5",
                                       "Started": "2026-11-06 10:00:00", "Recipe Revision": "11"}
    bad = dict(good) | {"Cycle ID": "c2", "Duration (s)": "twelve"}
    worse = dict(good) | {"Cycle ID": "c3", "Result": "PASS?"}
    day = "2026-11-06"
    f = log.path(day)
    f.parent.mkdir(parents=True)
    import csv
    with open(f, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows([good, bad, worse])
    assert [r["Cycle ID"] for r in log.read(day)] == ["c1"]
    assert log.totals(day)["OK"] == 1
    assert any("Duration (s)" in e for e in log.rejected) and any("'Result'" in e for e in log.rejected)


def test_dataset_manifest_schema_rejects_bad_rows(tmp_path):
    from vision_platform.tabular import DATASET_MANIFEST_SCHEMA, read_typed_csv
    f = tmp_path / "v2_manifest.csv"
    f.write_text("image_path,product,held\nimages/train/a.jpg,3_6kw,yes\n../../etc/x.jpg,3_6kw,no\n"
                 "images/train/b.jpg,3_6kw,perhaps\n", encoding="utf-8")
    rows, errors = read_typed_csv(f, DATASET_MANIFEST_SCHEMA)
    assert [r["image_path"] for r in rows] == ["images/train/a.jpg"] and rows[0]["held"] is True
    assert len(errors) == 2
    f.write_text("file,product\na.jpg,x\n", encoding="utf-8")
    assert read_typed_csv(f, DATASET_MANIFEST_SCHEMA) == ([], ["required column 'image_path' is missing"])


# ------------------------------------------------------------------------------------------ exit codes
def test_finish_is_ok_only_with_output(tmp_path):
    from vision_platform.exit_codes import FAILED, OK, finish
    out = tmp_path / "report.json"
    assert finish(out) == FAILED
    out.write_text("", encoding="utf-8")
    assert finish(out) == FAILED                                   # an empty output is not a result
    out.write_text(json.dumps({"ok": 1}), encoding="utf-8")
    assert finish(out) == OK


def test_second_start_does_not_report_success():
    import run_web
    from vision_platform.exit_codes import ALREADY_RUNNING
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen(1)
    try:
        assert run_web.main(["--port", str(s.getsockname()[1]), "--no-browser"]) == ALREADY_RUNNING
    finally:
        s.close()


def test_invalid_config_stops_the_server_with_code_4(monkeypatch, tmp_path):
    import run_web
    import vision_platform.config as config
    from vision_platform.exit_codes import CONFIG_INVALID
    empty = tmp_path / "platform_config.yaml"
    empty.write_text("", encoding="utf-8")
    monkeypatch.setattr(config, "DEFAULT_CONFIG", empty)
    monkeypatch.setattr(run_web, "already_running", lambda port: False)
    assert run_web.main(["--port", "7999", "--no-browser"]) == CONFIG_INVALID


def test_production_workspace_tool_exit_code(tmp_path):
    import subprocess
    from pathlib import Path
    tool = Path(__file__).resolve().parent.parent / "tools" / "production_workspace.py"
    (tmp_path / "src" / "catalog" / "products").mkdir(parents=True)
    r = subprocess.run([sys.executable, str(tool), str(tmp_path / "src"), str(tmp_path / "out")],
                       capture_output=True, text=True)
    assert r.returncode != 0                                       # nothing deployed -> no output -> not 0


def test_backup_command_exit_codes(tmp_path, monkeypatch):
    import subprocess
    import zipfile
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    ws = tmp_path / "ws"
    (ws / "catalog").mkdir(parents=True)
    (ws / "catalog" / "classes.json").write_text('{"a": 1}', encoding="utf-8")
    env = dict(__import__("os").environ, POC_PLATFORM_WORKSPACE=str(ws))
    run = lambda *a: subprocess.run([sys.executable, "-m", "vision_platform.backup", *a], cwd=root, env=env,  # noqa: E731
                                    capture_output=True, text=True)
    r = run("create", "--dest", str(tmp_path / "b"))
    assert r.returncode == 0, r.stderr
    z = next((tmp_path / "b").glob("backup_*.zip"))
    assert run("verify", str(z)).returncode == 0
    bad = tmp_path / "bad.zip"                                   # same manifest, one file changed
    with zipfile.ZipFile(z) as src, zipfile.ZipFile(bad, "w") as dst:
        for n in src.namelist():
            dst.writestr(n, b'{"a": 2}' if n == "catalog/classes.json" else src.read(n))
    assert run("verify", str(bad)).returncode == 1                # a damaged backup is never "0"
    assert run("restore", str(bad), str(tmp_path / "r")).returncode == 1
    assert run("health").returncode == 0
