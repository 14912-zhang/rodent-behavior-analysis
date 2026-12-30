# -*- coding: utf-8 -*-
"""Read-only checks for the RodentFlow integration.

Verifies package/model discovery and parses the sample run left by the installed
RodentFlow app when it is present. Safe to run on a machine without RodentFlow:
the run-parser assertions are skipped when no sample run exists.

Run:  cd behavior_recorder && python _verify_rodentflow.py
"""

import os
import sys
import tempfile
import traceback

sys.path.insert(0, ".")

from external import rodentflow


SAMPLE_RUN = os.path.join(
    os.path.expanduser("~"), "Documents", "RodentFlow",
    "新物体识别", "NOR_105045_2026-11-13_s1_43f2cd3e", "run1")


def check(label, fn):
    try:
        fn()
        print(f"{label} OK")
    except Exception:
        traceback.print_exc()
        sys.exit(1)


def _install():
    install = rodentflow.find_install()
    assert install, "RodentFlow Store package not installed"
    print("  version:", install["version"])
    print("  folder :", install["install_dir"])
    print("  aumid  :", install["aumid"])
    assert os.path.isfile(install["exe"])


def _models():
    rows = rodentflow.model_status()
    required = [row for row in rows if row["required"]]
    assert len(required) == len(rodentflow.REQUIRED_MODELS)
    missing_app = [row["name"] for row in required if not row["installed"]]
    missing_ws = [row["name"] for row in required if not row["workspace"]]
    print("  installed ok:", len(required) - len(missing_app), "/", len(required))
    print("  workspace ok:", len(required) - len(missing_ws), "/", len(required))
    assert not missing_app, f"models missing from app: {missing_app}"
    assert not missing_ws, f"models missing from workspace: {missing_ws}"


def _launch_argv():
    program, argument = rodentflow.launch_argv()
    assert program.lower().endswith("explorer.exe")
    assert argument.startswith("shell:AppsFolder\\")
    assert argument.endswith("!App")


def _work_folder():
    folder = rodentflow.work_folder()
    print("  work folder:", folder)
    assert folder


def _parse_sample():
    if not os.path.isdir(SAMPLE_RUN):
        print("  (no sample run, parser check skipped)")
        return
    result = rodentflow.load(SAMPLE_RUN)
    print("  run dir :", result.run_dir)
    print("  task    :", result.task)
    print("  video   :", result.video_name)
    print("  metrics :", len(result.metrics))
    print("  segments:", len(result.segments))
    print("  frames  :", len(result.frames))
    assert result.metrics, "no metrics parsed"
    assert len(result.metrics) >= 10, "metric count lower than expected"
    assert result.segments, "no behaviour segments parsed"
    assert result.frames, "no per-frame rows parsed"
    assert result.positions, "no trajectory positions parsed"
    assert result.speeds, "no speeds parsed"
    assert result.summary_row()["Video"] == result.video_name


def _export_sample():
    if not os.path.isdir(SAMPLE_RUN):
        print("  (no sample run, export check skipped)")
        return
    from export.excel_export import export_batch_excel
    result = rodentflow.load(SAMPLE_RUN)
    tmp = tempfile.mkdtemp(prefix="rf_check_")
    path = os.path.join(tmp, "result.xlsx")
    export_batch_excel(path, [result.summary_row()],
                       {result.video_name: result.trajectory_dataframe()})
    assert os.path.isfile(path)
    import openpyxl
    workbook = openpyxl.load_workbook(path, read_only=True)
    assert "Summary" in workbook.sheetnames, workbook.sheetnames
    print("  sheets:", workbook.sheetnames)


def main():
    print("RodentFlow integration checks")
    check("installation discovery", _install)
    check("model readiness", _models)
    check("launch command", _launch_argv)
    check("work folder", _work_folder)
    check("results parser", _parse_sample)
    check("Excel export", _export_sample)
    print("\nAll RodentFlow checks OK.")


if __name__ == "__main__":
    main()
