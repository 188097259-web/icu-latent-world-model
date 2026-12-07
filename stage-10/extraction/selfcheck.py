#!/usr/bin/env python3

import argparse
import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import tempfile
import threading
import time

sys.dont_write_bytecode = True

DB_ROOT = Path.home() / "数据库" / "重症数据库"
WORK_ROOT = Path.home() / "研究数据" / "icu_world_model" / "_work"
CODE_ROOT = Path(__file__).resolve().parent
AUTHORIZED_EXCLUSIONS = frozenset({
    "eICU-行数-dx_code_exp",
    "eICU-行数-apache_patient_result_wide",
    "eICU-行数-general_gcs",
    "eICU-行数-medication_dictionary_quality",
    "eICU-行数-medication_order_normalized",
    "eICU-行数-patient_event_anchors",
    "eICU-非官方-事件标志",
})
FORBIDDEN_TABLE = re.compile(r"\b(?:eicu_derived\.|eicu\.dx_code_exp\b)", re.I)
OTHER_DATABASE = re.compile(r"\b(?:nwicu|sicdb|nw_hosp|nw_icu)\b", re.I)
EXPECTED_REGISTERED = {"MIMIC": 168, "eICU": 154}


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec="seconds")


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_source_checker():
    path = DB_ROOT / "工具" / "自检.py"
    spec = importlib.util.spec_from_file_location("icu_registered_selfcheck", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def environment():
    import duckdb
    import numpy
    import pandas
    import pyarrow
    return {"python": sys.version.split()[0], "executable": sys.executable,
            "duckdb": duckdb.__version__, "pyarrow": pyarrow.__version__,
            "pandas": pandas.__version__, "numpy": numpy.__version__}


def save_report(report, destination):
    partial = destination.with_suffix(".json.tmp")
    partial.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    partial.replace(destination)


def run_selfcheck(db="all", max_seconds=7200, threads=4):
    import duckdb

    if db not in ("mimic", "eicu", "all"):
        raise ValueError("UnsupportedScope")
    if not 1 <= max_seconds <= 7200 or not 1 <= threads <= 8:
        raise ValueError("UnsupportedResourceLimit")
    names = ["MIMIC", "eICU"] if db == "all" else [{"mimic": "MIMIC", "eicu": "eICU"}[db]]
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = CODE_ROOT / ("selfcheck_" + db + ".json")
    log_path = WORK_ROOT / ("selfcheck_" + db + "_" + stamp + ".log")
    started = time.monotonic()
    report = {"schema_version": 1, "started_at": now(), "status": "running",
              "scope": names, "scope_note": "官方表范围自检；7项eICU非官方检查明确排除，非原始全部自检通过",
              "environment": environment(), "max_seconds": max_seconds,
              "threads": threads, "items": [], "source_fingerprints": {},
              "log_path": str(log_path)}
    source = load_source_checker()
    input_paths = [DB_ROOT / "工具" / "自检.py", DB_ROOT / "工具" / "检查清单.json"]
    input_paths += [DB_ROOT / "工具" / ("自检项目_" + name + ".sql") for name in names]
    report["source_fingerprints"] = {str(p.relative_to(DB_ROOT)): fingerprint(p) for p in input_paths}
    registry = json.loads((DB_ROOT / "工具" / "检查清单.json").read_text(encoding="utf-8"))["databases"]

    with log_path.open("x", encoding="utf-8") as log:
        def emit(item):
            line = "%s %s %.3fs" % (item["status"], item["id"], item.get("elapsed_seconds", 0))
            if "error_type" in item:
                line += " " + item["error_type"]
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()
            save_report(report, destination)

        def record(check_id, status, begin, **safe_details):
            item = {"id": check_id, "status": status,
                    "elapsed_seconds": round(time.monotonic() - begin, 3)}
            item.update(safe_details)
            report["items"].append(item)
            emit(item)
            return item

        def check_deadline():
            if time.monotonic() - started >= max_seconds:
                raise TimeoutError("RunDeadline")

        try:
            with tempfile.TemporaryDirectory(prefix="selfcheck_", dir=str(WORK_ROOT)) as scratch:
                parser = duckdb.connect(config={"temp_directory": str(Path(scratch) / "parser"), "threads": threads})
                try:
                    prepared = {}
                    for name in names:
                        begin = time.monotonic()
                        entry = registry[name]
                        if entry["dependencies"]:
                            raise ValueError("UnexpectedDatabaseDependency")
                        checks, attach = source.parse(DB_ROOT / "工具" / ("自检项目_" + name + ".sql"),
                                                      entry["ids"], entry["dependencies"], parser)
                        if attach or len(checks) != EXPECTED_REGISTERED[name]:
                            raise ValueError("RegisteredScopeChanged")
                        excluded = {c["id"] for c in checks if FORBIDDEN_TABLE.search(c["sql"])}
                        expected_excluded = AUTHORIZED_EXCLUSIONS if name == "eICU" else frozenset()
                        if excluded != expected_excluded:
                            raise ValueError("ExcludedScopeChanged")
                        if any(OTHER_DATABASE.search(c["sql"]) for c in checks):
                            raise ValueError("OutOfScopeDatabase")
                        path = source.locate(DB_ROOT, name)
                        prepared[name] = (path, checks)
                        record(name + "-预检", "passed", begin, registered_checks=len(checks),
                               included_checks=len(checks) - len(excluded), scope_excluded=len(excluded))
                finally:
                    parser.close()

                for name in names:
                    check_deadline()
                    path, checks = prepared[name]
                    begin = time.monotonic()
                    actual_hash = source.sha256(path)
                    size = path.stat().st_size
                    hash_ok = actual_hash == source.DBS[name]["sha256"] and size == source.DBS[name]["size"]
                    record(name + "-文件校验", "passed" if hash_ok else "failed", begin,
                           sha256=actual_hash, expected_sha256=source.DBS[name]["sha256"],
                           bytes=size, expected_bytes=source.DBS[name]["size"])
                    if not hash_ok:
                        report["status"] = "failed"
                        break
                    check_deadline()
                    con = duckdb.connect(str(path), read_only=True,
                                         config={"temp_directory": str(Path(scratch) / name),
                                                 "threads": threads, "memory_limit": "6GB"})
                    timer = threading.Timer(max(0.01, max_seconds - (time.monotonic() - started)), con.interrupt)
                    timer.daemon = True
                    timer.start()
                    try:
                        for check in checks:
                            check_deadline()
                            begin = time.monotonic()
                            if check["id"] in AUTHORIZED_EXCLUSIONS:
                                record(check["id"], "scope_excluded", begin)
                                continue
                            try:
                                rows = con.execute(check["sql"]).fetchmany(10001)
                                if len(rows) > 10000:
                                    raise ValueError("UnexpectedResultSize")
                                actual = source.shape(rows)
                                matched = source.same(actual, check["expected"])
                                del rows, actual
                                record(check["id"], "passed" if matched else "failed", begin,
                                       failure_kind=None if matched else "reference_mismatch")
                            except Exception as error:
                                record(check["id"], "failed", begin, failure_kind="query_exception",
                                       error_type=type(error).__name__)
                    finally:
                        timer.cancel()
                        timer.join()
                        con.close()
                fingerprints_after = {str(p.relative_to(DB_ROOT)): fingerprint(p) for p in input_paths}
                if fingerprints_after != report["source_fingerprints"]:
                    raise ValueError("SourceInputsChangedDuringRun")
                if report["status"] == "running":
                    report["status"] = ("failed" if any(i["status"] == "failed" for i in report["items"])
                                        else "passed_project_scope")
        except BaseException as error:
            report["status"] = "incomplete"
            record("运行中断", "failed", time.monotonic(), error_type=type(error).__name__)
        finally:
            report["ended_at"] = now()
            report["elapsed_seconds"] = round(time.monotonic() - started, 3)
            report["counts"] = {status: sum(i["status"] == status for i in report["items"])
                                for status in ("passed", "failed", "scope_excluded")}
            save_report(report, destination)
            line = report["status"] + " " + json.dumps(report["counts"], ensure_ascii=False)
            print(line, flush=True)
            log.write(line + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", choices=("mimic", "eicu", "all"), default="all")
    parser.add_argument("--max-seconds", type=int, default=7200)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    try:
        report = run_selfcheck(args.db, args.max_seconds, args.threads)
        return 0 if report["status"] == "passed_project_scope" else 1
    except BaseException as error:
        print("selfcheck_setup_failed " + type(error).__name__, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
