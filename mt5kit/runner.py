# -*- coding: utf-8 -*-
r"""Run an EA through the MT5 Strategy Tester for every period in a config, from the command line (Windows).

  python -m mt5kit.runner config.json MyEA.ex5 MyEA.set [--tag NAME] [--only P1 CONT] [--set Key=Val ...]

For each period: copies the .ex5 to <data>\MQL5\Experts\mt5kit\, the .set (UTF-16) to <data>\MQL5\Profiles\Tester\,
writes a tester .ini, starts terminal64.exe /config:<ini> (ShutdownTerminal=1), waits, copies the report to
out_dir\<TAG>_<PERIOD>.htm and appends the metrics to out_dir\<TAG>_results.json.

Use a terminal that is NOT your live trading terminal: the tester run closes the terminal when it finishes.
The terminal must already be logged in to a broker account with the symbol's history (no password is written here).
Then:  python -m mt5kit.gate --cont out\<TAG>_CONT.htm --periods out\<TAG>_P*.htm
"""
import argparse
import configparser
import io
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import report as rp


def load_config(path):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    cfg.setdefault("portable", False)
    if not cfg.get("data_dir"):
        if not cfg["portable"]:
            raise SystemExit("config: data_dir is required unless portable=true (MT5: File > Open Data Folder)")
        cfg["data_dir"] = str(Path(cfg["terminal_exe"]).parent)
    for k, v in dict(model=4, deposit=10000, currency="USD", leverage="1:500", timeout_s=6 * 3600, out_dir="reports").items():
        cfg.setdefault(k, v)
    return cfg


def read_set(path, overrides):
    raw = Path(path).read_bytes()
    txt = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8-sig")
    lines, seen = [], set()
    for line in txt.splitlines():
        k = line.partition("=")[0].strip()
        if "=" in line and k in overrides:
            rest = line.split("||", 1)[1] if "||" in line else None      # keep optimisation ranges
            line = f"{k}={overrides[k]}" + (f"||{rest}" if rest else "")
            seen.add(k)
        lines.append(line)
    return lines + [f"{k}={v}" for k, v in overrides.items() if k not in seen]


def write_ini(cfg, data, expert_rel, setname, name, period):
    cp = configparser.ConfigParser()
    cp.optionxform = str
    cp["Common"] = {"ProxyEnable": "0", "NewsEnable": "0"}
    cp["Experts"] = {"AllowDllImport": "0", "Enabled": "1"}
    cp["Tester"] = {
        "Expert": expert_rel, "ExpertParameters": setname, "Symbol": cfg["symbol"], "Period": cfg["timeframe"],
        "Optimization": "0", "Model": str(cfg["model"]), "FromDate": period[0], "ToDate": period[1], "ForwardMode": "0",
        "Deposit": str(cfg["deposit"]), "Currency": cfg["currency"], "Leverage": str(cfg["leverage"]),
        "ProfitInPips": "0", "ExecutionMode": str(cfg.get("execution_delay_ms", 0)), "UseLocal": "1", "UseCloud": "0",
        "Report": f"reports\\{name}", "ReplaceReport": "1", "ShutdownTerminal": "1", "Visual": "0",
    }
    buf = io.StringIO()
    cp.write(buf)
    ini = data / f"mt5kit_{name}.ini"
    ini.write_bytes(b"\xff\xfe" + buf.getvalue().encode("utf-16-le"))
    return ini


def terminal_running(exe):
    ps = f"(Get-Process terminal64 -ErrorAction SilentlyContinue | Where-Object {{ $_.Path -eq '{exe}' }}).Count"
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True)
    return r.stdout.strip() not in ("", "0")


def run(cfg, ex5, setfile, tag, only=(), overrides=None):
    exe, data, out = Path(cfg["terminal_exe"]), Path(cfg["data_dir"]), Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    dst = data / "MQL5" / "Experts" / "mt5kit" / f"{tag}.ex5"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ex5, dst)
    setname = f"mt5kit_{tag}.set"
    sdir = data / "MQL5" / "Profiles" / "Tester"
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / setname).write_bytes(b"\xff\xfe" + ("\r\n".join(read_set(setfile, overrides or {})) + "\r\n").encode("utf-16-le"))
    rf = out / f"{tag}_results.json"
    res = json.loads(rf.read_text(encoding="utf-8")) if rf.exists() else {}
    for p, per in cfg["periods"].items():
        if only and p not in only:
            continue
        name = f"{tag}_{p}"
        while terminal_running(exe):                 # one tester run per terminal at a time
            time.sleep(30)
        ini = write_ini(cfg, data, f"mt5kit\\{tag}.ex5", setname, name, per)
        for e in (".htm", ".html"):
            (data / "reports" / f"{name}{e}").unlink(missing_ok=True)
        print(f"START {name} {per[0]} -> {per[1]}", flush=True)
        t0 = time.time()
        proc = subprocess.Popen([str(exe), f"/config:{ini}"] + (["/portable"] if cfg["portable"] else []))
        try:
            proc.wait(timeout=cfg["timeout_s"])
        except subprocess.TimeoutExpired:
            proc.terminate()
            print(f"TIMEOUT {name}")
        rep = next((data / "reports" / f"{name}{e}" for e in (".htm", ".html") if (data / "reports" / f"{name}{e}").exists()), None)
        if not rep:
            print(f"FAIL {name}: no report after {time.time() - t0:.0f}s (check the terminal's Tester journal)")
            res[p] = {"status": "no_report"}
            continue
        for f in (data / "reports").glob(f"{name}*"):          # .htm + its .png charts
            shutil.copy2(f, out / f.name)
        m = rp.metrics(out / rep.name)
        res[p] = {**m, "status": "ok", "seconds": round(time.time() - t0), "report": str(out / rep.name)}
        rf.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"DONE {name} ({res[p]['seconds']}s): net {m['net']:+.2f}  PF {m['pf']}  eqDD {m['dd_rel_pct']}%  "
              f"trades {m['trades']:.0f}  [{m['quality']}]", flush=True)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("ex5")
    ap.add_argument("setfile")
    ap.add_argument("--tag", help="run name (default: ex5 file name)")
    ap.add_argument("--only", nargs="*", default=[], help="run only these periods")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VAL", help="override inputs of the .set file")
    a = ap.parse_args(argv)
    run(load_config(a.config), a.ex5, a.setfile, a.tag or Path(a.ex5).stem, a.only, dict(kv.split("=", 1) for kv in a.set))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
