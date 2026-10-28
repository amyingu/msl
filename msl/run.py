"""Small shared helpers for the three paper commands; this is not a workflow engine."""
from __future__ import annotations
import hashlib, json, subprocess, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
def git_commit() -> str:
    return subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip()
def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary=path.with_suffix(path.suffix+".tmp"); temporary.write_text(json.dumps(value,indent=2,sort_keys=True,default=str)+"\n"); temporary.replace(path)
def begin(root: Path, command: str, args: dict) -> Path:
    root.mkdir(parents=True,exist_ok=True); path=root / f"{command}_manifest.json"
    write_json(path,{"command":command,"status":"RUNNING","started_at_unix":time.time(),"git_commit":git_commit(),"arguments":args})
    return path
def finish(path: Path, **extra) -> None:
    row=json.loads(path.read_text()); row.update(status="SUCCESS",finished_at_unix=time.time(),**extra); write_json(path,row)
def digest(path: Path) -> str: return hashlib.sha256(path.read_bytes()).hexdigest()
