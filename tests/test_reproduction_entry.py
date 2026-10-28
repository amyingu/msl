import subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def test_three_entrypoints_have_help_without_importing_torch():
    for entry in ("prepare.py", "train.py", "simulate.py"):
        completed=subprocess.run([sys.executable,entry,"--help"],cwd=ROOT,capture_output=True,text=True)
        assert completed.returncode == 0, completed.stderr
        assert "usage:" in completed.stdout
def test_train_requires_prepared_artifacts(tmp_path):
    completed=subprocess.run([sys.executable,"train.py","--dataset","uci_har","--output-root",str(tmp_path)],cwd=ROOT,capture_output=True,text=True)
    assert completed.returncode != 0
    assert "prepare.py" in completed.stderr
