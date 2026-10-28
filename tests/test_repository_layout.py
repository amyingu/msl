from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def test_minimal_paper_layout():
    assert (ROOT/"data"/"README.md").is_file()
    assert (ROOT/"requirements.txt").is_file()
    assert (ROOT/"msl"/"discovery").is_dir()
    assert (ROOT/"msl"/"split_learning").is_dir()
    assert (ROOT/"msl"/"d2d").is_dir()
    assert not (ROOT/"FORMAL_PROTOCOL.md").exists()
    assert not (ROOT/"configs").exists() or not any((ROOT/"configs").rglob("*.yaml"))
