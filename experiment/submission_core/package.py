"""Create the independent manuscript and numerical evidence archive from the MSL root."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from paper.core import verify

NAME = "MSL-ISODATA-submission"
PAPER = Path("paper/core")
DEST = Path("outputs") / (NAME + ".zip")
METRICS = b"round,accuracy,macro_f1,weighted_f1"


def release_files():
    """Allow only manuscript sources, summaries, code and explicit non-sample logs."""
    for name in ("Makefile", "README.md", "schedule_notes.md", "verify.py", "mypackage.sty",
                 "references.bib", "multimodal.tex", "methods.tex", "experiments.tex",
                 "multimodal.bbl", "multimodal.pdf", "figure/method/D2D.pdf"):
        yield PAPER/name, Path(name)
    for pattern in ("generated/*.tex", "generated/*.pdf", "evidence/*.csv"):
        for path in sorted(PAPER.glob(pattern)):
            yield path, path.relative_to(PAPER)

    for path in (Path("LICENSE"), Path("tests/test_core_submission.py"),
                 *sorted(Path("experiment/submission_core").glob("*.py"))):
        yield path, "reproduction"/path

    records = Path("reproduction/records")
    for panel in ("curves", "controls", "participation"):
        for path in sorted({Path(r["source"]) for r in verify.records(panel)}):
            verify.require(path.parts[0]=="outputs" and path.suffix==".csv" and
                           path.read_bytes().splitlines()[0]==METRICS, path)
            yield path, records/path
            if path.parent.name=="cool_inspired":
                audit=path.with_suffix(".json")
                yield audit, records/audit
            if panel=="participation":
                yield path.with_suffix(".json"), records/path.with_suffix(".json")
                run = path.parts[3].lower()+"_"+path.stem.removeprefix("seed_")
                log = Path("outputs/paper-core-v1/participation/logs")/(run+".log")
                yield log, records/log

    for row in verify.records("costs"):
        path = verify.event_path(row["dataset"],row["method"],row["seed"])
        yield path, records/path


def write_entry(archive, path, data):
    info = ZipInfo((Path(NAME)/path).as_posix(), date_time=(2026,12,19,0,0,0))
    info.external_attr = 0o100644 << 16
    archive.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)


def main():
    verify.verify(repo=Path("."))
    files = {}
    for source, target in release_files():
        verify.require(not target.is_absolute() and ".." not in target.parts and target not in files, target)
        verify.require(source.resolve()==Path.cwd()/source, source)
        files[target] = source.read_bytes()
    manifest = "".join(f"{sha256(data).hexdigest()}  {path.as_posix()}\n"
                       for path,data in sorted(files.items()))
    DEST.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=DEST.parent) as tmp:
        temp = Path(tmp)/DEST.name
        with ZipFile(temp, "x") as archive:
            for path,data in sorted(files.items()):
                write_entry(archive, path, data)
            write_entry(archive, "manifest.sha256", manifest.encode())
        with ZipFile(temp) as archive:
            verify.require(archive.testzip() is None, "archive integrity")
        temp.replace(DEST)
    print(DEST, len(files), "files plus manifest", sha256(DEST.read_bytes()).hexdigest())


if __name__=="__main__":
    main()
