"""Archive a compiled paper plus only aggregate training curves and audit scripts."""
from pathlib import Path
import csv
import hashlib
import io
from zipfile import ZipFile, ZIP_DEFLATED

NAME = "MSL-evaluation-v2"
ROOT = Path("paper")
DEST = Path("outputs") / (NAME + ".zip")


def add(entries, rel, path):
    target = Path(rel)
    if (path.is_symlink() or target.is_absolute() or ".." in target.parts
            or target.suffix.lower() not in ("", ".tex", ".bib", ".bbl", ".pdf", ".sty", ".csv",
                                              ".json", ".sha256", ".md", ".py", ".log")):
        raise ValueError(f"unexpected source {path}")
    entries[target.as_posix()] = path.read_bytes()


def main():
    files = {}
    for filename in ("multimodal.tex","experiments.tex","method_learning.tex","method_execution.tex",
                     "multimodal.pdf","multimodal.bbl","references.bib","mypackage.sty","Makefile",
                     "实验结果溯源.md","verify.py","figure/method/D2D.pdf"):
        add(files,filename,ROOT/filename)
    for folder in ("generated","evidence"):
        for path in sorted((ROOT/folder).iterdir()):
            add(files,path.relative_to(ROOT),path)
    for path in [*sorted(Path("experiment").glob("paper_*.py")),
                 *sorted(Path("experiment").glob("eval_*.py")),
                 *sorted(Path("tests").glob("test_eval_*.py")),Path("tests/test_paper_loso.py")]:
        add(files,Path("reproduction")/path,path)
    for name in ["discovery.log",*(f"{phase}_{i}.log" for phase in ("robust","isodata") for i in range(3))]:
        add(files,"reproduction/logs/"+name,Path("outputs/paper-loso-v1")/name)
    for dataset in ("uci_har", "mhealth"):
        for method in ("random", "fedavg_lf"):
            name = f"{dataset}_{method}.log"
            root = Path("outputs/paper-eval-v2/skew")
            add(files, "reproduction/logs/skew/"+name, root/"logs"/name)
            meta = root/"training/M1"/dataset/method/"seed_101.run.json"
            add(files, Path("reproduction/records")/meta, meta)
    sources = {}
    for name in ("runs.csv","loso_runs.csv","new_skew_summary.csv"):
        if name == "new_skew_summary.csv" and len(sources) != 150:
            raise ValueError("unexpected fixed and LOSO record count")
        with (ROOT/"evidence"/name).open() as f:
            for r in csv.DictReader(f):
                path = Path(r["source"])
                if path.suffix!=".csv" or path.parts[0]!="outputs" or ".." in path.parts:
                    raise ValueError(path)
                raw = path.read_bytes()
                if hashlib.sha256(raw).hexdigest()!=r["sha256"]:
                    raise ValueError(f"changed curve {path}")
                rows = list(csv.reader(io.StringIO(raw.decode("ascii"))))
                interval = int(r["eval_every"]) if name=="new_skew_summary.csv" else 10
                if interval not in (10,200):
                    raise ValueError(interval)
                if rows[0]!=["round","accuracy","macro_f1","weighted_f1"] or len(rows)!=2+200//interval:
                    raise ValueError(path)
                for i,row in enumerate(rows[1:]):
                    if len(row)!=4 or int(row[0])!=interval*i or not all(0<=float(x)<=1 for x in row[1:]):
                        raise ValueError(f"invalid row in {path}")
                sources[path] = raw
    if len(sources)!=156:
        raise ValueError("unexpected count of distinct records")
    for path,data in sources.items():
        files["reproduction/records/"+path.as_posix()] = data
    manifest = "".join(f"{hashlib.sha256(v).hexdigest()}  {k}\n" for k,v in sorted(files.items()))
    files["manifest.sha256"] = manifest.encode()
    DEST.parent.mkdir(exist_ok=True)
    with ZipFile(DEST, "w", compression=ZIP_DEFLATED, compresslevel=9) as archive:
        for k,v in sorted(files.items()):
            archive.writestr(NAME+"/"+k,v)
    with ZipFile(DEST) as archive:
        if archive.testzip() is not None:
            raise ValueError("archive CRC error")
        print(f"{DEST}: {len(files)} files with {len(sources)} distinct metric CSVs")
    print("SHA256",hashlib.sha256(DEST.read_bytes()).hexdigest())


if __name__=="__main__":
    main()
