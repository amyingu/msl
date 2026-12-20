"""Check the original LFS IDs before extracting CREMA-D audio and video."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

ROOT = Path("outputs/crema-v1")
RAW = ROOT / "raw"
NAMES = {"audio": ("AudioWAV", ".wav"), "video": ("VideoFlash", ".flv")}
OFFICIAL = "1658cd342dff90010aa843eaeebd53610a08b1dc"
# Original dataset authors flag these releases for corrupt, partial or concatenated content.
EXCLUDE = ("1076_MTI_NEU_XX", "1076_MTI_SAD_XX", "1064_TIE_SAD_XX", "1064_IEO_DIS_MD")
EMOTIONS = ("ANG", "DIS", "FEA", "HAP", "NEU", "SAD")


def pointers(modality, root=RAW):
    folder, ext = NAMES[modality]
    with ZipFile(root / "pointers.zip") as z:
        if z.comment.decode() != OFFICIAL:
            raise ValueError("unexpected CREMA-D repository revision")
        ret = {}
        for name in z.namelist():
            if name.endswith(ext) and f"/{folder}/" in name:
                version, oid, size = z.read(name).decode().strip().splitlines()
                if not oid.startswith("oid sha256:"):
                    raise ValueError(name)
                ret[Path(name).stem] = (int(size.split()[1]), oid.split(":")[1])
    if len(ret) != 7442:
        raise ValueError("incomplete LFS index")
    return ret


def extract(modality, root=RAW):
    folder, ext = NAMES[modality]
    expected = pointers(modality, root)
    dest = root / folder
    dest.mkdir(mode=0o700, exist_ok=True)
    with ZipFile(root / f"{modality}.zip") as z:
        entries = [k for k in z.namelist() if k.endswith(ext)]
        table = {Path(k).stem:k for k in entries}
        # The 2019 WAV mirror has a truncated intensity suffix. The LFS hash
        # check below still applies to the contents under the current name.
        if modality == "audio" and "1040_ITH_SAD_X" in table:
            table["1040_ITH_SAD_XX"] = table.pop("1040_ITH_SAD_X")
        if len(entries) != len(table) or table.keys() != expected.keys():
            raise ValueError(f"archive identifiers differ from official list ({len(entries)})")
        bad = []
        for stem,(size, sha) in sorted(expected.items()):
            path = dest / (stem + ext)
            data = path.read_bytes() if path.exists() else z.read(table[stem])
            if len(data) != size or sha256(data).hexdigest() != sha:
                bad.append(stem)
                continue
            if not path.exists():
                temp = path.with_suffix(".part")
                temp.write_bytes(data)
                temp.rename(path)
        if bad:
            raise ValueError(f"{len(bad)} mismatched files: {bad[:25]}")
    print(folder, len(table), "verified", flush=True)


def manifest(root=RAW):
    audio, video = (pointers(mod, root) for mod in NAMES)
    if audio.keys() != video.keys():
        raise ValueError("unmatched official clip sets")
    rows = []
    for stem in sorted(audio):
        actor, sentence, emotion, intensity = stem.split("_")
        if emotion not in EMOTIONS:
            raise ValueError(stem)
        rows.append(dict(clip=stem, actor=int(actor), label=EMOTIONS.index(emotion),
                         excluded=int(stem in EXCLUDE), audio_sha256=audio[stem][1], video_sha256=video[stem][1]))
    if sum(row["excluded"] for row in rows) != len(EXCLUDE) or len({r["actor"] for r in rows}) != 91:
        raise ValueError("unexpected actor/clip set")
    with (root.parent / "manifest.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=(*NAMES,"manifest"))
    mode = parser.parse_args().mode
    if mode == "manifest":
        manifest()
    else:
        extract(mode)
