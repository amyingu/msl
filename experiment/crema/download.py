"""Resume the public CREMA-D video mirror by byte ranges, verifying its SHA-256."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import time

import requests

URL = "https://huggingface.co/datasets/NoahMartinezXiang/2014_CREMA-D/resolve/main/CREMA-D.zip"
SHA = "3c56da3f92faa44f02f0030b2c00aaffe1a329e8ca25de170ef3c90e85812ae6"
SIZE = 2106421524
WORK = Path("outputs/crema-v1/raw")
STEP = 8 * 1024**2


def fetch(start):
    end = min(start + STEP, SIZE) - 1
    path = WORK / "chunks" / f"{start:010d}"
    if path.is_file() and path.stat().st_size == end-start+1:
        return path
    for attempt in range(5):
        try:
            with requests.get(URL, headers={"Range": f"bytes={start}-{end}"}, stream=True,
                              timeout=(20, 90)) as res:
                if res.status_code != 206 or res.headers.get("Content-Range") != f"bytes {start}-{end}/{SIZE}":
                    raise ValueError((res.status_code, res.headers.get("Content-Range")))
                buf = res.content
                if len(buf) != end-start+1:
                    raise ValueError(len(buf))
                path.write_bytes(buf)
                return path
        except (requests.RequestException, ValueError) as exc:
            print("retry", start, attempt, type(exc).__name__, str(exc)[:80], flush=True)
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def main():
    target = WORK / "video.zip"
    if target.exists():
        raise FileExistsError(target)
    (WORK / "chunks").mkdir(parents=True, exist_ok=True)
    h = sha256()
    temp = target.with_suffix(".part")
    with ThreadPoolExecutor(max_workers=5) as pool, temp.open("wb") as f:
        for i, p in enumerate(pool.map(fetch, range(0, SIZE, STEP))):
            b = p.read_bytes()
            h.update(b)
            f.write(b)
            if i % 10 == 0:
                print(f"{f.tell()/SIZE:.1%}", flush=True)
    if h.hexdigest() != SHA:
        raise ValueError("unexpected video archive SHA-256")
    temp.rename(target)
    print(target, SHA)


if __name__ == "__main__":
    main()
