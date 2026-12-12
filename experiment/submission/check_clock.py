"""Check the sum of the profiled component costs against an intact local SL update."""
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from statistics import mean

import torch
from msl.d2d.measurements.frequency import read_cpu_mhz
from msl.models.encoders import create_encoder
from msl.protocol import DATASETS
from .common import ROOT, DATA, SOURCE, PROFILES, write_csv, export_json


def measure(job):
    ds, mid, cpu = job
    os.sched_setaffinity(0, {cpu})
    torch.set_num_threads(1)
    torch.manual_seed(101)
    spec = DATASETS[ds]
    b = spec["batch_size"]
    name = spec["modalities"][mid]
    rows = json.loads((PROFILES/"measurements/client_stages.json").read_text())["rows"]
    stages = [r for r in rows if r["dataset"] == ds and r["modality"] == name]
    cid = stages[0]["representative_client_id"]
    data = torch.load(SOURCE/ds/"dataset.pt",map_location="cpu",weights_only=False,mmap=True)
    model = create_encoder(ds,data["modality_encoder_types"][mid],data["modality_input_shapes"][mid])
    model.load_state_dict(torch.load(SOURCE/ds/"encoders"/f"{cid}.pt",map_location="cpu",weights_only=False)["state_dict"])
    x = data["train"]["modalities"][mid][:b].clone()
    grad = torch.ones(b,128)
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec["client_lr"],weight_decay=1e-4)
    measurements = []
    for i in range(10):
        before = read_cpu_mhz(cpu)
        start = time.perf_counter()
        h = model(x,None)
        optimizer.zero_grad()
        h.backward(grad)
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        optimizer.step()
        elapsed = time.perf_counter()-start
        hz = (before+read_cpu_mhz(cpu))*5e5
        if i>=2:
            measurements.append(dict(seconds=elapsed,hz=hz,cycles=elapsed*hz))
    predicted = sum(r[k+"_cycles_per_sample"]*b for r in stages for k in ("forward","backward","optimizer"))
    observed = mean(r["cycles"] for r in measurements)
    export_json(ROOT/"calibration"/f"intact_{ds}_{name}.json",measurements)
    return dict(dataset=ds,modality=name,cpu=cpu,measured_cycles=observed,simulated_cycles=predicted,
                absolute_error_pct=100*abs(predicted/observed-1))


if __name__ == "__main__":
    inputs = [(ds,mid) for ds in DATA[::-1] for mid in range(len(DATASETS[ds]["modalities"]))]
    # Avoid sharing one logical core between simultaneous measurements.
    jobs = [(ds,mid,10+i) for i,(ds,mid) in enumerate(inputs)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(measure, jobs))
    write_csv(ROOT/"tables/intact_clock_check.csv", rows)
