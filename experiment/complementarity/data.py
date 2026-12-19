"""Prepare the CPU screening panels. Run from the MSL repository root."""
import argparse
from hashlib import sha256
from pathlib import Path
import zipfile

import numpy as np
import torch
from msl.datasets.pipeline import (DATA_ROOT, PAMAP2_ACTIVITY_IDS, PLACEMENT_COLUMNS,
                                   _activity_segments, _interpolate_interior,
                                   _mhealth, _pamap2_protocol_dir, _uci)
from msl.protocol import DATASETS

ROOT = Path("outputs/cn-pilot")
DSADS_SHA = "f42ad7744ecf14151c9fa3a86dfb5b24de9d7cb7ffe956ef5de242983459c77e"
KU_SHA = "9fe5d0052f2f1d6711afac42ee4badd968116afa8ba4b8ba591f4fdd771c2ec2"


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def describe(x):
    """Fixed per-window descriptors, axes [sample, channel, time]."""
    diff = np.diff(x, axis=2)
    power = np.abs(np.fft.rfft(x, axis=2)[:, :, 1:])**2 / x.shape[2]**2
    vals = [x.mean(2), x.std(2), x.min(2), x.max(2),
            np.abs(diff).mean(2), diff.std(2)]
    vals.extend(np.log1p(v.sum(2)) for v in np.array_split(power, 4, axis=2))
    out = np.stack(vals, axis=2).astype(np.float32)
    if not np.isfinite(out).all():
        raise ValueError("nonfinite sensor feature")
    return out


def dsads():
    path = ROOT / "raw/dsads.zip"
    if digest(path) != DSADS_SHA:
        raise ValueError("DSADS archive differs from the UCI file used for this trial")
    panels = []
    with zipfile.ZipFile(path) as z:
        if sum(p.endswith(".txt") for p in z.namelist()) != 9120:
            raise ValueError("unexpected DSADS file count")
        for a in range(1, 20):
            for p in range(1, 9):
                x = []
                for s in range(1, 61):
                    raw = z.read(f"data/a{a:02d}/p{p}/s{s:02d}.txt")
                    data = np.loadtxt(raw.splitlines(), dtype=np.float32, delimiter=",")
                    if data.shape != (125, 45):
                        raise ValueError((a,p,s,data.shape))
                    x.append(data.T)
                panels.append(describe(np.stack(x)))
    x = np.concatenate(panels).reshape(9120,5,3,3,10)
    return dict(label=np.repeat(np.arange(19),480),
                person=np.tile(np.repeat(np.arange(1,9),60),19),
                **{name:x[:,:,k].reshape(9120,-1) for k,name in enumerate(("acc","gyro","mag"))})


def kuhar():
    path = ROOT / "raw/kuhar/2.Trimmed_interpolated_data.zip"
    if digest(path) != KU_SHA:
        raise ValueError("KU-HAR v5 archive mismatch")
    activities = ("0.Stand","1.Sit","11.Walk","5.Lay","8.Jump","14.Run",
                  "15.Stair-up","16.Stair-down")
    panels,labels,ids = [],[],[]
    with zipfile.ZipFile(path) as z:
        for name in sorted(z.namelist()):
            action,file = name.split("/")
            if action not in activities or not name.endswith(".csv"):
                continue
            pid = int(file.split("_")[0])
            if pid==1101:
                continue
            data = np.loadtxt(z.read(name).splitlines(),dtype=np.float32,delimiter=",")
            if data.shape[1]!=8:
                raise ValueError(name)
            x = data[::2,[1,2,3,5,6,7]]
            n = len(x)//128
            if not n:
                continue
            panels.append(describe(x[:n*128].reshape(n,128,6).transpose(0,2,1)))
            labels.extend([activities.index(action)]*n)
            ids.extend([pid]*n)
    if len(ids)!=8979 or len(set(ids))!=79:
        raise ValueError((len(ids),len(set(ids))))
    x = np.concatenate(panels)
    return dict(label=np.array(labels),person=np.array(ids),
                acc=x[:,:3].reshape(len(ids),-1),gyro=x[:,3:].reshape(len(ids),-1))


def pamap2():
    directory = _pamap2_protocol_dir(DATA_ROOT / "PAMAP2")
    cols = sum(PLACEMENT_COLUMNS.values(), [])
    panels, labels, ids = [], [], []
    for p in range(101,109):
        path = directory / f"subject{p}.dat"
        data = np.loadtxt(path, dtype=np.float32, usecols=[1,*cols])
        windows = []
        for i,j,a in _activity_segments(data[:,0].astype(int)):
            # Restrict interpolation to the same subject and continuous activity.
            x = _interpolate_interior(data[i:j,1:])
            for start in range(0, len(x)-255,256):
                w = x[start:start+256]
                if np.isfinite(w).all():
                    windows.append(w.T)
                    labels.append(PAMAP2_ACTIVITY_IDS.index(a))
                    ids.append(p)
        panels.append(describe(np.stack(windows)))
        print(p, len(windows), digest(path), flush=True)
    x = np.concatenate(panels).reshape(len(ids),3,3,3,10)
    by_type = {name:x[:,:,k].reshape(len(ids),-1) for k,name in enumerate(("acc","gyro","mag"))}
    by_place = {name:x[:,k,:,:,:].reshape(len(ids),-1) for k,name in enumerate(PLACEMENT_COLUMNS)}
    both = {name+"_ag":x[:,k,:2].reshape(len(ids),-1) for k,name in enumerate(PLACEMENT_COLUMNS)}
    return dict(label=np.array(labels),person=np.array(ids),**by_type,**by_place,**both)


def existing(name):
    data = (_uci if name=="uci_har" else _mhealth)(DATASETS[name])
    parts = [data["train"],data["test"]]
    out = dict(label=np.concatenate([p["labels"].numpy() for p in parts]),
               person=np.concatenate([p["subject_ids"].numpy() for p in parts]))
    for i,mod in enumerate(data["modality_names"]):
        out[mod] = np.concatenate([describe(v["modalities"][i].numpy()).reshape(len(v["labels"]),-1)
                                   for v in parts])
    return out


def iemocap():
    """Local, restricted S5 cache. Pool only valid time steps."""
    path = Path("outputs/iemocap-v1/preparation/iemocap/dataset.pt")
    if digest(path)!="959dead2416637e4e7a772fd10d2b3a5e586b3411b326724bc91e5e5eace0a09":
        raise ValueError("different S5 cache")
    data = torch.load(path,map_location="cpu",weights_only=True)
    parts = [data["train"],data["test"]]
    output = dict(label=np.concatenate([p["labels"].numpy() for p in parts]),
                  person=np.concatenate([p["session_ids"].numpy() for p in parts]))
    for i,key in enumerate(data["modality_names"]):
        pooled = []
        for p in parts:
            for seq,length in zip(p["modalities"][i],p["modality_lengths"][i]):
                valid = seq[:int(length)]
                pooled.append(torch.cat([valid.mean(0),valid.std(0,unbiased=False)]))
        output[key] = torch.stack(pooled).numpy()
    return output


def save(name, panel):
    target = ROOT / "features" / (name+".npz")
    target.parent.mkdir(exist_ok=True, parents=True)
    n = len(panel["label"])
    if not all(len(x)==n and np.isfinite(x).all() for x in panel.values()):
        raise ValueError(name)
    np.savez(target,**panel)
    print(name,n,np.bincount(panel["label"]),np.unique(panel["person"]),digest(target),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["dsads","pamap2","uci_har","mhealth","kuhar","iemocap"])
    name = parser.parse_args().dataset
    loaders = {"dsads":dsads,"pamap2":pamap2,"kuhar":kuhar,"iemocap":iemocap}
    save(name, loaders[name]() if name in loaders else existing(name))
