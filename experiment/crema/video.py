"""Six evenly spaced CREMA-D face crops with frozen EmotiEffNet-B0 features.

The reference specifies B0 and six faces but no checkpoint or detector. This
implementation uses the EmotiEffLib AFEW ONNX model with OpenCV Zoo YuNet.
Select and crop in source order without access to labels or train/test splits.

YuNet checks six equally spaced frames, endpoints included. A missed frame
uses the nearest successfully detected sampled box from that clip, ties going
to the earlier box. If all six miss, use the first detection among the remaining
frames. Always extract features from the six originally selected frames. Clips
with no detection anywhere raise an error. Audit fields record every fallback.
"""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import sys

import numpy as np


MODEL_DIR = Path("outputs/crema-v1/models/video")
B0 = "enet_b0_8_best_afew.onnx"
YUNET = "face_detection_yunet_2023mar.onnx"
SOURCES = {
    B0: "https://github.com/sb-ai-lab/EmotiEffLib/blob/main/models/affectnet_emotions/onnx/" + B0,
    YUNET: "https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/" + YUNET,
}
SHA256 = {
    B0: "7aa2ea31c1311f4f8aa9d3fdb085d418dd4e7a48c4b9ed41df8c044f91d0213f",
    YUNET: "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
}
FRAMES, WIDTH = 6, 1280
MEAN = np.array([.485, .456, .406])
STD = np.array([.229, .224, .225])


def sample_indices(count):
    """Use first and last frames and four nearest equally spaced indices."""
    if count < FRAMES:
        raise ValueError(f"only {count} decoded video frames")
    return np.rint(np.linspace(0, count-1, FRAMES)).astype(int).tolist()


def _runtime(model_dir):
    # Optional project-local dependencies, leaving the normal training environment intact.
    local = model_dir / "python"
    if local.is_dir() and str(local.resolve()) not in sys.path:
        sys.path.insert(0, str(local.resolve()))
    import cv2
    import onnx
    import onnxruntime
    return cv2, onnx, onnxruntime


def _features_session(path, onnx, ort, threads):
    # EmotiEffLib 1.1.1 exposes the input of the final classifier as its embedding.
    model = onnx.load(path, load_external_data=False)
    final = model.graph.node[-1]
    params = {p.name: list(p.dims) for p in model.graph.initializer}
    if final.op_type != "Gemm" or params.get(final.input[1]) != [8, WIDTH]:
        raise ValueError("unexpected EmotiEffNet-B0 classifier")
    output = onnx.helper.make_tensor_value_info(final.input[0], onnx.TensorProto.FLOAT, [None, WIDTH])
    del model.graph.node[-1]
    model.graph.output[0].CopyFrom(output)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(model.SerializeToString(), opts, providers=["CPUExecutionProvider"])


class VideoExtractor:
    """One CPU-only extractor per worker. Inputs are local FLV or MP4 paths."""

    def __init__(self, model_dir=MODEL_DIR, threads=1):
        root = Path(model_dir)
        if threads < 1:
            raise ValueError("threads must be positive")
        for name, expected in SHA256.items():
            if sha256((root / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"wrong or truncated video model: {name}")
        cv, onnx, ort = _runtime(root)
        cv.setNumThreads(threads)
        self.cv = cv
        self.detector = cv.FaceDetectorYN.create(str(root / YUNET), "", (320, 240), .6, .3, 100)
        self.session = _features_session(root / B0, onnx, ort, threads)
        self.metadata = dict(sha256=SHA256.copy(), sources=SOURCES.copy(), cv2=cv.__version__,
                             onnx=onnx.__version__, onnxruntime=ort.__version__, device="cpu",
                             threads=threads, frames=FRAMES, width=WIDTH, input_size=224,
                             mean=MEAN.tolist(), std=STD.tolist(), score_threshold=.6, crop_scale=1.1)

    def _decode(self, path):
        cv = self.cv
        cap = cv.VideoCapture(str(path), cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 1])
        try:
            if not cap.isOpened():
                raise ValueError(f"video cannot be opened: {path}")
            frames = []
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frames and frame.shape != frames[0].shape:
                    raise ValueError(f"video dimensions changed: {path}")
                frames.append(frame)
        finally:
            cap.release()
        if len(frames) < FRAMES:
            raise ValueError(f"video too short or corrupt: {path}")
        return frames

    def _detect(self, frame):
        h, w = frame.shape[:2]
        # Try a smaller copy first. Always take the final crop from the original pixels.
        for width in dict.fromkeys((min(w, 320), w, min(w, 224))):
            height = round(width * h / w)
            small = frame if width == w else self.cv.resize(frame, (width, height))
            self.detector.setInputSize((width, height))
            _, faces = self.detector.detect(small)
            if faces is None or not len(faces):
                continue
            best = faces[faces[:, -1].argmax()]
            x, y, bw, bh = best[:4] * np.array([w / width, h / height] * 2)
            cx, cy = x + bw / 2, y + bh / 2
            radius = .55 * max(bw, bh)
            box = [max(0, round(cx-radius)), max(0, round(cy-radius)),
                   min(w, round(cx+radius)), min(h, round(cy+radius))]
            if box[2] > box[0] and box[3] > box[1]:
                return box, float(best[-1])
        return None

    def _sample(self, path):
        frames = self._decode(path)
        indices = sample_indices(len(frames))
        detections = {i: self._detect(frames[i]) for i in indices}
        hits = [i for i in indices if detections[i] is not None]
        count = len(hits)
        if not hits:
            for i in range(len(frames)):
                if i not in detections:
                    detections[i] = self._detect(frames[i])
                    if detections[i] is not None:
                        hits.append(i)
                        break
        if not hits:
            raise ValueError(f"no face detected anywhere in {path}")
        crops, sources, boxes, scores = [], [], [], []
        for i in indices:
            # On a missed detection reuse a nearby box, preserving the requested frame.
            source = min(hits, key=lambda k: abs(k-i))
            box, score = detections[source]
            a, b, c, d = box
            rgb = self.cv.cvtColor(frames[i][b:d, a:c], self.cv.COLOR_BGR2RGB)
            crops.append(self.cv.resize(rgb, (224, 224)))
            boxes.append(box)
            sources.append(source)
            scores.append(score if source == i else None)
        audit = dict(frames=len(frames), indices=indices, detected=count, reused=FRAMES-count,
                     box_sources=sources, boxes=boxes, scores=scores)
        x = (np.stack(crops) / 255. - MEAN) / STD
        return np.ascontiguousarray(x.transpose(0, 3, 1, 2), dtype=np.float32), audit

    def extract(self, paths):
        """Return float32 [clips, 6, 1280] and JSON-serializable per-clip audits."""
        paths = list(paths)
        features = np.empty((len(paths), FRAMES, WIDTH), dtype=np.float32)
        records = []
        for i, path in enumerate(paths):
            x, audit = self._sample(path)
            y = self.session.run(None, {"input": x})[0]
            if y.shape != (FRAMES, WIDTH) or y.dtype != np.float32 or not np.isfinite(y).all():
                raise ValueError(f"invalid video features in {path}")
            features[i] = y
            records.append(audit)
        return features, records
