# CREMA-D 数据与冻结特征复现

本页记录本次实验所用文件、版本、输入及预处理。以下命令按顺序在 MSL 项目根目录的同一个 Bash 会话运行。目录均相对项目根目录。代码默认将媒体和缓存放在 Git 忽略的 `outputs/crema-v1/`。无需将原始数据、模型权重、人脸坐标或特征加入 Git。

## 1. 数据来源与筛选

- 数据清单依据 [CREMA-D 官方仓库](https://github.com/CheyneyComputerScience/CREMA-D) 的 `1658cd342dff90010aa843eaeebd53610a08b1dc` 版本。作者为 Cao、Cooper、Keutmann、Gur、Nenkova 和 Verma。官方说明列出 [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1.0/) 和 [DbCL 1.0](https://opendatacommons.org/licenses/dbcl/1.0/)。
- WAV 文件来自 [Kaggle 的 ejlok1/cremad](https://www.kaggle.com/datasets/ejlok1/cremad)。镜像的 `1040_ITH_SAD_X.wav` 映射回官方文件名 `1040_ITH_SAD_XX.wav`，字节内容保持不变。
- FLV 文件来自 [Hugging Face 的 NoahMartinezXiang/2014_CREMA-D](https://huggingface.co/datasets/NoahMartinezXiang/2014_CREMA-D)。`download.py` 按 8 MiB 分块下载，核验整个视频包的长度和 SHA-256。中断后可复用相同版本的分块。
- 两份媒体包均以官方 Git LFS 指针逐文件校验。`source.py` 检查版本、片段标识、大小和 SHA-256。7,442 对音视频按片段名匹配。类别取自文件名的表演情绪，类别索引 0–5 对应 ANG、DIS、FEA、HAP、NEU、SAD。
- 根据[官方已知问题](https://github.com/CheyneyComputerScience/CREMA-D/blob/1658cd342dff90010aa843eaeebd53610a08b1dc/README.md)，对过短、画面错误、时长异常或连接多种情绪的四段视频成对排除音频和视频。片段为 `1076_MTI_NEU_XX`、`1076_MTI_SAD_XX`、`1064_TIE_SAD_XX`、`1064_IEO_DIS_MD`。清单中保留这些行，标记为 `excluded=1`。实际提取覆盖 91 名演员的 7,438 对片段，各类依次为 1,271、1,270、1,271、1,271、1,086、1,269。参考稿采用 7,442 段，比较时需要披露此差异。

## 2. 环境和原始文件

本次在已有的项目开发环境中运行，Python 3.11、PyTorch 2.4.1+cu124、NumPy 2.3.0、SciPy 1.17.1、requests 2.34.2。以下命令假定已安装项目基础依赖。视频使用 CPU 版 ONNX Runtime，视频提取器自动识别 `models/video/python`。音频侧用 `PYTHONPATH` 加载 `models/audio/vendor`。离线单元测试使用合成数据检查预处理和缓存校验，无需下载媒体或权重。

```bash
set -eu
umask 077
out=outputs/crema-v1
raw="$out/raw"
audio="$out/models/audio"
video="$out/models/video"
mkdir -p "$raw" "$audio" "$video"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -m unittest tests.test_crema_features -v
python -m pip install --target "$audio/vendor" --only-binary=:all: --no-deps \
    transformers==4.46.3 tokenizers==0.20.3 huggingface_hub==0.26.5 \
    safetensors==0.5.3 PyYAML==6.0.2 regex==2024.11.6
python -m pip install --target "$video/python" --only-binary=:all: --no-deps \
    opencv-python-headless==4.11.0.86 onnxruntime==1.23.2 onnx==1.17.0 \
    protobuf==5.29.5 flatbuffers==25.9.23 humanfriendly==10.0 coloredlogs==15.0.1
export PYTHONPATH="$PWD/$audio/vendor${PYTHONPATH:+:$PYTHONPATH}"
```

本次官方索引来自 GitHub 的 `master` 快照。为避免后续分支更新影响复现，命令以固定提交取索引。GitHub 生成的压缩包目录前缀和打包时间可能变化，逐片校验采用存储在官方指针中的摘要。镜像存在本地时跳过重复下载。文件校验失败时应先排查损坏或版本变动，切勿仅修改预期摘要。

```bash
fetch_crema_file() {
    if [ ! -f "$1" ]; then
        curl --fail --location --retry 4 --output "$1.part" "$2"
        mv "$1.part" "$1"
    fi
}
rev=1658cd342dff90010aa843eaeebd53610a08b1dc
fetch_crema_file "$raw/pointers.zip" "https://codeload.github.com/CheyneyComputerScience/CREMA-D/zip/$rev"
fetch_crema_file "$raw/audio.zip" https://www.kaggle.com/api/v1/datasets/download/ejlok1/cremad
if [ ! -f "$raw/video.zip" ]; then
    python -m experiment.crema.download
fi
python -m experiment.crema.source audio
python -m experiment.crema.source video
python -m experiment.crema.source manifest
sha256sum "$raw/pointers.zip" "$raw/audio.zip" "$raw/video.zip" "$out/manifest.csv"
```

| 文件 | 本次运行的 SHA-256 |
|---|---|
| `raw/pointers.zip`，官方 master 快照 | `80a805c5c9c089aab9c3739c5155edf21b6581447afd206727fb7a1a75fc9389` |
| `raw/audio.zip` | `86091616af4b388b306b0c68c38c95023e9064aa4a704768663f368e7b87ca87` |
| `raw/video.zip` | `3c56da3f92faa44f02f0030b2c00aaffe1a329e8ca25de170ef3c90e85812ae6` |
| `manifest.csv` | `bf1bc25554b5030bd33ac355530dfccc864aac83dc20d95f636171aeadefcc79` |

## 3. 冻结模型及校验

[Microsoft WavLM Base+](https://huggingface.co/microsoft/wavlm-base-plus) 的两个配置文件来自固定主线版本。推理权重采用该仓库 [PR 2 的 safetensors 版本](https://huggingface.co/microsoft/wavlm-base-plus/discussions/2)。下面下载的原始 PyTorch 文件仅用于校验，`verify_conversion` 读取存储记录并逐一比对 248 个张量的原始字节，不反序列化该文件中的模型对象。编码仅加载 safetensors。

参考稿第 5 页指定 EmotiEffNet-B0 和人脸裁剪，没有指明具体检查点或检测器。本次选用 [EmotiEffLib 的 enet_b0_8_best_afew](https://github.com/sb-ai-lab/EmotiEffLib/blob/main/models/affectnet_emotions/onnx/enet_b0_8_best_afew.onnx) 和 [OpenCV Zoo 的 YuNet 2023mar](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)。前者通过 jsDelivr 读取官方仓库内容并核对 Git 对象 `d87faf71e8756d68c701ffd88b4cde4be460f57d`，后者与 OpenCV 官方 Git LFS 指针一致。预处理及输出层遵循 [EmotiEffLib 1.1.1](https://pypi.org/project/emotiefflib/1.1.1/) 的 ONNX 路径。软件授权参见 [EmotiEffLib 代码许可证](https://github.com/sb-ai-lab/EmotiEffLib/blob/main/LICENSE)和 [YuNet 许可证](https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/LICENSE)。

```bash
base=https://huggingface.co/microsoft/wavlm-base-plus/resolve
main=4c66d4806a428f2e922ccfa1a962776e232d487b
safe=98fd61b9c652129c839c0a25a05987d8f59256a4
for f in config.json preprocessor_config.json; do
    fetch_crema_file "$audio/$f" "$base/$main/$f"
done
fetch_crema_file "$audio/model.safetensors" "$base/$safe/model.safetensors"
fetch_crema_file "$audio/microsoft.bin.download" "$base/$main/pytorch_model.bin"
fetch_crema_file "$video/enet_b0_8_best_afew.onnx" \
    https://cdn.jsdelivr.net/gh/sb-ai-lab/EmotiEffLib@main/models/affectnet_emotions/onnx/enet_b0_8_best_afew.onnx
fetch_crema_file "$video/face_detection_yunet_2023mar.onnx" \
    https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
python - <<'PY'
from experiment.crema.audio import MODEL_DIR, FILES, check_digest, verify_conversion
from experiment.crema.video import MODEL_DIR as video, SHA256
for name, digest in FILES.items():
    check_digest(MODEL_DIR / name, digest)
for name, digest in SHA256.items():
    check_digest(video / name, digest)
print(verify_conversion(MODEL_DIR / "microsoft.bin.download"), "tensors verified")
PY
```

| 模型目录中的文件 | SHA-256 |
|---|---|
| `audio/config.json` | `fea6df1c2700a3954fc07e70588aecc9055eeb28db2ff57151a2db0d19180ed4` |
| `audio/preprocessor_config.json` | `99272fe8ccfab114b68b478681ea47ee3a1ce62bb788cb92dd6e4f69fb1f1da2` |
| `audio/model.safetensors` | `1a252e49ddf1897f1f07f0d73c2a7cca86a05b0ad8d0189a6edc0ad3e55f1ae6` |
| `audio/microsoft.bin.download` | `3bb273a6ace99408b50cfc81afdbb7ef2de02da2eab0234e18db608ce692fe51` |
| `video/enet_b0_8_best_afew.onnx` | `7aa2ea31c1311f4f8aa9d3fdb085d418dd4e7a48c4b9ed41df8c044f91d0213f` |
| `video/face_detection_yunet_2023mar.onnx` | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |

## 4. 按同一清单提取和检查

音频转为单声道 16 kHz，短于三秒时重复拼接，截取前 48,000 个采样点。按照参考稿的标准化描述，显式启用 `do_normalize=True`，覆盖处理器默认值。冻结 WavLM 最后一层输出 149×768。

视频按实际解码帧数取包含首尾的六个等距位置，以 `np.rint` 取最近的整数帧。YuNet 阈值为 0.6，按比例缩放至宽度最多 320 像素，未检出时尝试原尺寸和宽度最多 224 像素。选择置信度最高的检测框，以框中心和长边的 1.1 倍裁剪正方形，边界截断。漏检时沿用时间上最近的已检出采样帧的框，距离相同取较早帧，仍裁当前帧。如果六帧全部漏检，扫描其余帧找到首个检测框。整段无人脸则终止并报错。原始画面裁剪后按 RGB 顺序缩放至 224×224，除以 255 并按 ImageNet 均值、标准差归一化。取最终 Gemm 分类层之前的特征，每段输出 6×1,280。

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -m experiment.crema.extract audio --device cuda --batch 8
python -m experiment.crema.extract video --workers 12
python - <<'PY'
from experiment.crema.extract import batches, check
for key in ("audio", "video"):
    n = sum(len(check(key, offset, rows)) for offset, rows in batches())
    if n != 7438:
        raise ValueError((key, n))
    print(key, n, "clips verified")
PY
```

音频提取脚本将 PyTorch 的 CUDA 缓存分配器上限设为显卡容量的 5%，此上限不涵盖 CUDA 上下文等额外开销。启动时空闲显存低于 2,100 MiB 或后续批次开始前低于 700 MiB 会中止。无可用 GPU 时可用 `--device cpu`。视频采用 12 个单线程 CPU 工作进程，降低 `--workers` 可减少资源占用。数值可能随运行环境及批处理方式略有差异。

两个分支按同一个有序片段清单每 64 段保存一批，各 117 批。`features/audio` 与 `features/video` 中各批次保留 float32 数组及对应 JSON，记录片段次序、文件 SHA-256 和运行信息。重跑同一配置时会校验已有批次的片段次序、摘要、维度、类型与有限值。若改动模型或预处理方式，请使用独立的输出目录或仓库副本，避免复用原来的缓存。
