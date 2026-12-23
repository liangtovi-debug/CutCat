# 美颜面板的 AI 分区与变色

选中一个视频片段，在「美颜」展开「AI 分区与变色」。两套功能可分别启用。软件只读取本机已导入的模型，不自动下载。下列模型和独立推理环境均不随应用分发。

## 五官分割

1. 在 [EasyPortrait ONNX 模型库](https://huggingface.co/sadzip/EasyPortrait-ONNX/tree/19e22b9d1bfd87e67b82e4b2749405686aeecba2) 获取 `segformer_b0_fp_512.onnx`。这是 [EasyPortrait 项目](https://github.com/hukenovs/easyportrait) 权重的第三方 ONNX 转换版。使用前请核对模型库和原项目的使用条件。
2. 点击「导入五官分割模型」，选中原文件。勾选「眼眉、唇部和牙齿分区」，再调整亮眼、眉色、唇色或美牙。
3. 五官分区通过随应用安装的 OpenCV 在本机推理。选择指定人像时只解析目标脸部。没有检测出牙齿时，美牙不会把整片嘴唇染白。

模型 SHA-256 为 `6be671f5cd146ecaebc982d6f2598889e804bb3cb90a619fb95842afb7d22d0b`。

## 六类人像分区

1. 查看 [Google Image Segmenter 模型说明](https://ai.google.dev/edge/mediapipe/solutions/vision/image_segmenter)，获取 [Selfie Multiclass 256 × 256 v1](https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite)。点击「导入六类人像模型」。
2. 在独立 Python 3.12 虚拟环境中安装 [LiteRT](https://pypi.org/project/ai-edge-litert/2.5.0/)。以下是 Windows 示例。

   ```powershell
   py -3.12 -m venv "$HOME\CutCat\portrait-runtime"
   & "$HOME\CutCat\portrait-runtime\Scripts\python.exe" -m pip install --only-binary=:all: ai-edge-litert==2.5.0 numpy==2.2.4
   ```

3. 点击「选择 LiteRT 环境」，指定该虚拟环境下的 `Scripts\python.exe`，确认后勾选「开启六类分区与肤色保护」。只选择自己信任的解释器和软件包。换电脑或重新启动应用后，需要重新选择解释器。
4. 选择头发、面部皮肤、身体皮肤、服装、背景或配饰，选择目标颜色并调节变色强度。此调整作用于整帧所有同类区域。关闭六类分区即可暂时停用变色。

模型 SHA-256 为 `c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0`。

## 运行和验证

模型经过固定文件长度与 SHA-256 校验，存放在用户主目录的 `CutCat/portrait-models`。项目只记录开关和颜色参数，不保存解释器路径。六类模型使用本机独立进程，通过管道接收 256 × 256 RGB 数据，并返回概率图。预览和导出调用相同的美颜函数。CPU 耗时取决于画面尺寸和人脸数量。

六类人像模型不提供眼睛或牙齿标签，这两类依赖单独的五官模型。边缘发丝、运动模糊、侧脸、遮挡、多人重叠和小脸可能影响分类。使用前请检查运动片段和导出结果。这些区域用于局部调节，不提供精细发丝透明度。

离线回归可执行 `python -m pytest tests/test_semantic_portrait.py tests/test_portrait_models.py`。
