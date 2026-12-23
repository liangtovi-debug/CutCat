# Windows DirectML 可选推理组件

本构建选项只供本地 Windows x64 验证。未完成应用发行许可、隐私告知和实际硬件验收前，请勿分发带此组件的草稿。开关默认关闭。基础包继续排除 ONNX Runtime，打包脚本不会访问网络、修改主虚拟环境或安装模型。

## 构建来源和范围

- [ONNX Runtime DirectML 1.24.4 的 PyPI 文件](https://pypi.org/project/onnxruntime-directml/1.24.4/#files) 选用 `onnxruntime_directml-1.24.4-cp312-cp312-win_amd64.whl`，SHA-256 为 `f2ecb68b7b7b259d2ef3112ae760149f9b5a1e7c0fbb73d539da6250a648a614`。每个允许进入打包环境的文件都须匹配预先锁定的字节数与 SHA-256。
- 仅包含 Python 推理接口、原生绑定、提供程序共享库、DirectML 及声明文件。Python 绑定已内置推理引擎，不额外收录 `onnxruntime.dll`、训练工具、示例模型或整个 site-packages。
- ONNX Runtime 使用 MIT 许可。随包保留 `LICENSE`、`ThirdPartyNotices.txt`、`Privacy.md` 和 `verified-inputs.json`。模型许可独立审核，此选项不新增模型。
- `DirectML.dll` 文件版本 1.15.4 适用 [Microsoft DirectML 的单独条款](https://www.nuget.org/packages/Microsoft.AI.DirectML/1.15.4/License)。第 1 和第 3 节限定平台、应用内分发和声明保留范围，不可将 DLL 单独对外发布。发行前应确认目标用途、出口限制、终端用户告知和第三方声明。
- [Windows 官方 ONNX Runtime 构建的隐私说明](https://github.com/microsoft/onnxruntime/blob/v1.24.4/docs/Privacy.md) 指出平台遥测默认开启。应用在创建会话前应调用 `onnxruntime.disable_telemetry_events()`，并复核实际版本的运行行为及 [Microsoft 隐私声明](https://aka.ms/privacy)。该调用不能证明所有系统组件均无遥测。

## 本地重现

从已安装打包依赖的干净源码版本运行。独立目录只提供原始 wheel 解出的文件，不要加入 `PYTHONPATH`。若构建解释器能直接导入其他版本的 `onnxruntime`，构建会停止。

另需从 [Microsoft.AI.DirectML 1.15.4 官方 NuGet 包](https://www.nuget.org/packages/Microsoft.AI.DirectML/1.15.4) 原样提取根目录的 `LICENSE.txt`、`LICENSE-CODE.txt`、`ThirdPartyNotices.txt`。将三份声明放入 `CUTCAT_DML_SITE` 下的 `directml-notices` 目录，或使用本地验证目录 `build/live-qa/dml-package/notices`。任一声明缺失或内容不匹配都会使可选构建停止。无需将 NuGet 包中的 DLL 或模型拷入打包环境。

```powershell
$env:CUTCAT_BUNDLE_DML = '1'
$env:CUTCAT_DML_SITE = (Resolve-Path 'build/live-qa/portrait/ort').Path
& ../.venv/Scripts/python.exe -B scripts/build_app.py
```

仅填写 `CUTCAT_DML_SITE` 不会启用打包。可在同一会话中独立启用已验证的 OCIO 选项。构建后清除进程环境中的开关即可恢复默认构建。

## 验收

1. 打包脚本检查 `dist/LumenEdit-Draft/_internal` 下原生文件的路径、数量、大小和散列，以及 `lumen/assets/licenses/onnxruntime-directml` 内的声明和输入回执。出现重复或替换的运行库立即终止。
2. 在未设置 `PYTHONPATH` 的目标机运行冻结程序，确认加载的是包内 DirectML，检查会话提供程序、实际节点执行日志和真实推理结果。仅列出 `DmlExecutionProvider` 无法证明 GPU 已工作。
3. 按 [DirectML 执行提供程序要求](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html) 使用兼容 DirectX 12 的设备、顺序执行和关闭内存模式。核验缺少合适设备或运行库时的明确降级。不可把 CPU 回退记录成 DirectML 成功。
