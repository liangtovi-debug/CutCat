# CutCat 媒体导入与轨道基础改进

本轮基于 CutCat 现有公开代码实现。指定的 `G:\wink-research` 与
`G:\Claude\capcut_peek` 资料在当前云端环境不可用，因此本轮没有声称已读取或复制其中内容。

## 已实现

### 媒体导入

- 用户选择文件后立即显示“正在读取媒体”的不可交互占位卡。
- 占位卡不属于 `Project.media`，不能选择、拖拽或加入时间线。
- ffprobe 和元数据解析仍在后台执行，成功后原位替换为真实媒体卡。
- 取消、失败、项目切换或过期任务都会清理占位卡。
- 原有批量并行探测、单次事务提交和取消机制保持不变。

### 媒体库交互

- 单击只选中/预览媒体。
- 双击或拖拽仍是明确的入时间线动作。
- 首帧/缩略图由现有 `ThumbnailController` 异步补齐。
- 占位卡不能触发时间线编辑。

### 轨道基础契约

- `Project.timeline_rows` 固定为上层视频轨、下层音频轨。
- 视频素材只能放到视频轨，纯音频素材只能放到音频轨。
- 调整层保存在独立 FX 轨集合，不参与媒体拖放。
- 新增纯模型回归覆盖跨轨拖放拒绝和调整层隔离。

### 人像效果接口

新增 `lumen.portrait_effect_state`。它只定义本地人像效果的可控状态机，不包含 Wink 或任何第三方闭源代码、模型或资源。

状态流转为：

`idle → detecting → tracking → rendering → ready`

异常和取消可从检测、跟踪、渲染阶段进入 `error` 或 `cancelled`。错误、进度和 clip ID 都是结构化字段，后续本地渲染器可接入。

## 测试

新增：

- `tests/test_media_bins_ui.py::test_import_stages_noninteractive_placeholder_before_probe`
- `tests/test_media_track_contract.py`
- `tests/test_portrait_effect_state.py`

精确命令：

```bash
python -m pytest -q tests/test_media_bins_ui.py::test_import_stages_noninteractive_placeholder_before_probe tests/test_media_track_contract.py tests/test_portrait_effect_state.py
```

本轮云端环境没有可用的 Windows/macOS checkout，因此上述命令尚未运行。不得把新增测试文件视为已通过。

## 回滚边界

- 媒体占位功能可通过回滚 `lumen/ui_media_bins.py` 和对应 UI 测试撤回，不改变项目文件格式。
- 人像状态机是独立新模块，删除该模块及测试不会改变既有项目文件格式。
- 没有引入第三方闭源代码、模型、素材或网络服务。
