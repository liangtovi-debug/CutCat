# CutCat Studio 媒体导入与轨道基础改进

本轮基于 CutCat Studio 现有代码独立实现，并已在可写 Windows 11 实机完成研究目录核验、缺陷修复、完整 `pytest` 回归、冻结包构建自检与桌面 8 项实操验收（未复制任何第三方闭源代码、二进制模型或资源）。

## 已实现与实机补齐修复

### 媒体导入

- 用户选择文件后立即显示“正在读取媒体… · {文件名}”的不可交互占位卡（已补齐 `zh-CN` 本地化词条）。
- 占位卡不属于 `Project.media`，不能选择、拖拽或加入时间线（Windows 11 实机双击占位卡验证不可入轨）。
- `ffprobe` 和元数据解析仍在后台执行，成功后原位替换为真实媒体卡。
- 取消、失败、项目会话切换或过期任务均立即清理占位卡（已补齐 `job.finished` / `job.failed` / 会话切换清理钩子及回归测试）。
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

新增 `lumen.portrait_effect_state`。它只定义本地人像效果的可控状态机，不包含任何第三方闭源代码、模型或资源。

状态流转为：

`idle → detecting → tracking → rendering → ready`

异常和取消可从检测、跟踪、渲染阶段进入 `error` 或 `cancelled`。错误、进度和 clip ID 都是结构化字段，后续本地渲染器可接入。

## 测试与实机验证

新增与扩展：

- `tests/test_media_bins_ui.py::test_import_stages_noninteractive_placeholder_before_probe`
- `tests/test_media_bins_ui.py::test_import_placeholder_clears_on_failure_and_project_switch`
- `tests/test_media_track_contract.py`（已同步登记至 `scripts/windows_full_costs.json`）
- `tests/test_portrait_effect_state.py`（已同步登记至 `scripts/windows_full_costs.json`）

已在 Windows 11 实机通过：

```powershell
python -m pytest -q tests/test_media_bins_model.py tests/test_media_bins_persistence.py tests/test_media_bins_signal.py tests/test_media_bins_ui.py tests/test_media_bins_workflow.py tests/test_media_track_contract.py tests/test_portrait_effect_state.py tests/test_track_edit_locks_model.py tests/test_timeline_audit_regressions.py tests/test_davinci_wheels_mask_fxtrack_compound.py tests/test_i18n_coverage.py tests/test_desktop_ci_policy.py tests/test_sound_library.py
```

结果：**473 passed, 0 failed**；另加本地模型中心与组件安装回归 **48 passed, 9 skipped（macOS 专属项）**，合计 **521 passed, 0 failed**。

## 回滚边界

- 媒体占位功能可通过回滚 `lumen/ui_media_bins.py` 和对应 UI 测试撤回，不改变项目文件格式。
- 人像状态机是独立新模块，删除该模块及测试不会改变既有项目文件格式。
- 没有引入第三方闭源代码、模型、素材或网络服务。
