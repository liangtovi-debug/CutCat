# CutCat 跨平台工程交换开发任务（交给 Antigravity）

## Naming requirement

The user-facing product and export entry point are **CutCat Studio（剪辑猫）**. Keep this name consistent in the export dialog, compatibility report, generated package metadata, documentation, and release notes. `LumenEdit-Draft` may appear only as a legacy internal identifier when required for backward compatibility.

## 目标

让 CutCat 每个项目都可以通过一次“导出工程”操作，生成一个跨软件工程交换包：

- Mac：Final Cut Pro
- Windows：Adobe Premiere Pro、DaVinci Resolve
- Windows：剪映的可用素材交接包

不要寻找或伪造一个不存在的“所有软件都直接打开的万能私有工程格式”。内部使用统一时间线模型，外部按软件自动生成适配文件。

## 用户体验

用户只点击一次：

文件 → 导出 → 工程交换文件

软件自动生成一个工程目录，不要求用户理解各软件格式差异。导出完成页要显示：

- 已生成哪些文件
- 哪些能力可编辑保留
- 哪些效果被预渲染
- 哪些效果未支持
- 哪些媒体缺失
- 打开导出目录

支持两种模式：

1. 引用原素材，生成轻量交换文件。
2. 创建可迁移工程包，按用户选择复制媒体，生成媒体清单和兼容性报告。

禁止覆盖原始素材、源项目和用户已有导出物。重复导出要自动递增版本号。

## 目标软件适配

### Final Cut Pro

使用公开 FCPXML，不生成或修改私有 .fcpbundle 数据库。

至少保留：

- 资源 ID和媒体 URI
- 项目分辨率、帧率、时间基准
- 视频和音频轨道
- 片段 offset、duration、start
- 裁切、分割、片段顺序
- 音频采样率、声道、音量、淡化和静音
- 基础位置、缩放、旋转、不透明度
- 标记、片段名、原始文件名

### Premiere Pro

不要直接把 FCPXML 1.x 当成 Premiere 原生可导入格式。Adobe 官方说明 Premiere 不能直接导入 FCPXML，需要转换为 Premiere 能识别的标准 XML。

实现 Premiere 适配器，优先输出：

- 标准 XML
- EDL 作为低风险备用
- 媒体包和兼容性报告

必须在 Premiere 真机验证，不把 XML 解析通过当成导入通过。

### DaVinci Resolve

Resolve 支持 XML、AAF、EDL，并支持 Final Cut XML。

实现 Resolve 适配器，至少输出：

- XML 或 FCPXML
- EDL
- 按能力增加 AAF 或 OpenTimelineIO

必须真机检查轨道、音频同步、时间码、媒体重连和基础变换。

### 剪映

不要伪造剪映私有工程文件。剪映官方说明目前不支持直接导入或导出其他第三方剪辑软件的项目文件。

第一阶段输出剪映可用的交接包：

- 分段视频或渲染后的成片片段
- 原始/处理后的媒体文件
- SRT 字幕
- 独立音频
- 标记和片段清单
- JSON 媒体清单
- 兼容性说明

不能声称这是原生剪映工程。

## 路径与安全

必须覆盖：

- Windows UNC 路径，例如 \\media-server\\rushes\\scene 01.mov
- Windows 盘符路径
- macOS 路径
- 中文、日文、韩文
- 空格、#、%、& 等特殊字符
- XML 转义和 URI 编码
- 离线素材、只读目录、重复文件名、非法输出目录
- 失败回滚，不能留下半截 XML 冒充成功

## 测试要求

自动测试至少覆盖：

- 单视频裁切、分割、删除、重排
- 多视频轨道和多音频轨道
- 音频采样率、声道、音量、淡化
- 24、25、29.97、30、50、59.94、60 fps
- Unicode、空格、特殊字符和 UNC 路径
- 连续导出三次，检查 ID、路径、版本递增和不覆盖
- 缺失媒体和重新链接报告
- XML 结构、资源引用、时间值、UTF-8
- 每项降级都能定位到片段或效果 ID

真机验收：

1. Mac 导入 Final Cut Pro FCPXML。
2. Windows 导入 Premiere 标准 XML 或 EDL。
3. Windows 导入 DaVinci Resolve XML/EDL/AAF。
4. Windows 用剪映验证素材包、SRT、音频和分段视频。
5. 检查时间线长度、帧率、画面尺寸、裁切、音频同步和媒体重连。
6. 检查重复导出的两个版本都能打开。

没有目标软件的环境只能做结构验证，不能宣称真机兼容。

## 代码交付要求

- 先审计现有 FCPXML/EDL writer、资源 ID、时间换算和导出菜单。
- 建立独立的工程交换服务层，不和普通 MP4 导出耦合。
- 保留现有入口，扩展为“工程交换文件”。
- 对无法映射的 Live FX、复杂蒙版、液化、美颜、神经网络效果提供保留提示或预渲染选项，不能静默丢失。
- 增加 docs/ 说明、fixture 和回归测试。
- 运行针对性测试，并记录实际通过和阻塞。
- 不把源码声明当成已验收能力。
- 只同步到用户私有仓库 liangtovi-debug/LumenEdit 的 feat/mac-native-verified 分支，提交消息带 [skip ci]，不要强推，不要公开发布。
- 如果遇到 Git 合并锁或缺失构建 receipt，先记录阻塞，不要删除用户文件、原始素材、配置或凭据。

## 完成定义

只有以下条件全部满足，才能说跨平台工程交换完成：

- 软件内有稳定、可重复的导出入口
- 工程交换文件结构测试通过
- 路径、时间线、视频、音频和重复导出测试通过
- 导出失败不破坏原项目和原始素材
- 至少一次在 Final Cut Pro、Premiere Pro、DaVinci Resolve 真机导入验证
- 剪映交接包可实际使用
- GitHub 私库保存源码、测试、文档和提交 SHA
- 未支持的能力明确列出
