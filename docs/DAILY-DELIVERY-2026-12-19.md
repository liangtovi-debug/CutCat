# CutCat 今日交付汇报

## 交付范围

今天完成了 P0 实时代理、轨道混音、人像跟踪基础、MODNet 无绿幕抠像、代理媒体注册和更新提醒，并重建了 Windows 原生包。

## 已完成内容

### 实时代理播放

- Quick Monitor 连续衔接有界代理窗口
- 窗口结束后自动准备下一段，不再强制停在第一个短区间
- 保留 source fingerprint、revision 和取消机制
- 复杂效果使用 bounded final proxy，仍不是完整 GPU compositor

### 轨道混音器

- Mixer 对话框
- 主输出增益
- 每条音频轨基础增益
- L/R 电平表和峰值保持
- 轨道批量增益一次撤销

当前轨道推子调整的是本轨片段基础增益，还不是独立的 audio bus。

### 人像跟踪

- YuNet 跨帧匹配
- 确定性 track ID
- 短暂丢脸容忍
- 贴纸关键帧转换
- 限定器窗口关键帧转换
- 字幕中点定位转换

字幕已加入可选 tracking keyframes，并由 drawtext 生成逐帧位置表达式。Caption 面板新增“字幕逐帧跟随人脸”，会读取字幕区间视频帧、检测人脸并保存一次可撤销的跟踪结果。

### 无绿幕抠像

- 集成 MODNet ONNX portrait matting
- 模型文件 `lumen/assets/models/modnet_portrait_matting.onnx`
- `portrait_cutout` 片段效果
- preview 和 export 使用同一条 post-grade 链
- 真实 4K 素材首帧推理通过

当前输出是黑底前景提取，还不是透明 alpha 轨道或背景替换。

### 代理媒体

- source identity 代理注册表
- 源文件变化自动失效
- Proxy Media Manager
- Attach Proxy
- Detach Proxy

Generate Proxy、播放器自动切换和导出回原片仍需下一轮完成。

### 更新提醒

- 启动后异步读取 GitHub Release 元数据
- Help 菜单手动检查
- 状态栏新版本按钮
- 预发布版本排序

## 测试结果

### 目标功能回归

| 测试 | 结果 |
| --- | --- |
| 人像跟踪与绑定 | 4 passed |
| MODNet 抠像 | 2 passed |
| 代理媒体 | 2 passed |
| Mixer 与 Quick Monitor | 通过 |
| 更新提醒、i18n、命令目录 | 通过 |
| 两个远程工作副本针对性回归 | 各 22 passed |

### 完整测试

bounded runner 收集到 22,236 个测试节点。大部分 shard 通过，剩余 shard 因既有 UI 像素契约失败而停止。当前不能声称全量测试完全通过。

当前已知基线失败包括颜色参考 letterbox/wipe 像素期望和部分历史 UI 对齐契约。

## Windows 原生包

- 构建 commit `f09db04`
- native smoke `success: true`
- return code `0`
- smoke 耗时 `66.062s`
- ZIP 大小 `166,356,165 bytes`
- ZIP SHA-256 `e35a68c45336d161e3818dc481b9aa505ef531fe30d10e419bf707de17c52162`
- 包内包含 YuNet 和 MODNet 模型

## GitHub 推送

- CutCat `main` → `d250f3d`
- LumenEdit `feat/cutcat-studio-merged` → `1fa6ced`
- LumenEdit `main` 保持 `c3095bb`

本轮没有覆盖现有 GitHub Release 资产，只完成了源码推送、本机重建和 native smoke。

