# 啮齿类动物行为学分析平台

基于 **PyQt5 + YOLO** 的大鼠/小鼠行为学视频分析软件，支持六种范式：
**EPM**（高架十字迷宫）、**OFT**（旷场实验）、**Barnes**（巴恩斯迷宫）、**NOR**（新物体识别）、**TST**（悬尾实验）、**FST**（强迫游泳实验）。

提供自动追踪、分区判定、行为指标计算、轨迹/热图可视化与 Excel/图表导出。

## 目录结构

| 目录 | 说明 |
|---|---|
| `behavior_main/` | **统一平台（主力应用）**：启动器选择六种范式，每个范式一个模块 |
| `behavior_recorder/` | **行为记录与分析仪（独立应用，英文界面）**：录制 / 素材库 / 分析三个页签，支持录制时实时分析、Arduino TTL 硬件触发；覆盖 EPM/OFT/Barnes/NOR 四种范式 |
| `epm_analyzer/` | 旧版独立 EPM 应用；其 `model/` 目录同时是统一平台的 EPM 模型来源，**不可删除** |
| `oft/`、`NOR/`、`barnes_maze/` | 旧版单文件应用（oft 为 Tkinter + 中文界面）；其模型目录同时被统一平台引用 |
| `fit.py` | 独立命令行工具：从 YOLO 分割掩码拟合 EPM 十字 ROI（`python fit.py --help`） |

> `behavior_recorder/` 完全独立，不得 import 其他目录的代码；`behavior_main/` 只从旧目录加载模型权重，不加载代码。

## 环境要求

- Windows + Python 3.x
- 依赖（手动安装，无 requirements.txt）：

```bash
pip install PyQt5 opencv-python numpy pandas scipy matplotlib openpyxl ultralytics
# 可选：reportlab（文档生成）、psutil、tensorrt（TensorRT 引擎一键导出）
```

- GPU 加速：先按 `oft/requirements-cuda.txt` 从 cu121 索引安装 PyTorch。

## 快速开始

### 统一平台（behavior_main）

必须在 `behavior_main/` 目录内运行（相对导入不打包）：

```bash
cd behavior_main
python main.py
```

### 行为记录仪（behavior_recorder）

```bash
cd behavior_recorder
python main.py                  # 正常启动
python main.py --test-source    # 合成运动目标摄像头，无硬件跑通全流程
```

无 Arduino 时自动降级为状态栏提示，不影响录制。

## 验证与测试

```bash
cd behavior_main      && python _verify_imports.py          # 导入链冒烟测试（无需 GUI）
cd behavior_recorder  && python _verify_imports.py          # 同上
cd behavior_recorder  && python smoke_test.py               # 无头端到端：录制→素材库→分析→导出
cd behavior_recorder  && python integration_test.py         # 完整 GUI 集成测试（需显示环境）
cd behavior_recorder  && python arduino_test_gui.py         # Arduino TTL 离线诊断
```

## 打包 Windows exe

```bash
cd behavior_main
build_exe.bat    # PyInstaller（onedir），需 yolo conda 环境，耗时 5–15 分钟
```

产物：`dist/BehaviorPlatform/BehaviorPlatform.exe`（onedir 而非 onefile：torch+CUDA DLL 数 GB）。
构建产物（`build/`、`dist/`、`build_log.txt`）已加入 `.gitignore`，可随时重建。

## 模型文件

| 应用 | 权重 | 位置 |
|---|---|---|
| behavior_main | `mouse.pt` + `field.pt`（EPM） | `epm_analyzer/model/`（代码硬编码，勿移动） |
| behavior_main | OFT / Barnes / NOR | `oft/MODEL/best.pt`、`barnes_maze/model/best.pt`、`NOR/model/best.pt` |
| behavior_recorder | 全部自带 | `behavior_recorder/models/`（相对路径，整个文件夹可整体拷贝） |

- TensorRT `.engine` / `.onnx` 为运行时从 `.pt` 导出的机器相关产物，已 gitignore；缺失时自动回退 `.pt`。
- 引擎只在推理所在的机器上生成，不要跨机器拷贝。

## 旧版应用

各自目录内运行：`oft/` → `python main-gui.py`；`epm_analyzer/` → `python main.py`。
`NOR/`、`barnes_maze/` 为单文件脚本。旧目录主要作为模型存放处与历史参考保留，新功能一律开发在 `behavior_main/` 或 `behavior_recorder/`。

## 文档索引

- [CLAUDE.md](CLAUDE.md) — 架构深度说明（模块结构、数据流、坑）
- [AGENTS.md](AGENTS.md) — AI 代理工作指引（精简版）
- [behavior_recorder/PRD.md](behavior_recorder/PRD.md) — 记录仪产品需求文档
- [oft/CLAUDE.md](oft/CLAUDE.md) — 旧版 OFT 应用说明
