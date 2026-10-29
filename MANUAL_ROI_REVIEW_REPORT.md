# 手动标定 + ROI 链路 复查报告

- 复查对象：当前工作区**未提交**的改动（`AGENTS.md` + `behavior_main/modules/{epm,oft,barnes}/dialogs.py`
  + `behavior_recorder/analysis/{epm,oft,barnes}/dialogs.py`，共 +732 / −49 行），以及它们上下游的
  ROI 数据链路（dialog → widget → worker → analyzer → 展示/持久化）。
- 复查方式：逐行读代码 + 离屏（`QT_QPA_PLATFORM=offscreen`）实跑，共 **37 项行为断言**（合成 mp4、直接驱动
  handler）。脚本放在系统临时目录，**没有改动仓库任何代码**。
- 结论一句话：**新加的三个手动标定模式本身算得对**（EPM 的 mm/px、OFT 的 650 规范透视比例、
  Barnes 的 cm/px 都自洽，边界与退化输入也有防护），但**手动模式与旧 ROI 生命周期之间的接缝**、
  以及上一轮报告里那批“多视频 ROI 冲突”的代码级成因**依然原样存在**——如果现在感觉冲突没了，
  大概率是操作流程变了，不是代码修好了。

> 说明：上一轮写在仓库根目录的 `ROI_BUG_REPORT.md` 现在已经不在仓库里（根目录只剩 `AGENTS.md` /
> `CLAUDE.md` / `README.md`）。本轮把它的关键项逐条对照当前代码重新验证，结论见 §一。

---

## 摘要（按严重度排序）

| # | 严重度 | 问题 | 位置 |
|---|---|---|---|
| **P1** | 高 | EPM 清空视频列表不清 ROI/逐视频微调 → 新一批视频静默沿用旧标定（实测已复现越权复用） | `behavior_main/modules/epm/epm_widget.py:356` |
| **P2** | 高 | EPM 混分辨率批次：几何按比例缩放了，但 mm/px 没跟着换 → 距离/速度成比例错（实测 2 倍偏差） | `epm/roi_manager.py:184` |
| **P3** | 设计如此 | EPM 分割 Auto Fit 路径不设物理比例（scale=1.0）→ 距离/速度是像素单位（按你的确认：像素就是本意，已加提示文案，数值未改） | `epm/dialogs.py:711` |
| **P4** | 中高 | recorder EPM：`adjustments` 反序列化键没转 int → 保存后自动加载，逐视频 scale/rotate/offset 静默失效 | `behavior_recorder/analysis/epm/worker.py:292` |
| **P5** | 中 | recorder 把整批 EPM 的**按序号** ROI 存成 `<第一条视频>.roi.json` → 换批次/换顺序复用即错配 | `behavior_recorder/ui/analyze_tab.py:399` |
| **P6** | 中 | EPM “Auto Fit All” 后 `base_roi_manager` 变成某一条视频的拟合，却当全批兜底 → 失败视频用别人的 ROI | `epm/dialogs.py:785` |
| **P7** | 中 | recorder Barnes 标定只回传**当前一条**视频的 ROI → 多视频批次里其余视频被直接跳过（实测对话框里有 2 条，payload 只有 1 条） | `behavior_recorder/analysis/barnes/worker.py:177` |
| **M1** | 中 | EPM 手动画十字后，迷宫参数（臂宽/中心尺寸）改动变成**静默无效**，而十字几何恰恰依赖这两个值 | `epm/dialogs.py:1080` |
| **M2** | 中 | EPM 手动画十字后，“Auto Detect ROI（field.pt）”被永久挡住（缺 center_point_rel，且回不到取点模式） | `epm/dialogs.py:468` |
| **M3** | 中低 | Barnes 双击画圆的**第一击没有视觉反馈**，且这期间动半径 spinbox 会把圆心悄悄弹回上一个圆 | `barnes/dialogs.py:208,287` |
| **M4** | 中低 | Barnes 只点圆心后按 OK：新圆心被丢弃，存的是旧圆（实测 `roi_data` 圆心未变） | `barnes/dialogs.py:367` |
| **M5** | 低 | EPM 手工十字不校验 4 个方向是否真的分开 → 4 击挤在同一方向也能“成功”，得到一条 12 px² 的退化中心区 | `epm/dialogs.py:888` |
| **M6** | 低 | EPM 手工取点途中可以切视频，两次取点会混进同一个十字（实测圆心落在 (640,360)，但最后点的是 (640,480)） | `epm/dialogs.py:807,845` |
| **M7** | 低 | 手动画十字会**无提示地**清掉全部逐视频微调和分割拟合结果 | `epm/dialogs.py:944` |
| **P8** | 低 | OFT “Apply ROI to All” 取的是**第一条**已标定视频；worker 对缺失 ROI 的视频用硬编码 40 cm 自动检测 | `oft/oft_widget.py:494`、`oft/worker.py:182` |
| **P9** | 低 | Barnes 改圆盘直径后立即翻页：直径改动丢失（实测存 75，spin 已是 90） | `barnes/dialogs.py:367` |
| **U1** | 低 | EPM 提示 “Click scale bar start (or skip)”，但真跳过就建不出 ROI，OK 会被拒（实测 `is_calibrated=False`） | `epm/dialogs.py:964,1150` |
| **U2–U5** | 低 | 文档/一致性小问题（见 §三） | — |

> **修复状态（批次 1 + 批次 2，2026-10-16）**：已修 **P1、P2、P4、P5、P6、P7、P8、P9、
> M1、M2、M3、M4、M5、M6、U3**；P3 按你的决定维持像素单位（只加提示，未改数值）；
> **按“不影响分析的不用改”保留不动**：M7（语义保留，见 §八）、M8、U1、U2、U4、U5。
> 详细改动与验证见 §七、§八。

---

## 一、既有 ROI 链路问题（上一轮 A–M 的重新验证，**仍然存在**）

这几条就是你最初说的“多视频之间一直有 roi 冲突”的代码级成因，本轮逐条对照当前代码确认**未被修改**：

**P1（高）EPM `_clear_videos` 不清任何 ROI 状态。**
`behavior_main/modules/epm/epm_widget.py:356` 只清 `video_paths / video_list / all_results`。而
`base_roi_manager`、`roi_manager`、`per_video_adjustments`、`per_video_roi_managers`
（`epm_widget.py:50-53`）全部留着。对比另外两个模块是清干净的：OFT 清 `video_rois`
（`oft_widget.py:454`），Barnes 清 `roi_data / roi_data_by_video`（`barnes_widget.py:345`）。

实测（离屏构造 `EPMWidget`）：清空后填入一条全新视频 → `roi_manager.is_calibrated == True`、
`per_video_adjustments == {0: {...}}`、`per_video_roi_managers == {1: ...}`，且“Start”按钮**已点亮**。
也就是说新批次的第 1/2 条视频会按序号吃到上一批的 ROI 与微调参数——EPM 是唯一按**序号**索引 ROI 的模块，
这是所有跨视频串台的根。便宜修法：`_clear_videos` 里把四个状态一起清掉并复位 `roi_status_label` /
`btn_save_roi`（照 Barnes 抄即可）。

**P2（高）混分辨率批次：几何缩了、单位没缩。**
`epm/roi_manager.py:184` `scale_to_frame()` 把 zone 几何和 origin 按 `new_w/cal_w` 缩放，却把
`scale_x/scale_y` 原样拷过去（第 188-189 行）。mm/px 是“每像素多少毫米”，换了分辨率应当
`mm_per_px * cal_w / new_w`。实测：标定帧 640×480、另一条 1280×720，复用后 `scale_x` 不变，
而正确值应是它的一半 → 该视频的 `Total Distance (m)`、`Avg/Max Speed (cm/s)` 全部 **2 倍偏大**。
手动十字正是把所有视频都压到“共享 base ROI”这条路径上（它清空了 per-video 拟合），所以**手动模式让这个问题更容易踩到**。
注意勾选“Auto-adapt ROI to different resolutions”只是把几何一起缩放；**不勾**则几何不缩放（zone 直接错位），
两种设置下混分辨率批次都不成立。

**P3（高）分割 Auto Fit 不设物理比例。**
`epm/dialogs.py:711`（`_fit_segmentation_on_frame`）建 `ROIManager` 时只填 zones/origin，
`scale_x/scale_y` 保持默认 `1.0`（`epm/roi_manager.py:19`）。于是 “Auto Fit (Segmentation)” /
“Auto Fit All Videos” 之后，`TrackingAnalyzer.add_frame` 里的
`distance = sqrt((dx*scale_x)² + (dy*scale_y)²)` 实际把 **像素数当毫米数**用：
表格里 `Total Distance (m)` = 像素/1000，`cm/s` = 像素/秒/10，数值完全没有物理意义。
（顺带说明：新加的手动十字这条路径**反而设对了** `scale_x/scale_y = mm/px`，见 §四。）
危险组合：先 “Auto Fit All” 再对单条视频补一次手工十字 → 全批被换成 mm 比例（好事），
但若只对单条用分割拟合、其余用 base ROI，同一次导出里就会出现两种单位。

**P4（中高）recorder EPM 重载后逐视频微调失效。**
`behavior_recorder/analysis/epm/worker.py:292` `roi_payload_from_dict` 里
`per_video_roi` 的键转了 `int(k)`，`adjustments` 却没转（第 294 行直接 `data.get(...)`）。
`AnalysisThread._get_roi_for_video` 用 `self.per_video_adjustments.get(video_index)`（int）取值，
字符串键永远取不到 → 保存过 ROI 再自动加载时，所有逐视频的 scale/rotate/offset 静默归零。
一行修：`{int(k): v for k, v in ...}`。

**P5（中）按序号索引的 ROI 被存成“第一条视频”的文件。**
`behavior_recorder/ui/analyze_tab.py:399-430`：`_save_roi()` 写 `<video_paths[0]>.roi.json`，
`_try_load_roi()` 也只看第一条视频。EPM 的 payload（base + 序号键的 adjustments/per_video_roi）
**整批**塞进这一个文件；下次把这个文件当“这条视频的标定”给一批顺序/成员不同的视频用，
序号键就整体错配（这正是跨视频串台的另一个入口）。便宜修法：文件里存一份视频列表指纹
（路径或 名称+分辨率 列表），不匹配时拒绝自动加载并提示重新标定。

**P6（中）Auto Fit All 之后 base 是某一条视频的拟合。**
`epm/dialogs.py:785-791`：`base_roi_manager = per_video_roi_managers.get(current_index, first_mgr)`。
拟合失败的视频没有自己的 manager（worker 里回落到 base，`epm/worker.py:54-58`），
于是它们会**用别的视频的 ROI** 参与分析，界面上没有任何提示。

**P7（中）recorder Barnes：多视频只回传一条。**
`behavior_recorder/analysis/barnes/worker.py:177` 用的是 `dlg.get_roi_data()`（=当前视频那一份），
而不是 `dlg.get_video_rois()`（=整批）。对话框里辛苦标了 3 条，只有当前这条进入 payload；
`BarnesAnalysisThread` 对没有 ROI 的视频直接 `Warning: No ROI for X, skipping`（worker.py:92）跳过。
实测：对话框内标了 2 条视频，`get_roi_data()` 返回 1 条的 dict，`get_video_rois()` 返回 2 条。
（record_tab 的实时录制路径恰好需要“单条 payload”，`_rekey_live_payload` 取 `next(iter(...))`，
改成整批后该路径仍然正常——`record_tab.py:818`。）

**P8（低）OFT 的两个“兜底”会给出静默错误结果。**
`oft/oft_widget.py:494` 的 “Apply ROI to All” 用 `next(iter(self.video_rois.values()))`
——第一条已标定视频，而不是界面上正在看的这条；`oft/worker.py:182` / recorder 同款
对缺 ROI 的视频自动检测并把场地**硬编码当 40 cm**（`'arena_size_cm': 40.0`），
单位换算随之全错但日志里只是轻描淡写一句 Warning。

**P9（低）Barnes 直径改动只在按 OK 时对**当前**视频生效**（`barnes/dialogs.py:367-374`）。
实测：`diameter_spin` 从 75 改成 90 后直接翻页，存进 `video_rois` 的仍是 75。

---

## 二、本次手动标定新增代码里的问题

**M1（中）EPM 十字画完后，迷宫参数旋钮变成静默空操作。**
`_finish_manual_cross`（`epm/dialogs.py:859-949`）没有回填 `center_point_rel`，而
`_on_maze_param_changed`（`epm/dialogs.py:1080-1086`）以 `if self.center_point_rel:` 为门槛
→ 改 Center Size / Arm Length / Arm Width / Known Distance 一律无反应。
但十字的几何**恰恰**依赖 `center_size_spin`（hc）和 `arm_width_spin`（hw），
没有比例尺点时 mm/px 的兜底公式也用 `center_size/2 + arm_length`（第 882-883 行）。
实测：先画十字，再把 Arm Width 从 60 改到 120、Center Size 从 60 改到 120，zones 逐字节不变。
后果是“臂宽画不对 → 只能整条十字重画”，帮助文字里也没说“请先设好臂宽”。
便宜修法：十字的 4+1 个点已经存在 `manual_points_rel`，用它们 + 当前旋钮值重建即可
（把 `_finish_manual_cross` 里的建模部分抽成 `_build_manual_cross()`，参数变化时重调）。

**M2（中）EPM 十字画完后，field.pt 的 “Auto Detect ROI” 被永久挡住。**
`_auto_detect_roi` 第一句就是 `if not self.center_point_rel: 提示 "Please mark the maze center point first"`
（`epm/dialogs.py:468-471`），可手动路径之后 `calibration_mode == "done"`，
点击画面根本不会再进入取点模式（`_on_mouse_press`，第 951-991 行），
“1. Mark Center Point” 那几个 radio 也没有接任何 handler（第 197-203 行）→ 只能按 Reset 把十字一起清掉。
便宜修法：手工十字结束时把 `center_point_rel/center_point` 设成点击的圆心
（但要连同 M1 一起处理，否则随后的参数变化会按默认迷宫把十字覆盖掉）。

**M3（中低）Barnes 双击画圆：第一击无反馈 + spinbox 滞后。**
第一击只写 `_center`/`_radius=0`（`barnes/dialogs.py:291-296`），而 `_update_display` 的门槛是
`self._center and self._radius > 0`（第 212 行）→ 画面上什么都没画，用户以为没点上。
同时 `_sync_fine_adjust` 只在 `_apply_circle` 里调用（第 262 行），此刻三个 spinbox 还显示**上一个圆**
的值；实测第一击后 spin 仍是 (300,300,80) 而圆心已是 (320,240)。如果这期间动了半径 spin，
`_on_fine_adjust` 会用滞后的 `spin_cx/cy` 把圆心**弹回旧位置**（第 276-285 行）。
便宜修法：第一击后画一个待定圆心标记，并同步 spin（半径 0）。

**M4（中低）Barnes 只点圆心就按 OK：新圆心被丢掉。**
`roi_data` 只在 `_apply_circle` 里重建（第 248-264 行），`_on_accept` 仅补
`disk_diameter_cm` 和 `scale_cm_per_pixel`（第 367-374 行，且还带 `if self._radius > 0` 门槛）。
实测：已有圆 (300,300) r=120，双击模式下只点新圆心 (350,350)，按 OK 后 `roi_data['circle_center']`
仍是 (300,300)，而 `_center` 是 (350,350) → 存盘/应用到别的视频时用旧圆，且没有任何提示。

**M5（低）EPM 十字缺少方向合理性校验。**
只有 `if min(dists) < 10 or min(dists) <= hc * 1.05`（第 888 行）挡“离圆心太近”，
不检查 4 个方向是否真的分开。实测把 4 个“臂尖”都点在圆心正上方 1~3 px 内，仍被接受：
5 个 zone 建好，中心区平行四边形的面积只有 **12 px²**（理论应为 ~(2×35.4)²≈5000 px²），
后续分区统计基本全错也不报错。OFT 那条路径有面积校验（`_quad_area < 100` 拒绝），EPM 建议加
“对向轴夹角/相邻轴夹角”校验，不通过就退回重新取点（现成的重试分支就在第 889-894 行）。

**M6（低）EPM 取点途中切视频会混帧。**
`_switch_video`（第 807-822 行）不取消 `_manual_capture`，点全是按“当时那一帧”的相对坐标存的，
所以 A 帧点 2 个、B 帧点 3 个会合成一个十字。实测：640×480 上点了圆心 (320,240) 后按 Next，
在 1280×720 上点 (640,480) 作为“圆心”，最终 `origin` 落在 (640,360) —— 与最后一次点击差 120 px。
便宜修法：`_switch_video` 里把 capture 复位（OFT 的 `_load_current_video` 就是这么做的）。

**M7（低）手工十字无提示地清空全批逐视频状态。**
`epm/dialogs.py:944-945` 把 `per_video_params` 和 `per_video_roi_managers` 整体置空。
和 auto 路径行为一致，但手动十字的用户心理预期是“只补这一条视频”，
实际会把之前逐视频微调过的 scale/rotate/offset 和全部分割拟合结果一起丢掉（无确认、无日志）。
至少应在状态栏/日志说明一句，或只清掉与当前视频冲突的部分。

**M8（提示性）OFT 那个硬编码 650 是冗余的。**
`oft/dialogs.py:276-285`：`set_arena_corners(corners, arena_size_px=650)` 之后又手写
`scale_cm_per_pixel = arena_cm / 650.0`。**单位是对的**（见 §四实测），但这行其实永远会被
`OFTRoiManager.from_dict → compute_scale()` 重算覆盖（`oft/roi_manager.py:50-57,154-167`），
属于“多余的魔法数”：两个 650 必须一起改才不出事，改错一个还会被静默覆盖。建议直接删掉这行，
或从 `mgr.arena_size_px` 取值写。

---

## 三、设计/一致性上的“不合理”点（低）

- **U1** `epm/dialogs.py:964-967` 状态栏写 “Step 2: Click scale bar start (or skip)”，但真“skip”
  （只点了圆心）时 `_rebuild_base_roi()` 从未被调用（它只在第二个比例尺点落下时触发，第 975-980 行），
  实测 `base_roi_manager.is_calibrated == False`，按 OK 只会弹 “Please complete ROI calibration”。
  要么文案改成“必须点两个比例尺点，或改迷宫参数”，要么在跳过时按参数旋钮建默认 ROI。
- **U2** EPM 手工十字的**臂宽/中心尺寸来自旋钮而不是点击**（第 885-886 行），四点点击只决定
  方向与臂长；帮助文字没说这一点，也没说“请先把臂宽设对”（与 M1 合起来就是踩坑组合）。
- **U3** zone 顺序不一致：手工十字把 center 追加在最后（第 928 行），而
  `create_default_zones` 把 center 放第一个（`epm/roi_manager.py:36-42`）。`ROIManager.get_zone_at`
  是“先命中先返回”（`epm/roi_manager.py:80-84`），于是默认 ROI 下交叠处算中心、手工 ROI 下算臂。
  影响很小（交叠区本来很窄），但要统一建议以 center 优先。
- **U4** `AGENTS.md:54-58` 的 “Each calibration dialog also has a manual mode” 措辞偏宽：
  NOR（以及 TST/FST）并没有手动模式。建议改成 “The EPM/OFT/Barnes dialogs also have a manual mode…”。
- **U5** `AGENTS.md.bak` 仍在仓库根目录未跟踪（此前是你要求的备份，`git status` 每次都会带上它）。
  提交前建议删除或加进 `.gitignore`，避免误提交。

---

## 四、已验证**没问题**的部分（省得你重复怀疑）

1. **三个手动模式的数学与单位自洽**（离屏实测 37 项断言全过）：
   - EPM 手工十字：`scale_x = mm_per_px`（标定帧），有比例尺点时 = `known_distance/像素距离`
     （实测 300/320=0.9375 精确命中）；无比例尺点时 = `(center/2+arm)/平均臂长`（实测 1.17949=理论值）。
     与 `TrackingAnalyzer` 的 `dx*scale_x` 用法一致（实测 10 px → 10×scale_x mm）。四个臂多边形都能
     正确包含各自的臂尖点，中心平行四边形包含圆心。
   - OFT 四角：`scale = arena_cm/650` 且分析用的是**透视校正后坐标**（`get_corrected_position`），
     自洽。实测 400 px 见方场地 + 40 cm：图像上 100 px → 9.985 cm（±0.15%，来自 `arena_size-1`
     的 dst 约定，与 Hough 路径同款偏差，可忽略）；`is_in_square_area` / `is_in_center_area` 判定正常；
     蝶形点序（TL,TR,BL,BR 交叉）被面积校验挡下（算得 0 px²）。
   - Barnes：`scale = diameter/(2r)` 正确（75 cm / r=100 → 0.375 cm/px），两击、Auto Detect、
     拖拽三条路径统一走 `_apply_circle`，`r<=10` 会被拒绝并把 spin 回滚。
2. **JSON 往返没有类型坑**：手工十字的 polygon 坐标是 `np.float64`，但 `np.float64` 是 `float` 子类，
   `json.dump` 正常（实测 `save_config`/`load_config` 往返后 zone 数与 scale 精确一致；
   recorder 的 `_mgr_to_dict` 同理）。
3. **双侧同步完好**：`behavior_recorder/analysis/{epm,oft,barnes}/dialogs.py` 与
   `behavior_main/modules/*/dialogs.py` **逐字节一致**，只有 EPM 头部按约定不同（无 `import sys`、
   `APP_DIR` + `models/field.pt`）。
4. **仓库自带冒烟测试全绿**（当前工作区）：`behavior_main/_verify_imports.py`、
   `behavior_recorder/_verify_imports.py`、`smoke_test.py`、`integration_test.py` 都通过
   （0 error/fail）——即本次未提交改动没有破坏导入链与 recorder 主流程。
5. 手动十字路径正确地把 `per_video_params` / `per_video_roi_managers` 清空并切到
   “per-video → base 兜底”的取用顺序，与 worker 的 `_get_roi_for_video` 契约一致
   （`epm/worker.py:49-67`）。

---

## 五、建议的修复顺序（等你点头再动代码）

1. **P1**（3 行，EPM `_clear_videos`）→ 直接消灭“跨批次串台”的主入口。
2. **P4**（1 行，`int(k)`）→ recorder 保存/复用不再丢微调。
3. **P2 / P3**（EPM 单位）→ 决定“混分辨率”和“分割拟合”要不要给物理比例；
   这两条决定了 m/cm/s 数值能不能信。
4. **M3 / M4 + M1 / M2**（手动模式接缝）→ 都是十几行的本地改动。
5. **P7 / P5 / P6 / P8 / P9**（recorder 批处理与兜底行为）。
6. **M5 / M6 / M7 / U1–U5**（防护与文案）。

## 六、想跟你确认的几个问题

1. **混分辨率批次（P2）**：一次标定吃全批，是同机位同分辨率的固定场景吗？
   如果偶尔混分辨率，你希望“按帧自动换算 mm/px”，还是干脆在 UI 上禁止/警告？
2. **分割 Auto Fit 的单位（P3）**：这套路径本来打算用“像素”还是“毫米”？
   要改成毫米的话，得确定从拟合几何里怎么取物理跨度（用哪个旋钮值当基准）。
3. **recorder Barnes 批量（P7）**：Analyze 选项卡里多视频批量分析是预期用法吗？
   是的话我就把回传改成 `get_video_rois()`（实时录制路径不受影响）。
4. **手动十字的旋钮联动（M1/M2）**：你更想要哪种？
   (a) 画完十字后改臂宽/中心尺寸 → 用已点击的点**重建**十字；
   (b) 手动模式下把参数旋钮置灰，强制“先设参数再画”；
   (c) 保持现状，只补一句帮助文字。
5. 需要先动哪几条？我可以按上面顺序分小批提交，每批附离屏验证结果。

---

## 七、批次 1：已修项（2026-10-16，按你对四个问题的选择）

四个决定的落地方式：**① 混分辨率自动换算 mm/px；② 分割 Auto Fit 保持像素单位（不改数值，只加提示）；
③ recorder 不做多视频批量（改为明确提示会跳过）；④ EPM 十字按“用已点击的点重建”。**

| 已修 | 改动 | 位置 |
|---|---|---|
| **P1** | `_clear_videos()` 一并清空 `base_roi_manager` / `per_video_adjustments` / `per_video_roi_managers`，重建 `roi_manager`，复位 ROI 状态标签 + 禁用 `btn_save_roi` | `behavior_main/modules/epm/epm_widget.py:356-379` |
| **P2** | `scale_to_frame()` 现在让 `scale_x/scale_y` 按帧尺寸比例**反向换算**（几何各轴缩放的同一比例），混分辨率批次的距离/速度不再成比例错 | `behavior_main/modules/epm/roi_manager.py:184-201`、recorder 同名副本 |
| **P3** | 不改单位（按 ②）；在 “Cross fit / Auto-fit all” 状态文案与帮助文字里注明 px 单位 | `behavior_main/modules/epm/dialogs.py` |
| **P4** | `adjustments` 反序列化转 `int` 键（`per_video_roi` 原本就转了） | `behavior_recorder/analysis/epm/worker.py:292-297` |
| **P7** | 按 ③：`calibrate_roi` 保持单条 payload，但在列表含多条视频时弹窗说明其余视频会被跳过 | `behavior_recorder/analysis/barnes/worker.py:177-193` |
| **M1** | 抽出 `_build_manual_cross()`，新增 `_rebuild_manual_cross()`：迷宫参数（中心尺寸/臂长/臂宽/已知距离）变化时，用**已点击的 5 个点**重建十字；参数导致臂过短时保留旧 ROI 并提示 | `behavior_main/modules/epm/dialogs.py`（`_finish_manual_cross` / `_build_manual_cross` / `_on_maze_param_changed`） |
| **M2** | 十字成功后把点击的圆心写回 `center_point_rel/center_point`，field.pt 的 “Auto Detect ROI” 与画面中心标记恢复可用；非手动路径（参数化重建 / field.pt / 分割拟合）会清掉手动十字状态，避免两种 ROI 叠加 | 同上 + `_clear_manual_cross()` |
| **M6** | `_switch_video` 取消进行中的手动取点；已完成的十字随视频切换保留，并用**标定帧**记录（重建不会因切视频而算错像素）；重新画十字会重新绑定当前帧 | 同上 |
| **M3** | Barnes 双击第一击：保留预览半径（不再清零）、同步三个 fine-adjust spinbox、叠加待定圆心十字标记 | `behavior_main/modules/barnes/dialogs.py`（`_on_mouse_press` / `_update_display`） |
| **M4** | `_on_accept`：若已点圆心但未点边沿，用现有半径落定新圆心；若连半径都没有则弹窗说明“圆心单点不构成圆”，不再静默丢弃 | 同上 |

**验证（全部基于当前工作区）**

- 离屏行为断言 **39 项全过**：修复项 **21/21**（`P1` 清空后 Start 保持禁用；`P2` 2 倍/1.5 倍帧换算、
  同物理位移横竖两轴在两种分辨率下得到相同 mm；`M1` 臂宽 60→120 半宽 25.43→50.87 px、中心尺寸变化
  同时改 mm/px；`M2` `center_point_rel` 已回填；`M6` 取点途中切视频被取消、已完成的十字跨视频保留、
  新十字绑定 1280×720 帧；`M3` spinbox 跟随圆心；`M4` OK 保留新圆心）+
  回归 **18/18**（十字几何/覆盖/JSON 往返/“太近”拒绝重启不变；OFT 四角 100px=10cm 不变；
  Barnes 拖拽与 `r<=10` 回滚不变；两击路径经真实 `QMouseEvent` 端到端仍可用；recorder 镜像同行为；
  `P4` 键类型；`P7` 单条列表不弹窗）。
- 仓库自带冒烟测试 4 个全绿（`behavior_main/_verify_imports.py`、`behavior_recorder/_verify_imports.py`、
  `smoke_test.py`、`integration_test.py`）。
- 镜像同步：`behavior_recorder/analysis/{barnes}/dialogs.py` 与 `analysis/epm/roi_manager.py` 逐字节一致；
  `analysis/epm/dialogs.py` 仅剩文档化的头部差异（`import sys`/PyInstaller 分支 ↔ `APP_DIR` + `models/field.pt`）。
- 行尾：改动过的 4 个 `dialogs.py` 全部 CRLF；其余被改文件保持原有 LF（与仓库既有一致）。

**仍在清单上、等你决定**：P5（recorder 以第一条视频名保存整批按序号 ROI）、P6（Auto Fit All 后 base 是
某条视频的拟合）、P8（OFT Apply-to-All 取第一条 / 缺失 ROI 时硬编码 40 cm）、P9（Barnes 直径改动随翻页丢失）、
M5（EPM 十字缺方向合理性校验）、M7（手动十字清空全批微调无提示）、M8（OFT 冗余的 650 魔法数）、
U1–U5（含 AGENTS.md 那句 “Each calibration dialog …” 措辞）。

---

## 八、批次 2：按“不影响分析的不用改”筛选后的改动

筛选标准：**会不会让导出的数字/分区结果静默出错**。会 → 改；纯文案、纯冗余、纯卫生 → 不动。

### 已修（都直接影响分析结果）

| 已修 | 为什么影响分析 | 改动 | 验证 |
|---|---|---|---|
| **P5** | recorder 把 EPM **按序号**索引的整批 ROI 存成 `<第一条视频>.roi.json`，换批次/换顺序复用时序号错位 → 用错视频的 ROI 出结果 | ROI 文件新增 `"videos": [文件名...]` 指纹；`_try_load_roi` 发现列表不一致就**拒绝加载**并在日志说明（旧文件无指纹仍兼容） | 同列表可加载；把 `a,b,c` 换成 `a,c,b` 后拒绝并给出日志 |
| **P6** | Auto Fit All 里拟合失败的视频没有自己的 ROI，worker 会**回落到别的视频的拟合**继续算，界面无任何提示 | 拟合结束后统计缺拟合的视频，弹窗点名列出“这些视频将用 X 的共享 ROI 分析” | 3 条视频第 3 条拟合失败 → 弹窗含 `c.mp4` 与共享 ROI 来源 `a.mp4` |
| **P8** | (a) OFT “Apply ROI to All” 取的是 dict 里**第一条**已标定视频（Prev/Next 还会就地轮转 `video_paths`），会把 A 的场地框复制给 B → 场地/中心区判定全错；(b) 缺 ROI 时 worker 自动检测并把场地当 **40 cm**，非 40 cm 场地的 cm 距离/速度成比例偏 | (a) 改用界面上正在看的视频（`current_result.video_path`），无则退回第一条，并在日志里写明来源；(b) 自动检测时明确打印“assuming a 40.0 cm field（请标定 ROI 设定真实尺寸）”（两侧 worker 同步） | (a) 当前视频为 B → A 也拿到 B 的 ROI；(b) 两侧源码均含该提示 |
| **P9** | Barnes 改“Disk Diameter (cm)”只在按 OK 时对当前视频重算 scale，翻页/继续标定别的视频就丢 → `scale_cm_per_pixel` 还是旧的，cm 距离/速度错 | 连上 `valueChanged` → 立刻用当前圆重算 scale（两侧同步）；加载视频时用 `blockSignals` 避免重写 `roi_data` | 75→90 立即生效（scale 0.45）；翻页后仍存 90 |
| **M5** | 4 个臂尖点若挤在同一方向（或输错顺序），原来的校验只挡“太近”，会**照建 5 个退化 zone**，所有分区统计都是垃圾 | 新增方向校验：相邻臂夹 ≥30°、两对“对向臂”≥120°，否则退回重新取点（提示文案同步更新为 “points too close to the centre or overlapping”） | 4 点挤在 1~3 px 内 → 拒绝并重启；60° 夹角与常规倾斜场地仍通过 |
| **U3** | 手工十字把 center 追加在 zone 列表**最后**，而 `get_zone_at()` 先命中先返回 → 中心/臂交叠处被算成臂（默认 ROI 则是算中心），分区时间/次数有系统性差异 | 手工十字改为 center 排第一（与 `create_default_zones` 一致） | zone 顺序 = `center, open_north, open_south, closed_west, closed_east` |

### 按你的要求**保留不动**（不改变分析结果）

| 保留项 | 说明 |
|---|---|
| **M7** | 手动画十字仍会清空全批逐视频微调与分割拟合（与 auto / field.pt 路径行为一致，属于“重新标定即复位”的既定语义）；不改。唯一的残留是**没有提示**——若你也想要一句提示，说一声，一行文字即可。 |
| **M8** | OFT `_finish_corner_capture` 里 `arena_cm / 650.0` 是冗余写法（加载时会被 `OFTRoiManager.compute_scale()` 重算覆盖），实测单位正确（400 px 场地 + 40 cm → 100 px = 9.98 cm），无数字影响，不改。 |
| **U1** | “Click scale bar start (or skip)” 与实际不符（跳过比例尺点就没有 ROI、OK 会被拒），纯文案/流程体验，不改。 |
| **U2** | 手工十字的臂宽来自旋钮（帮助文字没写）。M1 修好后改旋钮会实时重建，实际陷阱已消失，仅剩文案，不改。 |
| **U4** | `AGENTS.md` 那句 “Each calibration dialog also has a manual mode” 措辞偏宽（NOR/TST/FST 没有），纯文档，不改。 |
| **U5** | `AGENTS.md.bak` 未跟踪（你此前要求的备份，且它是 LF，与 CRLF 的正式文件不同），纯仓库卫生，不改。 |

### 批次 2 验证

- 合并后的离屏套件 **34/34 全过**：批次 1 的修复（P1/P2/M1/M2/M3/M4/M6）与回归（十字几何/覆盖/mm 换算/
  JSON/太近拒绝、OFT 10 cm、Barnes 拖拽与回滚、真实 `QMouseEvent` 双击）全部保持通过，加上批次 2 的
  P5/P6/P8/P9/M5/U3 新断言 13 项。
- 4 个仓库冒烟测试全绿（含 recorder 的 `smoke_test.py` / `integration_test.py`，这两个覆盖了改动过的
  `analyze_tab` / `record_tab` 路径）。
- 镜像：`behavior_recorder/analysis/barnes/dialogs.py` 逐字节一致；`analysis/epm/dialogs.py` 仅剩头部差异；
  recorder 的 `analyze_tab.py` / `record_tab.py` / `oft/worker.py` 为就地小改（不属于可复制文件）。