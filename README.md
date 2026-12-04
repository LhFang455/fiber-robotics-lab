# 光纤机器人传感仿真实验室

当前版本：**v0.5.0** · [版本更新说明](docs/releases/v0.5.0.md)。

一个本地运行的 Streamlit 教学实验室，覆盖点式/准分布式 FBG、分布式 Rayleigh/OFDR、φ-OTDR/DAS、Brillouin、Raman、偏振与干涉传感，并将它们用于机器人抓取、触觉、足底平衡、形状重建和结构健康监测。

## Windows 便携版

从 [v0.5.0 发布页](https://github.com/LhFang455/fiber-robotics-lab/releases/tag/v0.5.0) 下载 `fiber-robotics-lab-v0.5.0-windows-x64.zip`，完整解压后，双击其中的 `光纤机器人实验室.exe`。请保留旁边的 `_internal` 文件夹。便携版内置 Python 和三维资源，使用系统的 Microsoft Edge WebView2 Runtime。缺少运行时的电脑可从[微软 WebView2 下载页](https://developer.microsoft.com/microsoft-edge/webview2/)获取 x64 Evergreen 独立安装程序，在离线电脑安装一次。

实验数据可通过页面的下载按钮另存到本机。关闭桌面窗口会同时结束它启动的本地服务。

要在下次启动时继续，在弯曲标定、连续体形状、结构健康、三维抓取、分布式感知或偏振与干涉页顶部点击 **保存当前实验**。重新打开桌面版，在侧栏 **实验存档 → 打开本机实验存档** 选择保存的 JSON。连续体形状会回到所选纤芯和沿程节点，分布式感知会恢复空间测点、DAS 双采样率和温补设置。有基线 A 的实验会恢复与当前 B 的对照。三维抓取会恢复姿态、物体位置和任务进度。

如需从源码重新打包，在 Windows x64 上进入项目目录，运行以下命令。生成的 ZIP 位于 `dist`。

```powershell
py -3.12 -m venv .venv-desktop
.\.venv-desktop\Scripts\python -m pip install -r desktop/requirements.txt
.\.venv-desktop\Scripts\python desktop/build_windows.py
```

## 网页版本地打开

本项目为本地运行的 Streamlit 应用，GitHub 页面本身不承载在线演示。请在已安装 Python 3.10+ 的终端中执行。以下给出使用内置 `venv` 的完整命令；若使用其他虚拟环境工具，只需按该工具的方式创建并激活环境，再执行对应代码块中的安装和启动命令。

macOS/Linux：

```bash
git clone https://github.com/LhFang455/fiber-robotics-lab.git
cd fiber-robotics-lab
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Windows PowerShell：

```powershell
git clone https://github.com/LhFang455/fiber-robotics-lab.git
cd fiber-robotics-lab
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

命令完成后，终端会显示本地访问地址；通常在浏览器打开 `http://localhost:8501` 即可。若已通过网页下载 ZIP，可解压后进入项目目录，跳过 `git clone` 命令后继续执行。

若需要复现本项目已经验证的精确 Python 包版本，可将安装命令改为：

```bash
python -m pip install -r requirements-verified.txt
```

环境激活后，上述安装与启动命令在各平台一致。浏览器打开后，可在左侧统一设置温度变化、波长测量噪声和随机种子。推荐按以下路径体验：

### 已验证环境与测试条件

v0.4.0 记录的验证环境为 macOS 26.6.2（Apple Silicon）、Python 3.13.9、NumPy 2.4.6、Plotly 6.7.0、Streamlit 1.58.0、pytest 9.0.3。本地修订版的测试环境为 Windows、Python 3.12.15 和固定依赖。标定页的拖动、位置锁定、键盘、预设和基线联动均在 Chromium 中验证。

在项目根目录、已激活 Python 环境且已安装 `requirements.txt` 的前提下，可执行下列测试；测试不依赖浏览器或网络，但要求仓库中的本地 Three.js 文件保持完整：

```bash
python -m pytest tests -p no:cacheprovider
```

在 Windows PowerShell 下，请先执行 `$env:PYTHONUTF8 = "1"`，确保读取中文测试资料的子进程也使用 UTF-8。

GitHub Actions 配置会使用 `requirements-verified.txt` 运行 Ruff 与完整测试。本仓库包含的第三方运行时及外部兼容工具边界见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。项目自身的开源授权仍需在公开分发前单独确定。

1. **基础标定与解调**：比较原始波长、温度补偿、故障诊断与解调输出。
2. **手部抓取与触觉**：完成二维/三维抓取并比较多材质接触模式。
3. **足底感知与装配**：联系六区载荷、CoP 反演与空载装配筛查。
4. **形状与结构监测**：比较连续体重建与点式异常定位。
5. **分布式光学与数据**：比较分布式、偏振/干涉机制并完成八列数据检查。
6. **电子皮肤与多模态感知**：从三轴触觉单元推进到 FBG 光学皮肤、压力场重建和动态滑移判别。

## 中英文切换

侧栏顶部的 **英文 / Chinese (Simplified)** 按钮可切换全站界面，包括图表、三维演示与文本报告。切换保留实验参数和座谈进度；英文采用统一的专业表述。也可通过 `?lang=en` 直接进入英文版。JSON 实验配置保留原格式，便于跨语言导入。使用与维护说明见 [中英文界面](docs/BILINGUAL.md)。

## 领域实验室地图

| 编号 | 领域实验室 | 内部实验 |
|---|---|---|
| ① | 系统总览 | 六条引导式路线、独立进度、领域目录与感知链 |
| ② | FBG 基础与解调 | 弯曲标定与诊断；解调与实验任务 |
| ③ | 手部抓取与触觉 | 二维抓取；三维抓取；材质识别 |
| ④ | 足底感知与装配 | 平衡与步态；装配校验 |
| ⑤ | 形状与结构监测 | 连续体形状；结构健康 |
| ⑥ | 分布式光学与数据 | 分布式感知；偏振与干涉；数据兼容 |
| ⑦ | 电子皮肤与多模态感知 | 三轴触觉单元；FBG 光学皮肤；稀疏压力重建；动态滑移与多模态 |

六条引导式路线共同覆盖②至⑦的全部内部实验；同一实验可在不同路线中承担基础、对照或汇总任务。每条路线都显示预计时间、前置建议、最终产物，并可下载当前学习记录。

## 直观模型演示

在 **③ 手部抓取与触觉 → 三维抓取** 依次点击“恢复三维初始姿态”和“三维一键握拳”，打开“拖动物体 · 手掌近景”。沿 X 轴把罐体从 0.0 拖到 +1.0，拇指释放，其余四指保持接触。罐体上的编号与表中的接触指节、位置和反演力一一对应。

下方的五指位移－接触力曲线与拖动同步。白色竖线标出当前位移，绿色色带标出所选轴上连续判定抓稳的采样区间。

![沿 X 轴拖动罐体后，拇指释放，其余四指在罐体上的估算接触位置](docs/images/grasp-object-drag.png)

在 **⑤ 形状与结构监测 → 结构健康** 中载入“局部异常”，沿梁轴拖动缺陷标记。紫色虚线保留对照位置，右侧按测点显示两处的波长漂移与差值。点击“固定当前位置作对照”可更换比较起点。

![六点阵列中，缺陷从 320 mm 移到 80 mm 后各通道的波长响应](docs/images/health-defect-drag.png)

在 **⑦ 电子皮肤与多模态感知 → FBG 光学皮肤** 页首打开“双压头旋转实验”。勾选标准算例，保持 8 通道、8 N 总载荷和 30 mm 间距，拖动任一压头绕质心旋转。对照中心单点加载，双点沿 X 排列时的最大通道绝对差约为 3.22 pm，沿 Y 排列时约为零。

![双压头转到 45°，第 3 和第 6 通道的双点响应均比中心单点低 4.96 pm](docs/images/skin-probe-rotation.png)

在 **② FBG 基础与解调 → 弯曲标定与诊断 → 光纤安装位置** 中载入“理想标定”，拖动光纤穿过中性层，可以直接对照受拉、受压和角度不可反演时的读数。安装位置与本页偏置、温补反演和实验记录同步。

![固定弯曲 45°，将光纤从 +1 mm 拖过中性层至 −1 mm 时的读数变化](docs/images/fiber-placement.gif)

要模拟复装偏差，在 +1.00 mm 处打开“锁定标定位置”，保持 45° 弯曲并把实线拖到 +0.90 mm。虚线保留原位置，温补反演角变为 40.50°，可以直接读出 −0.10 mm 的安装偏差和 −4.50° 的反演角误差。

首页提供“3 分钟看懂光纤感知”，通过足底重心、FBG 温补和稀疏压力重建三章展示成果，可直接进入完整实验。

弯曲标定、材质识别、足底步态、装配校验、连续体形状、结构健康、分布式感知、偏振与干涉、FBG 光学皮肤、动态滑移、三轴触觉单元和稀疏压力重建十二个实验现提供可播放的三维模型，其中光学演示可切换偏振态、Sagnac 环路和 EFPI 微腔三个独立场景。进入对应实验后可重播、暂停、拖动进度、切换速度或全屏讲解；点击“当前参数”与下方实验图表对照。演示可收起，原有参数与导出保留。模型表面和外形有明确示意边界，不代表实测或有限元计算。

## 座谈展示

首页底部提供默认折叠的可选“机器人应用座谈”链路：感知神经 → 关节弯曲 → 臂腿形变 → 手足受力 → 反馈与验证。聚焦沿机器人结构布置的光纤感知，电子皮肤作为补充。演示参数独立，支持跳步、重置、关联模块导航和保留进度返回；明确载入算例时可同步到对应完整实验及其所需公共条件。各段仍为独立教学模型，不代表实物机器人集成或闭环已完成。详见 [座谈展示说明](docs/MEETING_SHOWCASE.md)。

## 用户指南

界面导航、逐页操作、演示功能速查和常见问题见 [用户指南](docs/USER_GUIDE.md)。

## 核心公式

FBG 波长变化采用：Δλ<sub>B</sub> = λ<sub>B</sub>[(1 − p<sub>e</sub>)ε + k<sub>T</sub>ΔT]。网站还以解析教学模型展示 Rayleigh/OFDR 连续应变、DAS 时空振动、Brillouin 频移、Raman 温度、Stokes 偏振态、Sagnac 相位、EFPI 干涉谱，以及电子皮肤的三轴力反演、FBG 感受野、稀疏压力重建与动态滑移判别。

## 模型边界

这是教学与方案验证工具，并非 COMSOL 的替代品。对于软材料大变形、粘接层、滞后、谱形失真、复杂接触、温度梯度或封装不对称，应以有限元或实验标定建立更精确的模型。应用中的“接触位置/力”尤其是简化的高斯传递模型；它用于理解传感器布置与可辨识性，不应直接作为真实硬件的最终标定公式。

## 迁移、公开部署与 FBG-SimPlus

从新电脑迁移、部署公开版本，以及独立安装和使用 FBG-SimPlus 的完整复制粘贴步骤见：[迁移与 FBG-SimPlus 使用说明](docs/MIGRATION_AND_FBG_SIMPLUS.md)。本仓库不包含 FBG-SimPlus 源码；兼容页处理其所需的通用八列文本数据，并保留原作者署名与 GPL-3.0 许可边界。

逐步操作说明：[零基础逐步操作手册](docs/STEP_BY_STEP_GUIDE.md)。网站左侧可下载离线 HTML 版，含全部实验子页的操作实例。
