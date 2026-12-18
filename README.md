# HumanActionTest

在 Windows 11 上用 MediaPipe Pose Landmarker 和纯 PyTorch ST-GCN++ 识别单人动作。程序在本地处理摄像头画面，默认不录像、不上传。

## 启动

双击 `start.bat`，或在 PowerShell 中运行以下命令。

```powershell
Set-Location E:\HumanActionTest
.\.venv\Scripts\python.exe main.py
```

等待 GPU 预热和摄像头初始化。控制台列出设备和实际打开的索引、名称、后端与协商参数。窗口底部的“采集”是实测 FPS。按 Q、Esc 或关闭窗口退出。运行 `.\start.bat --seconds 8` 可限时检查。

按 **D** 切换正常与调试面板。上半身入镜即可分析可见部位。要测试坐站转换、踢腿或跳跃，请让肩、髋、膝、脚踝都入镜。默认先缓存 3 秒，随后每秒最多分类 5 次。动作持续时间从确认开始计算。

- 正常模式显示姿态、已确认动作及其最近一次通过验证的原始得分、可见区域、活动等级和分区强度。横线代表缺乏有效观测。只有完整入镜且各区域速度可测时才显示全身强度。
- 调试模式显示原始 Top-3、首位能否进入目标列表、筛选原因、各区域实测点数、可靠度和强度。可靠度是各点置信度的平均值，短暂丢失时按时间衰减。动作确认只使用实测关节。还在缓存或没有有效人体时不显示旧预测。
- “坐站不确定”表示下肢或躯干证据不足。“无明确动作”表示已有观测但没有动作通过全部检验。“数据不足”表示当前尺度、运动或序列证据不足。

## 环境与文件

现有 Python 3.11.9 虚拟环境已安装依赖。保留 torch 2.9.1+cu128 和 torchvision 0.24.1+cu128，必须能访问 CUDA。只在需要补齐依赖时执行以下命令。已有的 GPU 包满足版本要求时 pip 会复用它们。

```powershell
.\.venv\Scripts\python.exe -m pip install --cache-dir cache/pip --proxy http://127.0.0.1:7890 -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

- `models/mediapipe/pose_landmarker_full.task` 为默认姿态模型，可切换到同目录的 `pose_landmarker_lite.task`。
- `models/stgcnpp/stgcnpp_ntu120_xsub_hrnet_joint.pth` 为 NTU120 XSub HRNet Joint 权重。启动时逐键核对，执行 strict=True 加载和 CUDA 前向检查。
- 模型、虚拟环境及 third_party 已在原工程的 Git 忽略列表中，复制项目时需单独保留模型。运行不依赖 MMCV 或 PYSKL 安装。

## 调整参数

编辑 `config/settings.toml`，保存后重新启动。

| 分组 | 用途 |
| --- | --- |
| camera | 默认 DirectShow 索引 1，1920×1080、30 FPS。最后设置 MJPG。失败时尝试其他索引及 MSMF。只允许指定索引时将 fallback 设为 false。 |
| pose | variant 可选 full、lite。confidence 过滤低分点。hold、unavailable、forget 分别控制模型补点时限、历史可靠度归零和对应缓存清理，默认 0.2、0.5、1 秒。max_gap 控制采集时间跳变重置。 |
| action | window 为窗口秒数，hz 为分类频率。min_samples、min_coverage 限制时间采样密度。score 与 margin 是原始 120 类首位最低得分及前两名最小差值。ema_tau 是历史概率平滑时间常数。 |
| motion | interval 与 smoothing 为位移测量间隔、平滑时间常数。weights、full_speed 按平移、上肢、下肢、躯干、头部排列。levels 为六档活动分界值，movement 为四档平移分界值，active 控制活动区域显示。 |
| display | width 是窗口初始宽度，font 需指向可用中文字体。 |

### 调整目标动作

编辑 [action_rules.toml](config/action_rules.toml) 后重启。默认 33 项。每项包括官方编号、几何规则名和时序类型。注释整行即可停用。新增动作时查阅 [中英文表](config/actions.tsv)，可复用适合的规则。需要新的几何条件时，在 `src/rules.py` 中添加相应检查。模型及 120 类映射保持不变。

- `hold` 用于阅读、打电话等可保持动作，无需持续高速运动。`dynamic` 用近期运动和幅度约束动态动作。`event` 用于姿态转换、跳跃等短时事件，触发后限时显示，冷却结束且原有证据消失后才能重新触发。
- `timing` 的确认、释放、冷却时间都以秒计。确认需要连续多次分类通过。调低 hz 时，应将保持和动态动作的释放时间调到大于分类间隔。
- `geometry` 中 quality 是动作验证要求的最低单点质量。距离以身体参考尺度为单位，轨迹只取连续实测片段。调整时先用 D 区分模型错误、阈值拒绝和关节遮挡。

摄像头打不开时先检查系统相机权限、索引及其他程序占用。在本机 DirectShow 枚举中，索引 1 显示为 HD Pro Webcam C920。若设备顺序改变，请以控制台输出为准。画面卡顿时可先尝试 lite 或降低检测输入宽度。

## 数据流程与限制

1. `src/camera.py` 用独立线程只保留最新帧。`src/pose.py` 以采集时的单调时钟驱动 VIDEO 模式，保留 x、y、visibility、presence。姿态检测使用 CPU，ST-GCN++ 使用 CUDA。
2. `src/skeleton.py` 取 visibility 与 presence 中较低值作为置信度，过滤越界和低分点。按 COCO 顺序取 17 点，图像相对坐标仅做一次 2x−1、2y−1 变换，缺失点清零。按真实时间就近对齐到至少 100 个时刻，再用单片段 UniformSample 取 100 帧。这样短片段无需循环拼接。第二个人位补零，输入为 [1, 2, 100, 17, 3]。
3. `src/stgcn.py` 依据 PYSKL 的 `configs/stgcn++/stgcn++_ntu120_xsub_hrnet/j.py`、STGCN、unit_gcn、mstcn、GCNHead 适配，仅保留推理分支。每层空间邻接矩阵直接加载训练权重。采用验证流程的单片段，省去离线测试的十片段平均。许可见 [LICENSE-PYSKL](LICENSE-PYSKL)。
4. `src/action.py` 保留完整 120 类 softmax。模型索引 i 对应 A(i+1)，顺序依据 [NTU RGB+D 120](https://github.com/shahroudy/NTURGB-D) 和本地 PYSKL 标签表。仅检查原始第一名。若它不在列表内，直接拒绝，其他类不重分配概率。候选还须通过对应区域、几何与时间验证。保持类和连续类额外检查平滑概率。
5. `src/skeleton.py` 分离短时补点与实测关节。时间回退、采集长间断、持续丢失或肩中心及肩宽突变会重置历史。同位置换人可能无法判断，快速转身也可能重置。
6. `src/motion.py` 优先使用肩髋长度和肩宽估计尺度，局部入镜时参考头部、可见骨段或短期历史，并平滑尺度变化。分区域位移除以秒数和尺度后映射到 0～100。肢体使用相对位移，平移参考髋部。无髋时躯干只反映肩部在画面中的变化。可见区域强度按可用项加权计算，遮挡恢复需重新积累连续观测。
7. `src/rules.py` 根据实测轨迹排除不合理候选。二维骨架无法可靠区分物体、前后深度或嘴部开合。打哈欠只接受伴随遮嘴动作的候选，可能漏识。坐姿、蹲姿和失衡受视角影响，跌倒结果仅供观察。MediaPipe 与训练用 HRNet 的骨架分布存在差异，阈值需要结合现场调整。
8. `src/display.py` 绘制骨架和中文面板。动作得分表示原始模型分类概率，活动等级单独按运动强度计算。
