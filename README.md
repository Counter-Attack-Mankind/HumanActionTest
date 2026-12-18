# HumanActionTest

在 Windows 11 上用 MediaPipe Pose Landmarker 和纯 PyTorch ST-GCN++ 识别单人动作。程序在本地处理摄像头画面，默认不录像、不上传。

## 启动

双击 `start.bat`，或在 PowerShell 中运行以下命令。

```powershell
Set-Location E:\HumanActionTest
.\.venv\Scripts\python.exe main.py
```

等待 GPU 预热和摄像头初始化。控制台列出设备和实际打开的索引、名称、后端与协商参数。窗口底部的“采集”是实测 FPS。按 Q、Esc 或关闭窗口退出。运行 `.\start.bat --seconds 8` 可限时检查。

请让一个人从头到脚入镜，保持双肩、髋、膝和脚踝可见。先连续入镜 3 秒，再尝试挥手、拍手等动作。动作持续时间从确认时开始计时。需要调试时先看有效点数、骨架缓存和原始 Top-3。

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
| pose | variant 选 full 或 lite。input_width 控制检测输入宽度。confidence 过滤单点，min_joints 按 COCO 17 点计数，界面显示 33 点中的有效数。 |
| action | window 为窗口秒数，hz 为分类频率。min_samples、min_coverage 控制序列密度。score、margin、alpha 分别控制平滑概率门槛、前两名最小差值和新概率权重。confirm 和 release 为连续确认和释放次数。 |
| motion | interval 为位移测量间隔，smoothing 为指数平滑时间常数，单位均为秒。weights、full_speed 按平移、上肢、下肢、躯干排列。levels 定义六档活动的五个分界值。 |
| display | width 指窗口初始宽度，font 需指向可用中文字体。 |

摄像头打不开时先检查系统相机权限、索引及其他程序占用。在本机 DirectShow 枚举中，索引 1 显示为 HD Pro Webcam C920。若设备顺序改变，请以控制台输出为准。画面卡顿时可先尝试 lite 或降低检测输入宽度。

## 数据流程与限制

1. `src/camera.py` 用独立线程只保留最新帧。`src/pose.py` 以采集时的单调时钟驱动 VIDEO 模式，保留 x、y、visibility、presence。姿态检测使用 CPU，ST-GCN++ 使用 CUDA。
2. `src/skeleton.py` 取 visibility 与 presence 中较低值作为置信度，过滤越界和低分点。按 COCO 顺序取 17 点，图像相对坐标仅做一次 2x−1、2y−1 变换，缺失点清零。按真实时间就近对齐到至少 100 个时刻，再用单片段 UniformSample 取 100 帧。这样短片段无需循环拼接。第二个人位补零，输入为 [1, 2, 100, 17, 3]。
3. `src/stgcn.py` 依据 PYSKL 的 `configs/stgcn++/stgcn++_ntu120_xsub_hrnet/j.py`、STGCN、unit_gcn、mstcn、GCNHead 适配，仅保留推理分支。每层空间邻接矩阵直接加载训练权重。采用验证流程的单片段，省去离线测试的十片段平均。许可见 [LICENSE-PYSKL](LICENSE-PYSKL)。
4. `src/action.py` 保留全部 120 类的原始 softmax Top-3。标签见 [中英文表](config/actions.tsv)，模型索引 i 对应 A(i+1)，顺序依据 [NTU RGB+D 120](https://github.com/shahroudy/NTURGB-D) 和本地 PYSKL 标签表。稳定动作另需满足连续确认、概率差和最低运动强度。静止、局部遮挡或细微动作可能显示未知。单人输入下双人互动类别可靠性有限，MediaPipe 与训练用 HRNet 的骨架分布也有差异。
5. 短暂丢失立即隐藏预测与强度，保留短期骨架记录。超过 max_gap 秒、时间回退、肩中心跳变或肩宽突变时重置。人员切换根据位置与尺度估计，同位置换人可能无法判断，快速转身也可能重置。
6. `src/motion.py` 以髋中心平移和相对髋中心的关节位移除以实际秒数、人体参考尺度，扣除噪声后映射到 0～100。不可见部位显示横线，综合分按可用项重分配权重。躯干不完整时不报强度。移动速度是相对分数。姿态由二维躯干方向、膝角与位移估计，坐姿与下蹲等容易受视角影响。
7. `src/display.py` 绘制骨架、边框与中文面板。模型得分表示类别间相对概率，活动等级由运动学分数独立计算。
