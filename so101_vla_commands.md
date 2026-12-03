# SO-101 + LeRobot / VLA 常用指令速查手册

> **你的当前硬件与环境参数（已验证）**
> - **主臂（Leader）**：`leader1` -> `/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5114521-if00`
> - **从臂（Follower）**：`follower1` -> `/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5116394-if00`
> - **第三视角相机（`camera1`）**：`/dev/video2`（640×480 @ 30fps）
> - **手腕相机（`camera2`）**：`/dev/video0`（640×480 @ 30fps）
> - **本地环境**：Conda `(lerobot)` + RTX 5060 8GB (`torch 2.7.1+cu128`)，LeRobot commit `882c80d4`
> - **云端大盘路径（算力自由）**：`/root/gpufree-data`

---

## 1. 硬件检查与遥操实时预览（不保存录像）

### 1.1 导入出厂标定（重装或新环境时用一次）
```bash
python /media/xiao/Work/soarm101/tools/import_factory_calibration.py
```

### 1.2 查看接入的摄像头设备号
```bash
lerobot-find-cameras opencv
```
*(注意：重新拔插 USB 或重启电脑后，`/dev/video0` 和 `/dev/video2` 可能会对调，开录或推理前建议看一眼 Rerun 窗口确认 `camera1`=第三视角、`camera2`=手腕。)*

### 1.3 双相机 + 双臂遥操预览（调机位/光照用，不落盘）
```bash
lerobot-teleoperate \
  --robot.type=so101_follower \
  --robot.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5116394-if00 \
  --robot.id=follower1 \
  --robot.cameras="{ camera1: {type: opencv, index_or_path: /dev/video2, width: 640, height: 480, fps: 30}, camera2: {type: opencv, index_or_path: /dev/video0, width: 640, height: 480, fps: 30} }" \
  --teleop.type=so101_leader \
  --teleop.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5114521-if00 \
  --teleop.id=leader1 \
  --display_data=true
```

---

## 2. 训练集录制、续录与数据检查

### 2.1 新建数据集录制（`lerobot-record`）
> 修改 `--dataset.repo_id`（数据集名）、`--dataset.num_episodes`（条数）、`--dataset.single_task`（英文任务指令）。
```bash
lerobot-record \
  --robot.type=so101_follower \
  --robot.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5116394-if00 \
  --robot.id=follower1 \
  --robot.cameras="{ camera1: {type: opencv, index_or_path: /dev/video2, width: 640, height: 480, fps: 30}, camera2: {type: opencv, index_or_path: /dev/video0, width: 640, height: 480, fps: 30} }" \
  --teleop.type=so101_leader \
  --teleop.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5114521-if00 \
  --teleop.id=leader1 \
  --display_data=true \
  --dataset.repo_id=local/so101_duck_toy \
  --dataset.num_episodes=30 \
  --dataset.single_task="Pick up the duck plush toy and place it on the white plate" \
  --dataset.push_to_hub=false
```

### 2.2 接着已有数据集续录（追加更多条数）
在上面命令最后加上 `--resume=true`（并把 `--dataset.num_episodes` 改成新的目标总条数，例如 `50`）：
```bash
# 同 2.1，末尾追加：
  --resume=true
```

### 2.3 录制快捷键速查
| 按键 | 作用 |
| :--- | :--- |
| **`→`（右方向键）** | 录制中按第 1 次：结束当前条进入**复位阶段**（此时不录像，用来重摆物体）；复位中按第 2 次：立刻开始录下一条 |
| **`←`（左方向键）** | 当前这条抓砸了，直接作废重录 |
| **`ESC`** | 提前收工，等待视频编码写完后安全退出（**不要直接 `Ctrl+C`**） |

### 2.4 检查数据集完整性 & 可视化回放
```bash
# 查看条数、帧数、相机和特征信息
cat ~/.cache/huggingface/lerobot/local/so101_duck_toy/meta/info.json

# 同步回放第 0 条视频 + 关节曲线
python -m lerobot.scripts.visualize_dataset \
  --repo-id local/so101_duck_toy \
  --episode-index 0
```

### 2.5 打包本地数据集（用于上传云服务器）
```bash
tar -czf ~/so101_duck_toy.tar.gz -C ~/.cache/huggingface/lerobot/local so101_duck_toy
```

---

## 3. 模型训练与 VLA 微调

### 3.1 本地 RTX 5060 训练 **ACT** Baseline
```bash
rm -rf outputs/train/act_so101_duck

lerobot-train \
  --dataset.repo_id=local/so101_duck_toy \
  --dataset.root=/home/xiao/.cache/huggingface/lerobot/local/so101_duck_toy \
  --policy.type=act \
  --output_dir=outputs/train/act_so101_duck \
  --job_name=act_so101_duck \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --steps=30000 \
  --save_freq=10000 \
  --batch_size=8 \
  --dataset.video_backend=pyav
```

### 3.2 本地 / 云端训练 **Diffusion Policy** Baseline（论文对比常用）
```bash
lerobot-train \
  --dataset.repo_id=local/so101_duck_toy \
  --dataset.root=/home/xiao/.cache/huggingface/lerobot/local/so101_duck_toy \
  --policy.type=diffusion \
  --output_dir=outputs/train/diffusion_so101_duck \
  --job_name=diffusion_so101_duck \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --steps=50000 \
  --save_freq=10000 \
  --batch_size=8 \
  --dataset.video_backend=pyav
```

### 3.3 云端 RTX 4090 微调 **SmolVLA**（基于 `lerobot/smolvla_base`）
```bash
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/root/gpufree-data/hf_cache

lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --dataset.repo_id=local/so101_duck_toy \
  --dataset.root=/root/gpufree-data/datasets/so101_duck_toy \
  --dataset.video_backend=pyav \
  --batch_size=32 \
  --steps=20000 \
  --save_freq=5000 \
  --output_dir=/root/gpufree-data/outputs/smolvla_so101_duck \
  --policy.device=cuda \
  --policy.push_to_hub=false
```
> 训完后云端打包权重（再用 FileZilla 从 `/root/gpufree-data/` 拖回本地）：
> ```bash
> tar -czf /root/gpufree-data/smolvla_last.tar.gz -C /root/gpufree-data/outputs/smolvla_so101_duck/checkpoints/last pretrained_model
> ```

---

## 4. 本地真机推理（RTX 5060，只需接从臂 + 双相机）

> ⚠️ **安全提醒**：真机自主运行前清空桌面杂物，人守在机械臂旁，手随时能切断电源。每次重新跑前先 `rm -rf` 删掉旧的 `eval_*` 目录避免 `FileExistsError`。

### 4.1 启动 **ACT** 本地真机推理
```bash
rm -rf ~/.cache/huggingface/lerobot/local/eval_act_duck

lerobot-record \
  --robot.type=so101_follower \
  --robot.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5116394-if00 \
  --robot.id=follower1 \
  --robot.cameras="{ camera1: {type: opencv, index_or_path: /dev/video2, width: 640, height: 480, fps: 30}, camera2: {type: opencv, index_or_path: /dev/video0, width: 640, height: 480, fps: 30} }" \
  --display_data=true \
  --dataset.repo_id=local/eval_act_duck \
  --dataset.num_episodes=5 \
  --dataset.single_task="Pick up the duck plush toy and place it on the white plate" \
  --dataset.push_to_hub=false \
  --policy.path=/home/xiao/outputs/train/act_so101_duck/checkpoints/last/pretrained_model
```

### 4.2 启动 **SmolVLA**（或其他任意 VLA）本地真机推理
> 只需修改 `--policy.path` 指向对应模型的 `pretrained_model` 目录，以及 `--dataset.single_task` 指定语言指令！
```bash
rm -rf ~/.cache/huggingface/lerobot/local/eval_smolvla_duck
export HF_ENDPOINT=https://hf-mirror.com

lerobot-record \
  --robot.type=so101_follower \
  --robot.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CE5116394-if00 \
  --robot.id=follower1 \
  --robot.cameras="{ camera1: {type: opencv, index_or_path: /dev/video2, width: 640, height: 480, fps: 30}, camera2: {type: opencv, index_or_path: /dev/video0, width: 640, height: 480, fps: 30} }" \
  --display_data=true \
  --dataset.repo_id=local/eval_smolvla_duck \
  --dataset.num_episodes=5 \
  --dataset.single_task="Pick up the duck plush toy and place it on the white plate" \
  --dataset.push_to_hub=false \
  --policy.path=/home/xiao/outputs/train/smolvla_so101_duck/pretrained_model
```
*(想测试 **10k** 权重或**新物体/新语言指令泛化**时，只改最后两行的 `--dataset.single_task` 和 `--policy.path` 即可。)*

---

## 5. 仿真环境推理与批量评测（发论文算成功率统计用）

> LeRobot 内置了 `lerobot.scripts.eval`（或 `lerobot-eval`），用于在 **PushT / Aloha / LIBERO** 等仿真基准里批量跑几十上百次 rollout 并自动统计成功率、保存评测视频。

### 5.1 启动指定 VLA / 策略的仿真评测（以 LIBERO / PushT / Aloha 为例）
```bash
export HF_ENDPOINT=https://hf-mirror.com

python -m lerobot.scripts.eval \
  --policy.path=/你的仿真模型路径/pretrained_model \
  --env.type=pusht \
  --eval.n_episodes=50 \
  --eval.batch_size=10 \
  --policy.device=cuda
```
- `--env.type` 可替换为：`pusht`、`aloha`、`xarm`、`libero`（需安装对应仿真环境包，如 `pip install gym-pusht`、`gym-aloha` 或 LIBERO）。
- 也可以直接传 Hugging Face 上的预训练模型测试仿真，例如 `--policy.path=lerobot/diffusion_pusht`。
- **注意**：在 SO-101 真机上微调出来的权重，**不能直接**丢进 PushT/Aloha 仿真里跑（本体自由度和相机视角不同）；要做 **SO-101 自己的 MuJoCo 仿真评测**，需要使用 SO-101 的 MuJoCo 场景（配合已安装的 Robotics 插件里的 `mujoco-playground` / `mujoco-python` 来搭建）。

---

## 6. 常用避坑备忘

1. **本地安装新包切勿覆盖 5060 的 PyTorch**：本地补装 SmolVLA 依赖请用 `pip install transformers accelerate num2words -i https://mirrors.aliyun.com/pypi/simple/`，不要用会重装 `torch` 的整包命令。
2. **国内拉取 Hugging Face 权重必加镜像**：`export HF_ENDPOINT=https://hf-mirror.com`。
3. **云端拉代码跳过 LFS 卡死**：`GIT_LFS_SKIP_SMUDGE=1 git -c http.version=HTTP/1.1 clone ...`。
4. **报 `FileExistsError`**：录新数据或重跑评测前，删掉同名目录或换一个新的 `--dataset.repo_id`。
