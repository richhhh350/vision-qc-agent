# 视觉质检 Agent

![CPU checks](https://github.com/richhhh350/vision-qc-agent/actions/workflows/ci.yml/badge.svg)
![Version](https://img.shields.io/badge/version-2.0.0-blue)

**当前研究主线为 v2 CPU 版：基于 Anomalib PatchCore 的工业表面缺陷检测、定位与风险分流。** 已接入 EfficientAD 对照、二级 U-Net、人工反馈训练、模型注册与回滚，可通过 FastAPI / Streamlit 使用。自动放行仍关闭，系统保留报警与人工复核。

## v2 结果速览

**简历引用值**与简历精度一致。检测与风险结果均来自**开发集选中的 PatchCore / 256 等比例配置**，不是按测试集最高分选择模型。

| 核对项目 | 简历引用值 | 报告结果与口径 | 证据 |
|---|---|---|---|
| 一级检测器训练 | **1,042 张正常图像** | 仅用正常图像训练一级检测器 | [验证报告](docs/v2验证报告.md) |
| 官方完整测试集 | **1,004 张** | 894 张正常、110 张缺陷，KolektorSDD2 | [验证报告](docs/v2验证报告.md) |
| 图像级 AUROC | **0.934** | 0.9343 | [结果 JSON](results/v2/summary.json) |
| 像素级 AUROC | **约 0.990** | 约 0.9899；原图尺寸、分箱近似 | [结果 JSON](results/v2/summary.json) |
| 缺陷误放行率上界 | **12.1%** | 单侧 95% 上界 12.06%；验收集 50 个缺陷中误放行 2 个 | [风险验收](docs/v2验证报告.md) |
| 风险目标与放行状态 | **1%；自动放行关闭** | 未通过风险验收，保留报警与人工复核 | [风险验收](docs/v2验证报告.md) |
| HTTP p95 延迟 | **227 ms** | 227.3 ms；CPU 单并发、200 次请求，完整演示策略 | [压测记录](results/v2/http-benchmark.json) |

HTTP 压测使用上述一级模型加条件调用的二级 U-Net，包含解码、路由、叠图与 SQLite 等开销；硬件为 i7-1360P，4 个推理线程，batch=1，预热 10 次。该延迟不等同于纯模型推理时间，也不外推至其他硬件、样本比例或并发量。

完整官方测试集用于持续基准比较，并非新的最终盲测。风险验收样本不足以证明 1% 目标；关闭放行后的零误放行不能解释为风险验收通过。像素 AUROC 接近 0.990 不代表所有缺陷区域均能准确定位。

[完整 v2 验证报告](docs/v2验证报告.md) · [机器可读结果](results/v2/summary.json) · [HTTP 压测记录](results/v2/http-benchmark.json) · [使用与复现](docs/v2使用与复现.md)

## v2 已实现

- **检测与定位：**正式 Anomalib PatchCore、CPU 预算版 EfficientAD；等比例缩放与切片推理，输出原图坐标热力图和候选框。
- **风险分流：**独立概率拟合、类别条件 conformal 预测集合、精确二项风险上界；证据不足、证书失效或策略变化时关闭放行。
- **人工反馈：**正常反馈更新一级训练集，带掩膜的缺陷反馈训练二级 U-Net；二级输出只供人工复核参考，不参与自动放行。
- **服务与版本：**FastAPI、中文 Streamlit、SQLite 反馈记录、后台候选训练、模型注册与回滚；切换后需显式重启服务。
- **实验与导出：**真实数据池的四种选样策略、三个种子主动学习对照；PyTorch / ONNX 数值与路由核验。

PatchCore、EfficientAD 和 U-Net 已在本机真实数据实验中训练并接入 v2 服务。EfficientAD 是明确记录的 CPU 预算配置，不能视为完整论文配方复现。尚未证明主动学习节省标注成本或降低复核率；真实产线风险验收、GPU 性能、VLM 和热更新仍未完成。

## v2 快速开始（推荐研究入口）

先克隆仓库，再按 [v2 使用与复现](docs/v2使用与复现.md) 完成环境、数据清单和预训练权重准备；数据、模型权重与虚拟环境不随仓库分发。准备完成后训练开发集选中的配置并启动：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup-v2.ps1
.\.venv-v2\Scripts\python.exe scripts/v2.py train --manifest data/ksdd2-v2.csv --output runs/my-v2 --config configs/v2/patchcore-letterbox256.json
powershell -ExecutionPolicy Bypass -File scripts/start.ps1 -V2 -Run runs/my-v2 -State runs/state-v2
```

上面的启动命令使用显式 `-V2` 参数。二级反馈、独立重校准、ONNX 与回滚的完整步骤见复现说明；完整演示策略及其压测条件见验证报告。Windows 实测依赖记录在 `requirements-v2-tested.txt`。

看板：<http://127.0.0.1:8501>；API 文档：<http://127.0.0.1:8000/docs>。

## 历史版本：v1 轻量基线

v1 使用自研轻量 patch memory，**不是论文版 PatchCore**。不带 `-V2` 的旧演示命令仍使用 v1；这一点不适用于上面的 v2 深度模型。v1 的图像级 AUROC **0.928229**、风险上界 **6.33%** 属于旧配置，不能与 v2 的 **0.9343 / 12.06%** 混用。两版训练划分与定位评估口径不同，不把差值当作受控模型消融。

[v1 发布说明](docs/releases/v1.0.0.md) · [v1 验证结果](docs/验证结果.md) · [v1 结果快照](results/v1/README.md) · [历史 v2 规划](docs/v2加强版规划.md)

<details>
<summary>展开 v1 轻量演示、训练与反馈命令</summary>

### v1 快速开始

需要 Python 3.11+。CPU 版已在 Windows / Python 3.14 本地验证。新电脑先克隆并生成演示模型：

```powershell
git clone https://github.com/richhhh350/vision-qc-agent.git
cd vision-qc-agent
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1
powershell -ExecutionPolicy Bypass -File scripts/start.ps1
```

已运行过 setup 的电脑只需执行 start。数据集、虚拟环境和训练模型不随 Git 仓库分发；真实数据版本请先完成 [下载与训练](docs/公开数据集评测.md)，再用 `scripts/start.ps1 -Run runs/ksdd2-routing -State runs/state-ksdd2` 启动。v1 实测模型未通过 1% 漏检风险验收，保留报警与人工复核，自动放行关闭；结果快照见 `results/v1/`。

看板：<http://127.0.0.1:8501>；API 文档：<http://127.0.0.1:8000/docs>。默认仅监听本机。日志与进程信息保存在 `runs/`。

停止本项目启动的服务：`powershell -ExecutionPolicy Bypass -File scripts/stop.ps1`。

体验流程：上传 `data/demo/test/test-0000.png` 查看正常样本；上传 `test-0080.png` 查看缺陷；输入不同产品类别观察强制复核；在复核队列保存标签。在正式回流演示中，请使用 `data/demo/pool/` 或新图像，测试集图片不能进入训练。

或手动安装（核心服务只需 `.[dev]`；ONNX 和绘图需要对应 extras）：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,onnx,plots]"
.\.venv\Scripts\python.exe -m vision_qc.cli demo
.\.venv\Scripts\python.exe -m uvicorn vision_qc.api:create_app --factory --host 127.0.0.1 --port 8000
# 另一个终端
.\.venv\Scripts\python.exe -m streamlit run dashboard.py --server.address 127.0.0.1
```

项目不自动读取 `.env`，本地请用 PowerShell 环境变量设置；Compose 会读取 `.env`。`.env.example` 列出了可用变量。

### v1 训练与实验

```powershell
.\.venv\Scripts\python.exe -m vision_qc.cli train --manifest data/your_manifest.csv --output runs/product-a
.\.venv\Scripts\python.exe -m vision_qc.cli evaluate --run runs/product-a --manifest data/your_manifest.csv
.\.venv\Scripts\python.exe -m vision_qc.cli experiments --run runs/demo --manifest data/demo/manifest.csv --seed 42
.\.venv\Scripts\python.exe scripts/plot_experiments.py --directory runs/demo/experiments/seed-42
.\.venv\Scripts\python.exe -m vision_qc.cli benchmark --run runs/demo --image data/demo/test/test-0080.png
.\.venv\Scripts\python.exe -m vision_qc.cli export-onnx --run runs/demo --image data/demo/test/test-0080.png
.\.venv\Scripts\python.exe -m pytest -q
```

新类别小样本适应：`python scripts/adapt_category.py --reference-run runs/demo --manifest data/new-category-routing.csv --output runs/adaptation`。它只用验证集选择样本预算，合格后只评一次测试；多预算候选均关闭放行，上线前需要新验收集。

每个训练命令创建新目录，拒绝覆盖。报告保存为 `metrics-test.json`、`predictions-test.json`、`benchmark.json` 和 `experiments/seed-*/` 下的 CSV。报告里的延迟不包含 HTTP、图像解码与磁盘写入，详细边界随结果保存。

`experiments` 的主动学习曲线是固定 pool 上的离线 oracle 仿真；缺陷标签不会进入正常记忆库。由于选样使用原校准数据，这些自适应曲线没有复用校准的覆盖保证。比较多个种子时分别指定 `--seed`。

### v1 人工反馈闭环

```powershell
.\.venv\Scripts\python.exe -m vision_qc.cli retrain --run runs/demo --state runs/state --output runs/candidate-01
# 准备全新、独立的 calibration 和 validation 图片，使用相同类别的 manifest
.\.venv\Scripts\python.exe -m vision_qc.cli recalibrate --run runs/candidate-01 --manifest data/fresh_manifest.csv --output runs/calibrated-01
```

候选版本关闭自动放行；旧模型与旧标签历史保留。`recalibrate` 固定候选权重，拒绝与历史实验或反馈图像重叠的校准/验收样本。只有新的风险上界通过，才可能重新开启放行。

切换版本：停止现有服务后，执行 `scripts/start.ps1 -Run runs/calibrated-01`；回滚时换回 `runs/demo` 或旧生产目录。当前是显式重启切换，不做热更新。

</details>

## 数据清单

```csv
id,path,category,split,label,group,mask
a001,images/good.png,pcb,train,0,batch01-part01,
a002,images/scratch.png,pcb,calibration,1,batch02-part03,masks/scratch.png
```

路径相对 manifest，也可以是绝对路径。split 支持 `train/dev/prob_fit/calibration/acceptance/test/pool`，兼容 v1 的 `validation`；label 为 0=正常、1=缺陷，只有 pool 可为空；mask 非零像素表示缺陷。

每个模型仅一个产品类别，train 只允许正常。重复图像不能跨集合；同一工件及其增强图像填同一 group。只含正常校准集时无法证明缺陷漏检率，系统不会自动放行。默认风险阈值 1%，小校准集会导致高复核率。

```powershell
.\.venv\Scripts\python.exe scripts/import_dataset.py --kind mvtec --root D:/datasets/mvtec --category bottle --output data/bottle.csv
.\.venv\Scripts\python.exe scripts/import_dataset.py --kind visa --root D:/datasets/VisA --category pcb1 --output data/pcb1.csv
.\.venv\Scripts\python.exe scripts/benchmark_public.py --manifest data/bottle.csv --output runs/bottle-main
```

以上导入与 `benchmark_public.py` 命令为旧基准入口。默认 `--protocol official`：所有官方训练正常图进入 train，官方训练缺陷（若有）放入 pool，完整官方测试集保留为 test。主评测用 `benchmark_public.py`，只报告检测与定位，不生成风险证书。路由实验改用 `--protocol routing`，仅在官方训练部分继续划分。MVTec 等没有训练缺陷时，自动放行将保持关闭。v2 使用 `prepare_v2_data.py` 生成 train/dev/prob_fit/calibration/acceptance/pool 划分，见 [v2 数据准备](docs/v2使用与复现.md)。真实数据需自行补充工件/批次 group；不同许可见 [第三方说明](docs/第三方说明.md)。

## Docker

v1 容器入口：先在本机生成 `runs/demo` 后，执行 `docker compose up --build`。容器默认仅通过本机映射端口访问。Windows 上生成的绝对数据路径不适合直接在容器中重训练；容器训练请在容器内生成 manifest / 运行目录。v2 另提供 `Dockerfile.v2`。本机未安装 Docker，两个容器入口均未声称完成构建验证。

## 目录

```
src/vision_qc/      检测、校准、路由、队列、实验、服务和 CLI
dashboard.py       中文操作界面
scripts/           安装、启动、数据导入、绘图与 v1/v2 训练入口
tests/             统计边界、数据隔离、API 与反馈集成测试
docs/              完善后的计划书与实际验证结果
results/v1/        不含原图和个人路径的汇总评测快照
results/v2/        深度模型、逐图预测、三种子学习与几何对照证据
data/              本地数据，不纳入 Git
runs/              模型、报告、SQLite、上传图像，不纳入 Git
```

## 许可与数据来源

源码尚未指定开源许可证。公开数据、权重和依赖分别遵循原发布者条款，详见 [第三方说明](docs/第三方说明.md)。本仓库不上传原始数据集、人工复核图片、凭据或数据库。
