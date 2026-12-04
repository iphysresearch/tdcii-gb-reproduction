# 太极数据挑战 II 1.1 银河系双星复现实验

[English](README.md)

本项目复现太极数据挑战 II 1.1 训练集中的两张银河系双星诊断图。第一张比较自适应频率窗口内的源数，第二张记录用残差更新噪声估计时逐轮扣除的源数。Notebook 可在 CPU 上重绘已保存的全量结果，上游流程可从原始注入星表重新生成两张图。

## 运行 Notebook

在仓库根目录用 Python 3.12 创建轻量 notebook 环境。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[notebook]'
jupyter lab notebooks/TDCII_GB_reproduction.ipynb
```

在 JupyterLab 中选择 **Run All Cells**，即可重绘保存的全量结果。把 `UPSTREAM_RUN_DIR` 指向已完成的上游运行目录，可重绘该次运行的结果。改为 `REPO / "examples/demo"` 可使用合成数据。若在远程服务器上启动 Jupyter，可将其绑定到 `127.0.0.1`，再通过 SSH 转发端口访问。 [Notebook](notebooks/TDCII_GB_reproduction.ipynb) · [全量结果](examples/full/) · [合成示例](examples/demo/)

## 两张图的含义

1. **自适应频率窗口。** 三组计数共用同一套窗口边界。蓝色是全部注入源，绿色是相对仪器噪声满足 SNR ≥ 7 的源，红色是第一轮实际扣除的源。源表存的是 SNR 的平方，绿色按 `snr2 >= 49` 筛选。窗口宽度考虑随频率变化的展宽和观测期间的频漂。核对 10 mHz 高频覆盖时，用相同频率门槛对注入源与扣除源逐一匹配。

   ![全量运行的自适应频率窗口计数图，展示注入源、SNR ≥ 7 的源和第一轮扣除的源](examples/full/results/01_frequency_windows.png)

2. **逐轮累计扣除。** 水平虚线表示第 0 轮初筛候选总数。累计曲线从第 1 轮开始，只累加每轮新增扣除的源。每轮扣除后，以残余 A/E/T 频谱更新噪声估计，再筛选下一轮候选。

   ![全量运行的逐轮累计扣除曲线，截至第 53 轮累计扣除 19,025 个源](examples/full/results/02_cumulative_subtraction.png)

计算全程使用注入星表中已知的波形参数。图中的“可分辨”指星表模板达到阈值并被扣除，计数反映给定源参数时的回收情况。

历史频率窗口代码的 `snr2 >= 7` 对应 SNR ≥ √7。本仓库的全量参考计数使用图例所示的 SNR ≥ 7。

## 从原始星表重新计算

从 TDC II 训练集发布页获取 `ComponentParameters.zip`，解出 `ComponentParameters/TDCII1.1/GB_Catalog_Alternative.npy`。将文件放在 `local_data/GB_Catalog_Alternative.npy`，即可沿用示例配置的路径。全量文件是约 3.1 GiB 的 NumPy 数组，共 45,798,127 行、9 列，第 2 列是以 Hz 为单位的起始频率，Python 列索引为 1。原始星表和生成的大型 HDF5 均存放在仓库之外。 [CC BY 4.0 训练集记录](https://doi.org/10.5281/zenodo.17538642) · [文件校验值与署名](docs/THIRD_PARTY.md#tdc-ii-training-data-and-example-results)

为波形合成和逐轮扣除建立单独的 Linux 环境。

```bash
conda env create -f environment-upstream.yml
conda activate tdcii-upstream
python -m pip install -e .
bash scripts/setup_upstream.sh
cp configs/upstream.example.json configs/upstream.local.json
```

如果星表放在其他位置，在 `configs/upstream.local.json` 中修改 `paths.catalog`，并将 `paths.runs_root` 指向有足够空间的磁盘。模拟器、数值轨道和波形依赖的固定版本见组件说明。 [第三方组件](docs/THIRD_PARTY.md)

先用真实星表的试跑配置检查整条流程。该配置抽取 20,000 个源，并特意保留较多高频源，观测时长 8 天、采样间隔 5 秒，最多执行 10 轮扣除。

```bash
tdcii-run --config configs/upstream.local.json --profile pilot --device cpu
```

全量配置使用 NVIDIA GPU 和带 `nvcc` 的 CUDA 12 Toolkit。将 `CUDAHOME` 指向服务器上的 Toolkit 安装位置。

```bash
python -m pip install cupy-cuda12x==13.6.0
CUDAHOME=/usr/local/cuda bash scripts/setup_upstream.sh
tdcii-run --config configs/upstream.local.json --profile full --device gpu
```

全量配置的观测时长为 31,558,140 秒，采样间隔为 5 秒。程序基于太极轨道模拟加速度噪声和读出噪声，估计 A/E/T 仪器噪声功率谱，合成并叠加星表中的双星波形，再把银河系双星总信号和每个源相对仪器噪声的 SNR² 写入 `out_data.h5`。随后更新残差 PSD、应用同一 SNR 门槛，并保存每轮扣除目录。验收运行生成的 HDF5 为 4.36 GiB。

用 `--output-dir /path/to/run` 指定运行目录。长任务可先执行 `--stage generate`，再用同一个输出目录执行 `--stage finish`。运行完成后可查看 `instrument_psd.npz`、`out_data.h5`、`iterations/`、`frequency_counts.npz`、`iteration_counts.csv`、`run_summary.json`，以及 `results/` 下的两张图。

### 用已有运行产物绘图

可用 `tdcii-snapshot` 把同次运行的原始产物转换成便携绘图数据。将 `--through` 设为最后记录的迭代轮次。下面的示例读取由可信运行生成、包含对象字段的源目录。

```bash
tdcii-snapshot \
  --catalog /path/to/GB_Catalog_Alternative.npy \
  --snr-h5 /path/to/run/out_data.h5 \
  --iter-dir /path/to/run/iterations \
  --through 53 --out-dir /path/to/snapshot --trusted-object-npy
```

命令生成 `frequency_counts.npz` 和 `iteration_counts.csv`，供绘图函数读取。Notebook 加载运行目录时还会读取 `tdcii-run` 生成的配置和摘要。`--trusted-object-npy` 会为含对象字段的旧版源目录启用 pickle 加载，只对来源可信的文件使用。 [绘图函数](src/tdcii_gb/analysis.py)

## 全量参考运行

| 指标 | 结果 |
| --- | ---: |
| 注入源数及有限 SNR² 值数 | 45,798,127 |
| A/E/T 频点数 | 3,155,815 |
| 相对仪器噪声满足 SNR ≥ 7 的源数 | 99,586 |
| 初筛扣除候选数 | 101,869 |
| 第 1 轮扣除 | 7,729 |
| 截至第 53 轮累计扣除 | 19,025 |
| 10 mHz 及以上的注入源在第 1 轮的匹配结果 | 995 / 995 |

原研究流程在 NVIDIA RTX A6000 上使用随机种子 `2026` 生成这套参考结果。用同一份仪器噪声 PSD，本仓库从原始星表重新生成了全量 HDF5，分箱计数和 54 份目录（初筛候选加后续 53 轮）均与参考运行一致。第 53 轮新增扣除为零，满足停止条件。历史截图来自更早的运行，噪声种子没有留存。

[逐轮计数 CSV](examples/full/iteration_counts.csv) · [校验摘要](examples/full/validation.json)

## 目录结构

| 路径 | 用途 |
| --- | --- |
| [notebooks/](notebooks/) | 学生 notebook 及两张图的说明 |
| [src/tdcii_gb/](src/tdcii_gb/) | 源表处理、上游运行、统计和绘图 |
| [configs/](configs/) | 路径模板及试跑、全量参数 |
| [examples/demo/](examples/demo/) | 用于 CPU 绘图的小型合成示例 |
| [examples/full/](examples/full/) | 全量参考运行保存的计数与图表 |
| [LICENSE](LICENSE) | 本项目许可证 |
| [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md) | 上游来源及组件许可证说明 |

## 维护检查

```bash
python -m pip install -e '.[test]'
python -m pytest
```

CPU 测试覆盖 SNR 门槛、分箱边界、轮次编号、重复扣除检查和随仓库保存的全量计数。GitHub 在推送和拉取请求时执行同一组检查。用 `python scripts/make_demo.py` 更新合成示例，本机路径保存在被 Git 忽略的 `configs/upstream.local.json`。
