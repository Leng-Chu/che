# CP-MACE

本文档说明本仓库中 CP-MACE 数据转换、模型改动、训练命令和模型使用方式。当前默认流程是完整转换 `datasource.txt` 指定的数据，可选抽样部分数据进行测试。

## 1. 环境配置

本项目使用 conda 环境，环境名建议保持为 `chemistry`。核心原则是：先安装和机器 CUDA/驱动匹配的 PyTorch，再安装 MACE 依赖，并通过 `PYTHONPATH` 使用当前仓库里修改过的本地 MACE 源码。

### 1.1 当前环境

已验证过的包版本：

```text
torch==2.11.0+cu126
CUDA runtime used by torch: 12.6
torch.cuda.is_available() == True
本地 mace 源码版本来自 mace-torch 0.3.15，但实际运行时使用本仓库的 ./mace 源码
e3nn==0.4.4
ase==3.28.0
numpy==2.4.4
h5py==3.16.0
torch-ema==0.3
matscipy==1.2.0
lmdb==2.2.0
```

### 1.2 从零创建环境

Windows PowerShell：

```powershell
conda create -n chemistry python=3.11 -y
conda activate chemistry
python -m pip install --upgrade pip setuptools wheel
```

Linux 服务器：

```bash
conda create -n chemistry python=3.11 -y
conda activate chemistry
python -m pip install --upgrade pip setuptools wheel
```

### 1.3 安装依赖

服务器上先用 `nvidia-smi` 查看驱动支持的 CUDA 版本，然后安装匹配的 PyTorch wheel。下面是 CUDA 12.6 的示例：

Windows PowerShell：

```powershell
python -m pip install --index-url https://download.pytorch.org/whl/cu126 torch torchvision torchaudio
```

Linux 服务器：

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cu126 torch torchvision torchaudio
```

如果服务器的 CUDA wheel 不是 `cu126`，到 PyTorch 官网选择对应 CUDA 版本后替换这条命令。CPU 只用于小调试，不建议完整训练。

服务器上需要安装常用依赖时，可以显式运行：

Windows PowerShell：

```powershell
python -m pip install e3nn==0.4.4 numpy opt_einsum ase torch-ema prettytable matscipy h5py torchmetrics python-hostlist configargparse GitPython pyYAML tqdm lmdb orjson matplotlib pandas
```

Linux 服务器：

```bash
python -m pip install e3nn==0.4.4 numpy opt_einsum ase torch-ema prettytable matscipy h5py torchmetrics python-hostlist configargparse GitPython pyYAML tqdm lmdb orjson matplotlib pandas
```

### 1.4 运行前环境变量

从仓库根目录运行训练和评估前，建议设置：

Windows PowerShell：

```powershell
$env:PYTHONPATH = "$PWD"
$env:TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD = "1"
```

Linux 服务器：

```bash
export PYTHONPATH="$PWD"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
```

`PYTHONPATH` 用来确保 Python 导入的是当前仓库里修改过的 `mace` 包，而不是环境里可能已安装的普通 `mace-torch`。`TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` 是为了兼容当前 `e3nn==0.4.4` 在较新 PyTorch 中读取内部 `constants.pt` 的行为。

### 1.5 环境验证

Windows PowerShell 和 Linux 都可以运行：

```bash
python -c "import torch, e3nn, ase, h5py, torch_ema, matscipy, lmdb; print('torch', torch.__version__); print('cuda available', torch.cuda.is_available()); print('torch cuda', torch.version.cuda)"
```

如果 `cuda available` 为 `False`，完整训练会跑到 CPU 上，速度会非常慢；需要先检查服务器驱动、CUDA 版本和 PyTorch wheel 是否匹配。

再验证是否能找到本地 MACE CLI：

```bash
python -m mace.cli.run_train --help
```

如果这一步报 `No module named mace`，通常是没有在仓库根目录运行，或没有把仓库根目录加入 `PYTHONPATH`。

## 2. 数据准备与转换

### 2.1 当前数据范围

数据入口只读取 `datasource.txt` 中列出的目录，脚本会在这些目录下递归查找 `OUTCAR`。没有写入 `datasource.txt` 的 `data` 子目录不会参与转换。

当前 `datasource.txt` 为：

```text
data\balance\cluster
data\balance\dissolve2
data\rea\cluster3
data\rea\dissolve\4\a
```

因此当前完整训练数据只来自以下 4 个文件：

```text
data/balance/cluster/OUTCAR
data/balance/dissolve2/OUTCAR
data/rea/cluster3/OUTCAR
data/rea/dissolve/4/a/OUTCAR
```

本次完整转换输出：

```text
data/cp_mace_full/train.xyz    11795 frames
data/cp_mace_full/valid.xyz      655 frames
data/cp_mace_full/test.xyz       655 frames
data/cp_mace_full/summary.json
```

总计 13,105 帧，没有跳过数据源。

### 2.2 数据转换思路

转换脚本为：

```text
scripts/convert_cp_vasp_to_extxyz.py
```

脚本对每个 `OUTCAR` 做流式解析：

1. 读取头部信息：元素顺序、`ions per type`、晶胞、初始 `NELECT` 和 `TARGETMU`。
2. 逐帧读取 `POSITION / TOTAL-FORCE` 坐标与力。
3. 对齐最近一次收敛后的 `number of electron`、`E-fermi` 和能量；能量优先使用 `energy(sigma->0)`。
4. 计算默认电子输入特征：

```text
electron_delta = electron_number - neutral_nelect
```

5. 每条轨迹内部按时间顺序切分 train/valid/test，默认比例为 90/5/5。其中 5% validation 来自 SI 的训练设置；额外 5% test 是本实现为了训练后评估保留的。

写入 extxyz 的关键字段为：

```text
atoms.info["REF_energy"]       # eV
atoms.arrays["REF_forces"]     # eV/Ang
atoms.info["fermi_level"]      # eV
atoms.info["electron_number"]  # absolute Ne
atoms.info["electron_delta"]   # Ne - neutral_nelect，默认模型输入
atoms.info["target_mu"]        # VASP TARGETMU
atoms.info["neutral_nelect"]   # OUTCAR header NELECT
atoms.info["source"]           # 来源 OUTCAR，使用 / 分隔以避免 extxyz 转义问题
atoms.info["frame_index"]      # OUTCAR 内帧序号，从 1 开始
atoms.info["head"]             # MACE head，默认 Default
atoms.info["config_type"]      # 默认 cp_vasp
```

### 2.3 完整数据转换命令

在仓库根目录运行：

```powershell
conda activate chemistry

python scripts\convert_cp_vasp_to_extxyz.py `
  --datasource datasource.txt `
  --output_dir data\cp_mace_full
```

默认 `--max_frames_per_outcar 0`，含义是转换每个 `OUTCAR` 的全部帧。

如果只想做快速调试，可以显式抽样：

```powershell
python scripts\convert_cp_vasp_to_extxyz.py `
  --datasource datasource.txt `
  --output_dir data\cp_mace_debug `
  --max_frames_per_outcar 5
```

抽样时默认用等间隔抽样；如果想只取开头帧，可加：

```powershell
--sampling head
```

## 3. 模型修改与训练

### 3.1 模型修改思路

论文中的 CP-MLFF 目标可写为：

```text
(R, Ne) -> (E, F, EF)
```

本实现基于本地 `mace` 包做了以下修改：

```text
mace/tools/default_keys.py
mace/data/utils.py
mace/data/atomic_data.py
mace/modules/extensions.py
mace/modules/loss.py
mace/tools/arg_parser.py
mace/tools/arg_parser_tools.py
mace/tools/model_script_utils.py
mace/tools/scripts_utils.py
mace/tools/train.py
mace/tools/tables_utils.py
mace/cli/eval_configs.py
mace/calculators/mace.py
```

核心改动：

```text
模型入口：CPScaleShiftMACE
默认电子特征：electron_delta
输入方式：node augmentation，把图级连续特征广播到节点 embedding
新增读出：从每层 invariant/scalar 节点特征做 graph mean pooling，再用 MLP 输出 fermi_level
新增 loss：cp_weighted = E + F + EF 联合损失
新增指标表：CPRMSE，报告 E/F/EF 误差
```

默认 loss 权重：

```text
energy_weight = 1.0
forces_weight = 100.0
fermi_weight = 10.0
```

默认使用 `electron_delta` 而不是绝对 `electron_number`，因为不同体系的原子数和组成不同，绝对电子数会混合“体系大小/组成差异”和“恒电势充放电量”；`electron_delta` 更直接表达相对初始中性电子数的电荷调节。

如果后续想改用绝对电子数训练，可在训练命令中加入：

```powershell
--cp_electron_feature electron_number
```

### 3.2 完整训练命令

下面命令使用 `data/cp_mace_full` 中的完整训练/验证/测试集训练一个 CP-MACE 单模型。参数选择逻辑是：SI 中明确给出的 CP-MLFF ensemble 超参数优先；SI 未给出的 MACE 结构细节沿用当前 MACE 默认值；再加上本仓库 CP-MACE 必需的 `CPScaleShiftMACE`、`cp_weighted` 和 `CPRMSE`。

SI 明确写到的训练设置包括：

```text
validation fraction = 5%
hidden_irreps = "128x0e + 128x1o"
r_max = 5.0 Angstrom
batch_size = 2
forces_weight = 100.0
energy_weight = 1.0
fermi_weight = 10.0
4 个 CP-MLFF 模型独立训练
100 epoch 后 force 和 EF 的验证误差已经稳定收敛
```

当前 `data/cp_mace_full` 已按 90/5/5 重新划分，验证集为 655 帧，占总数据的 5%。`test.xyz` 是本实现额外保留的 5% 最终评估集；SI 只明确要求 5% validation，没有明确 test fraction。

当前 PyTorch/e3nn 组合下建议先设置两个环境变量：

```powershell
$env:PYTHONPATH = "$PWD"
$env:TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD = "1"
```

完整训练命令：

```powershell
python -m mace.cli.run_train `
  --name cp_mace_full_seed123 `
  --work_dir runs\cp_mace_full_seed123 `
  --train_file data\cp_mace_full\train.xyz `
  --valid_file data\cp_mace_full\valid.xyz `
  --test_file data\cp_mace_full\test.xyz `
  --config_type_weights '{"cp_vasp":1.0}' `
  --model CPScaleShiftMACE `
  --loss cp_weighted `
  --error_table CPRMSE `
  --E0s average `
  --energy_weight 1.0 `
  --forces_weight 100.0 `
  --fermi_weight 10.0 `
  --cp_electron_feature electron_delta `
  --cp_embedding_dim 32 `
  --cp_fermi_hidden_dim 64 `
  --r_max 5.0 `
  --hidden_irreps "128x0e + 128x1o" `
  --MLP_irreps 16x0e `
  --radial_MLP "[64, 64, 64]" `
  --num_radial_basis 8 `
  --num_cutoff_basis 5 `
  --num_interactions 2 `
  --correlation 3 `
  --max_ell 3 `
  --max_num_epochs 100 `
  --batch_size 2 `
  --valid_batch_size 2 `
  --default_dtype float64 `
  --device cuda `
  --plot False `
  --num_workers 16 `
  --eval_interval 1 `
  --seed 123
```

这是完整数据上的单模型训练命令。若要更接近论文中的 ensemble 做法，需要用不同 `--seed` 和不同 `--name/--work_dir` 独立训练 4 个模型，再对预测结果取平均。SI 没有给出 4 个 seed 的具体数值，可以自行选 4 个固定整数，例如 `123/234/345/456`。本仓库当前没有实现 ensemble 管理脚本、active learning 或 MD 后处理。

参数含义如下：

```text
--name
  本次实验名称，也决定默认模型文件名，例如 cp_mace_full_seed123.model。通常需要改：多次实验或多 seed 训练时必须改。

--work_dir
  日志、checkpoint、结果和最终模型输出目录。通常需要改：多次实验时改成不同目录。

--train_file / --valid_file / --test_file
  训练、验证、测试 extxyz 文件。通常需要改：换数据集或换数据划分时改。

--config_type_weights
  不同 config_type 的整体权重。本数据转换脚本写入 config_type=cp_vasp，所以这里显式写 {"cp_vasp":1.0}。通常不需要改，除非后续混入多类数据并想给不同类别不同权重。

--model CPScaleShiftMACE
  使用本仓库新增的 CP-MACE 模型入口。通常不要改；改回普通 MACE 会失去 electron_delta 输入和 fermi_level 输出。

--loss cp_weighted
  使用能量、力、Fermi level 的联合损失。通常不要改。

--error_table CPRMSE
  训练结束时输出 CP 指标表，包含 E/F/EF 误差。通常不要改。

--E0s average
  用训练集最小二乘估计元素参考能量。MACE 官方更推荐在训练集中加入 IsolatedAtom 构型；当前数据没有孤立原子，所以用 average。通常需要改：如果后续准备了可靠孤立原子能量，应改成对应 E0 表或加入 IsolatedAtom 数据。

--energy_weight / --forces_weight / --fermi_weight
  联合损失中 E/F/EF 的权重。SI 使用 1.0/100.0/10.0。通常需要改：如果 EF 很准但力很差，优先调高 forces_weight；如果力准但 EF 误差高，调高 fermi_weight。

--cp_electron_feature electron_delta
  CP-MACE 的图级电子输入特征。默认使用 electron_delta = electron_number - neutral_nelect。通常需要改：只有当你明确想用绝对电子数时才改成 electron_number。

--cp_embedding_dim / --cp_fermi_hidden_dim
  electron_delta 连续特征 embedding 维度、Fermi readout MLP 隐层维度。通常不需要先改；EF 拟合不足时可增大。

--r_max
  原子邻居截断半径，单位 Angstrom。SI 使用 5.0。通常需要改：体系相互作用范围更长时增大；数据噪声大或想加速时可减小。

--hidden_irreps
  MACE 主干隐藏表示规模。SI 使用 "128x0e + 128x1o"，即 128 个标量特征和 128 个向量特征。通常最需要调：模型不准时可试 "128x0e + 128x1o + 128x2e" 或更大通道数，但这会偏离 SI 复现设置。

--MLP_irreps / --radial_MLP / --num_radial_basis / --num_cutoff_basis
  readout MLP、径向 MLP、距离基函数和 cutoff 平滑基函数设置。SI 没有给出这些值，这里使用 MACE 默认/常用值。通常先不改。

--num_interactions
  message passing 层数。SI 没有给出该值，这里使用 MACE 默认值 2。通常需要改：复杂体系可试 3，但训练和显存开销会增加。

--correlation
  每层的相关阶数；body order 为 correlation + 1。SI 没有给出该值，这里使用 MACE 默认值 3。通常先不改。

--max_ell
  球谐函数最高阶。SI 没有给出该值，这里使用 MACE 默认值 3。通常先不改；如果改大模型容量会增加。

--max_num_epochs / --batch_size
  训练 epoch 上限和 batch size。SI 使用 batch_size=2，并指出 100 epoch 后验证误差已经稳定收敛；这里设置为 100 和 2。通常需要改：如果你的完整数据比论文训练集大很多、训练过慢，服务器上可以适当增大 batch_size，但这会偏离 SI 复现设置。

--valid_batch_size
  验证集 batch size。这里和 SI 的 batch_size 保持一致。通常可以设得更大以加速验证。

--default_dtype
  数值精度。MACE 默认是 float64；float32 通常更快但精度略低。通常需要改：服务器资源紧张或追求速度时可改 float32。

--device
  训练设备。服务器 GPU 训练用 cuda；CPU 调试用 cpu。

--plot
  是否生成训练曲线和散点图。这里关闭以减少额外依赖和输出。通常需要可视化时改成 True。

--num_workers
  DataLoader 读取进程数。服务器上可设为 8、16 或更高；Windows 本地调试时建议设 0。

--eval_interval
  每隔多少个 epoch 做一次验证。这里设为 1，便于像 SI 的 Figure S1 那样观察每个 epoch 的收敛曲线；验证开销大时可增大。

--seed
  随机种子。论文使用多个 seed 训练 ensemble；要复现 ensemble，就用 4 个不同 seed 分别训练。
```

通常最需要改的参数是：

```text
--name / --work_dir / --seed
--batch_size / --max_num_epochs
--hidden_irreps / --num_interactions / --r_max
--energy_weight / --forces_weight / --fermi_weight
--default_dtype / --num_workers
```

### 3.3 训练输出和指标

训练输出目录示例：

```text
runs/cp_mace_full_seed123/
```

主要产物：

```text
runs/cp_mace_full_seed123/cp_mace_full_seed123.model
runs/cp_mace_full_seed123/logs/
runs/cp_mace_full_seed123/checkpoints/
```

`CPRMSE` 指标包含：

```text
RMSE_E_per_atom  # meV/atom
RMSE_F           # meV/Ang
RMSE_EF          # meV
```

模型 forward 额外输出：

```python
output["fermi_level"]
```

并保留 MACE 原有输出：

```python
output["energy"]
output["forces"]
output["node_energy"]
```

## 4. 训练后模型使用方式

使用 `eval_configs` 预测时，输入结构必须带有训练时使用的电子特征。默认是：

```python
atoms.info["electron_delta"] = electron_number - neutral_nelect
```

命令行预测示例：

```powershell
$env:PYTHONPATH = "$PWD"
$env:TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD = "1"

python -m mace.cli.eval_configs `
  --configs data\cp_mace_full\test.xyz `
  --model runs\cp_mace_full_seed123\cp_mace_full_seed123.model `
  --output runs\cp_mace_full_seed123\test_pred.xyz `
  --device cuda `
  --default_dtype float64
```

输出 extxyz 会包含：

```text
MACE_energy
MACE_forces
MACE_fermi_level
```

ASE Calculator 示例：

```python
from ase.io import read
from mace.calculators import MACECalculator

atoms = read("data/cp_mace_full/test.xyz", index=0)
atoms.info["electron_delta"] = atoms.info["electron_delta"]

calc = MACECalculator(
    model_paths="runs/cp_mace_full_seed123/cp_mace_full_seed123.model",
    model_type="CPScaleShiftMACE",
    device="cuda",
    default_dtype="float64",
)
atoms.calc = calc

energy = atoms.get_potential_energy()
forces = atoms.get_forces()
fermi_level = calc.results["fermi_level"]
```

## 5. 当前限制

当前实现支持监督学习训练和单模型验证；如果要复现论文 ensemble，需要手动用 4 个不同 seed 分别训练并在预测时做平均。当前仍不包含 active learning、长时间 CP-FFMD、slow-growth MD 或生产级误差评估流程。

当前默认 `target_mu` 是作为数据字段保留，没有作为模型输入；模型默认输入为 `electron_delta`。如果后续需要复现更完整的恒电势条件控制，可以进一步把 `target_mu` 或其他电化学条件作为图级输入特征加入模型。
