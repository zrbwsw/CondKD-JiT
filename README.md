# CondKD+JiT

**第一版实验指南 · ImageNet 256 × 256 · JiT-B/16 · Patch-wise CondKD**

让 JiT 第 4 层的表示帮助小型网络去除 DINOv2 特征中的噪声，能否像 REPA 一样加速图像生成模型的学习？比较的重点是相同训练步数和相同训练时间下的 FID。

本仓库以 [官方 JiT](https://github.com/LTH14/JiT) 为训练入口，借鉴 [官方 CondKD](https://github.com/jiequancui/Representation-Learning-As-Conditional-Generation) 的 SplitTok 与条件去噪头。JiT 的生成条件仍为时间和类别。教师和辅助头只参与训练，生成时从像素噪声出发，按原有 JiT 采样流程生成图片。

**交付内容**　[可应用的补丁](./CondKD-JiT-v1.patch) 修改 4 个 JiT 文件，新增训练辅助模块与自检脚本。下文的路径均相对于应用补丁后的官方 JiT 根目录。已核对上游版本、补丁应用、Python 语法及数值公式。PyTorch 前后向、GPU 显存、吞吐量和 FID 尚待实测。

[应用补丁](#setup) · [训练目标](#objective) · [逐文件修改](#changes) · [运行与评估](#run) · [诊断与对照](#experiments)

## 第一版参数

| 项目 | 固定选择 | 实现含义 |
|---|---|---|
| 生成器 | JiT-B/16，256 × 256，12 个 block | 保留原始 x-prediction、v-loss 和 label dropout |
| 学生特征 | 第 4 个 block 的输出 `[B,256,768]` | 取 `blocks[3]` 的输出，保留梯度 |
| 教师特征 | 冻结 DINOv2-B/14，224 × 224 | 使用同一张干净图的 `x_norm_patchtokens` |
| 归一化 | 整个 768 维 token 的 RMS 调至 1 | FP32 计算，先归一化，再切分 |
| SplitTok | 每个位置 12 组，每组连续 64 维 | 只切教师，学生条件保留完整 768 维 |
| 覆盖范围 | 每图 256 × 12 = 3,072 个目标 | 全部参与，重复采样倍数为 1 |
| 时间 | 每图一个连续 $t$ | 两个分支复用同一个采样值，噪声相互独立 |
| 辅助头 | 共享的两层 AdaLN 残差 MLP | 宽 320，时间频率维数 128，12 个可学习组嵌入 |
| 辅助目标 | 64 维高斯噪声，逐元素 MSE | 关闭方差预测、VB、类别中心收缩、特征 Mixup 和条件丢弃 |
| 总损失 | $\mathcal L_{\mathrm{JiT}}+0.5\mathcal L_{\mathrm{KD}}$ | 不叠加 REPA 余弦损失，无额外时间权重 |

<a id="setup"></a>

## 1. 固定上游版本并应用补丁

| 官方项目 | 本版核对的提交 | 用途 |
|---|---|---|
| [LTH14/JiT](https://github.com/LTH14/JiT/tree/cbc743a2ada5e9762697da2c83f8c4f8379e8c17) | `cbc743a2ad` | 唯一基础训练仓库，补丁打在这里 |
| [CondKD](https://github.com/jiequancui/Representation-Learning-As-Conditional-Generation/tree/e2629b68803d0be0333d8c0106c10c83da2e99cc/condkd/gendd_imagenet) | `e2629b6880` | 查阅 ImageNet 蒸馏代码，运行时无需导入 |
| [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2/tree/7764ea0f912e53c92e82eb78a2a1631e92725fc8) | `7764ea0f91` | 提供 ViT-B/14 模型定义及预训练权重 |

以下命令适用于 Linux、Bash 和支持 BF16 的 NVIDIA GPU。先在同一工作目录准备三个独立目录。补丁以 Git 的统一差异格式提供，保留 JiT 的原始目录结构、提交记录和许可证。

```bash
git clone https://github.com/zrbwsw/CondKD-JiT.git
git clone https://github.com/LTH14/JiT.git JiT-v1
git clone https://github.com/facebookresearch/dinov2.git dinov2

git -C dinov2 checkout --detach 7764ea0f912e53c92e82eb78a2a1631e92725fc8
cd JiT-v1
git switch -c condkd-v1 cbc743a2ada5e9762697da2c83f8c4f8379e8c17
git apply --check ../CondKD-JiT/CondKD-JiT-v1.patch
git apply ../CondKD-JiT/CondKD-JiT-v1.patch
git status --short
```

预期出现 `model_jit.py`、`denoiser.py`、`engine_jit.py`、`main_jit.py` 四项修改，以及 `patch_condkd.py`、`smoke_condkd.py` 两个新文件。后续命令均从 `JiT-v1` 执行。手工移植时也可以直接阅读第 3 节，无需重复应用补丁。

按 [JiT 的环境定义](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/environment.yaml) 创建环境，使用官方提供的 [DINOv2 ViT-B/14 backbone 权重](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth)。训练进程从本地读取模型和权重，避免多卡同时下载。

```bash
conda env create -f environment.yaml
conda activate jit
mkdir -p ../weights
export DINO_REPO="$(cd ../dinov2 && pwd)"
export DINO_WEIGHTS="$(cd ../weights && pwd)/dinov2_vitb14_pretrain.pth"
curl -fL --retry 3 -o "$DINO_WEIGHTS" \
  https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth

# 换成实际的 ImageNet 根目录，应包含 train/<类别目录>/<图像>。
export IMAGENET_PATH=/data/imagenet
export OUT="$PWD/runs/condkd_v1"
```

如需对照 CondKD 的原始代码，可单独执行下面两行。该目录无需加入 `PYTHONPATH`。

```bash
git clone https://github.com/jiequancui/Representation-Learning-As-Conditional-Generation.git ../CondKD-ref
git -C ../CondKD-ref checkout --detach e2629b68803d0be0333d8c0106c10c83da2e99cc
```

<a id="objective"></a>

## 2. 一次训练迭代中发生了什么

```mermaid
flowchart TD
    I["同一张完成数据增强的干净图"] --> X["像素线性加噪"]
    I --> D["冻结 DINOv2-B/14"]
    T["每图一个 t"] --> X
    X --> A["JiT 第 1 至 4 层"]
    A --> B["JiT 第 5 至 12 层"]
    B --> V["像素 v-loss"]
    D --> N["逐 token 归一化与 12 组切分"]
    N --> F["特征线性加噪"]
    T --> F
    F --> H["共享 AdaLN 去噪头"]
    A -->|"同位置完整学生 token"| H
    T --> H
    G["通道组编号"] --> H
    H --> M["特征噪声 MSE"]
    V --> L["总损失"]
    M -->|"乘 0.5"| L
```

### 2.1 共用每张图片的时间值

设 $b$ 表示图片，$i$ 表示空间位置，$j$ 表示通道组。JiT 用干净图像的系数定义时间。沿用 [时间采样与像素前向过程](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/denoiser.py#L45-L65) 和 [默认参数](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/main_jit.py#L53-L57)。

$$
s_b\sim\mathcal N(-0.8,0.8^2),\qquad t_b=\operatorname{sigmoid}(s_b),\qquad
x_{b,t}=t_bx_b+(1-t_b)\epsilon_b^x .
$$

例如第 1 张图取到 $t_1=0.3$，它的全部 3,072 个目标都使用干净系数 0.3 和噪声系数 0.7。第 2 张图可以取其他值。辅助头直接接收 `t.flatten()`，不再次采样时间，不查 DDPM 的离散系数表，时间也无需翻转。

两个分支分别产生独立的标准高斯噪声。即便一个像素 patch 恰好也有 $16\times16\times3=768$ 个数，仍需独立生成特征噪声，避免辅助头利用两个分支共享的随机量。

### 2.2 先对齐空间，再切分通道

两个分支共用 JiT 数据管线的裁剪和翻转。JiT 从 256 × 256 输入获得 16 × 16 个 patch。教师把同一视野缩放到 224 × 224，以步长 14 得到同样的 16 × 16 网格。位置 $i=16r+c$ 对应同一行列，无需插值教师 token。

每个教师 token $d_{bi}$ 先进行无可学习参数的尺度归一化。

$$
\bar d_{bi}=\sqrt{768}\,\frac{d_{bi}}{\max(\lVert d_{bi}\rVert_2,10^{-6})},\qquad
u_{bij}=\bar d_{bi}[64j:64(j+1)],\quad 0\le j<12.
$$

普通单位长度归一化会让每维 RMS 降到 $1/\sqrt{768}\approx0.036$。尺度恢复后，非退化 token 每维均方为 1，与单位高斯噪声的尺度相配。整体归一化保留了组与组之间的相对能量差异。

| 同一空间位置 $i$ | 教师通道，左闭右开 | 学生条件 | 组编号 |
|---|---|---|---|
| 第一组 | `[0:64]` | $h^{(4)}_{bi}$ 的全部 768 维 | 0 |
| 第二组 | `[64:128]` | 同一个学生 token | 1 |
| 最后一组 | `[704:768]` | 同一个学生 token | 11 |

### 2.3 预测噪声与反向传播

每个目标只加噪一次。共享的条件去噪头 $f_\phi$ 接收带噪教师组、时间、对应学生 token 和组编号。

$$
z_{bij}=t_b u_{bij}+(1-t_b)\epsilon^d_{bij},\qquad
\hat\epsilon^d_{bij}=f_\phi(z_{bij},t_b,h^{(4)}_{bi},j).
$$

$$
\mathcal L_{\mathrm{KD}}=
\frac{1}{B\cdot256\cdot12\cdot64}
\sum_{b,i,j}\left\|\hat\epsilon^d_{bij}-\epsilon^d_{bij}\right\|_2^2 .
$$

主分支仍然预测干净图像 $\hat x$，令 $a_b=\max(1-t_b,0.05)$。像素损失对批次、通道和空间位置取平均。

$$
\mathcal L_{\mathrm{JiT}}=\operatorname{mean}
\left[\left(\frac{\hat x-x_t}{a_b}-\frac{x-x_t}{a_b}\right)^2\right],
\qquad
\mathcal L=\mathcal L_{\mathrm{JiT}}+0.5\mathcal L_{\mathrm{KD}}.
$$

KD 的梯度经学生条件回到前 4 层及其输入嵌入，也更新去噪头。第 5 至 12 层只接收像素分支的直接监督。冻结教师不接收梯度。辅助头在各组之间共享参数，估计各组条件去噪目标，不显式建模 12 组的完整联合分布。

<a id="changes"></a>

## 3. 如何从两个官方实现移植

### 3.1 从 CondKD 保留哪些设计

官方仓库中需要阅读的 ImageNet 代码位于 `condkd/gendd_imagenet/`。建议按下表顺序阅读。补丁重新实现所需的小型条件头，避免引入原分类训练器和反向采样器。

| CondKD 源码与入口 | 原有行为 | 本版修改 |
|---|---|---|
| [`DiffModel` 的条件与通道组](https://github.com/jiequancui/Representation-Learning-As-Conditional-Generation/blob/e2629b68803d0be0333d8c0106c10c83da2e99cc/condkd/gendd_imagenet/models/diff_model.py#L76-L108) | 对图像级学生向量做 LayerNorm，按目标组数复制条件，引入组编号 | 把样本索引扩展为图片与空间位置的二元组，按组广播条件，去掉类别中心、Mixup 和条件丢弃 |
| [`diffusion_batch_mul`](https://github.com/jiequancui/Representation-Learning-As-Conditional-Generation/blob/e2629b68803d0be0333d8c0106c10c83da2e99cc/condkd/gendd_imagenet/main_gendd_pretrain.py#L117) | 参数默认 10，分组后重复目标 | 保留全部 12 组，取消重复，等价于倍数 1 |
| [`DiffLoss`](https://github.com/jiequancui/Representation-Learning-As-Conditional-Generation/blob/e2629b68803d0be0333d8c0106c10c83da2e99cc/condkd/gendd_imagenet/diffloss.py#L9-L32) | 1000 步 cosine DDPM，内部独立抽取整数时间步，输出通道加倍 | 用 JiT 的连续时间做线性插值，输出 64 维噪声 |
| [`SimpleMLPAdaLN`](https://github.com/jiequancui/Representation-Learning-As-Conditional-Generation/blob/e2629b68803d0be0333d8c0106c10c83da2e99cc/condkd/gendd_imagenet/diffloss.py#L178-L239) | 合并时间、条件和组嵌入，残差调制与零初始化 | 沿用这一结构，宽 320、深 2，直接支持四维张量 |
| [`training_losses`](https://github.com/jiequancui/Representation-Learning-As-Conditional-Generation/blob/e2629b68803d0be0333d8c0106c10c83da2e99cc/condkd/gendd_imagenet/diffusion/gaussian_diffusion.py#L722-L791) | 学习方差时组合 MSE 和 VB | 直接计算噪声 MSE，不需要 DDPM 后验或反向采样 |

**两个不同的计数。** `12` 是覆盖 768 维教师所需的组数。`1` 是同一目标独立加噪的次数。本版既没有把每张图扩成 30,720 个目标，也没有在每个 patch 随机抽取一组。

### 3.2 修改 `model_jit.py`，返回第 4 层特征

[官方 `JiT.forward` 与 `JiT_B_16`](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/model_jit.py#L331-L364) · [补丁对应部分](https://github.com/zrbwsw/CondKD-JiT/blob/ffa19f50e9f9281266b95c7c4ffad8149a36397f/CondKD-JiT-v1.patch#L163-L201)

为 `JiT.forward` 增加仅限关键字的参数 `return_h4=False`。在原循环中完成 `x = block(...)` 后保存张量。在所有 block 和最终像素预测层计算完毕后按开关返回。

```python
# 在原有 block 循环内，紧跟 x = block(...)。
if return_h4 and i == 3:
    h4 = x

# 在原有 unpatchify 调用之后。
return (output, h4) if return_h4 else output
```

这段为插入位置示意，完整实现见补丁。`in_context_start=4` 使用零基下标。执行顺序如下。

| 阶段 | 下标 | token 数量 | 注意事项 |
|---|---:|---:|---|
| 第 4 个 block 完成 | 3 | 256 | 直接保存 `h4`，不要 `detach()` 或切掉前 32 个 token |
| 第 5 个 block 开始前 | 4 | 288 | 原始 JiT 在序列前插入 32 个类别 token |
| 最终输出层前 | 循环结束 | 256 | 保留官方去除类别前缀的代码 |

学生在前 4 层已经通过 AdaLN 获得类别和时间信息。保持默认返回值为像素张量，可使 `generate` 和 `_forward_sample` 的调用方式保持不变。

### 3.3 新增 `patch_condkd.py`，实现教师与辅助头

**教师输入。** [`build_teacher` 和 `teacher_tokens`](https://github.com/zrbwsw/CondKD-JiT/blob/ffa19f50e9f9281266b95c7c4ffad8149a36397f/CondKD-JiT-v1.patch#L219-L240) 在每个训练进程各加载一份本地 ViT-B/14，使用 `eval()`、`requires_grad_(False)` 和 `no_grad()`。输入为 [JiT 数据管线](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/main_jit.py#L139-L160) 已完成裁剪和翻转的干净图，先从 $[-1,1]$ 恢复至 $[0,1]$，再进行带抗锯齿的 bicubic 缩放，最后使用 [ImageNet RGB 均值和标准差](https://github.com/facebookresearch/dinov2/blob/7764ea0f912e53c92e82eb78a2a1631e92725fc8/dinov2/data/transforms.py#L42-L43)。

[`forward_features`](https://github.com/facebookresearch/dinov2/blob/7764ea0f912e53c92e82eb78a2a1631e92725fc8/dinov2/models/vision_transformer.py#L257-L273) 返回的 `x_norm_patchtokens` 已移除 CLS 和 register token。这里的末层归一化、输入图像的 RGB 标准化，以及加噪前的 token RMS 归一化，作用对象各不相同。

**一次性加噪。** [`make_draw`](https://github.com/zrbwsw/CondKD-JiT/blob/ffa19f50e9f9281266b95c7c4ffad8149a36397f/CondKD-JiT-v1.patch#L241-L255) 把时间从 `[B]` 展为 `[B,1,1,1]`。下例省略形状检查及诊断用的固定噪声入口。

```python
target = F.normalize(tokens.detach().float(), dim=-1, eps=1e-6) * math.sqrt(768)
clean = target.reshape(B, 256, 12, 64)
noise = torch.randn_like(clean)
tau = t.float().view(B, 1, 1, 1)
noisy = tau * clean + (1 - tau) * noise
```

**条件头。** [`AdaBlock` 和 `PatchCondKD`](https://github.com/zrbwsw/CondKD-JiT/blob/ffa19f50e9f9281266b95c7c4ffad8149a36397f/CondKD-JiT-v1.patch#L256-L321) 用独立的 [JiT 时间嵌入器](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/model_jit.py#L40-L77) 编码同一个连续时间。学生先归一化并投影一次，随后进行广播。

$$
c_{bij}=W_h\operatorname{LN}(h^{(4)}_{bi})+E_t(t_b)+E_g(j).
$$

| 张量 | 全部 12 组一次计算时的形状 |
|---|---|
| 学生投影 | `[B,256,1,320]` |
| 时间嵌入 | `[B,1,1,320]` |
| 组嵌入 | `[1,1,12,320]` |
| 合并条件及去噪隐藏层 | `[B,256,12,320]` |
| 预测噪声 | `[B,256,12,64]` |
| 每图平方和除以元素数后 | `[B]` |
| 批次均值 | 标量 |

每个残差块从 $c$ 生成 shift、scale、gate，调制当前特征，再经过两层线性映射与 SiLU，最后进行门控残差相加。输出层执行一次 shift 和 scale 调制后映射到 64 维。没有额外的跨 patch 注意力。

**显存控制。** 单个完整的 BF16 隐藏张量每张图片占 $256\times12\times320\times2=1{,}966{,}080$ 字节，即 1.875 MiB。每卡 128 张时仅这个张量就需要 240 MiB，完整训练还要保存多层调制、中间激活、参数和梯度。

`--kd_group_batch 3` 将 12 组分为 4 批。配合 `--kd_checkpoint` 时，反向传播会重新计算组内的中间激活。噪声在循环外一次生成，重计算不会重抽噪声。各批先累计平方和，最后统一除以 $256\times12\times64$，即使最后一批较小也能保持正确权重。仅分批而不开激活检查点时，反向传播前仍可能保留全部分批的计算图。

### 3.4 修改 `denoiser.py`，合并两项损失

[官方 `Denoiser.forward`](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/denoiser.py#L49-L65) · [本版修改](https://github.com/zrbwsw/CondKD-JiT/blob/ffa19f50e9f9281266b95c7c4ffad8149a36397f/CondKD-JiT-v1.patch#L1-L62)

在 `Denoiser.__init__` 中按 `--condkd` 注册 `self.kd`，保证 DDP、优化器和 EMA 初始化时已经能看到辅助头。训练时仍然只调用一次 `sample_t`。以下是开启分支后的核心逻辑，外层变量来自官方实现。

```python
x_pred, h4 = self.net(z, t.flatten(), labels_dropped, return_h4=True)
v_pred = (x_pred - z) / (1 - t).clamp_min(self.t_eps)
pixel_loss = (v - v_pred).square().mean()
kd_loss = self.kd(h4, teacher, t.flatten())
total = pixel_loss + self.kd_weight * kd_loss
return total, pixel_loss.detach(), kd_loss.detach()
```

只对日志中的分项调用 `detach()`。主损失的分母仍使用原有的下界 0.05，KD 分支直接在噪声空间计算 MSE。未传 `--condkd` 时，模型沿用原始单标量损失接口。

### 3.5 修改 `main_jit.py` 与 `engine_jit.py`，处理训练和保存

[入口补丁](https://github.com/zrbwsw/CondKD-JiT/blob/ffa19f50e9f9281266b95c7c4ffad8149a36397f/CondKD-JiT-v1.patch#L114-L162) · [训练循环补丁](https://github.com/zrbwsw/CondKD-JiT/blob/ffa19f50e9f9281266b95c7c4ffad8149a36397f/CondKD-JiT-v1.patch#L63-L113) · [官方优化器与保存逻辑](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/util/misc.py#L240-L278)

1. 在 `main_jit.py` 中创建带辅助头的学生，沿用官方的 DDP、AdamW 和两套 EMA。教师在纯生成评估的提前返回之后创建，作为独立对象传给训练循环。
2. 在 `engine_jit.py` 中使用原始干净图运行教师，将得到的 token 作为第三个参数传给模型。教师特征只作为去噪目标，不传入 JiT 的图像预测网络。
3. 对总损失执行一次 `backward`、一次优化器更新及一次 EMA 更新。所有 rank 同步归约分项损失，仅主进程写 TensorBoard。
4. 检查点沿用 `model`、`model_ema1`、`model_ema2`、`optimizer` 等字段。模型与两套 EMA 含 `net.*`、`kd.*`，不含冻结教师。`--resume` 接收包含 `checkpoint-last.pth` 的目录。

| 新参数 | 默认值 | 使用方式 |
|---|---|---|
| `--condkd` | 关闭 | 打开本版实验。省略即可运行官方 JiT 基线 |
| `--kd_weight` | 0.5 | 乘在原始 KD 均值上，启用时需为正 |
| `--kd_group_batch` | 12 | 单次并行计算 1 至 12 组，总覆盖固定为 12 |
| `--kd_checkpoint` | 关闭 | 打开辅助头的激活重计算 |
| `--dino_repo` | 空 | 启用 KD 训练时指定本地官方 DINOv2 根目录 |
| `--dino_weights` | 空 | 指定无 register 的 ViT-B/14 backbone 权重文件 |

<a id="run"></a>

## 4. 从自检到训练

### 4.1 先验证几何、梯度和权重

在应用补丁并激活 JiT 环境后执行。前两条命令使用合成数据，不依赖 ImageNet。第三条加载真实教师，检查模型、权重和输入形状。

```bash
python smoke_condkd.py
TORCH_COMPILE_DISABLE=1 python smoke_condkd.py --backbone

python - <<'PY'
import os
import torch
from patch_condkd import build_teacher, teacher_tokens, make_draw

teacher = build_teacher(os.environ["DINO_REPO"], os.environ["DINO_WEIGHTS"], "cuda")
x = torch.rand(2, 3, 256, 256, device="cuda") * 2 - 1
tokens = teacher_tokens(teacher, x)
clean, _ = make_draw(tokens, torch.ones(2, device="cuda"))
assert not teacher.training and not tokens.requires_grad
assert not any(p.requires_grad for p in teacher.parameters())
assert torch.isfinite(clean).all()
torch.testing.assert_close(clean.square().mean((-1, -2)), torch.ones(2, 256, device="cuda"))
print("DINOv2 OK", tokens.shape, clean.shape)
PY
```

[`smoke_condkd.py`](https://github.com/zrbwsw/CondKD-JiT/blob/ffa19f50e9f9281266b95c7c4ffad8149a36397f/CondKD-JiT-v1.patch#L322-L403) 中的默认测试覆盖 $t=0$、$t=1$、整体归一化、全组与 5+5+2 分批、学生梯度、12 个组嵌入的梯度和教师接口。`--backbone` 还会在 CUDA 上验证原始返回值与开启第 4 层输出后的像素预测一致，并检查联合反向传播。官方 JiT 的 RoPE 和注意力实现使用 CUDA，完整主干测试需要 GPU。

**如何解读第一次反向传播。** 辅助头的调制层和输出层采用零初始化，初始预测为零，逐元素 KD 期望接近 1。第一次反传时，非零输出层梯度可以与零学生条件梯度同时出现。默认测试显式为部分层设置小的非零权重以验证梯度通路，该操作只出现在测试脚本。真实训练应在若干次有效参数更新后再检查条件梯度。

### 4.2 单卡小规模试跑

建议用一个独立的 ImageNet 格式小目录检查训练和保存。若 `IMAGENET_PATH` 指向完整 ImageNet，下列命令会遍历整个训练集一轮。该试跑的 batch、学习率和 warmup 只用于排查实现问题。

```bash
torchrun --standalone --nproc_per_node=1 main_jit.py \
  --model JiT-B/16 --img_size 256 --batch_size 2 --num_workers 2 \
  --epochs 1 --warmup_epochs 0 --lr 1e-4 --log_freq 1 \
  --data_path "$IMAGENET_PATH" --output_dir "$PWD/runs/check_v1" \
  --condkd --kd_weight 0.5 --kd_group_batch 3 --kd_checkpoint \
  --dino_repo "$DINO_REPO" --dino_weights "$DINO_WEIGHTS"
```

检查 TensorBoard 的 `train_loss`、`train_pixel`、`train_condkd`，第三项记录乘以 0.5 之前的原始 MSE。相同 step 应满足 `train_loss ≈ train_pixel + 0.5 × train_condkd`。确认最后写出了 `checkpoint-last.pth`，并检查显存峰值与每秒处理图片数。

### 4.3 正式训练示例

下例沿用 [JiT 官方 256 分辨率训练示例](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/README.md#L53-L69) 的 8 卡、每卡 128、600 epoch 和基础学习率。仅作为可比的目标配置，新增教师及 12 组去噪会增加显存和计算需求，需先测单卡容量。这里开启分批重计算，仍使用全部 12 组。

```bash
torchrun --standalone --nproc_per_node=8 main_jit.py \
  --model JiT-B/16 --img_size 256 --proj_dropout 0.0 \
  --P_mean -0.8 --P_std 0.8 --noise_scale 1.0 --t_eps 0.05 \
  --batch_size 128 --blr 5e-5 --epochs 600 --warmup_epochs 5 \
  --seed 0 --data_path "$IMAGENET_PATH" --output_dir "$OUT" \
  --condkd --kd_weight 0.5 --kd_group_batch 3 --kd_checkpoint \
  --dino_repo "$DINO_REPO" --dino_weights "$DINO_WEIGHTS"
```

- **基线**　删去最后两行的所有 KD 和教师参数，去掉倒数第三行末尾的续行符，另设输出目录。其余训练设置保持一致。
- **续训**　使用原训练参数并加 `--resume "$OUT"`。先确认目录下存在 `checkpoint-last.pth`，否则官方入口会从头开始。不同结构的优化器与 EMA 不能直接混用。
- **学习率**　官方入口在未传 `--lr` 时使用 `blr × 全局 batch / 256`。示例全局 batch 为 1,024，实际学习率为 $2\times10^{-4}$。减小每卡 batch 会同时改变学习率和每轮更新次数，需同步调整对照组。
- **显存不足**　先在开启 `--kd_checkpoint` 时把 `--kd_group_batch` 从 3 降到 1，这仍会计算 12 组。再考虑降低每卡图片数。记录峰值显存、全局 batch 和训练时间。

### 4.4 生成评估与导出

评估完整训练检查点时保留 `--condkd`，这样能严格加载 `kd.*` 参数。评估分支会在构建 DINOv2 之前返回，[采样代码](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/denoiser.py#L67-L122) 只调用 `self.net`。保留辅助头对象会占用少量参数内存，采样时不会调用它或增加 NFE。

```bash
test -f "$OUT/checkpoint-last.pth" && \
torchrun --standalone --nproc_per_node=8 main_jit.py \
  --evaluate_gen --condkd --model JiT-B/16 --img_size 256 \
  --resume "$OUT" --output_dir "$OUT" --data_path "$IMAGENET_PATH" \
  --sampling_method heun --num_sampling_steps 50 --gen_bsz 128 \
  --num_images 50000 --cfg 2.9 --interval_min 0.1 --interval_max 1.0
```

原始入口会先创建训练数据集，纯评估时也应传入有效的 `--data_path`。保持各组 CFG、区间、采样步数、EMA 和参考统计一致。默认使用 [第一套 EMA](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/engine_jit.py#L86-L93) 和 [`fid_stats/jit_in256_stats.npz`](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/engine_jit.py#L133-L158)。该评估脚本在计算指标后清理生成图片目录，需要留样时提前调整保存逻辑。

要在未打补丁的官方 JiT 中只使用主干，可从自己训练的检查点导出纯 `JiT` 模型权重。下面生成的文件适合 `JiT_models["JiT-B/16"](...).load_state_dict(...)`，不包含优化器和 EMA 列表，不可用来直接续训。

```bash
python - <<'PY'
from pathlib import Path
import os
import torch

root = Path(os.environ["OUT"])
ckpt = torch.load(root / "checkpoint-last.pth", map_location="cpu", weights_only=False)
net = {k.removeprefix("net."): v for k, v in ckpt["model_ema1"].items()
       if k.startswith("net.")}
assert net and not any(k.startswith("kd.") for k in net)
torch.save(net, root / "jit_b16_ema1_only.pth")
PY
```

<a id="experiments"></a>

## 5. 怎样判断学生特征是否真的有帮助

### 5.1 固定噪声，打乱空间条件

线性插值下，当 $0<t<1$，定义隐式的干净特征估计 $\hat u=(z-(1-t)\hat\epsilon)/t$。可得

$$
\lVert \hat\epsilon-\epsilon\rVert_2^2
=\frac{t^2}{(1-t)^2}\lVert\hat u-u\rVert_2^2 .
$$

这只用于解释，不需要训练时显式除以 $t$。例如 $t=0.1$ 时，若直接输出 $\hat\epsilon=z$，其误差为 $0.1(u-\epsilon)$。在完整 768 维上平均，归一化后的目标与独立单位噪声给出约 0.02 的期望 MSE，即便去噪头忽略了学生条件。因此，原始 KD 损失的下降无法单独证明表征学习有效。

建议在固定验证批次和固定时间上，复用同一份教师特征及特征噪声，只打乱每张图片内部的学生空间位置。下面是独立诊断函数，可在验证时调用，未加入默认训练循环。传入解包后的 `Denoiser`、带噪图片对应的 `h4`、同一干净图对应的 `tokens` 以及形状为 `[B]` 的同一个 `t`。

```python
import torch

@torch.no_grad()
def spatial_gap(model, h4, tokens, t):
    b, n, d = h4.shape
    noise = torch.randn(b, n, 12, 64, device=h4.device)
    order = torch.rand(b, n, device=h4.device).argsort(dim=1)
    wrong = h4.gather(1, order[..., None].expand(b, n, d))
    matched = model.kd.per_image(h4, tokens, t, noise)
    shuffled = model.kd.per_image(wrong, tokens, t, noise)
    return matched, shuffled, shuffled - matched
```

分别报告 $t=0.1,0.3,0.5,0.7,0.9$ 的平均差值。正差值支持模型利用空间对应关系。差值很小也可能意味着模型利用了全图共享的信息，可补做固定时间的跨图像打乱。该诊断衡量的是条件依赖性，最终仍以生成质量和成本为准。

### 5.2 实验顺序与记录

| 实验 | 相对设置 | 目的 | 当前实现 |
|---|---|---|---|
| E0 | 官方 JiT-B/16 | 测生成基线和吞吐量 | 不传 `--condkd` |
| E1 | 第 4 层 + 相同教师 + REPA，权重 0.5 | 对照确定性投影和余弦对齐 | 独立对照，补丁未实现 |
| E2 | 第 4 层 + CondKD，全部 12 组，共享时间，权重 0.5 | 本版主实验 | 传 `--condkd` |
| E3 | 在 E2 上只改为独立的特征时间 | 检查共享时间的影响 | 后续消融 |

先在同一训练预算比较 E0、E1、E2。E3 可按相同的 Logit-Normal 分布为每图另采一个时间，特征加噪和头的时间输入同时切换到该值，保留像素分支的时间。这样可以隔离“两个时间是否相同”这一变量。

每次记录提交、随机种子、全局 batch、优化步数、训练时长、images/s、峰值显存、两项未加权损失、空间打乱差值和 FID-50K。对照组即使相同随机种子，也可能因教师初始化和辅助噪声改变随机数流。若需要逐样本严格配对，应额外固定数据次序与像素噪声。

## 6. 常见问题排查

| 现象 | 优先检查 |
|---|---|
| 第 4 层出现 224 或 288 个 token | 是否误删 32 个图像 token，或把零基下标 4 当成第 4 层 |
| 教师输出为 257 个 token | 是否使用了包含 CLS 的输出，检查 `x_norm_patchtokens` |
| KD 初始均值接近 12 | 是否把 12 组分别取均值后直接求和 |
| KD 很低，但打乱空间几乎无影响 | 先分时间桶检查，再排查学生特征是否被 `detach` |
| 断点加载报缺少或多出 `kd.*` | 核对运行开关、检查点类型和输出目录 |
| 启用 KD 后检查点显著变大 | 检查是否误把整个教师注册到 `Denoiser`，或复制了 12 套独立去噪头 |

## 来源及使用范围

本实验保留 [JiT 的 MIT 许可](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/LICENSE) 和官方训练流程。条件蒸馏设计参考 [Knowledge Distillation as Conditional Generation](https://github.com/jiequancui/Representation-Learning-As-Conditional-Generation/blob/e2629b68803d0be0333d8c0106c10c83da2e99cc/condkd/gendd_imagenet/diffloss.py)，教师采用 [DINOv2 官方模型](https://github.com/facebookresearch/dinov2/blob/7764ea0f912e53c92e82eb78a2a1631e92725fc8/dinov2/hub/backbones.py#L87-L91)。本仓库仅提供适配补丁和实验说明，不提供预训练教师权重、ImageNet 数据或未经验证的性能数字。
