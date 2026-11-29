# 大模型参数量与计算量估算

## 内容概览

- Decoder-only 模型的参数量拆解与手算
- 一次前向的 `2PT` FLOPs 近似
- 完整训练的 `6PT` FLOPs 与训练时间估算
- MFU 的定义、统计口径与示例计算

模型名称里的 7B、14B 或 70B 只是规模标签。要判断模型能否装入显存，以及一次训练或推理需要多少计算，还要结合层数、隐藏维度、词表、前馈网络结构和 Token 数。

本文建立「模型结构 → 参数量 → 工作负载计算量 → 模型 FLOPs 利用率（MFU）」的估算链：先把模型配置转换成参数与计算预算，再区分理论计算量与实测吞吐。

## 1. Decoder-only 模型参数量

### 1.1 模型结构与计算边界

先选定一个简化结构：隐藏维度为 $d$，词表大小为 $V$，层数为 $L$；注意力使用多头注意力（MHA），每块有两个仅含缩放向量的归一化层。计算中省略偏置和末尾归一化层，词嵌入与输出头默认不共享。

### 1.2 参数组件拆解

**词嵌入与输出头**

词嵌入和输出头各有 $Vd$ 个参数，合计 $2Vd$。共享两者时只减少一份 $Vd$，而不是整个模型的参数量减半。

**注意力投影**

Q、K、V 和输出投影各有一个 $d\times d$ 矩阵，因此每层共有：

$$
4\times d^2
$$

个注意力参数。分组查询注意力（GQA）会改变 K、V 投影的大小，需要按实际头数另算。

**前馈网络与归一化**

设前馈中间维度为 $m$：

- 标准 FFN 有升维、降维两个矩阵，参数量为 $2dm$；
- SwiGLU 多一个门控投影，共 $3dm$；
- 每层两个归一化缩放向量另占 $2d$ 个参数。

标准 FFN 取 $m=4d$，或 SwiGLU 取 $m\approx8d/3$ 时，前馈参数均约为 $8d^2$。省略较小的归一化项，每层参数近似为：

$$
4d^2+8d^2=12d^2
$$

加上词嵌入与输出头，得到常用近似：

$$
P\approx2Vd+12Ld^2
$$

![模型结构到参数量的估算链路](https://raw.githubusercontent.com/swpucwf/MyBolgImage/main/img/image-20261129122200727.png)

### 1.3 小型配置参数量核算

取 $V=10$、$d=6$、$L=1$，标准 FFN 的中间维度为：

$$
m=4d=4\times6=24
$$

逐项计算：

| 组件 | 计算 | 参数量 |
| --- | --- | ---: |
| 词嵌入 | $Vd=10\times6$ | 60 |
| 输出头 | $Vd=10\times6$ | 60 |
| 注意力投影 | $4d^2=4\times6^2$ | 144 |
| 标准 FFN | $2dm=2\times6\times24$ | 288 |
| 归一化向量 | $2d=2\times6$ | 12 |
| 合计 | $60+60+144+288+12$ | 564 |

近似公式不计归一化：

$$
2Vd+12Ld^2=2\times10\times6+12\times1\times6^2=120+432=552
$$

552 与 564 的差额正好是 12 个归一化参数。SwiGLU 取 $m=16$ 时，前馈参数为：

$$
3dm=3\times6\times16=288
$$

与标准 FFN 的 288 相同，因此总数仍为 564。

### 1.4 参数量估算实现

下面的函数显式计入归一化参数，并使用实际整数中间维度。

```python
def calculate_transformer_params(
    vocab_size,
    hidden_dim,
    num_layers,
    intermediate_size=None,
    tie_embeddings=False,
    ffn_type='swiglu',
):
    """按 dense Decoder-only Transformer 的简化结构估算参数量。"""
    if min(vocab_size, hidden_dim, num_layers) <= 0:
        raise ValueError('vocab_size、hidden_dim 和 num_layers 必须为正数')
    if ffn_type not in {'dense', 'swiglu'}:
        raise ValueError("ffn_type 必须为 'dense' 或 'swiglu'")
    if intermediate_size is not None and intermediate_size <= 0:
        raise ValueError('intermediate_size 必须为正数')

    if intermediate_size is None:
        intermediate_size = 4 * hidden_dim if ffn_type == 'dense' else round(8 * hidden_dim / 3)

    embedding_params = vocab_size * hidden_dim
    attention_params = num_layers * (4 * hidden_dim * hidden_dim)
    ffn_matrix_count = 2 if ffn_type == 'dense' else 3
    ffn_params = num_layers * (ffn_matrix_count * hidden_dim * intermediate_size)
    layernorm_params = num_layers * (2 * hidden_dim)
    lm_head_params = 0 if tie_embeddings else vocab_size * hidden_dim

    return embedding_params + attention_params + ffn_params + layernorm_params + lm_head_params


def test_calculate_transformer_params():
    dense_small = calculate_transformer_params(10, 6, 1, ffn_type='dense')
    swiglu_small = calculate_transformer_params(10, 6, 1, intermediate_size=16)

    assert dense_small == 120 + 144 + 288 + 12 == 564
    assert swiglu_small == dense_small
    assert dense_small - (2 * 10 * 6 + 12 * 6**2) == 12
    assert calculate_transformer_params(10, 6, 1, tie_embeddings=True) == 504

    tied = calculate_transformer_params(1000, 64, 2, 256, tie_embeddings=True)
    untied = calculate_transformer_params(1000, 64, 2, 256, tie_embeddings=False)
    dense = calculate_transformer_params(1000, 64, 2, 256, tie_embeddings=True, ffn_type='dense')

    assert tied == 195328
    assert untied == 259328
    assert dense == 162560

    result = calculate_transformer_params(32000, 4096, 32, 11008, tie_embeddings=False)
    assert result == 6_738_411_520

    print('参数量函数测试通过')


test_calculate_transformer_params()
```

### 1.5 7B 级配置参数量核算

取 $V=32000$、$d=4096$、$L=32$、SwiGLU 中间维度 $m=11008$，词嵌入与输出头不共享。这里的 11008 是显式配置，不替换成未经取整的 $8d/3$。

**词嵌入与输出头**

$$
2Vd=2\times32000\times4096=262144000
$$

**注意力投影**

$$
4096^2=16777216
$$

$$
L\times4d^2=32\times4\times16777216=2147483648
$$

**SwiGLU 前馈网络**

$$
d\times m=4096\times11008=45088768
$$

$$
L\times3dm=32\times3\times45088768=4328521728
$$

**归一化向量**

$$
L\times2d=32\times2\times4096=262144
$$

**总参数量**

$$
262144000+2147483648+4328521728+262144=6738411520
$$

即约 6.74B。逐项相加时，注意力、前馈网络和词嵌入输出头是主要来源，归一化参数只有 262144。

```python
vocab_size = 32000
hidden_dim = 4096
num_layers = 32
intermediate_size = 11008

total_params = calculate_transformer_params(
    vocab_size,
    hidden_dim,
    num_layers,
    intermediate_size,
    tie_embeddings=False,
)
print(f"估算参数量: {total_params / 1e9:.2f}B")
print("当前配置：MHA、三矩阵 SwiGLU、每块两个归一化向量、词嵌入与输出头不共享。")
```

```text
估算参数量: 6.74B
当前配置：MHA、三矩阵 SwiGLU、每块两个归一化向量、词嵌入与输出头不共享。
```

## 2. 前向计算量估算

### 2.1 前向计算量近似

对 dense Transformer，1 个参数处理 1 个 Token 常用约 2 次浮点运算估算。矩阵乘法 $Y=W\times X$ 中，每个权重元素对应一次乘法和一次加法，即一次 MAC 计为 2 FLOPs。

因此：

$$
C_{forward}\approx2PT
$$

其中 $P$ 是模型总参数量，$T$ 是处理的 Token 数。该公式忽略了 Attention 矩阵乘积、归一化、激活函数、padding 和其他算子；这些项的占比会随序列长度、模型结构和 batch 改变，不能固定写成 99%。

### 2.2 7B 模型前向计算量核算

取 $P=7\times10^9$、$T=1\times10^{12}$：

$$
C_{forward}\approx2\times7\times10^9\times1\times10^{12}
$$

$$
=14\times10^{21}=1.4\times10^{22}\ \text{FLOPs}
$$

### 2.3 前向计算量估算实现

```python
def calculate_forward_flops(num_params_b, num_tokens, flops_per_param_token=2):
    """粗估 dense Transformer 一次前向的 FLOPs。"""
    if num_params_b < 0 or num_tokens < 0 or flops_per_param_token < 0:
        raise ValueError('参数量、token 数和 FLOPs 系数不能为负数')
    return num_params_b * 1_000_000_000 * num_tokens * flops_per_param_token


def test_calculate_flops():
    result = calculate_forward_flops(7, 1_000_000_000_000)
    assert result == 14_000_000_000_000_000_000_000
    print('FLOPs 函数测试通过')


test_calculate_flops()
```

观察前向 FLOPs 对 token 数的敏感性， W固定参数量，只改变 Token 数：

```python
def compare_forward_token_scales(num_params_b, token_counts):
    """比较不同 token 数下的一次前向 FLOPs；结果不是实测耗时。"""
    if not token_counts or any(tokens < 0 for tokens in token_counts):
        raise ValueError('token_counts 不能为空且不能包含负数')
    return {tokens: calculate_forward_flops(num_params_b, tokens) for tokens in token_counts}


print('7B 模型不同 token 数的前向 FLOPs：')
for tokens, flops in compare_forward_token_scales(7, [1_000, 8_000, 32_000]).items():
    print(f'{tokens:>6} tokens -> {flops:.2e} FLOPs')
```

```text
7B 模型不同 token 数的前向 FLOPs：
  1000 tokens -> 1.40e+13 FLOPs
  8000 tokens -> 1.12e+14 FLOPs
 32000 tokens -> 4.48e+14 FLOPs
```

## 3. 训练计算量与时间估算

### 3.1 训练计算量分解

训练不仅包含前向传播计算损失，还包含反向传播计算梯度：

1. 前向传播约 $2PT$ FLOPs；
2. 计算激活值梯度约 $2PT$ FLOPs；
3. 计算权重梯度约 $2PT$ FLOPs。

因此反向传播约为前向的 2 倍，总训练计算量为：

$$
C_{train}=C_{forward}+C_{backward}\approx2PT+4PT=6PT
$$

不同训练方式的资源边界不同：

| 训练方式 | 前向与反向 | 优化器状态 | 底座权重 | 本文处理方式 |
| --- | --- | --- | --- | --- |
| 全参数训练 / 微调 | 全模型参与 | 覆盖全部参数 | 通常可更新 | 作为 `6PT` 基线 |
| LoRA | 经过底座并更新 Adapter | 主要维护 Adapter | 通常冻结 | 只作概念对照 |
| QLoRA | 量化底座参与计算并更新 Adapter | 主要维护 Adapter | 低比特冻结 | 只作资源边界说明 |

LoRA 和 QLoRA 的收益不能只从 FLOPs 公式判断；激活、量化反量化、kernel 和实际 workload 仍需测量。

### 3.2 7B 模型训练计算量核算

取 $P=7\times10^9$、$T=1\times10^{12}$：

$$
C_{train}\approx6\times7\times10^9\times1\times10^{12}
$$

$$
=42\times10^{21}=4.2\times10^{22}\ \text{FLOPs}
$$

对应拆分为：

- 前向：$1.4\times10^{22}$ FLOPs；
- 激活梯度：$1.4\times10^{22}$ FLOPs；
- 权重梯度：$1.4\times10^{22}$ FLOPs。

### 3.3 千卡 A100 集群训练时间估算

假设每张 A100 的 BF16 理论峰值为 312 TFLOP/s，有效效率为 35%，集群规模为 1000 张卡。

单卡有效算力：

$$
312\times10^{12}\times0.35=109.2\times10^{12}\ \text{FLOP/s}
$$

集群有效算力：

$$
109.2\times10^{12}\times1000=1.092\times10^{17}\ \text{FLOP/s}
$$

训练时间：

$$
\frac{4.2\times10^{22}}{1.092\times10^{17}}
=384615.38\ \text{s}
$$

换算为小时和天：

$$
384615.38\div3600=106.84\ \text{h}
$$

$$
106.84\div24=4.45\ \text{days}
$$

该结果随峰值、效率、并行方式和统计口径变化，只用于建立数量级直觉，也没有检查显存容量是否足够。

### 3.4 训练计算量与时间估算实现

```python
def calculate_training_flops(num_params_b, num_tokens, flops_per_param_token=6):
    """粗估 dense Transformer 训练 FLOPs，不代表真实训练耗时。"""
    if num_params_b < 0 or num_tokens < 0 or flops_per_param_token < 0:
        raise ValueError('参数量、token 数和 FLOPs 系数不能为负数')
    return num_params_b * 1_000_000_000 * num_tokens * flops_per_param_token


def estimate_training_time(num_params_b, num_tokens, gpu_tflops, num_gpus, efficiency=0.35):
    """按理论训练 FLOPs 和假设效率估算小时数。"""
    if gpu_tflops <= 0 or num_gpus <= 0 or not 0 < efficiency <= 1:
        raise ValueError('gpu_tflops、num_gpus 必须为正数，efficiency 必须在 (0, 1]')

    total_flops = calculate_training_flops(num_params_b, num_tokens)
    effective_flops = gpu_tflops * 1e12 * num_gpus * efficiency
    return total_flops / effective_flops / 3600


def training_flops_breakdown(num_params_b, num_tokens):
    """拆出前向、反向和训练总 FLOPs。"""
    forward = calculate_forward_flops(num_params_b, num_tokens)
    activation_backward = 2 * num_params_b * 1_000_000_000 * num_tokens
    weight_backward = 2 * num_params_b * 1_000_000_000 * num_tokens
    return {
        'forward': forward,
        'activation_backward': activation_backward,
        'weight_backward': weight_backward,
        'total': forward + activation_backward + weight_backward,
    }


breakdown = training_flops_breakdown(7, 1_000_000_000_000)
assert breakdown['total'] == calculate_training_flops(7, 1_000_000_000_000)
assert calculate_training_flops(7, 1_000_000_000_000) == 3 * calculate_forward_flops(7, 1_000_000_000_000)
print('训练 FLOPs 拆分:', {key: f'{value:.2e}' for key, value in breakdown.items()})

scenarios = [
    ('1x A100 80GB', 312, 1, 0.35),
    ('8x A100 80GB', 312, 8, 0.35),
    ('1000x A100 80GB', 312, 1000, 0.35),
    ('8 卡假设峰值 500 TFLOP/s', 500, 8, 0.45),
]

assert abs(estimate_training_time(7, 1_000_000_000_000, 312, 1000, 0.35) / 24 - 4.451566951566952) < 1e-9
print('7B 训练计算时间粗估（1T tokens；峰值与效率为给定条件，不检查显存容量）：')
print('-' * 70)

for name, gpu_tflops, num_gpus, efficiency in scenarios:
    hours = estimate_training_time(7, 1_000_000_000_000, gpu_tflops, num_gpus, efficiency)
    print(f"{name:<20} {hours:>12.1f} 小时  ({hours / 24:>8.1f} 天)")
    
```

```text
训练 FLOPs 拆分: {'forward': '1.40e+22', 'activation_backward': '1.40e+22', 'weight_backward': '1.40e+22', 'total': '4.20e+22'}
7B 训练计算时间粗估（1T tokens；峰值与效率为给定条件，不检查显存容量）：

----------------------------------------------------------------------

1x A100 80GB             106837.6 小时  (  4451.6 天)
8x A100 80GB              13354.7 小时  (   556.4 天)
1000x A100 80GB            106.8 小时  (     4.5 天)
8 卡假设峰值 500 TFLOP/s     6481.5 小时  (   270.1 天)
```

## 4. 模型 FLOPs 利用率（MFU）

### 4.1 MFU 定义与统计口径

MFU 用模型实际完成的 FLOPs 除以耗时，再除以同一统计范围内的硬件峰值：

$$
MFU=\frac{C_{model}}{t_{elapsed}\times C_{peak}}
$$

三项必须覆盖同一范围：计算整个集群的模型工作量时，分母使用参与设备的峰值之和；计算单卡工作量时，使用单卡峰值。

硬件不会把所有时间都花在矩阵乘法上。显存带宽、通信、kernel 效率、输入流水线和并行策略都会影响 MFU，但它不能单独代表训练工程质量。

### 4.2 MFU 计算示例

给定模型工作量 $C_{model}=10^{15}$ FLOPs，耗时 $t=10$ 秒，单卡峰值 $312$ TFLOP/s：

实际达到的吞吐：

$$
\frac{10^{15}}{10}=10^{14}\ \text{FLOP/s}
$$

硬件峰值：

$$
312\times10^{12}=3.12\times10^{14}\ \text{FLOP/s}
$$

因此：

$$
MFU=\frac{10^{14}}{3.12\times10^{14}}
=\frac{1}{3.12}\approx0.3205=32.05\%
$$

8 卡场景中，模型工作量和峰值都扩大 8 倍：

$$
\frac{8\times10^{15}}{10\times8\times312\times10^{12}}
=\frac{1}{3.12}
$$

所以耗时相同时，MFU 保持不变。

### 4.3 时间占比与 MFU 的区别

计算时间占比只说明时间花在哪里，不能直接推出 MFU。给定互不重叠的计算、显存等待和通信等待区间，可以先算时间占比，再结合模型 FLOPs 和硬件峰值计算 MFU。

较低的 MFU 只能说明需要继续检查，不能单独证明通信或 I/O 是主瓶颈；应把它与时间线、访存、通信和输入流水线记录一起分析。

### 4.4 MFU 估算实现

```python
def calculate_mfu(model_flops, elapsed_seconds, peak_tflops):
    """用同一范围的模型 FLOPs、完成秒数和总峰值 TFLOP/s 计算 MFU。"""
    if model_flops < 0 or elapsed_seconds <= 0 or peak_tflops <= 0:
        raise ValueError('model_flops 不能为负数，elapsed_seconds 和 peak_tflops 必须为正数')

    achieved_flops = model_flops / elapsed_seconds
    return achieved_flops / (peak_tflops * 1e12)


def compute_time_fraction(compute_ms, memory_wait_ms, comm_wait_ms):
    """汇总非重叠的计算与等待区间；不据此推断设备瓶颈。"""
    if min(compute_ms, memory_wait_ms, comm_wait_ms) < 0:
        raise ValueError('时间区间须为非负数')

    total_ms = compute_ms + memory_wait_ms + comm_wait_ms
    if total_ms <= 0:
        return {'compute_time_fraction': 0.0, 'dominant_stall': 'none', 'stall_ratio': 0.0}

    compute_fraction = compute_ms / total_ms
    stalls = {'memory': memory_wait_ms, 'communication': comm_wait_ms}
    if memory_wait_ms == comm_wait_ms:
        dominant = 'none' if memory_wait_ms == 0 else 'mixed'
    else:
        dominant = max(stalls, key=stalls.get)

    return {
        'compute_time_fraction': round(compute_fraction, 3),
        'dominant_stall': dominant,
        'stall_ratio': round((memory_wait_ms + comm_wait_ms) / total_ms, 3),
    }


cases = [
    (100, 30, 20),
    (100, 60, 40),
    (100, 10, 5),
]
for case in cases:
    print(case, '->', compute_time_fraction(*case))

print('MFU example:', round(calculate_mfu(1e15, 10, 312), 4))
single_mfu = calculate_mfu(1e15, 10, 312)
cluster_mfu = calculate_mfu(8e15, 10, 8 * 312)

assert abs(single_mfu - 1 / 3.12) < 1e-12
assert single_mfu == cluster_mfu
assert compute_time_fraction(100, 0, 0)['dominant_stall'] == 'none'
assert compute_time_fraction(100, 30, 20)['compute_time_fraction'] == 0.667
assert compute_time_fraction(0, 0, 0)['dominant_stall'] == 'none'
print('A high compute-time fraction does not by itself prove high MFU')
```

```text
(100, 30, 20) -> {'compute_time_fraction': 0.667, 'dominant_stall': 'memory', 'stall_ratio': 0.333}
(100, 60, 40) -> {'compute_time_fraction': 0.5, 'dominant_stall': 'memory', 'stall_ratio': 0.5}
(100, 10, 5) -> {'compute_time_fraction': 0.87, 'dominant_stall': 'memory', 'stall_ratio': 0.13}
MFU example: 0.3205
A high compute-time fraction does not by itself prove high MFU
```

## 写在最后

参数量、FLOPs 和 MFU 是三个不同层次：参数量描述模型规模，FLOPs 描述完成工作负载所需的理论运算量，MFU 描述实际吞吐相对于硬件峰值的比例。估算时先统一结构、Token 数、精度、设备范围和统计口径，再用实测数据校正。
