# GPU 物理架构与内存层级

难度：Hard ｜ 环境：CPU-first ｜ 标签：硬件系统、GPU、内存层级 ｜ 目标人群：具备基础张量运算知识的读者

## 内容概览

- GPU 计算吞吐、显存带宽与容量约束
- 矩阵乘的计算量、存储字节与执行路径
- 内存层级、算术强度与 Roofline 模型
- Attention 工作集随序列长度的增长
- 多卡显存分摊与通信开销

GPU 上的模型计算同时受计算吞吐、显存带宽和容量约束。流式多处理器（SM）组织线程执行，并使用寄存器与共享内存等片上资源。当前阶段访问或暂时保留的数据集合称为工作集（Working Set）；它的大小与复用关系影响哪些数据可以保留、哪些需要反复搬运。

同样叫 GPU，不同产品的显存、片上资源和指令能力并不相同；架构名称也不能直接当作某块设备的完整规格。本文把这些差别连接到计算单元、内存层级和工作集，支撑算子优化中分块、矩阵计算与资源判断。

## 1. 计算吞吐与数据供给

### 1.1 资源约束分类

GPU 规格中的峰值算力只描述计算单元最快能完成多少运算，不表示数据已经及时送到计算单元。Transformer 由多个重复的计算模块组成，Attention 和 MLP 都会产生输入、权重、激活与中间结果；如果这些数据的读取、写回和复用跟不上，计算单元就会等待，峰值算力也无法转化为同等的程序加速。

判断一个算子受什么限制，可以先量化两个问题：它要完成多少计算，以及要从内存搬运多少数据。前者用 FLOPs 表示，后者用 Bytes 表示。

| 现象 | 候选约束 | 需要核对 |
| --- | --- | --- |
| 数据装不下 | 显存容量 | 当前工作集、临时缓冲与可用容量 |
| 数据搬得慢 | 显存带宽或访存路径 | 实际搬运量、缓存命中与有效带宽 |
| 计算做得慢 | 计算吞吐 | 实际计算路径、吞吐与资源用量 |

不同 GPU 代际会在 dtype 支持、片上存储、异步搬运和互连能力上做不同取舍。这些能力会改变算子执行方式，但不能只凭架构名称判断具体性能。

![GPU 计算单元与内存层级关系](https://raw.githubusercontent.com/swpucwf/MyBolgImage/main/img/image-20261129211719081.png)

### 1.2 数据传输时间估算

固定 1 MiB 数据，只改变假设带宽。字节数除以带宽得到纯传输时间，不是单次内存访问延迟；实际存储层次的带宽需按设备与访问方式查询或测量。

1 MiB 的字节数为：

$$
1\ \text{MiB}=1024^2=1048576\ \text{Bytes}
$$

1000 GB/s 下的纯传输时间为：

$$
\frac{1048576}{1000\times10^9}\ \text{s}
=1.048576\times10^{-6}\ \text{s}
=1.048576\ \mu\text{s}
$$

2000 GB/s 下带宽翻倍，因此时间减半：

$$
\frac{1.048576}{2}=0.524288\ \mu\text{s}
$$

```python
import math


def bytes_to_gb(bytes_val: float) -> float:
    """将字节量换算为十进制 GB。"""
    return bytes_val / 1e9


def estimate_transfer_times(bandwidths_gb_s: dict, payload_bytes: int = 1024**2) -> dict:
    """按显式带宽场景计算纯传输毫秒数。"""
    if type(payload_bytes) is not int or payload_bytes < 0:
        raise ValueError("payload_bytes 须为非负整数")

    result = {}
    for name, bandwidth in bandwidths_gb_s.items():
        if type(bandwidth) not in (int, float) or not math.isfinite(bandwidth) or bandwidth <= 0:
            raise ValueError("场景带宽须为有限正实数，单位 GB/s")
        result[name] = {
            "bandwidth_gb_s": bandwidth,
            "estimated_transfer_ms": payload_bytes / (bandwidth * 1e9) * 1e3,
        }
    return result


bandwidths_gb_s = {"scenario_a": 1000, "scenario_b": 2000}
mem_analysis = estimate_transfer_times(bandwidths_gb_s=bandwidths_gb_s)

assert bytes_to_gb(1_000_000_000) == 1
assert math.isclose(mem_analysis["scenario_a"]["estimated_transfer_ms"], 0.001048576)
assert mem_analysis["scenario_b"]["estimated_transfer_ms"] == (
    mem_analysis["scenario_a"]["estimated_transfer_ms"] / 2
)
assert estimate_transfer_times(
    bandwidths_gb_s=bandwidths_gb_s,
    payload_bytes=0,
)["scenario_a"]["estimated_transfer_ms"] == 0

for name, row in mem_analysis.items():
    print(
        f"{name}: 给定 {row['bandwidth_gb_s']:g} GB/s，"
        f"1 MiB 纯传输估算 {row['estimated_transfer_ms'] * 1000:g} us"
    )
```

```text
scenario_a: 给定 1000 GB/s，1 MiB 纯传输估算 1.04858 us
scenario_b: 给定 2000 GB/s，1 MiB 纯传输估算 0.524288 us
```

### 1.3 架构名称、设备型号与计算能力

架构名称（如 Ampere、Hopper、Blackwell）描述一类硬件设计，产品型号指向具体设备，计算能力（Compute Capability，CC）则标识 CUDA 硬件功能与指令特性。三者不能互换：同属 Blackwell 的产品也可能对应不同 CC；同一 CC 也不意味着显存容量、SM 数量、带宽与互连配置相同。

例如 NVIDIA 的[设备计算能力表](https://developer.nvidia.com/cuda/gpus)将 A100 列为 CC 8.0、H100 列为 9.0、B200 列为 10.0，而 GeForce RTX 5070 Ti 列为 12.0。CC 是能力分类，不是可直接比较快慢的分数；不能因为 12.0 大于 10.0，就推断消费级产品在给定训练或推理任务上更快。

判断一个优化能否使用，先核对具体型号与 CC，再查目标指令、数据类型和资源限制；判断它是否值得使用，还要结合输入、数据布局与真实执行结果。驱动支持的 CUDA 版本、PyTorch 构建使用的 CUDA 版本和本机 Toolkit 版本属于软件条件，不是设备 CC。

| 要判断的问题 | 需要核对的对象 | 对算子实现的影响 |
| --- | --- | --- |
| 某条矩阵或搬运指令能否使用 | CC、该指令的目标要求、编译器支持 | 选择支持的路径，保留必要的回退实现 |
| 一个分块能否容纳 | 具体设备与内核的线程、寄存器、共享内存限制 | 决定分块、缓冲及驻留条件 |
| 数据能否装入显存、搬得是否足够快 | 产品显存、带宽及访问方式 | 判断容量、复用和数据供给压力 |
| 多卡之间如何交换数据 | 实际链路、主机拓扑与互连配置 | 决定通信路径，不从架构名称推断带宽 |

## 2. 矩阵乘的计算量与执行路径

### 2.1 CUDA Core 与 Tensor Core

Transformer 的 Attention 和 MLP 都包含矩阵乘法。Tensor Core 是专门提高矩阵乘加吞吐的计算单元，更适合回答“矩阵乘法算得够不够快”，而不是直接回答“整个 Transformer 模块算得够不够快”。

CUDA Core 负责更通用的线程级计算；Tensor Core 提供特定矩阵乘加路径，支持的数据类型、累加方式和块形状随设备与实现变化。FP32 输入也可能按 TensorFloat-32（TF32）模式进行矩阵计算，这由精度配置和后端共同决定。TF32 是计算精度模式，输入仍以 FP32 存储；配置含义见 [PyTorch 2.11 TF32 说明](https://docs.pytorch.org/docs/2.11/notes/cuda.html#tensorfloat-32-tf32-on-ampere-and-later-devices)。因此输入 dtype、内部计算精度与实际指令要分别核对。

Tensor Core 只覆盖矩阵乘加这一段路径；数据准备、布局转换、Softmax 和结果写回仍然需要其他执行单元与内存层级配合。因此，矩阵乘法具备 Tensor Core 候选路径，不等于整个 Transformer 模块都会按同样比例加速。

### 2.2 矩阵乘计算量与存储核算

以 $2\times4$ 左输入乘 $4\times3$ 右输入为例，输出形状为 $2\times3$。

FLOPs 按每次乘加两次运算计算：

$$
2\times M\times N\times K=2\times2\times3\times4=48
$$

输入元素数为：

$$
M\times K+K\times N=2\times4+4\times3=20
$$

输出元素数为：

$$
M\times N=2\times3=6
$$

假设输入各读一次、输出写一次，总元素数为 $20+6=26$。统一采用 BF16 时，每元素 2 字节：

$$
26\times2=52\ \text{Bytes}
$$

统一采用 FP32 时，每元素 4 字节：

$$
26\times4=104\ \text{Bytes}
$$

工作量相同，存储字节不同；这些账目仍不能确定实际使用哪条矩阵指令。

较大矩阵 $M=1024$、$N=1024$、$K=4096$ 的计算量为：

$$
2\times1024\times1024\times4096=8589934592\ \text{FLOPs}
$$

输入输出元素数为：

$$
1024\times4096+4096\times1024+1024\times1024
=9437184
$$

因此 BF16 的最低输入输出字节数为：

$$
9437184\times2=18874368\ \text{Bytes}
$$

FP32 则为：

$$
9437184\times4=37748736\ \text{Bytes}
$$

```python
def estimate_matmul_workload(m: int, n: int, k: int, dtype: str = "bf16") -> dict:
    """返回矩阵乘 FLOPs、输入输出元素及最低一次读写字节。"""
    if any(type(dim) is not int or dim <= 0 for dim in (m, n, k)):
        raise ValueError("矩阵维度须为正整数")

    dtype_sizes = {"fp16": 2, "bf16": 2, "fp8": 1, "fp32": 4}
    if type(dtype) is not str or dtype not in dtype_sizes:
        raise ValueError("须使用 fp16、bf16、fp8 或 fp32")

    inputs = m * k + k * n
    outputs = m * n
    return {
        "flops": 2 * m * n * k,
        "input_elements": inputs,
        "output_elements": outputs,
        "dtype": dtype,
        "minimum_io_bytes": (inputs + outputs) * dtype_sizes[dtype],
    }


shape = dict(m=2, n=3, k=4)
low_precision = estimate_matmul_workload(**shape, dtype="bf16")
fp32 = estimate_matmul_workload(**shape, dtype="fp32")

assert low_precision == {
    "flops": 48,
    "input_elements": 20,
    "output_elements": 6,
    "dtype": "bf16",
    "minimum_io_bytes": 52,
}
assert fp32["flops"] == 48 and fp32["minimum_io_bytes"] == 104
assert estimate_matmul_workload(m=1, n=1, k=1, dtype="fp8")["minimum_io_bytes"] == 3

print(
    f"2×4 @ 4×3：{low_precision['flops']} FLOPs，"
    f"BF16 输入输出 {low_precision['minimum_io_bytes']} B，"
    f"FP32 输入输出 {fp32['minimum_io_bytes']} B"
)
for dtype in ("bf16", "fp32"):
    row = estimate_matmul_workload(m=1024, n=1024, k=4096, dtype=dtype)
    print(f"{dtype}: {row['flops']:,} FLOPs，最低输入输出 {row['minimum_io_bytes']:,} B")
```

```text
2×4 @ 4×3：48 FLOPs，BF16 输入输出 52 B，FP32 输入输出 104 B
bf16: 8,589,934,592 FLOPs，最低输入输出 18,874,368 B
fp32: 8,589,934,592 FLOPs，最低输入输出 37,748,736 B
```

### 2.3 SM、Warp 与资源驻留

线程执行分组与计算资源要分别记录。SM 占用率（Occupancy）描述驻留线程束数相对设备上限的比例；它还受寄存器与共享内存需求影响，不能用线程槽是否填满来代替，也不直接等于吞吐。

| 对象 | 作用 |
| --- | --- |
| SM | 调度线程块并组织片上计算资源 |
| Warp | 以一组线程为单位执行指令 |
| CUDA Core | 执行通用线程级计算 |
| Tensor Core | 执行特定形状的矩阵乘加 |

## 3. 内存层级与 Roofline 模型

### 3.1 片上存储与全局显存

会反复使用的数据若能留在靠近计算单元的存储中，就有机会减少较远层级的读取。寄存器保存线程临时值，共享内存供线程块协作，缓存尝试满足重复访问，全局显存则容纳权重、激活与大部分状态。先按数据用途区分这些位置，再检查复用是否真的减少了显存搬运。

HBM 和 GDDR 是两类显存技术；SRAM 是常用于片上缓存和共享存储的存储技术，它们不是与寄存器、缓存并列的访问层级。

| 层级 | 主要作用 | 主要观察点 | 典型风险 |
| --- | --- | --- | --- |
| 寄存器 | 保存线程正在使用的临时值 | 临时值数量与寄存器占用 | 溢出到本地内存空间，增加存取；资源过多也会限制驻留 |
| 共享内存 | 在线程块内复用数据 | 数据块容量与重复使用次数 | 存储体冲突使访问需要分批服务 |
| L2 缓存 | 缓冲多个 SM 对全局数据的访问 | 不同线程块能否复用相同数据 | 命中不足时反复访问显存 |
| 全局显存 | 保存权重、激活和中间结果 | 搬运字节、有效带宽与容量 | 数据供给过慢或工作集装不下 |

同一 Warp 的相邻线程读取连续地址时，更容易合并访问；跨度过大可能增加内存事务。合适的数据块与复用安排需要结合具体实现选择。

### 3.2 算术强度与 Roofline 上界

算术强度表示每搬运一个字节完成多少浮点运算：

$$
\text{Arithmetic Intensity}=\frac{\text{FLOPs}}{\text{Bytes}}
$$

强度较低时，数据供给更可能限制吞吐；强度较高时，还要比较计算上限。Roofline 模型把计算吞吐与带宽上限放到一起，形成理论上界。

给定峰值计算吞吐 $300$ TFLOP/s、带宽 $1500$ GB/s，交点算术强度为：

$$
\frac{300\times10^{12}}{1500\times10^9}
=200\ \text{FLOP/B}
$$

低于交点时，带宽上界为：

$$
I\times\frac{1500}{1000}\ \text{TFLOP/s}
$$

其中除以 1000 是把 GB/s 与 TFLOP/s 的量纲统一。三种输入分别为：

| 场景 | FLOPs | Bytes | 算术强度 | 带宽上界 | Roofline 上界 | 限制项 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 低强度 | $2\times10^6$ | $10^6$ | 2 FLOP/B | 3 TFLOP/s | 3 TFLOP/s | 带宽 |
| 平衡点 | $2\times10^{10}$ | $10^8$ | 200 FLOP/B | 300 TFLOP/s | 300 TFLOP/s | 平衡 |
| 高强度 | $2\times10^{12}$ | $10^8$ | 20000 FLOP/B | 30000 TFLOP/s | 300 TFLOP/s | 计算 |

```python
def estimate_arithmetic_intensity(flops: float, bytes_moved: float) -> float:
    """返回每个明确假设的搬运字节对应的 FLOPs。"""
    if (
        any(
            type(value) not in (int, float) or not math.isfinite(value)
            for value in (flops, bytes_moved)
        )
        or flops < 0
        or bytes_moved <= 0
    ):
        raise ValueError("FLOPs 须为有限非负实数，搬运字节须为有限正实数")
    return flops / bytes_moved


def roofline_estimate(
    flops: float,
    bytes_moved: float,
    peak_compute_tflops: float,
    memory_bandwidth_gb_s: float,
) -> dict:
    """返回给定参考条件下的 Roofline 上界。"""
    intensity = estimate_arithmetic_intensity(flops=flops, bytes_moved=bytes_moved)
    if any(
        type(value) not in (int, float) or not math.isfinite(value) or value <= 0
        for value in (peak_compute_tflops, memory_bandwidth_gb_s)
    ):
        raise ValueError("计算上限与带宽须为有限正实数")

    bandwidth_roof = intensity * memory_bandwidth_gb_s / 1000
    if bandwidth_roof < peak_compute_tflops:
        limiting_roof = "memory"
    elif bandwidth_roof > peak_compute_tflops:
        limiting_roof = "compute"
    else:
        limiting_roof = "balance"

    return {
        "arithmetic_intensity": intensity,
        "bandwidth_roof_tflops": bandwidth_roof,
        "roofline_upper_tflops": min(peak_compute_tflops, bandwidth_roof),
        "limiting_roof": limiting_roof,
    }


reference = dict(peak_compute_tflops=300, memory_bandwidth_gb_s=1500)
cases = {
    "low_intensity": dict(flops=2_000_000, bytes_moved=1_000_000),
    "at_balance": dict(flops=20_000_000_000, bytes_moved=100_000_000),
    "high_intensity": dict(flops=2_000_000_000_000, bytes_moved=100_000_000),
}
reports = {name: roofline_estimate(**values, **reference) for name, values in cases.items()}

assert reports["low_intensity"]["roofline_upper_tflops"] == 3
assert reports["low_intensity"]["limiting_roof"] == "memory"
assert reports["at_balance"]["arithmetic_intensity"] == 200
assert reports["at_balance"]["limiting_roof"] == "balance"
assert reports["high_intensity"]["limiting_roof"] == "compute"
assert reports["high_intensity"]["roofline_upper_tflops"] == 300

for name, result in reports.items():
    print(
        f"{name}: {result['arithmetic_intensity']:g} FLOP/B，"
        f"模型上界 {result['roofline_upper_tflops']:g} TFLOP/s，{result['limiting_roof']}"
    )
```

```text
low_intensity: 2 FLOP/B，模型上界 3 TFLOP/s，memory
at_balance: 200 FLOP/B，模型上界 300 TFLOP/s，balance
high_intensity: 20000 FLOP/B，模型上界 300 TFLOP/s，compute
```

## 4. Attention 工作集与序列长度

### 4.1 Attention 工作集增长

以标准多头注意力（MHA）为例，Q、K、V 分别是查询、键和值，单头的 score 矩阵保存每对查询与键的分数。序列长度为 $N$ 时，每头需要 $N\times N$ 个分数；长度翻倍，分数矩阵体积变成四倍，而固定头数与头维下的 Q / K / V 和输出体积只翻倍。

QK 与 PV 两次矩阵乘的计算量都包含 $N^2$，因此总 FLOPs 也随序列长度平方增长。

### 4.2 小型配置存储与计算量核算

取 $N=4$、2 头、头维 $d_h=3$、每元素 2 字节、batch 为 1。

Q、K、V 三份张量：

$$
3\times1\times4\times2\times3\times2=144\ \text{Bytes}
$$

单层全部头的分数矩阵：

$$
1\times2\times4\times4\times2=64\ \text{Bytes}
$$

输出张量：

$$
1\times4\times2\times3\times2=48\ \text{Bytes}
$$

三部分合计：

$$
144+64+48=256\ \text{Bytes}
$$

QK 与 PV 的 FLOPs：

$$
4\times1\times2\times4\times4\times3=384
$$

序列长度从 4 增加到 8 时：

- Q / K / V：144 → 288 Bytes，变为 2 倍；
- 分数矩阵：64 → 256 Bytes，变为 4 倍；
- 输出：48 → 96 Bytes，变为 2 倍；
- QK / PV FLOPs：384 → 1536，变为 4 倍。

```python
def calculate_attention_vram(
    seq_len: int,
    num_heads: int,
    head_dim: int,
    dtype_bytes: int = 2,
    batch_size: int = 1,
) -> dict:
    """返回 MHA 中 QKV、单份分数矩阵和输出的 GB 存储和及 QK/PV FLOPs。"""
    if any(
        type(value) is not int or value <= 0
        for value in (seq_len, num_heads, head_dim, dtype_bytes, batch_size)
    ):
        raise ValueError("形状与元素字节数须为正整数")

    qkv = 3 * batch_size * seq_len * num_heads * head_dim * dtype_bytes
    matrix = batch_size * num_heads * seq_len * seq_len * dtype_bytes
    output = batch_size * seq_len * num_heads * head_dim * dtype_bytes
    flops = 4 * batch_size * num_heads * seq_len * seq_len * head_dim

    return {
        "qkv": bytes_to_gb(qkv),
        "attention_matrix": bytes_to_gb(matrix),
        "output": bytes_to_gb(output),
        "total": bytes_to_gb(qkv + matrix + output),
        "qk_pv_flops": flops,
    }


def attention_sensitivity(
    seq_lens,
    batch_size: int = 1,
    num_heads: int = 32,
    head_dim: int = 128,
    dtype_bytes: int = 2,
) -> list:
    """按序列长度返回未舍入的 MHA 存储估算，GB 采用十进制。"""
    if not isinstance(seq_lens, (list, tuple)) or not seq_lens:
        raise ValueError("seq_lens 须为非空长度序列")

    rows = []
    for seq_len in seq_lens:
        result = calculate_attention_vram(
            seq_len=seq_len,
            num_heads=num_heads,
            head_dim=head_dim,
            dtype_bytes=dtype_bytes,
            batch_size=batch_size,
        )
        rows.append({
            "seq_len": seq_len,
            "qkv_gb": result["qkv"],
            "attention_matrix_gb": result["attention_matrix"],
            "total_working_set_gb": result["total"],
            "qk_pv_flops": result["qk_pv_flops"],
        })
    return rows


small = calculate_attention_vram(seq_len=4, num_heads=2, head_dim=3)
assert small == {
    "qkv": 144 / 1e9,
    "attention_matrix": 64 / 1e9,
    "output": 48 / 1e9,
    "total": 256 / 1e9,
    "qk_pv_flops": 384,
}

rows = attention_sensitivity(seq_lens=[4, 8], num_heads=2, head_dim=3)
assert rows[1]["attention_matrix_gb"] == 4 * rows[0]["attention_matrix_gb"]
assert rows[1]["qkv_gb"] == 2 * rows[0]["qkv_gb"]
assert rows[1]["qk_pv_flops"] == 4 * rows[0]["qk_pv_flops"]
```

### 4.3 序列长度敏感性与分块

单头完整分数矩阵的字节数为：

$$
N^2\times\text{dtype\_bytes}
$$

$N=2048$、BF16 每元素 2 字节时：

$$
2048^2\times2=8388608\ \text{Bytes}=8\ \text{MiB}
$$

$N=4096$ 时：

$$
4096^2\times2=33554432\ \text{Bytes}=32\ \text{MiB}
$$

长度为 128 的方形分数块容量为：

$$
128^2\times2=32768\ \text{Bytes}=32\ \text{KiB}
$$

$N=2048$ 时，每个轴需要 $2048\div128=16$ 个块，共 $16^2=256$ 个块；$N=4096$ 时需要 $32^2=1024$ 个块。非整除长度按向上取整计算。

分数块只是分块注意力临时状态的一部分；Q / K / V 块、累加结果及 Softmax 状态仍需存储。完整模型峰值和实际搬运量需要单独记录，分数矩阵的存储大小不作为 Roofline 的搬运分母。

```python
def attention_score_bytes(seq_len: int, dtype_bytes: int = 2) -> int:
    """返回单头完整分数矩阵字节量。"""
    if any(type(value) is not int or value <= 0 for value in (seq_len, dtype_bytes)):
        raise ValueError("序列长度和元素字节数须为正整数")
    return seq_len * seq_len * dtype_bytes


def tile_bytes(block_size: int, dtype_bytes: int = 2) -> int:
    """返回一个方形分数块的容量字节数。"""
    if any(type(value) is not int or value <= 0 for value in (block_size, dtype_bytes)):
        raise ValueError("块大小和元素字节数须为正整数")
    return block_size * block_size * dtype_bytes


def compare_attention_working_set(
    seq_len: int,
    block_size: int = 128,
    dtype_bytes: int = 2,
) -> dict:
    """比较单头分数矩阵和一个分数块；网格按行、列分别向上取整。"""
    score = attention_score_bytes(seq_len=seq_len, dtype_bytes=dtype_bytes)
    block = tile_bytes(block_size=block_size, dtype_bytes=dtype_bytes)
    axis_tiles = (seq_len + block_size - 1) // block_size
    return {
        "score_mib": score / 1024**2,
        "score_tile_kib": block / 1024,
        "tile_grid": (axis_tiles, axis_tiles),
        "score_tile_count": axis_tiles**2,
        "score_to_tile_capacity_ratio": score / block,
    }


assert compare_attention_working_set(seq_len=100, block_size=32)["tile_grid"] == (4, 4)
assert compare_attention_working_set(seq_len=100, block_size=32)["score_tile_count"] == 16
assert tile_bytes(block_size=128) == 32_768

for length in (2048, 4096):
    result = compare_attention_working_set(seq_len=length)
    print(
        f"N={length}: 单头 score {result['score_mib']:g} MiB，"
        f"分数块 {result['score_tile_kib']:g} KiB，网格 {result['tile_grid']}"
    )
```

```text
N=2048: 单头 score 8 MiB，分数块 32 KiB，网格 (16, 16)
N=4096: 单头 score 32 MiB，分数块 32 KiB，网格 (32, 32)
```

## 5. 多卡显存分摊与通信开销

### 5.1 通信路径与成本来源

当单卡装不下模型或需要跨卡协作时，参数、激活或 KV Cache 可能需要在 GPU 之间交换。显存分摊并不会消除成本，而是把一部分成本转移到通信带宽、通信延迟和同步等待。

PCIe、NVLink 和 NVSwitch 可以提供不同的连接带宽与拓扑条件；具体差异取决于设备、链路数量和平台实现。如果分摊后需要频繁 All-Reduce、All-Gather 或状态同步，通信就可能成为新的瓶颈。

| 通信方式 | 典型用途 | 主要代价 |
| --- | --- | --- |
| PCIe | GPU 与 CPU、GPU 与 GPU 之间的数据传输 | 带宽和延迟受主机拓扑影响 |
| NVLink | 节点内 GPU 间的高速互连 | 需要匹配的 GPU、链路和拓扑 |
| NVSwitch | 在多 GPU 系统中提供更均匀的互连路径 | 仍需考虑同步与通信量 |
| All-Reduce / All-Gather | 聚合或交换并行计算中的参数、梯度或激活 | 通信量、同步等待和关键路径阻塞 |

### 5.2 链路传输时间估算

把一条链路的有效带宽作为显式输入，用相同传输量比较两条假设路径。带宽统一为 GB/s，即每秒十亿字节；真实 PCIe 或 NVLink 路径还要核对方向、链路数量和拓扑。

传输 64 MB、带宽为 16 GB/s 时：

$$
\frac{64\times10^6}{16\times10^9}\ \text{s}
=4\times10^{-3}\ \text{s}=4\ \text{ms}
$$

带宽为 64 GB/s 时：

$$
\frac{64\times10^6}{64\times10^9}\ \text{s}
=1\times10^{-3}\ \text{s}=1\ \text{ms}
$$

四轮通信且每轮同步开销 0.05 ms：

$$
(4+0.05)\times4=16.2\ \text{ms}
$$

$$
(1+0.05)\times4=4.2\ \text{ms}
$$

```python
def pcie_vs_nvlink(
    payload_mb: float,
    pcie_gb_s: float,
    nvlink_gb_s: float,
    communication_rounds: int = 1,
    sync_overhead_ms: float = 0.0,
) -> dict:
    """按给定单向有效 GB/s 和十进制 MB 估算链路毫秒数。"""
    if any(
        type(value) not in (int, float) or not math.isfinite(value) or value <= 0
        for value in (payload_mb, pcie_gb_s, nvlink_gb_s)
    ):
        raise ValueError("传输量和带宽须为有限正实数")
    if type(communication_rounds) is not int or communication_rounds < 1:
        raise ValueError("传输轮数须为正整数")
    if (
        type(sync_overhead_ms) not in (int, float)
        or not math.isfinite(sync_overhead_ms)
        or sync_overhead_ms < 0
    ):
        raise ValueError("同步开销须为有限非负实数")

    pcie_once = payload_mb / pcie_gb_s
    nvlink_once = payload_mb / nvlink_gb_s
    return {
        "pcie_once_ms": pcie_once,
        "nvlink_once_ms": nvlink_once,
        "pcie_total_ms": (pcie_once + sync_overhead_ms) * communication_rounds,
        "nvlink_total_ms": (nvlink_once + sync_overhead_ms) * communication_rounds,
    }


inputs = dict(payload_mb=64, pcie_gb_s=16, nvlink_gb_s=64)
one = pcie_vs_nvlink(**inputs)
many = pcie_vs_nvlink(**inputs, communication_rounds=4, sync_overhead_ms=0.05)

assert one["pcie_once_ms"] == 4 and one["nvlink_once_ms"] == 1
assert math.isclose(many["pcie_total_ms"], 16.2)
assert math.isclose(many["nvlink_total_ms"], 4.2)

print(f"单轮给定路径：{one['pcie_once_ms']:g} / {one['nvlink_once_ms']:g} ms")
print(f"四轮含同步：{many['pcie_total_ms']:g} / {many['nvlink_total_ms']:g} ms")
```

```text
单轮给定路径：4 / 1 ms
四轮含同步：16.2 / 4.2 ms
```

## 写在最后

GPU 性能分析需要同时记录计算量、搬运字节、工作集容量和执行路径。峰值算力只给出计算上界，带宽给出数据供给上界，容量决定工作集能否驻留；实际瓶颈应由固定 workload 下的 profiler、有效带宽和资源占用共同确认。

更完整的训练硬件与性能指标讨论可参见[训练硬件基础与性能指标](../AI-Infra/1-大模型训练优化/02-训练硬件基础与性能指标.md)。
