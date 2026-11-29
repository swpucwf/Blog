# 大模型数值格式与混合精度

## 内容概览

- 常见 dtype 的位宽与理论权重容量
- FP16 与 BF16 的位分布、动态范围和舍入误差
- 损失缩放、FP32 主权重与静态训练状态账本
- A100 的 BF16 / TF32 路径与 H100 的 FP8 格式选择

模型中的参数、梯度、激活值和缓存都要以特定数据类型（dtype）存储和计算。相同张量采用 FP32、BF16、FP16 或 INT8 时，存储字节数、数值范围、误差风险和可用硬件路径都会变化。

本文按「数值表示 → 状态字节数 → 精度选择」展开：先计算模型状态的理论容量，再结合数值范围判断精度是否值得进入真实硬件验证。

## 1. 数据格式与理论权重容量

### 1.1 位宽与字节数

计算机底层 1 Byte（字节）= 8 bits（位）。理论存储下界只按元素位宽计算；真实模型还可能包含 scale、zero-point、packing、padding 和 runtime workspace。

| 格式 | 位宽 | 每元素理论占用 | 常见用途 |
| --- | ---: | ---: | --- |
| FP32 | 32 bits | 4 Bytes | 高精度主权重、优化器状态、部分累加路径 |
| FP16 | 16 bits | 2 Bytes | 训练与推理中的低精度存储和计算 |
| BF16 | 16 bits | 2 Bytes | 大动态范围训练与 Tensor Core 计算 |
| INT8 | 8 bits | 1 Byte | 权重量化与部分整数计算路径 |
| INT4 | 4 bits | 0.5 Byte | AWQ、GPTQ 等低比特权重量化 |

![常见数据格式的位宽与理论存储占用](https://raw.githubusercontent.com/swpucwf/MyBolgImage/main/img/image-20261128155834355.png)

### 1.2 7B 模型的权重下界

做权重下界估算时，可以把参数量乘以每参数字节数。一个 7B（70 亿）参数的模型采用 FP16 / BF16 加载时，按十进制单位分四步计算：

1. 参数量：$7\text{B}=7\times10^9$ 个参数；
2. 每参数占用：$16\text{ bits}\div8=2\text{ Bytes}$；
3. 总字节数：$7\times10^9\times2=14\times10^9\text{ Bytes}$；
4. 换算为 GB：$14\times10^9\text{ Bytes}\div10^9=14\text{ GB}$。

$$
7 \times 10^9 \times 2\ \text{Bytes} = 14\ \text{GB}
$$

同理，其他格式的 7B 权重下界为：

| 格式 | 每参数字节数 | 手算过程 | 7B 权重下界 |
| --- | ---: | --- | ---: |
| FP32 | 4 | $7\times10^9\times4\div10^9$ | 28 GB |
| FP16 / BF16 | 2 | $7\times10^9\times2\div10^9$ | 14 GB |
| INT8 | 1 | $7\times10^9\times1\div10^9$ | 7 GB |
| INT4 | 0.5 | $7\times10^9\times0.5\div10^9$ | 3.5 GB |

这里的 GB 按十进制计算。该结果只是权重存储下界，不包含 KV Cache、激活、量化元数据和运行时缓冲，也不是完整的推理或训练峰值显存。

### 1.3 位宽换算器

下面的计算器把参数量和 dtype 作为显式输入。保持模型规模不变时，容量差异只来自每元素位宽。

```python
DTYPE_BITS = {
    'fp32': 32,
    'fp16': 16,
    'bf16': 16,
    'int8': 8,
    'int4': 4,
}
BITS_PER_BYTE = 8
PARAMS_PER_BILLION = 1_000_000_000
BYTES_PER_DECIMAL_GB = 1_000_000_000


def calculate_model_memory(num_params_b, dtype):
    """计算理论权重占用，不包含量化元数据和运行时缓冲。"""
    if num_params_b < 0:
        raise ValueError("num_params_b must be non-negative")

    try:
        bits_per_element = DTYPE_BITS[dtype]
    except KeyError as exc:
        raise ValueError(f'unsupported dtype: {dtype}') from exc

    num_params = num_params_b * PARAMS_PER_BILLION
    total_bits = num_params * bits_per_element
    total_bytes = total_bits / BITS_PER_BYTE
    return total_bytes / BYTES_PER_DECIMAL_GB


def test_calculate_model_memory():
    """验证位宽比例、参数规模比例与非法输入。"""
    assert calculate_model_memory(7, 'fp16') == 14
    assert calculate_model_memory(7, 'int8') == 7
    assert calculate_model_memory(13, 'fp16') == 26
    assert calculate_model_memory(70, 'int4') == 35
    assert calculate_model_memory(14, 'fp16') == 2 * calculate_model_memory(7, 'fp16')

    try:
        calculate_model_memory(7, 'unknown')
    except ValueError:
        pass
    else:
        raise AssertionError('未知 dtype 必须报错')


test_calculate_model_memory()
```

固定模型规模，只改变数据格式：

```python
MODEL_NAME = '7B 教学模型'  # 可修改：只用于输出标签。
MODEL_PARAMS_B = 7          # 可修改：模型参数量，单位 B。
DTYPE_CANDIDATES = ['fp32', 'fp16', 'bf16', 'int8', 'int4']

print(f"{MODEL_NAME} 的理论权重容量：")
print("-" * 40)
for dtype in DTYPE_CANDIDATES:
    memory = calculate_model_memory(MODEL_PARAMS_B, dtype)
    print(f"{dtype.upper():<8} {memory:>6.1f} GB")
```

```text
7B 教学模型 的理论权重容量：
----------------------------------------
FP32        28.0 GB
FP16        14.0 GB
BF16        14.0 GB
INT8         7.0 GB
INT4         3.5 GB
```

![7B 模型在不同数据格式下的理论权重容量](https://raw.githubusercontent.com/swpucwf/MyBolgImage/main/img/image-20261128160129520.png)

## 2. FP16 与 BF16 的位分布

### 2.1 符号位、指数位与尾数位

一个浮点数由符号位（Sign）、指数位（Exponent）和尾数位（Mantissa / Fraction）组成。核心关系是：指数位决定数值范围，尾数位决定数值分辨率。

| 属性 | FP16 | BF16 |
| --- | ---: | ---: |
| 符号位 | 1 | 1 |
| 指数位 | 5 | 8 |
| 尾数位 | 10 | 7 |
| 最大有限值 | 65504 | 约 $3.4 \times 10^{38}$ |
| 1 附近的机器精度 | $9.765625 \times 10^{-4}$ | $7.8125 \times 10^{-3}$ |

FP16 的指数位较少，最大有限值为 65504，但尾数较长，对小数部分的表示更细。BF16 使用与 FP32 相同的 8 位指数，动态范围接近 FP32；代价是尾数从 10 位降到 7 位，从 FP32 转换时会发生更明显的舍入。动态范围更大不代表不会出现 Inf / NaN。

### 2.2 FP16 最大有限值 65504 的计算过程

“5 位指数”并不直接等于 65504。最大有限值由指数位数、尾数位数、指数偏置和保留字段共同决定。

IEEE 754 二进制浮点的规范化形式可以写成：

$$
x = (-1)^s \times \left(1 + \frac{M}{2^f}\right) \times 2^{E-b}
$$

其中：

- $s$ 是符号位；
- $E$ 是指数字段的整数编码，不是最终指数；
- $M$ 是尾数字段的整数编码；
- $f$ 是尾数位数；
- $b$ 是指数偏置（bias）。

当指数位宽为 $e$ 时，偏置为：

$$
b = 2^{e-1} - 1
$$

全 1 的指数字段留给 Inf / NaN，因此最大有限指数字段为：

$$
E_{\max} = 2^e - 2
$$

最大尾数字段为：

$$
M_{\max} = 2^f - 1
$$

对 FP16，$e=5$、$f=10$，所以：

| 项目 | 计算 | 结果 |
| --- | --- | ---: |
| 指数偏置 $b$ | $2^{5-1}-1$ | 15 |
| 最大有限指数字段 $E_{\max}$ | $2^5-2$ | 30 |
| 最大尾数字段 $M_{\max}$ | $2^{10}-1$ | 1023 |

第一步，计算最大有效数（significand）：

$$
1 + \frac{1023}{1024} = \frac{2047}{1024} = 1.9990234375
$$

第二步，计算指数部分：

$$
2^{E_{\max}-b} = 2^{30-15} = 2^{15} = 32768
$$

第三步，相乘：

$$
x_{\max} = \frac{2047}{1024} \times 32768 = 2047 \times 32 = 65504
$$

也可以从 $2^{16}=65536$ 反推：最大有效数比 2 少一个该区间内的 ULP，而 $2^{15}$ 附近的 ULP 为 $2^{15-10}=32$，所以：

$$
65504 = 65536 - 32
$$

这解释了为什么最大值不是 65536：65536 需要有效数恰好等于 2，会进入下一个指数区间，而当前区间能表示的最大有效数是 $2-2^{-10}$。

同一套参数还能得到 FP16 的机器精度和最小正数：

- 1 附近的 ULP：$2^{-10}=0.0009765625$，这也是 `torch.finfo(torch.float16).eps`；
- 最小正规数：$2^{1-15}=2^{-14}$；
- 最小次正规数：$2^{1-15-10}=2^{-24}$。

### 2.3 BF16 最大有限值的对照计算

BF16 的 $e=8$、$f=7$，偏置仍为 $2^{8-1}-1=127$。全 1 指数字段同样保留，因此：

$$
E_{\max}=2^8-2=254,\qquad M_{\max}=2^7-1=127
$$

最大有效数为：

$$
1 + \frac{127}{128} = \frac{255}{128} = 1.9921875
$$

指数部分为：

$$
2^{254-127}=2^{127}
$$

所以 BF16 的最大有限值为：

$$
x_{\max}=\frac{255}{128}\times 2^{127}\approx 3.3895313892515355\times 10^{38}
$$

BF16 的 1 附近机器精度为：

$$
2^{-7}=0.0078125
$$

对比 FP16 的 $2^{-10}=0.0009765625$，可以看到：BF16 用更多指数位换来了更大的动态范围，但用更少尾数位换来了更低的分辨率。最小正规数和最小次正规数分别为 $2^{-126}$ 与 $2^{-133}$。

### 2.4 用通用公式复算

下面的函数只依赖指数位宽和尾数位宽，可以同时复算 FP16、BF16 与 FP32。

```python
def ieee_binary_float_info(exponent_bits, fraction_bits):
    """按 IEEE 754 二进制浮点规则计算有限范围与机器精度。

    参数:
        exponent_bits: 指数位宽 e（指数占多少个二进制位）
        fraction_bits: 尾数位宽 f（小数部分占多少个二进制位）

    IEEE 754 单精度类格式的位结构（不含符号位，符号位单独 1 位）:
        符号位 1 位 | 指数 e 位 | 尾数 f 位
    数值可理解为: (-1)^符号 × 有效尾数 × 2^指数
    """
    # 位宽合法性校验：指数至少 2 位才能编码偏移，尾数至少 1 位
    if exponent_bits < 2 or fraction_bits < 1:
        raise ValueError('exponent_bits 至少为 2，fraction_bits 至少为 1')

    # 偏移量 bias：指数用"无符号整数 + 偏移"的方式编码正负指数。
    # 例如 fp32: e=8, bias=127；指数字段 127 代表真实指数 0。
    bias = 2 ** (exponent_bits - 1) - 1

    # 最大"指数字段"值（编码后的无符号整数）。
    # e 位共有 2^e 种编码，全 1（=2^e-1）被保留给 Inf/NaN，
    # 因此有限数能用的最大字段值是 2^e-2。
    max_exponent_field = 2 ** exponent_bits - 2

    # 最大"尾数字段"值：f 位全为 1 时的整数值，等于 2^f-1。
    # 这里只是给出字段上限；真正参与数值计算的是下面的有效尾数。
    max_fraction_field = 2 ** fraction_bits - 1

    # 最大正有限数 max_finite：
    #   指数取最大有限指数：真实指数 = 最大字段值 - bias
    #   尾数取全 1：正规数隐含前导 1，有效尾数 = 1.111...(f 个 1)
    #             = 1 + (1 - 2^-f) = 2 - 2^-f
    #   两者相乘即得到不溢出到 Inf 的最大普通浮点数。
    max_finite = (2 - 2 ** (-fraction_bits)) * 2 ** (max_exponent_field - bias)

    return {
        # 指数偏移量
        'bias': bias,
        # 有限数可用的最大指数字段（编码值）
        'max_exponent_field': max_exponent_field,
        # 最大尾数字段（全 1 的整数值）
        'max_fraction_field': max_fraction_field,
        # 最大正有限数（超过它就会被舍入成 Inf）
        'max_finite': max_finite,
        # 最小正规数（normal）：指数字段取最小非零值 1，真实指数 = 1 - bias。
        # 正规数带有隐含前导 1。
        'min_normal': 2.0 ** (1 - bias),
        # 最小非规格化数（subnormal）：指数字段为 0 时隐含前导 1 消失，
        # 尾数最低位对应 2^-f，因此比最小正规数再小 2^f 倍，用于平滑下溢。
        'min_subnormal': 2.0 ** (1 - bias - fraction_bits),
        # 机器精度 eps：在 1 附近，相邻两个可表示浮点数的间距（1 ulp），
        # 等于 2^-f；尾数越少，1 附近的间隔越大、精度越低。
        'eps_near_one': 2.0 ** (-fraction_bits),
    }


if __name__ == '__main__':
    # 三种常见格式：(指数位 e, 尾数位 f)
    formats = {
        'fp16': (5, 10),   # 半精度：范围小、精度中等
        'bf16': (8, 7),    # bf16：范围同 fp32，但尾数少、精度低
        'fp32': (8, 23),   # 单精度：范围与精度平衡
    }
    for name, (exponent_bits, fraction_bits) in formats.items():
        print(name, ieee_binary_float_info(exponent_bits, fraction_bits))

    # 断言校验：确认公式与位宽对应关系正确
    # fp16 最大有限数应为 65504
    assert ieee_binary_float_info(5, 10)['max_finite'] == 65504
    # fp16 机器精度为 2^-10
    assert ieee_binary_float_info(5, 10)['eps_near_one'] == 2 ** -10
    # bf16 机器精度为 2^-7
    assert ieee_binary_float_info(8, 7)['eps_near_one'] == 2 ** -7
    print('all assertions passed')

```

```text
fp16 {'bias': 15, 'max_exponent_field': 30, 'max_fraction_field': 1023, 'max_finite': 65504.0, 'min_normal': 6.103515625e-05, 'min_subnormal': 5.960464477539063e-08, 'eps_near_one': 0.0009765625}
bf16 {'bias': 127, 'max_exponent_field': 254, 'max_fraction_field': 127, 'max_finite': 3.3895313892515355e+38, 'min_normal': 1.1754943508222875e-38, 'min_subnormal': 9.183549615799121e-41, 'eps_near_one': 0.0078125}
fp32 {'bias': 127, 'max_exponent_field': 254, 'max_fraction_field': 8388607, 'max_finite': 3.4028234663852886e+38, 'min_normal': 1.1754943508222875e-38, 'min_subnormal': 1.401298464324817e-45, 'eps_near_one': 1.1920928955078125e-07}
```

| 格式 | 1 附近机器精度 | 最小正规数 | 最小次正规数 |
| --- | ---: | ---: | ---: |
| FP16 | $2^{-10}=0.0009765625$ | $2^{-14}$ | $2^{-24}$ |
| BF16 | $2^{-7}=0.0078125$ | $2^{-126}$ | $2^{-133}$ |
| FP32 | $2^{-23}=1.1920928955078125\times10^{-7}$ | $2^{-126}$ | $2^{-149}$ |

### 2.5 转换范围与舍入误差

使用同一组 FP32 数值分别转换为 FP16 和 BF16，观察最大有限值、机器精度、有限值数量和转换误差。唯一变化变量是目标 dtype。

误差只统计转换后仍为有限值的元素；全部溢出时，有限值误差记为 `None`，同时单独报告溢出数量。

```python
import torch

# 支持的浮点 dtype 映射：统一用字符串名称作为对外接口，内部转成 torch 常量
TORCH_FLOAT_DTYPES = {
    'fp32': torch.float32,
    'fp16': torch.float16,
    'bf16': torch.bfloat16,
}


def cast_error_report(values, dtype_name):
    """转换有限 FP32 输入；仅统计有限结果误差。

    流程:
        1. 先把输入建成 FP32 张量作为"源真值"；
        2. 检查源数据全部有限（不允许含 Inf/NaN）；
        3. 转成目标低精度 dtype，再转回 FP32，以便在同一精度下比较误差；
        4. 用 torch.finfo 读取该格式的最大有限值 max 和机器精度 eps；
        5. 用 isfinite 区分"未溢出"和"溢出"的元素，误差只在有限元素上统计。

    参数:
        values: 可被 torch.tensor 接受的数值序列，须为有限 FP32 数值
        dtype_name: 'fp32' / 'fp16' / 'bf16'

    返回:
        dict，含格式范围、精度、有限/溢出计数、最大绝对误差以及转回 FP32 后的取值
    """
    # 只放行已登记的浮点 dtype，其它（如 int8）直接报错
    if dtype_name not in TORCH_FLOAT_DTYPES:
        raise ValueError(f'unsupported float dtype: {dtype_name}')

    # 以 FP32 作为原始真值基准，保证后续比较精度一致
    source = torch.tensor(values, dtype=torch.float32)
    # 输入必须全部有限；含 Inf/NaN 时不纳入误差统计
    if not torch.isfinite(source).all():
        raise ValueError('输入须为有限的 FP32 数值')

    target_dtype = TORCH_FLOAT_DTYPES[dtype_name]
    # 第一次转换：压到目标低精度（可能发生舍入，也可能溢出成 Inf）
    converted = source.to(target_dtype)
    # 第二次转换：从低精度再回到 FP32，得到"低精度表示后能还原出的最接近值"
    restored = converted.to(torch.float32)
    # finfo 提供该浮点格式的元信息：max=最大有限值，eps=1 附近的机器精度
    info = torch.finfo(target_dtype)

    # 有限掩码：转换后仍是普通有限数的元素；为 False 即溢出成 Inf（或变成 NaN）
    finite_mask = torch.isfinite(converted)
    finite_count = int(finite_mask.sum().item())
    # 仅在未溢出的元素上计算绝对误差：还原值 - 原始值，取绝对值
    finite_errors = (restored[finite_mask] - source[finite_mask]).abs()

    return {
        'dtype': dtype_name,
        'max_finite': info.max,          # 该格式最大有限值
        'eps_near_one': info.eps,        # 该格式机器精度（1 ulp）
        'finite_count': finite_count,    # 未溢出（有限）元素个数
        'overflow_count': source.numel() - finite_count,  # 溢出元素个数
        'total_count': source.numel(),  # 元素总数
        # 有限元素中的最大绝对误差；若全部溢出则没有可比较对象，置 None
        'max_abs_error': float(finite_errors.max().item()) if finite_count else None,
        'restored': restored.tolist(),   # 转回 FP32 后的实际取值，便于逐个数核对
    }


def test_cast_error_report():
    """验证同为 16-bit 时，FP16 与 BF16 的范围—精度取舍。"""
    # 探针取值：1.0 / 1.001 考察 1 附近精度；60000、70000 考察上溢边界
    values = [1.0, 1.001, 60_000.0, 70_000.0]
    fp16 = cast_error_report(values, 'fp16')
    bf16 = cast_error_report(values, 'bf16')

    # fp16 最大有限值 65504：60000 可表示，70000 溢出 → 3 个有限、1 个溢出
    assert fp16['finite_count'] == 3
    assert fp16['overflow_count'] == 1

    # 全部溢出的极端情况：不应报误差，max_abs_error 应为 None
    all_overflow = cast_error_report([70_000.0], 'fp16')
    assert all_overflow['overflow_count'] == 1
    assert all_overflow['max_abs_error'] is None

    # bf16 指数位与 fp32 相同，范围足够大，4 个值都不溢出
    assert bf16['finite_count'] == 4
    # fp16 尾数更多（10 位），1 附近精度高于 bf16（7 位），故 eps 更小
    assert fp16['eps_near_one'] < bf16['eps_near_one']

    # 非浮点 dtype（int8）必须抛出 ValueError；没抛则用断言失败提示
    try:
        cast_error_report(values, 'int8')
    except ValueError:
        pass
    else:
        raise AssertionError('非浮点 dtype 必须报错')


# 执行内置测试
test_cast_error_report()

# 演示：打印 fp16 / bf16 对同一组探针值的转换报告
PROBE_VALUES = [1.0, 1.001, 60_000.0, 70_000.0]
for dtype_name in ['fp16', 'bf16']:
    report = cast_error_report(PROBE_VALUES, dtype_name)
    print(dtype_name, '->', report)
# 单独演示全部溢出时的报告形态（max_abs_error 为 None）
print('全部溢出时：', cast_error_report([70_000.0], 'fp16'))
```

```text
fp16 -> {'dtype': 'fp16', 'max_finite': 65504.0, 'eps_near_one': 0.0009765625, 'finite_count': 3, 'overflow_count': 1, 'total_count': 4, 'max_abs_error': 2.3484230041503906e-05, 'restored': [1.0, 1.0009765625, 60000.0, inf]}
bf16 -> {'dtype': 'bf16', 'max_finite': 3.3895313892515355e+38, 'eps_near_one': 0.0078125, 'finite_count': 4, 'overflow_count': 0, 'total_count': 4, 'max_abs_error': 144.0, 'restored': [1.0, 1.0, 59904.0, 70144.0]}
全部溢出时： {'dtype': 'fp16', 'max_finite': 65504.0, 'eps_near_one': 0.0009765625, 'finite_count': 0, 'overflow_count': 1, 'total_count': 1, 'max_abs_error': None, 'restored': [inf]}
```

同一组输入下，FP16 在 70000 处溢出，BF16 保留了有限值；BF16 在 60000 与 70000 附近的舍入误差也更明显。范围与精度需要同时观察，不能只看位宽。

输出中的舍入结果可以按 ULP 复算。FP16 在 1 附近的 ULP 为 $2^{-10}=0.0009765625$，所以 1.001 最近的可表示值为 $1+2^{-10}=1.0009765625$，误差为 $0.001-0.0009765625=0.0000234375$。

BF16 在 60000 附近处于 $[2^{15},2^{16})$ 区间，ULP 为 $2^{15-7}=256$。相邻可表示值为 59904 与 60160，60000 距离 59904 为 96，距离 60160 为 160，因此舍入到 59904。70000 处于 $[2^{16},2^{17})$ 区间，ULP 为 $2^{16-7}=512$；相邻可表示值为 69632 与 70144，70000 距离 70144 为 144，距离 69632 为 368，因此舍入到 70144。最大绝对误差由此正好是 144。

## 3. 损失缩放与梯度下溢

### 3.1 能解决与不能解决的问题

FP16 的范围较窄：过大的前向值可能变成 `Inf`，过小的梯度可能在转换时变成零。损失缩放先放大梯度，在低精度转换后再缩小，主要缓解小梯度下溢；它不能修复前向阶段已经发生的上溢。

BF16 的指数范围更大，通常较少依赖损失缩放，但尾数更短，舍入误差可能高于 FP16。两者都需要用固定输入检查有限值、零值比例和误差，不能只根据格式名称判断稳定性。

| 观察项 | FP16 | BF16 |
| --- | --- | --- |
| 范围风险 | 上溢与小梯度下溢 | 范围接近 FP32 |
| 分辨率 | 尾数较长 | 尾数较短 |
| 常见训练控制 | 动态损失缩放 | 通常不需要损失缩放，但仍需有限值检查 |

### 3.2 固定梯度的对照验证

下面的验证固定梯度，只改变 dtype 与缩放因子。

```python
def gradient_survival_report(gradients, dtype_name, loss_scale=1.0):
    """模拟梯度缩放与反缩放，统计非零、有限及有限非零数量。"""
    if loss_scale <= 0:
        raise ValueError('loss_scale must be positive')
    if dtype_name not in {'fp16', 'bf16'}:
        raise ValueError('dtype_name must be fp16 or bf16')

    source = torch.tensor(gradients, dtype=torch.float32)
    target_dtype = TORCH_FLOAT_DTYPES[dtype_name]
    low_precision = (source * loss_scale).to(target_dtype)
    restored = low_precision.to(torch.float32) / loss_scale

    return {
        'dtype': dtype_name,
        'loss_scale': loss_scale,
        'nonzero_count': int((restored != 0).sum().item()),
        'finite_count': int(torch.isfinite(restored).sum().item()),
        'finite_nonzero_count': int((torch.isfinite(restored) & (restored != 0)).sum().item()),
        'restored': restored.tolist(),
    }


TINY_GRADIENTS = [1e-4, 1e-6, 1e-8, 1e-10]
fp16_unscaled = gradient_survival_report(TINY_GRADIENTS, 'fp16', loss_scale=1.0)
fp16_scaled = gradient_survival_report(TINY_GRADIENTS, 'fp16', loss_scale=1024.0)
bf16_unscaled = gradient_survival_report(TINY_GRADIENTS, 'bf16', loss_scale=1.0)

assert fp16_scaled['finite_nonzero_count'] >= fp16_unscaled['finite_nonzero_count']
assert bf16_unscaled['finite_count'] == len(TINY_GRADIENTS)

print('FP16 without scaling:', fp16_unscaled)
print('FP16 with scaling:   ', fp16_scaled)
print('BF16 without scaling:', bf16_unscaled)
```

```text
FP16 without scaling: {'dtype': 'fp16', 'loss_scale': 1.0, 'nonzero_count': 2, 'finite_count': 4, 'finite_nonzero_count': 2, 'restored': [0.00010001659393310547, 1.0132789611816406e-06, 0.0, 0.0]}
FP16 with scaling:    {'dtype': 'fp16', 'loss_scale': 1024.0, 'nonzero_count': 4, 'finite_count': 4, 'finite_nonzero_count': 4, 'restored': [0.00010001659393310547, 1.000240445137024e-06, 1.0011717677116394e-08, 1.1641532182693481e-10]}
BF16 without scaling: {'dtype': 'bf16', 'loss_scale': 1.0, 'nonzero_count': 4, 'finite_count': 4, 'finite_nonzero_count': 4, 'restored': [0.00010013580322265625, 9.98377799987793e-07, 1.0011717677116394e-08, 1.000444171950221e-10]}
```

FP16 未缩放时有两个梯度下溢为零；缩放 1024 倍后四个梯度都保留下来。BF16 在这组输入下不需要缩放也能保留全部梯度。

下溢边界可以直接计算。FP16 的最小次正规数为：

$$
2^{1-15-10}=2^{-24}\approx5.960464477539063\times10^{-8}
$$

$10^{-8}$ 小于该边界，因此未缩放时会变成 0；$10^{-10}$ 更小，也会变成 0。缩放因子 1024 等于 $2^{10}$，缩放后的最小梯度为：

$$
10^{-10}\times2^{10}=1.024\times10^{-7}>2^{-24}
$$

四个梯度缩放后都越过最小次正规数边界，所以都能保留。反缩放只是把数值除回 $2^{10}$，不会恢复已经下溢为零的信息。

## 4. FP32 主权重与训练状态账本

### 4.1 为什么保留主权重

参数更新可以写成：

$$
W_{new} = W_{old} - \mathrm{LR} \times \mathrm{Gradient}
$$

如果权重只以 16 位浮点数保存，较小的更新量可能在舍入时消失。一些混合精度实现会保留 FP32 主权重（Master Weights）：先更新高精度副本，再转换成前向计算使用的格式。是否需要这份副本，取决于参数存储方式、优化器和框架实现。

### 4.2 静态训练状态账本

按一种明确配置计算：参数与梯度各用 2 字节，Adam 一阶矩、二阶矩各用 4 字节，额外主权重用 4 字节。

先算每参数静态占用：

$$
2+2+4+4=12\ \text{Bytes / parameter}
$$

7B 模型不含主权重时为：

$$
7\times10^9\times12\div10^9=84\ \text{GB}
$$

保留 FP32 主权重时，每参数再增加 4 字节：

$$
12+4=16\ \text{Bytes / parameter}
$$

$$
7\times10^9\times16\div10^9=112\ \text{GB}
$$

因此 112 GB 与 84 GB 的差额为 $112-84=28$ GB，正好是一份 7B FP32 主权重。该账本只统计静态训练状态，不包含激活与临时缓冲。

```python
def training_state_ledger(
    num_params_b,
    parameter_dtype='fp16',
    gradient_dtype='fp16',
    moment_dtype='fp32',
    keep_master_weights=True,
):
    """返回静态训练状态账本，不包含激活、临时缓冲和分配器预留。"""
    if num_params_b <= 0:
        raise ValueError('num_params_b must be positive')

    for dtype_name in (parameter_dtype, gradient_dtype, moment_dtype):
        if dtype_name not in DTYPE_BITS:
            raise ValueError(f'unsupported dtype: {dtype_name}')

    def component_gb(dtype_name, copies=1):
        return calculate_model_memory(num_params_b, dtype_name) * copies

    components = {
        'parameters_gb': component_gb(parameter_dtype),
        'gradients_gb': component_gb(gradient_dtype),
        'adam_first_moment_gb': component_gb(moment_dtype),
        'adam_second_moment_gb': component_gb(moment_dtype),
        'master_weights_gb': component_gb('fp32') if keep_master_weights else 0.0,
    }

    return {
        'components': components,
        'total_gb': sum(components.values()),
        'scope': 'static_training_states_only',
    }


def test_training_state_ledger():
    """验证每个训练状态只计数一次，并检查 Master Weights 增量。"""
    with_master = training_state_ledger(7, keep_master_weights=True)
    without_master = training_state_ledger(7, keep_master_weights=False)

    assert with_master['components']['parameters_gb'] == 14
    assert with_master['components']['adam_first_moment_gb'] == 28
    assert with_master['components']['adam_second_moment_gb'] == 28
    assert with_master['components']['master_weights_gb'] == 28
    assert with_master['total_gb'] - without_master['total_gb'] == 28


test_training_state_ledger()
```

```python
TRAINING_PARAMS_B = 7
KEEP_MASTER_WEIGHTS = True

ledger = training_state_ledger(
    TRAINING_PARAMS_B,
    parameter_dtype='fp16',
    gradient_dtype='fp16',
    moment_dtype='fp32',
    keep_master_weights=KEEP_MASTER_WEIGHTS,
)
for name, size_gb in ledger['components'].items():
    print(f'{name:<28} {size_gb:>6.1f} GB')
print('-' * 40)
print(f"{'total_gb':<28} {ledger['total_gb']:>6.1f} GB")
```

```text
parameters_gb                  14.0 GB
gradients_gb                   14.0 GB
adam_first_moment_gb           28.0 GB
adam_second_moment_gb          28.0 GB
master_weights_gb              28.0 GB
----------------------------------------
total_gb                      112.0 GB
```

这里容易重复计数的是 `12 bytes / parameter` 与 Master Weights：若前一项已经包含 FP32 主权重，就不要再额外加一份副本。

## 5. A100 的 BF16 Tensor Core 与 TF32

### 5.1 两条计算路径

A100 的关键变化不是简单增加一种存储 dtype，而是同时提供两条不同的计算路径：

- BF16 可以作为 16-bit Tensor Core 输入。V100 的 Tensor Core 矩阵乘加路径主要使用 FP16 输入；这不等于 V100 的所有计算都只能使用 FP16。A100 增加了 BF16 乘加路径，但收益仍取决于矩阵规模、算子实现和 workload。
- TF32 是 FP32 输入的一条计算路径。TF32 不是需要单独保存的 19-bit 模型 dtype；输入和输出仍可按 FP32 存储，矩阵乘法内部使用较低有效精度的 Tensor Core 路径。

`torch.backends.cuda.matmul.allow_tf32` 等配置会影响部分 FP32 矩阵乘法是否采用 TF32；实际行为还取决于 PyTorch、CUDA、算子和硬件。配置开关不能直接当成实测吞吐结论。

因此，FP32 / TF32 主要改变计算路径，BF16 / FP16 同时改变存储宽度和计算路径。真实 Tensor Core 使用情况需要固定 workload 并用 profiler 验证。

### 5.2 理论路径候选验证

下面的函数只比较理论路径，不估算 speedup，也不证明真实 Tensor Core 执行。

```python
def a100_precision_path(requested_dtype, allow_tf32=True):
    """返回 A100 的理论路径候选。"""
    table = {
        'fp32': {
            'storage_dtype': 'fp32',
            'compute_path': 'tf32' if allow_tf32 else 'fp32',
            'accumulation_dtype': 'fp32',
            'tensor_core_candidate': allow_tf32,
        },
        'tf32': {
            'storage_dtype': 'fp32',
            'compute_path': 'tf32',
            'accumulation_dtype': 'fp32',
            'tensor_core_candidate': True,
        },
        'bf16': {
            'storage_dtype': 'bf16',
            'compute_path': 'bf16_tensor_core',
            'accumulation_dtype': 'fp32',
            'tensor_core_candidate': True,
        },
        'fp16': {
            'storage_dtype': 'fp16',
            'compute_path': 'fp16_tensor_core',
            'accumulation_dtype': 'fp32',
            'tensor_core_candidate': True,
        },
    }
    if requested_dtype not in table:
        raise ValueError(f'unsupported dtype: {requested_dtype}')
    return {**table[requested_dtype], 'requires_gpu_validation': True}


for dtype in ['fp32', 'tf32', 'bf16', 'fp16']:
    print(dtype, '->', a100_precision_path(dtype))

assert a100_precision_path('fp32', allow_tf32=False)['compute_path'] == 'fp32'
assert a100_precision_path('fp32')['storage_dtype'] == 'fp32'
assert a100_precision_path('bf16')['tensor_core_candidate'] is True

try:
    a100_precision_path('int8')
except ValueError:
    print('dtype 边界校验通过')
else:
    raise AssertionError('本题只比较 A100 的 FP32 / TF32 / BF16 / FP16 路径')
```

```text
fp32 -> {'storage_dtype': 'fp32', 'compute_path': 'tf32', 'accumulation_dtype': 'fp32', 'tensor_core_candidate': True, 'requires_gpu_validation': True}
tf32 -> {'storage_dtype': 'fp32', 'compute_path': 'tf32', 'accumulation_dtype': 'fp32', 'tensor_core_candidate': True, 'requires_gpu_validation': True}
bf16 -> {'storage_dtype': 'bf16', 'compute_path': 'bf16_tensor_core', 'accumulation_dtype': 'fp32', 'tensor_core_candidate': True, 'requires_gpu_validation': True}
fp16 -> {'storage_dtype': 'fp16', 'compute_path': 'fp16_tensor_core', 'accumulation_dtype': 'fp32', 'tensor_core_candidate': True, 'requires_gpu_validation': True}
dtype 边界校验通过
```

## 6. H100 FP8：E4M3 与 E5M2

### 6.1 两种格式的取舍

FP8 提供比 16-bit 更低的存储和计算成本，H100 Tensor Core 也提供了原生 FP8 矩阵计算路径。格式选择与硬件支持需要分开判断：格式决定数值范围与精度，硬件和框架决定它是否真正进入 FP8 计算路径。

| 格式 | 指数位 | 尾数位 | 最大有限值 | 主要侧重点 | 常见用途 |
| --- | ---: | ---: | ---: | --- | --- |
| E4M3 | 4 | 3 | 448 | 精度 | 前向激活等张量 |
| E5M2 | 5 | 2 | 57344 | 动态范围 | 反向梯度等张量 |

E4M3 与 E5M2 的最大有限值不能直接套用同一套「全 1 指数保留」规则。E4M3FN 没有 Inf，指数全 1 仍可表示有限值，但尾数全 1 的编码留给 NaN。

对 E4M3FN，指数偏置为 $2^{4-1}-1=7$。最大有限指数字段为 15，最大有限尾数字段为 $2^3-2=6$，因此：

$$
1+\frac{6}{8}=\frac{14}{8}=1.75
$$

$$
2^{15-7}=2^8=256
$$

$$
x_{\max}=1.75\times256=448
$$

E4M3FN 的 1 附近机器精度为 $2^{-3}=0.125$，最小正规数为 $2^{1-7}=2^{-6}$，最小次正规数为 $2^{1-7-3}=2^{-9}$。

对 E5M2，指数偏置为 $2^{5-1}-1=15$，指数全 1 留给 Inf / NaN，所以最大有限指数字段为 30，尾数字段为 $2^2-1=3$：

$$
1+\frac{3}{4}=\frac{7}{4}=1.75
$$

$$
2^{30-15}=2^{15}=32768
$$

$$
x_{\max}=1.75\times32768=57344
$$

E5M2 的 1 附近机器精度为 $2^{-2}=0.25$，最小正规数为 $2^{1-15}=2^{-14}$，最小次正规数为 $2^{1-15-2}=2^{-16}$。

用 `math.ldexp` 可以避免手写幂运算，直接复算上述结果：

```python
import math


def fp8_e4m3fn_info():
    return {
        'max_finite': math.ldexp(1 + 6 / 8, 15 - 7),
        'eps_near_one': 2.0 ** -3,
        'min_normal': 2.0 ** (1 - 7),
        'min_subnormal': 2.0 ** (1 - 7 - 3),
    }


def fp8_e5m2_info():
    return {
        'max_finite': math.ldexp(1 + 3 / 4, 30 - 15),
        'eps_near_one': 2.0 ** -2,
        'min_normal': 2.0 ** (1 - 15),
        'min_subnormal': 2.0 ** (1 - 15 - 2),
    }


print('E4M3FN', fp8_e4m3fn_info())
print('E5M2', fp8_e5m2_info())
assert fp8_e4m3fn_info()['max_finite'] == 448
assert fp8_e5m2_info()['max_finite'] == 57344
```

```text
E4M3FN {'max_finite': 448.0, 'eps_near_one': 0.125, 'min_normal': 0.015625, 'min_subnormal': 0.001953125}
E5M2 {'max_finite': 57344.0, 'eps_near_one': 0.25, 'min_normal': 6.103515625e-05, 'min_subnormal': 1.52587890625e-05}
```

| 格式 | 1 附近机器精度 | 最小正规数 | 最小次正规数 |
| --- | ---: | ---: | ---: |
| E4M3FN | $2^{-3}=0.125$ | $2^{-6}$ | $2^{-9}$ |
| E5M2 | $2^{-2}=0.25$ | $2^{-14}$ | $2^{-16}$ |

常见的 `HYBRID` recipe 让前向使用 E4M3、反向使用 E5M2：前向激活更看重精度，反向梯度更看重动态范围。这不是所有模型的固定规则，具体选择还受张量分布、缩放因子和框架 recipe 影响。

### 6.2 缩放因子

缩放前先取得张量的绝对最大值 `amax`，再用格式最大有限值除以 `amax`：

$$
s = \frac{\text{format\_max\_finite}}{\text{amax}}
$$

例如 E4M3 的最大有限值为 448，给定 `amax = 2` 时，缩放因子为 $448\div2=224$。实际实现可以从当前张量或历史观测中选取 `amax`；下面的验证直接使用给定值。

文中其他缩放结果也可以直接手算：

| 场景 | 格式最大值 | `amax` | 缩放计算 | 结果 |
| --- | ---: | ---: | --- | ---: |
| HYBRID 前向 | 448 | 12 | $448\div12=112\div3$ | 约 37.3333 |
| HYBRID 反向 | 57344 | 800 | $57344\div800$ | 71.68 |
| E4M3 反向 | 448 | 800 | $448\div800$ | 0.56 |
| E5M2 前向 | 57344 | 12 | $57344\div12=14336\div3$ | 约 4778.6667 |

缩放因子小于 1 表示需要把张量缩小后再映射到目标格式；大于 1 表示需要放大。无论放大还是缩小，目标都是让观测到的最大绝对值落到格式的最大有限值附近。

### 6.3 策略与缩放验证

比较 `HYBRID`、`E4M3` 和 `E5M2` 三种策略，记录前向 / 反向格式以及由给定绝对最大值计算出的缩放因子。

```python
FP8_MAX_FINITE = {'E4M3': 448.0, 'E5M2': 57_344.0}


def fp8_scale_from_amax(amax, fp8_format):
    """根据观测绝对最大值计算映射到 FP8 范围的理论缩放因子。"""
    if amax <= 0:
        raise ValueError('amax must be positive')
    if fp8_format not in FP8_MAX_FINITE:
        raise ValueError(f'unsupported FP8 format: {fp8_format}')
    return FP8_MAX_FINITE[fp8_format] / amax


def fp8_variant_policy(recipe='hybrid', forward_amax=1.0, backward_amax=1.0):
    """返回前向 / 反向格式及由各自 amax 得到的理论缩放因子。"""
    recipes = {
        'hybrid': {
            'forward': {'format': 'E4M3', 'exp_bits': 4, 'mantissa_bits': 3, 'focus': 'precision'},
            'backward': {'format': 'E5M2', 'exp_bits': 5, 'mantissa_bits': 2, 'focus': 'range'},
        },
        'e4m3': {
            'forward': {'format': 'E4M3', 'exp_bits': 4, 'mantissa_bits': 3, 'focus': 'precision'},
            'backward': {'format': 'E4M3', 'exp_bits': 4, 'mantissa_bits': 3, 'focus': 'precision'},
        },
        'e5m2': {
            'forward': {'format': 'E5M2', 'exp_bits': 5, 'mantissa_bits': 2, 'focus': 'range'},
            'backward': {'format': 'E5M2', 'exp_bits': 5, 'mantissa_bits': 2, 'focus': 'range'},
        },
    }
    if recipe not in recipes:
        raise ValueError(f'未知 FP8 recipe: {recipe}')

    stages = recipes[recipe]
    return {
        'recipe': recipe,
        'stages': stages,
        'forward_scale': fp8_scale_from_amax(forward_amax, stages['forward']['format']),
        'backward_scale': fp8_scale_from_amax(backward_amax, stages['backward']['format']),
        'scaling_required': True,
        'scaling_source': 'provided_amax',
        'requires_gpu_validation': True,
    }


FORWARD_AMAX = 12.0
BACKWARD_AMAX = 800.0
for recipe in ['hybrid', 'e4m3', 'e5m2']:
    print(recipe, '->', fp8_variant_policy(recipe, FORWARD_AMAX, BACKWARD_AMAX))

assert fp8_variant_policy('hybrid')['stages']['forward']['format'] == 'E4M3'
assert fp8_variant_policy('hybrid')['stages']['backward']['format'] == 'E5M2'
assert fp8_variant_policy('hybrid')['scaling_required'] is True
assert fp8_variant_policy('hybrid', 2.0, 2.0)['forward_scale'] == 224.0

try:
    fp8_variant_policy('unknown')
except ValueError:
    print('非法 FP8 recipe 校验通过')
else:
    raise AssertionError('未知 FP8 recipe 应报错')
```

```text
hybrid -> {'recipe': 'hybrid', 'stages': {'forward': {'format': 'E4M3', 'exp_bits': 4, 'mantissa_bits': 3, 'focus': 'precision'}, 'backward': {'format': 'E5M2', 'exp_bits': 5, 'mantissa_bits': 2, 'focus': 'range'}}, 'forward_scale': 37.333333333333336, 'backward_scale': 71.68, 'scaling_required': True, 'scaling_source': 'provided_amax', 'requires_gpu_validation': True}
e4m3 -> {'recipe': 'e4m3', 'stages': {'forward': {'format': 'E4M3', 'exp_bits': 4, 'mantissa_bits': 3, 'focus': 'precision'}, 'backward': {'format': 'E4M3', 'exp_bits': 4, 'mantissa_bits': 3, 'focus': 'precision'}}, 'forward_scale': 37.333333333333336, 'backward_scale': 0.56, 'scaling_required': True, 'scaling_source': 'provided_amax', 'requires_gpu_validation': True}
e5m2 -> {'recipe': 'e5m2', 'stages': {'forward': {'format': 'E5M2', 'exp_bits': 5, 'mantissa_bits': 2, 'focus': 'range'}, 'backward': {'format': 'E5M2', 'exp_bits': 5, 'mantissa_bits': 2, 'focus': 'range'}}, 'forward_scale': 4778.666666666667, 'backward_scale': 71.68, 'scaling_required': True, 'scaling_source': 'provided_amax', 'requires_gpu_validation': True}
非法 FP8 recipe 校验通过
```

## 写在最后

精度选择不能只看位宽：容量、动态范围、舍入误差、训练状态和硬件计算路径需要一起核对。理论计算用于建立下界与候选，真实收益仍要落到固定 workload、有限值检查和 profiler 结果上。

混合精度训练的完整状态账本与工程取舍可参见[混合精度训练](../AI-Infra/1-大模型训练优化/15-混合精度训练.md)。
