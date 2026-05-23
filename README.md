# JPEG Media Experiment

第二次实验作业：实现教学版 JPEG 编解码流程，并通过实验分析编码参数对压缩效率和恢复质量的影响。

本项目不直接调用现成 JPEG 编码器，而是自行实现 JPEG 的主要算法步骤。DCT/IDCT 使用 `scipy.fft` 完成数值变换，其余流程包括颜色空间转换、分块、量化、Zigzag、DC 差分、AC 游程编码、Huffman 熵编码估算和实验分析。

## 实现内容

已实现的 JPEG 核心流程：

```text
RGB 图像
-> YCbCr 颜色空间转换
-> 色度降采样，支持 4:4:4 / 4:2:2 / 4:2:0
-> 8x8 分块
-> DCT
-> 量化
-> Zigzag 扫描
-> DC 差分编码
-> AC RLE，支持 EOB / ZRL
-> Huffman 编码大小估算
-> bitstream 写入估算
-> 解码恢复图像
```

评价指标：


- MSE
- PSNR
- 符号流压缩比
- Huffman/bitstream 压缩比


## 项目结构

```text
src/jpegmediaexp/
  amplitude.py       # JPEG amplitude bits 编码/解码
  bitstream.py       # bit 级写入和读取
  block.py           # padding、8x8 分块和块合并
  codec.py           # 教学版 JPEG encode/decode
  codec_types.py     # 配置和编码数据结构
  color.py           # RGB <-> YCbCr
  dataset_utils.py   # Hugging Face 数据集下载和保存
  dct.py             # DCT/IDCT 封装
  entropy.py         # DC 差分、AC RLE、EOB、ZRL
  experiments.py     # 实验运行、结果保存和绘图
  huffman.py         # Huffman 编码/解码工具
  metrics.py         # MSE、PSNR、压缩比
  quantization.py    # JPEG 量化表和质量因子缩放
  rle.py             # 基础 RLE 工具，用于验证
  subsampling.py     # 色度降采样/上采样
  zigzag.py          # Zigzag 扫描和逆扫描
```

实验输出目录：

```text
data/input/          # 输入样本图像
outputs/restored/    # 恢复图像
outputs/tables/      # CSV 结果表
outputs/figures/     # 实验图表
```

## 环境管理

项目使用 `uv` 管理依赖。

安装依赖：

```bash
uv sync
```

如果使用 SOCKS 代理访问 Hugging Face，需要 `httpx[socks]`，项目已包含该依赖。

## 使用方法

查看默认配置和数据集：

```bash
uv run python -m jpegmediaexp.main
```

运行正确性检查：

```bash
uv run python -m jpegmediaexp.main check
```

准备实验数据，每个数据集取 10 张并缩放到 `256x256`：

```bash
uv run python -m jpegmediaexp.main prepare-data --count 10 --size 256
```

如果命令已经打印如下内容但没有立即退出，可以按 `Ctrl+C`：

```text
saved 10 images for beans
saved 10 images for food101
saved 10 images for tiny_imagenet
```

这是 Hugging Face streaming 连接未及时释放导致的，图片已经保存完成。

运行完整实验：

```bash
uv run python -m jpegmediaexp.main run
```

实验完成后会生成：

```text
outputs/tables/results.csv
outputs/figures/quality_vs_psnr.png
outputs/figures/quality_vs_compression_ratio.png
outputs/figures/subsampling_vs_psnr.png
outputs/figures/subsampling_vs_compression_ratio.png
outputs/figures/dataset_vs_psnr.png
outputs/figures/dataset_vs_compression_ratio.png
outputs/restored/*.png
```

## 数据集

默认使用三个 Hugging Face 图像数据集：

```text
beans: AI-Lab-Makerere/beans
food101: ethz/food101
tiny_imagenet: zh-plus/tiny-imagenet
```

实验含义：

```text
beans：自然纹理图像
food101：复杂纹理图像
tiny_imagenet：通用自然物体图像
```

数据集使用 streaming 模式读取，避免完整下载大型数据集。

## 实验设计

### 1. 正确性验证

验证内容：

```text
RGB -> YCbCr -> RGB
DCT -> IDCT
Zigzag -> inverse Zigzag
RLE -> RLE decode
Huffman encode -> decode
JPEG entropy symbols encode -> decode
amplitude bits encode -> decode
bitstream write -> read
完整 JPEG encode -> decode
```

运行：

```bash
uv run python -m jpegmediaexp.main check
```

### 2. 质量因子实验

固定：

```text
subsampling = 4:2:0
```

改变质量因子：

```text
quality = 5, 10, 20, 30, 50, 70, 90, 95
```

观察：

```text
quality 增大 -> PSNR 增大 -> 压缩比下降
quality 减小 -> 高频系数被更多量化为 0 -> 压缩比提高 -> 失真增大
```

### 3. 色度采样实验

固定：

```text
quality = 50
```

比较：

```text
4:4:4
4:2:2
4:2:0
```

预期：

```text
4:4:4 质量最高，压缩比最低
4:2:0 压缩比最高，颜色细节损失更明显
```

### 4. 图像内容复杂度实验

固定：

```text
quality = 50
subsampling = 4:2:0
```

比较：

```text
beans
food101
tiny_imagenet
```

分析不同图像内容、高频纹理和边缘细节对压缩效率及恢复质量的影响。

## 结果表字段

`outputs/tables/results.csv` 字段：

```text
experiment                  实验类型
dataset                     数据集名称
image_name                  图片文件名
quality                     质量因子
subsampling                 色度采样方式
original_size               原始 RGB 字节数估算
compressed_size             JPEG 风格符号流大小估算
huffman_size                Huffman/bitstream 大小估算
compression_ratio           original_size / compressed_size
huffman_compression_ratio   original_size / huffman_size
mse                         均方误差
psnr                        峰值信噪比
restored_path               恢复图像路径
```


