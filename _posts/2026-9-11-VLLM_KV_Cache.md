---
layout: post
title: VLLM KV Cache 管理
---

前言：KV Cache 是推理框架的最核心组件之一。虽然相当大部分的推理加速特性对 KV Cache 管理没有太大改动，只需要在推理框架现有的 KV Cache 管理机制之上优化调度逻辑 / 流水排布 / 算子性能等方向即可，不需要对底层 KV Cache 的实际管理细节有太多感知。不过当你真正需要适配一个 KV Cache 结构与众不同的新模型 / 开发一个跟 KV Cache 结构强相关的新特性，需要对 (以 vLLM 为代表的) 推理框架存储、管理 KV Cache 的细节有清晰的认识并在此基础上进一步改进时，希望本文能给你带来帮助。

---------------------------------------------------------------

本文整理总结了 VLLM 的 KV Cache 管理机制。这里的核心问题在于：对于推理框架，要怎么将一整块连续可用的显存按需分配给不同请求，并满足以下两个核心要求：

- 灵活性：分配方式不受预先指定的 bs, seqlen 等参数限制，在实际负载情况高度不确定的线上推理服务场景中，始终能把所有可用显存榨干，避免显存浪费。
- 通用性：同一个分配思路尽可能兼容不同模型结构，尽可能避免对不同 Attention 结构需要定制重写分配逻辑。

<div align='center'>
<img width="400" alt="Image" src="https://raw.githubusercontent.com/zhangsicheng5/zhangsicheng5.github.io/master/images/20260911_vllm_kv_cache/0.png" />
</div>

KV Cache 分配本来是一个很简单的问题，不过随着模型 Attention 结构越来越复杂，对 KV Cache 管理机制也提出了越来越多的要求。本文由易到难，顺序分析 VLLM 现有的几种 KV Cache 管理模式及对应的思路，并在此基础上扩展一些与 KV Cache 基础结构强相关的特性的改造、适配方案。

另外，近来新模型结构层出不穷，推理框架发展日新月异，本文内容仅以当前 vLLM 现有结构为例，重在分析 KV Cache 结构发展历程及对应的设计思路。若涉及相关代码的分析/功能开发，最好的方式还是直接阅读 [vllm](https://github.com/vllm-project/vllm) & [vllm-ascend](https://github.com/vllm-project/vllm-ascend) 源码、实际部署调试。

---------------------------------------------------------------

# 0: BSND KV Cache - Demo

这是一个题外话，BSND KV Cache 常见于一些小 demo (例如用来展示模型基础结构的 demo 代码仓)，常见的推理引擎中通常不会使用这种格式。

该格式与训练时类似，根据用户手动指定的最大并发 `B(batch_size)` 及最大序列长度 `S(sequence_length)`，则 KV Cache 最多会储存 B * S 个 token。再加上每个 token 所需空间为 `N(head_num) * D(head_dim)`，最后 KV Cache 结构就是 [B, S, N, D].

假设我们指定 `B` = 4, `S` = 4096, 模型 `N` = 8, `D` = 512, 使用 BF16 格式，则此时我们申请的 KV Cache 占用 B * S * N * D * 2 = 128 MiB 空间，最多能储存 B * S = 16384 个 token。

<div align='center'>
<img width="400" alt="Image" src="https://raw.githubusercontent.com/zhangsicheng5/zhangsicheng5.github.io/master/images/20260911_vllm_kv_cache/0-1.png" />
</div>

BSND 格式的 KV Cache 已经能够满足基础的推理需求。但它有一个显而易见的问题：灵活性不足。我们预先指定了最大并发数及最大序列长度，但实际的在线推理场景中负载分布是高度不确定的。当实际的并发数、序列长度与预先指定值相差较大时，就很容易出现显存利用率低的问题。

例如，当推理系统收到 1 条长度为 8192 的序列，虽然总的 KV Cache buffer 容量大于该序列长度，但因为每条请求只能使用自己固定的 `S` = 4096 个 token 空间，无法跨 slot 分配 KV Cache，所以导致该请求无法被调度。

<div align='center'>
<img width="400" alt="Image" src="https://raw.githubusercontent.com/zhangsicheng5/zhangsicheng5.github.io/master/images/20260911_vllm_kv_cache/0-2.png" />
</div>

类似的，当推理系统收到 8 条长度为 1024 的序列。虽然总的 KV Cache buffer 容量大于所有这些序列长度之和，但由于一个 slot 只能用于一条请求的推理，我们最多也只能同时调度 4 条请求，另外 4 条请求需要排队等待，同时又有一半以上的 KV Cache 空间是闲置的。

<div align='center'>
<img width="400" alt="Image" src="https://raw.githubusercontent.com/zhangsicheng5/zhangsicheng5.github.io/master/images/20260911_vllm_kv_cache/0-3.png" />
</div>

因此，一个成熟的推理引擎中通常不会使用 BSND KV Cache。为解决上述问题，就引出了以下的 PA (Page Attention) 格式 KV Cache。

---------------------------------------------------------------

# 1: UniformSpec KV Cache - 基础的 PA 格式 KV Cache

UniformSpec 是后来增加了其他更多种类的异构 KV Cache 之后为做区分才有的名字，这里先简单理解为基础的 PA 格式 KV Cache 即可。Uniform Spec 这个名字指的是比较简单的同构 Attention 结构，即模型所有层都有相同的 Attention, KV Cache 结构 (KV Cache Spec)，例如比较经典的 [Qwen3-235B](https://huggingface.co/Qwen/Qwen3-235B-A22B), [DeepSeek-V3.1](https://huggingface.co/deepseek-ai/DeepSeek-V3.1) 等。

PA KV Cache 的思路类似于操作系统中的内存分页：我们不再预先假定请求并发数、序列长度，而是把可用显存按固定大小均匀分块，每一块可以储存 `block_size` 个 token。对应的 KV Cache 结构会变成 `[num_blocks, block_size, N, D]`，即把原来的 B * S 换成了 num_blocks * block_size。在实际推理服务中，调度器直接根据序列的实际长度按需分配 block，一条请求分配的 KV Cache 在 block 内连续，block 间则可以不连续，因此还需要一个 `block_table` 来记录每条请求的每个逻辑块实际储存在 KV Cache tensor 中的哪一个物理块上 (类似操作系统中的页表)。在这种情况下，不论序列并发数/长度如何分布，我们总能把 KV Cache 空间基本用满，浪费最多存在于每条请求的最后一个 block 内。

<div align='center'>
<img width="400" alt="Image" src="https://raw.githubusercontent.com/zhangsicheng5/zhangsicheng5.github.io/master/images/20260911_vllm_kv_cache/1-1.png" />
</div>

这种基础的 PA KV Cache 分配方式 —— UniformSpec 也是比较简单的。首先，推理引擎会在初始化 KV Cache 前先进行一次 profile run, 用 GPU 所有可用显存大小减去模型权重、激活值所占的部分，剩余的就是 KV Cache 可用的显存大小 `available_kv_cache_memory`。

<div align='center'>
<img width="500" alt="Image" src="https://raw.githubusercontent.com/zhangsicheng5/zhangsicheng5.github.io/master/images/20260911_vllm_kv_cache/1-2.png" />
</div>

然后，总的 `available_kv_cache_memory` 空间会均匀分给模型的所有层，每层 KV Cache 可用空间 `available_kv_cache_memory_layer` = `available_kv_cache_memory` / `num_layers`。

<div align='center'>
<img width="400" alt="Image" src="https://raw.githubusercontent.com/zhangsicheng5/zhangsicheng5.github.io/master/images/20260911_vllm_kv_cache/1-3.png" />
</div>

为计算每层可用显存可以分给多少个 block，推理引擎会先计算每个 block 所占空间大小: `page_size` = `block_size` * `head_num` * `head_dim`。这里注意区分这两个类似的概念：
- `block_size`: 每个 block 存多少个 token
- `page_size`: 每个 block 占用空间为多少字节

当我们已经知道了每层 KV Cache 可用空间大小，以及每个 block 所需空间大小之后，就可以计算出可以分配的 block 数量 `num_blocks` = `available_kv_cache_memory_layer` / `page_size`，所有层可用的的 `available_kv_cache_memory_layer` 都会被均匀分为 `num_blocks` 块。

<div align='center'>
<img width="600" alt="Image" src="https://raw.githubusercontent.com/zhangsicheng5/zhangsicheng5.github.io/master/images/20260911_vllm_kv_cache/1-4.png" />
</div>

模型每一层会申请一个独立的 KV Cache tensor，最终的 KV Cache 结构如下：

```
kv_caches = {
    'layers.0.attn.self_attn': torch.Tensor, # [num_blocks, head_num, head_dim]
    'layers.1.attn.self_attn': torch.Tensor, # [num_blocks, head_num, head_dim]
    ...,
    'layers.num_layers-1.attn.self_attn': torch.Tensor
}
```

最后需要说明的是，虽然模型一共有 `num_layers` 个独立的 KV Cache tensor，但因为每层的 KV Cache 空间大小相同，在服务同一条请求时每层 KV Cache 需要分配的空间大小也相同，所以它们可以共享同一份调度逻辑: UniformSpec KV Cache 只需要 1 个 `kv_cache_manager`，该 `kv_cache_manger` 不感知模型总共有多少层，它只负责根据**单层内**的 KV Cache block 余量以及当前请求所需 block 数量计算该请求的调度方案，这 1 份调度结果 (`new_block_ids`, `block_table` 等) 会被复制到模型每一层以相同的方式使用。

<div align='center'>
<img width="600" alt="Image" src="https://raw.githubusercontent.com/zhangsicheng5/zhangsicheng5.github.io/master/images/20260911_vllm_kv_cache/1-5.png" />
</div>

UniformSpec - 这一基础的 PA 格式 KV Cache 已经很好地解决了 KV Cache 的灵活分配问题。对不同规格的 GQA/MLA 模型，只需要在初始化时调整 KV Cache 的 `head_num`, `head_dim` 两个参数至模型实际规格即可。不过混合 Attention 模型的出现对 KV Cache 的组织方式提出了新的要求。

---------------------------------------------------------------

# 2: UniformType KV Cache - 多种不同规格 KV Cache 的组合

UniformType KV Cache 主要是为了混合 Attention 模型而设计的，例如 [DeepSeek-V3.2](https://huggingface.co/deepseek-ai/DeepSeek-V3.2), [GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) 等。相比前面提到的同构 Attention 模型每层有且仅有一个 KV Cache、每层的 KV Cache 结构都相同这样比较简单的结构，混合 Attention 模型在 KV Cache 上出现的变化有：
- 不同层间可能含有不同的 KV Cache 类型
- 同一层内也可能含有多个不同的 KV Cache 类型

这里我们以 [GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) 为例，首先，该模型每层都有一个普通的 MLA KV Cache (以下缩写为 KV Cache)，形状为 `[seqlen, 1(kv_head_num), 576(kv_head_dim)]` (简单起见，这里就不再区分 k & v 或者说 nope & rope ，把 kv 当成一个 cache)。其次，每 4 层中会有 1 层还有一个 Lightning Indexer K Cache (以下缩写为 LI Cache)，形状为 `[seqlen, 1(indexer_head_num), 128(indexer_head_dim)]` (模型开始还有两层连续的 Indexer Source 层，非严格 1:3，不过简单起见先忽略，不影响此处核心内容)。所以该模型整体 KV Cache 结构为：
- Layer 0, 4, 8, 12, ... : Indexer Source 层，每层含 2 个 Cache: KV Cache `[seqlen, 1, 576]` + LI Cache `[seqlen, 1, 128]`
- Layer 1, 2, 3, 5, 6, 7, ... : Indexer Share 层，每层只含 1 个 Cache: KV Cache `[seqlen, 1, 576]`

这种情况下在第 1 节中提到的 UniformSpec KV Cache 分配方案会出现两个问题：首先，所有可用显存空间不能再均匀按 `num_layers` 分给每一层，因为对于相同长度的序列，Indexer Source 层和 Indexer Share 层的 KV Cache 占用并不相同；其次，每层可用的显存空间也不能再均匀按一个固定的 `page_size` 切分，因为 Indexer Source 层需要的两个 KV Cache `head_dim` 并不相同，因此对应的 `page_size` 也不同。

UniformType KV Cache 就是针对这种场景的设计——模型的多个 KV Cache 非相同规格 (Spec)，但整体而言仍然是相同的类型 (Type)，区别只是 `head_num`, `head_dim` 参数不同 (至于什么样的 KV Cache 连相同 Type 都不算，参见下一节)。

UniformType KV Cache 的分配思路简单来说就是：抛弃层的概念，直接根据不同 KV Cache 的 `page_size` 按比例分配显存空间。UniformType KV Cache 会首先会使用一个相同的 `block_size` 计算出所有层所有 KV Cache 的 `page_size`，计算公式还是跟之前一样的 `page_size` = `block_size` * `head_num` * `head_dim`。由于 `head_num`, `head_dim` 不同，不同 KV Cache 可能有不同的 `page_size`。然后所有这些 KV Cache 会被组合为一个大的 UniformType KV Cache，其 `page_size` 即为所有 KV Cache `page_size` 之和。这个 `UniformType KV Cache page_size` 的含义是：要存储 1 个 block 的 `block_size` 个 token，对于整个模型所有层所有的 KV Cache 来说，需要占用的显存空间大小。

<div align='center'>
<img width="600" alt="Image" src="https://raw.githubusercontent.com/zhangsicheng5/zhangsicheng5.github.io/master/images/20260911_vllm_kv_cache/2-1.png" />
</div>

然后在计算可分配 block 数量时，把所有可用显存空间大小按上述 Uniform Type KV Cache 所占大小均匀切分：`num_blocks` = `available_kv_cache_memory` / `UniformType KV Cache page_size`。注意这里使用的是原始的未除以模型层数的全部 `available_kv_cache_memory`，因为层的概念已经被融入了 `UniformType KV Cache page_size` 中。

<div align='center'>
<img width="600" alt="Image" src="https://raw.githubusercontent.com/zhangsicheng5/zhangsicheng5.github.io/master/images/20260911_vllm_kv_cache/2-2.png" />
</div>

在实际申请 KV Cache Tensor 时，不同的 KV Cache 仍然分别各自申请独立的 Tensor。所有 KV Cache Tensor 最终都拥有相同的 `num_blocks` 和 `block_size`，这保证了所有 KV Cache 能存储的总上下文长度是相同的，不会出现部分 KV Cache 耗尽已无法调度新请求而另一部分 KV Cache 仍有可用显存空间被浪费的问题。不同 KV Cache 由于存储每个 token 需要占用的空间大小可能不同，所以每个 KV Cache Tensor 占用的显存大小可能是不同的，不同 KV Cache 占用显存大小之比就是它们的 `page_size` 之比，或者说是 `head_num * head_dim` 之比。

<div align='center'>
<img width="600" alt="Image" src="https://raw.githubusercontent.com/zhangsicheng5/zhangsicheng5.github.io/master/images/20260911_vllm_kv_cache/2-3.png" />
</div>

最终的 KV Cache 结构如下：

```
kv_caches = {
    'layers.0.attn.self_attn': torch.Tensor, # [num_blocks, kv_head_num, kv_head_dim] (MLA KV Cache)
    'layers.0.attn.indexer': torch.Tensor, # [num_blocks, li_head_num, li_head_dim] (Indexer K Cache)
    'layers.1.attn.self_attn': torch.Tensor, # [num_blocks, kv_head_num, kv_head_dim] (MLA KV Cache)
    'layers.2.attn.self_attn': torch.Tensor,
    'layers.3.attn.self_attn': torch.Tensor,
    'layers.4.attn.self_attn': torch.Tensor,
    'layers.4.attn.indexer': torch.Tensor,
    ...,
}
```

最后在调度方面，跟 UniformSpec KV Cache 类似的，虽然模型一共有 `n` 层 `m` 个独立的 KV Cache tensor，但每个 KV Cache `num_blocks`, `block_size` 都相同，在分配时也是等比例分配，所以它们仍然可以共享同一份调度逻辑: UniformType KV Cache 也只需要 1 个 `kv_cache_manager`，其调度结果 (`new_block_ids`, `block_table` 等) 会被复制到模型每一层以相同的方式使用。

<div align='center'>
<img width="600" alt="Image" src="https://raw.githubusercontent.com/zhangsicheng5/zhangsicheng5.github.io/master/images/20260911_vllm_kv_cache/2-4.png" />
</div>

UniformType KV Cache - 针对不同规格 KV Cache 做了改进之后，当前的分配方案看起来已经足够完善，不论模型每层有多少个 KV Cache，每个 KV Cache 的 `head_num`, `head_dim` 有多大区别，我们总能保证所有 KV Cache 都能被按需分配等比例的显存，可以容纳相同数量的 token，从而避免显存浪费。不过非线性增长 KV Cache 的出现又给我们带来了新的问题。

---------------------------------------------------------------

# 3: HMA / Hybrid KV Cache - 非线性增长 KV Cache
## 3.1: 我们需要 HMA 的原因

HMA(Hybrid Memory Architecture), 或者有时我们也直接叫做 Hybrid KV Cache，是一种多个 KV Cache 共享 block_pool 混合分配的分配方式。笔者接触到的第一个非线性增长 KV Cache / 第一个使用 HMA 的模型就是 [DeepSeek-V4](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro), 但如果这里直接以 DeepSeek-V4 来举例又未免太过于复杂，所以这里我们不妨以一个虚构的模型结构来说明一下 HMA 的基础设计思路。假设这个 Demo 模型总层数 `num_layers` = 2，其中 layer 0 是普通的 MLA Attention，含有一个 MLA KV Cache，`head_num` = 1, `head_dim` = 512, 序列长度为 `seq_len` 时需要占用的 KV Cache 大小为 `[seq_len, 1, 512]`; layer 1 则是一个 SWA (Sliding Window Attention)，SWA KV Cache 只需要保存最新的 `window_size` = 256 个 token，也就是说当序列长度为 `seq_len` 时 SWA KV Cache 大小为 `[min(seq_len, 256), 1, 512]`。

这时，假设我们仍然按照之前的 UniformType KV Cache 方式进行分配，那么我们设置 `block_size` = 128，计算出所有 MLA KV Cache, SWA KV Cache page_size 之和 `UniformType KV Cache page_size` = 128 * 512 * 2 + 128 * 512 * 2 = 256 KiB，并将所有可用显存除以 256 KiB 得到 `num_blocks` = `available_kv_cache_memory`(假设为 25600 KiB) / 256 KiB = 100，最后我们会申请出 1 个 MLA KV Cache `[num_blocks(100), mla_head_num(1), mla_head_dim(512)]` 以及 1 个 SWA KV Cache `[num_blocks(100), swa_head_num(1), swa_head_dim(512)]`，每个 KV Cache 各自有 100 个 block 可用，总共可以支持存储 100 * 128 = 12800 个 token。

<div align='center'>
<img width="300" alt="Image" src="https://raw.githubusercontent.com/zhangsicheng5/zhangsicheng5.github.io/master/images/20260911_vllm_kv_cache/3-1-1.png" />
</div>

实际分配时，当请求序列长度 `seq_len` <= `window_size(256)`, 一切正常，我们按顺序为请求在 layer_0 MLA KV Cache 和 layer_1 SWA KV Cache 中都分配了 block1, block2 这 2 个块。

<div align='center'>
<img width="450" alt="Image" src="https://raw.githubusercontent.com/zhangsicheng5/zhangsicheng5.github.io/master/images/20260911_vllm_kv_cache/3-1-2.png" />
</div>

但是当请求序列长度 `seq_len` = 257 > `window_size(256)` 后，问题出现了：按照 UniformType KV Cache 的流程，我们仍然需要为请求在 layer_0 MLA KV Cache 和 layer_1 SWA KV Cache 中都分配 block3 这第 3 个块。此时对于 SWA KV Cache 来说，多分配的 block3 是浪费的：因为不论序列长度是多少 SWA KV Cache 一共只需要 `window_size` / `block_size` = 2 个块，多分配的块只会被浪费掉；但如果我们不分配这个 block3，那 MLA KV Cache 新增的 KV 又没有地方存储；我们也没有办法将 SWA KV Cache 空间挪给 MLA KV Cache 使用——因为这两个 KV Cache 底层存储是两个彼此独立的 torch.Tensor，没有办法实现动态扩缩容的功能。

<div align='center'>
<img width="450" alt="Image" src="https://raw.githubusercontent.com/zhangsicheng5/zhangsicheng5.github.io/master/images/20260911_vllm_kv_cache/3-1-3.png" />
</div>

最后，当 `seq_len` = 12800 达到上限时，MLA KV Cache 的所有空间已经全部耗尽，但 SWA KV Cache 却剩余了 100 - 2 = 98 个 block 空间完全没有被使用，造成了大约 49% 的显存空间浪费。实际上，这 25600 KiB 显存空间本应该可以支持最多 `seq_len` = 25344 的序列: 占用 198 * 128 个 MLA KV Cache + 2 * 128 个 SWA KV Cache。

<div align='center'>
<img width="450" alt="Image" src="https://raw.githubusercontent.com/zhangsicheng5/zhangsicheng5.github.io/master/images/20260911_vllm_kv_cache/3-1-4.png" />
</div>

我们发现：上述问题出现的根本原因在于 UniformType KV Cache 包含了一个假设，即所有 KV Cache 需占用空间都是随序列长度线性增长的，区别只是由于 `head_num`, `head_dim` 导致的增长幅度不同。但是当 SWA KV Cache 这种显存空间占用量并非随序列长度线性增长的 KV Cache 出现后，不同 KV Cache 需要的显存空间之比可能是随着序列长度、请求数量动态变化的，因此 UniformType KV Cache 这种给所有 KV Cache 按固定比例分配显存空间的方式一定会在某种情况下出现显存分配不均导致浪费的问题。

那么有没有一种方法能解除上述的不同 KV Cache 按固定比例分配显存、分配完不可再调整的这个限制，让不同 KV Cache 之间能按需以动态比例占用显存呢？

有的兄弟，有的，不过我们需要亿点改造。

## 3.2 HMA 基础设计思路

HMA 的设计思路其实很简单，笔者总结为两点：共享显存，按需分配。既然不同 KV Cache 在不同时刻需要占用的显存是动态变化的，那我们就不要再按固定比例为它们分配显存、开辟独立的 KV Cache tensor，而是让多个 KV Cache 能够共享同一个显存池，实际推理时各自按需从显存池中取用。或者说形象一点，用大锅饭代替提前分餐，各自根据胃口从大锅里按需打饭。

还是回到 3.1 中的例子，模型总共 2 层，1 层 MLA + 1 层 SWA，`mla_page_size` = `swa_page_size` =  128 * 512 * 2 = 128 KiB, `available_kv_cache_memory` = 25600 KiB。HMA KV Cache 不会再对不同 KV Cache 的 `page_size` 求和，而是将所有可用显存 `available_kv_cache_memory` 直接按 `page_size` 均匀分割：`num_blocks` = `available_kv_cache_memory (25600 KiB)` / `page_size (128 KiB)` = 200。此时这 25600 KiB 显存 200 个 block 不再按某个固定的比例分配给 MLA/SWA KV Cache，而是由它们一起共享。虽然模型有两层两个 KV Cache，但我们只会申请一个物理 KV Cache tensor: `raw_kv_cache_tensor` = [num_blocks(200), 1, 512]，并被模型的 2 层一起绑定，即 `layer.0.mla_kv_cache` = `layer.1.swa_kv_cache` = `raw_kv_cache_tensor`。

<div align='center'>
<img width="400" alt="Image" src="https://raw.githubusercontent.com/zhangsicheng5/zhangsicheng5.github.io/master/images/20260911_vllm_kv_cache/3-2-1.png" />
</div>

上述 HMA 的显存分配方式解决了共享显存的问题后，在调度时还需要解决按需分配的问题。此时显然共享了同一份显存池的 2 个 MLA KV Cache & SWA KV Cache 不能再共享同一份调度逻辑了，它们各自需要一个 `kv_cache_manager`，根据自己的需求按需、顺序调度。

MLA KV Cache 的 `mla_kv_cache_manager` 跟原来一样，为长度为 `seq_len` 的序列分配 `seq_len / block_size(128)` 个块；

而 SWA KV Cache 的 `swa_kv_cache_manager` 则最多分配 `swa_window_size(256) / block_size(128)` = 2 个块，当序列长度增长至 256 以上时则不再分配新块 (或者为了实现方便也可以分配新块并同时释放旧块，但不影响 SWA KV Cache 最多只会同时占用 2 个块的结果)。

当再次出现 `seq_len` = 257 > `swa_window_size` 时，此时会为 MLA KV Cache 分配 3 个块，为 SWA KV Cache 分配 2 个块，总共分配 5 个块。

<div align='center'>
<img width="500" alt="Image" src="https://raw.githubusercontent.com/zhangsicheng5/zhangsicheng5.github.io/master/images/20260911_vllm_kv_cache/3-2-2.png" />
</div>

最后按照这种分配方式我们就可以支持最长 `seq_len` = 25344 的序列，为 MLA KV Cache 分配 198 个块，为 SWA KV Cache 分配 2 个块，总共分配 200 个块，耗尽全部可用的 25600 KiB 显存。

<div align='center'>
<img width="500" alt="Image" src="https://raw.githubusercontent.com/zhangsicheng5/zhangsicheng5.github.io/master/images/20260911_vllm_kv_cache/3-2-3.png" />
</div>

## 3.3 HMA 实际分配流程

上述流程中展示的只是一个简化的思路，实际的模型结构会更复杂，HMA 有更多需要解决的问题，相应的分配流程会更复杂一些。

**KV Cache 分组**

第一个问题是实际模型可能会有多层多个不同种类 KV Cache，而不是像上述例子一共只有 2 层 2 个 KV Cache。对于 HMA 来说，分配过程中也不再感知层这一概念，而是类似 UniformType KV Cache 将所有层的所有 KV Cache 统一考虑。HMA 分配第一步会首先对所有 KV Cache 进行分组，分组的依据是：
- 把同类型的 KV Cache 放到相同 group，不同类的 KV Cache 放到不同 group
- 所有 group 的大小尽可能接近，为此可能会把多个同类 KV Cache 再拆分为多个 group

举一个具体的例子，还是基于上述 MLA + SWA 的结构，但此时模型 `num_layers` = 40，其中 1 层 MLA KV Cache + 3 层 SWA KV Cache 间隔放置。layer 0, 4, 8, ... 为 MLA KV Cache，共 10 个, layer 1, 2, 3, 5, 6, 7, ... 为 SWA KV Cache，共 30 个。那么 HMA 一共会将这 40 个 KV Cache 分为 4 个 group，其中 group_0 包含 10 个 MLA KV Cache，group_1, group_2, group_3 各自包含 10 个 SWA KV Cache。此处引入两个新的概念：
- `group_size`: 横向宽度，每个 group 内包含多少个同类 KV Cache，同一行这些 `group_size` 个同类型的 KV Cache 会各自独占一块显存空间。`group_size` 类似 UniformSpec KV Cache 中的 `num_layers`，同一个 group 中不同的 KV Cache 所占显存空间各自申请、彼此独立。
- `group_num`: 纵向高度，一共有多少个 group，不同 group 同一位置 (同一列) 的这些 `group_num` 个可能不同类型的 KV Cache 会按照 3.2 所述思路共享同一块显存空间并按需取用。

在此处的例子中 `group_size` = 10，表示一共会申请 10 块独立的显存空间；`group_num` = 4，表示每块独立的显存空间会由 4 个不同 KV Cache 共享 (1 MLA + 3 SWA)。

<div align='center'>
<img width="600" alt="Image" src="https://raw.githubusercontent.com/zhangsicheng5/zhangsicheng5.github.io/master/images/20260911_vllm_kv_cache/3-3-1.png" />
</div>

分组完成之后，HMA 会将所有可用显存均匀分为 `group_size` 块：`available_kv_cache_memory_group` = `available_kv_cache_memory` / `group_size`。此分配方式类似 UniformSpec KV Cache 中显存按层均匀分配的流程。

<div align='center'>
<img width="400" alt="Image" src="https://raw.githubusercontent.com/zhangsicheng5/zhangsicheng5.github.io/master/images/20260911_vllm_kv_cache/3-3-2.png" />
</div>

然后按照 3.2 节中的思路，每个 group 可用显存会进一步按照 `page_size` 均匀分为多个大小相同的 block: `num_blocks` = `available_kv_cache_memory_group` / `page_size`。这 `num_blocks` 个块会由不同 group 同一位置 (同一列) 的多个 KV Cache 共享。

<div align='center'>
<img width="500" alt="Image" src="https://raw.githubusercontent.com/zhangsicheng5/zhangsicheng5.github.io/master/images/20260911_vllm_kv_cache/3-3-3.png" />
</div>

最后在调度时，从横向看，**同一行**内的同一个 group 中的 `group_size` 个同类型 KV Cache 会使用同一个 `kv_cache_manager`, **共享同一份调度结果** (类似 UniformSpec，此处用相同颜色表示)，并**存储在彼此独立的显存池中**；从纵向看，**同一列**中不同 group 的 `group_num` 个可能不同类型的 KV Cache 各自有自己的 `kv_cache_manager`, 顺序**独立调度**，所以一共会有 `group_num` 个彼此独立的 `kv_cache_manager` (此处用不同颜色表示)，并**共享显存池**。这里横向/纵向两个方向上的共享与独立是 HMA 的最核心的思路，也是初看比较难理解的地方，想清楚这里的组织方式是看懂实际模型中更复杂的 HMA 排布方式的基础。

<div align='center'>
<img width="600" alt="Image" src="https://raw.githubusercontent.com/zhangsicheng5/zhangsicheng5.github.io/master/images/20260911_vllm_kv_cache/3-3-4.png" />
</div>

**page_size 对齐**

第二个问题是实际模型中不同类型 KV Cache 的 `page_size` 可能是不同的。上述例子中我们先展示了所有 KV Cache `page_size` 都相同的简单情况，这种情况下我们按照这个统一的 `page_size` 将可用显存均匀切分即可。但是当模型不同类型 KV Cache 拥有不同的 `page_size` 时，为了让多个 KV Cache 仍然能共享同一块显存空间，同时尽可能减少显存浪费，这时就还需要进行 `page_size` 对齐的操作。

目前使用比较多的 `page_size` 对齐方式主要有 2 种。第 1 种是调整 `block_size` 以对齐 `page_size`。基础思路很简单：既然 `page_size` = `block_size` * `head_num` * `head_dim`，那么当 `head_num` 或 `head_dim` 不同导致最终 `page_size` 不同时，我们可以通过调整每个 block 内存放 token 数量 `block_size` 来保证最终每个 block 占用显存空间大小 `page_size` 相同。

还是以上述的 `num_layers` = 40，1 mla + 3 swa 间隔模型结构为例，但 swa KV Cache `head_dim` = 256 调整为原来的一半，mla KV Cache `head_dim` = 512 保持不变，`block_size` = 128。此时我们发现 `mla_page_size` = 128 * 512 * 2 = 128 KiB, `swa_page_size` = 128 * 256 * 2 = 64 KiB。如果还是按照 `page_size` = 128 KiB 分配显存，那对 swa KV Cache 来说，分配到的每个 block 最终只能用上一半，另一半的显存就被浪费了。所以为了对齐 `page_size`，我们将 `swa_block_size` 调整为原来的 `mla_page_size` / `swa_page_size` = 2 倍: `swa_block_size` = 128 * 2 = 256。此时两类 KV Cache 的 `page_size` 就再次对齐了：`mla_page_size` = `mla_block_size` * `mla_head_num` * `mla_head_dim` * dtype = 128 * 1 * 512 * 2 = 128 KiB, `swa_page_size` = `swa_block_size` * `swa_head_num` * `swa_head_dim` * dtype = 256 * 1 * 256 * 2 = 128 KiB。

按照上述思路，在 reshape kv_cache_tensor 时，不同的 KV Cache 会按照不同的解读方式来解读同一块显存空间，根据自己的 `block_size` 将 raw_kv_cache_tensor reshape 为不同的形状。对于这同一块 `available_kv_cache_memory_group` = 25600 KiB 显存，在 group0 mla KV Cache 看来，它的形状是 [200, 128, 1, 512]，一共 200 个 block，每个 block 可存储 128 个 token，每个 token 占用 512 * bf16; 而在 group1/2/3 swa KV Cache 看来，它的形状是 [200, 256, 1, 256]，一共 200 个 block，每个 block 可存储 256 个 token，每个 token 占用 256 * bf16。

<div align='center'>
<img width="600" alt="Image" src="https://raw.githubusercontent.com/zhangsicheng5/zhangsicheng5.github.io/master/images/20260911_vllm_kv_cache/3-3-5.png" />
</div>

相应的在调度时由于不同 KV Cache `block_size` 不同，因此会出现对相同序列不同 KV Cache 分配的 block 数量也不同的场景。例如此时对于 `seq_len` = 256 的序列，group0 mla_kv_cache_manager 需要分配 2 个块，但 group1/2/3 swa_kv_cache_manager 各自只需要分配 1 个块即可。

<div align='center'>
<img width="600" alt="Image" src="https://raw.githubusercontent.com/zhangsicheng5/zhangsicheng5.github.io/master/images/20260911_vllm_kv_cache/3-3-6.png" />
</div>

第 2 种 `page_size` 对齐方式是 padding，常用于不同 KV Cache `head_dim` 相差较大不成倍数难以通过调整 `block_size` 来对齐的情况，例如在 KV Cache 量化时存在的一些 scale/offset 这种 dim 非常小的 cache，不过简单起见我们还是以前面的 mla + swa 来举例。这里我们还是让 mla KV Cache 保持不变，`mla_head_num` = 1, `mla_head_dim` = 512;  swa KV Cache 调整为 `swa_head_num` = 1, `swa_head_dim` = 500。这时两个 KV Cache dim 之比为 128 : 125，如果强行调整 `block_size` 的话最终可能会出现一些很奇怪的 `block_size`值，导致后续的 attn 算子性能不佳或者根本不支持。这时我们可以通过直接补 pad，通过少量的显存浪费来简化实现逻辑。即我们还是按照 `head_dim` = 512 来对 swa KV Cache 进行分配，不过这 512 中只有 500 用于实际的数据存储，另外 512 - 500 = 12 被浪费，每个 block 中共有 128 * 12 * 2 = 3072 Bytes 的空间用于 padding 被浪费掉。

需要注意的是，我们的 padding 应该补在每个 block 内部，即

```
raw_kv_cache_tensor = torch.empty([26214400], dtype=torch.int8)
swa_kv_cache_tensor = raw_kv_cache_tensor.view(torch.bfloat16).view([200, 128, 1, 512])[..., :500]
```

而不是补在 block 外，所有 block 的 padding 统一补在整个 raw_kv_cache_tensor 最后，即

```
raw_kv_cache_tensor = torch.empty([26214400], dtype=torch.int8)
swa_kv_cache_tensor = raw_kv_cache_tensor.view(torch.bfloat16)[:200 * 128 * 1 * 500].view([200, 128, 1, 500])
```

参考下图，这是因为如果把所有 block 的 padding 统一补在最后的话，会导致前面的 block 显存占用范围与其他 KV Cache 的显存占用范围发生冲突，例如 `kv_cache_manager` 为 mla KV Cache 分配了 block0，为 swa KV Cache 分配了 block1，但此时 mla KV Cache block0 显存占用范围为 `[0, 131072)`, swa KV Cache block1 显存占用范围为 `[128000, 256000)`, mla block0 最后面与 swa block1 最前面的 3072 Bytes 是重叠的，导致数据相互覆盖，俗称踩内存。只有把 padding 补在每个 block 内部，才能保证所有 KV Cache 的 block 占用显存范围都能对齐，只要 block_id 不同，占用的显存范围也一定不同。

<div align='center'>
<img width="600" alt="Image" src="https://raw.githubusercontent.com/zhangsicheng5/zhangsicheng5.github.io/master/images/20260911_vllm_kv_cache/3-3-7.png" />
</div>

调整 `block_size` 和补 padding 这两种方式是可以叠加使用的，例如 `block_size` = 128, `mla_head_dim` = 512, `swa_head_dim` = 120，我们可以将 `swa_block_size` *= 4 扩展到 512，然后再补充 128 * 512 * 2 - 512 * 120 * 2 = 8192 Bytes 的 padding，最终将 `page_size` 对齐到 128 KiB。

**最终分配结果**

按照上述分配思路，最后 HMA KV Cache 的分配结果通常会由两部分组成：1 是一组物理 kv cache `raw_kv_cache_tensor`，它们实际占用显存空间，负责底层的数据存储; 2 是每层各自拥有自己的逻辑 kv cache `kv_cache_tensor`，它们不占用空间，只是前面 `raw_kv_cache_tensor` 的 view，根据 HMA 的分配规则可能多个 `kv_cache_tensor` 会共享同一个 `raw_kv_cache_tensor`，并按照自己的 `block_size`, `head_dim` 等参数进行切片, reshape, 以不同的方式解读同一块显存空间。

```
raw_kv_cache_tensors = {
    raw_kv_cache_tensor_0: torch.Tensor, # int8, [num_blocks * page_size * dtype_size]
    raw_kv_cache_tensor_1: torch.Tensor,
    raw_kv_cache_tensor_2: torch.Tensor,
    ...
}

kv_caches = {
    'layers.0.attn.mla_kv_cache': raw_kv_cache_tensor_0.view(
        torch.bfloat16).view([num_blocks, mla_head_num, mla_head_dim]),
    'layers.1.attn.swa_kv_cache': raw_kv_cache_tensor_0.view(
        torch.bfloat16).view([num_blocks, swa_head_num, swa_head_dim]),
    'layers.2.attn.swa_kv_cache': raw_kv_cache_tensor_0.view(
        torch.bfloat16).view([num_blocks, swa_head_num, swa_head_dim]),
    'layers.3.attn.swa_kv_cache': raw_kv_cache_tensor_0.view(
        torch.bfloat16).view([num_blocks, swa_head_num, swa_head_dim]),
    'layers.4.attn.mla_kv_cache': raw_kv_cache_tensor_1.view(...),
    'layers.5.attn.swa_kv_cache': raw_kv_cache_tensor_1.view(...),
    'layers.6.attn.swa_kv_cache': raw_kv_cache_tensor_1.view(...),
    'layers.7.attn.swa_kv_cache': raw_kv_cache_tensor_1.view(...),
    ...
}
```

最终在实际使用时，模型每层每个 KV Cache 只会与自己对应的逻辑 `kv_cache_tensor` 绑定，而不会感知到实际的物理 `raw_kv_cache_tensor`。在每个逻辑 KV Cache 看来，自己都独占这一块显存空间。而实际共享同一块显存空间的多个 KV Cache 的分配过程则完全交由调度侧它们各自的 `kv_cache_manager` 管理，以此确保它们的 block 分配不会冲突。

---------------------------------------------------------------

# 4: DeepSeek-V4 - UniformType & HMA 的结合

理解了 HMA KV Cache 的设计思路后，我们终于可以开始分析 DeepSeek-V4 的 KV Cache 组织方式了。V4 Flash 和 Pro 整体思路基本一样，区别只是模型层数略有差别。至于最新的 DeepSeek-V4.1-Flash，其创新则更多在 KV / Indexer Cache 的共享复用上，基础的 KV Cache 组织方式没有太大变动，因此这里我们就以经典的 [DeepSeek-V4-Pro](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro) 来举例。vllm(-ascend) 上的 DeepSeek-V4 KV Cache 结构经历了几次较大重构，其整体模型结构及前向流程这里也就不再赘述，若有兴趣可以参考 [vllm 官方 blog](https://vllm.ai/blog/2026-04-24-deepseek-v4) 以及 [一篇 vllm-ascend dskv4 0day 适配参与同事留下的 blog](https://mengqingcao.github.io/posts/deepseek-v4-kvcache-management/) 等相关材料，若需要进行相关代码开发建议直接阅读最新 vllm & vllm-ascend 源码。这里就只以社区 blog 为例分析一下基于 HMA 的 DeepSeek-V4 KV Cache 管理方式这个经典案例，理解一下现在这个 UniformType & HMA 结合的设计思路。

首先还是简单说一下 DeepSeek-V4 需要的几个核心 KV Cache 类型：
- Compressed kv cache: 包含 C4 Attention Cache (C4A), C4 Indexer K Cache (C4I), C128 Attention Cache (C128)。此处存储的都是压缩过的 MLA KV Cache，C4 层每 4 个 token 压成 1 个，C128 层每 128 个 token 压成 1 个。这三个 KV Cache 所占空间都是随序列长度线性增长的。
- Sliding window cache: 即第 3 节用于举例的 SWA KV Cache，不论序列长度多长，SWA Cache 中始终只保留最新的 128 个 token，所占空间与序列长度无关。
- Compressor State: 包含 C128 compressor state, C4 compressor state, C4 Indexer compressor state, 此处的 state 主要用于存储还没有填满压缩比 (4/128) 还无法压缩的 token，与 SWA 类似，state 所需空间大小也是固定、与序列长度无关的。

DeepSeek-V4-Pro 共 61 层，其中 30 层为 C4, 31 层为 C128。每个 C4 层所需 KV Cache 包括：SWA + C4A Cache + C4I Cache + C4A State + C4I State，共 5 个; 每个 C128 层所需 KV Cache 包括：SWA + C128 Cache + C128 State，共 3 个。

参考 [vllm dskv4 官方 blog](https://vllm.ai/blog/2026-04-24-deepseek-v4#keeping-the-kv-cache-memory-packed) 说明，在现有 HMA KV Cache 基础上，DeepSeek-V4 KV Cache 结构还有以下几点特殊的适配：

(1) 统一 (逻辑) block_size

这个问题的来源是 dskv4 新增的 Compressed KV Cache 这一类型，多个原始的输入 token 会根据各层不同的压缩率 (C4/C128) 进行压缩，在存储 KV Cache 时存储的是压缩后的 compressed entries。所以如果我们对齐的是 compressed entries 数量，即一个 block 内统一存储 block_size 个压缩过的 entry，那么就会造成压缩前的逻辑 block_size 不同：C4 层需要 block_size = 4 * 128 = 512 以填满 128 个 compressed entries, 而 C128 层需要 block_size = 128 * 128 = 16384 以填满 128 个 compressed entries。这样会造成 KV Cache block 分配时流程较为复杂。

因此这里 vllm 选择的思路是对齐逻辑 block_size，而保留压缩率不同。具体来说，现在 `page_size` 计算公式不再是原来的

`page_size` = `block_size` * `head_num` * `head_dim`

而是在此基础上再扩展了对不同压缩率的支持:

`page_size` = `block_size` * `head_num` * `head_dim` / `tokens_per_state`

这里的 state 表示压缩后的 compressed entry, tokens 表示原始的输入 token，`tokens_per_state` > 1 表示将多个原始 token 压缩存储 (例如 dskv4 的 4/128)，而 `tokens_per_state` < 1 则表示对一个原始 token 需要存储多个 state。这里的 `tokens_per_state` 基本可以理解为原 blog 中 `compress_ratio` 的倒数。具体对应到代码此处一直在频繁重构，因此建议理解原理即可，实际代码以你的代码版本为准。

因此最后对 C4/C128 层来说，它们的 `block_size` 一致，attn 头数/dim 也一致，但是因为 C128 层压缩更狠，所以最后 C128 `page_size` 会是 C4 `page_size` 的 1/32 (起到的效果类似于在不考虑压缩的情况下把 `head_dim` 变为了原来的 1/32)。

(2) Compressor State 管理

这个问题的来源是 dskv4 新增 Compressed KV Cache 之后需要额外存储的 Compressor State，存储尚未填满压缩长度 (4/128) 的那些临时 token。其中 C4 层需要 8 * token, C128 层需要 128 * token 大小的固定空间，与序列长度无关。

如官方 blog 所说，这里其实有一个相当简明的实现方式：既然此处 Compressor State 占用空间与序列长度无关，每条请求只需要固定大小的空间，那我们完全可以将它独立于原来的 KV Cache 机制单独管理，每条请求需要空间为

`state_size_bytes_per_req` = `state_token_num (8/128)` * `size_bytes_per_token`

再乘以最大并发数即可得到需要为 Compressor State 预留的总空间大小

`state_size_bytes` = `state_size_bytes_per_req` * `max_num_seqs`

最后将该大小从原始的 `available_kv_cache_memory` 中减去即可。State 占用空间跟模型权重类似，初始化时即分配好，所需空间排除出 KV Cache 可用显存范围。这其实也是我们在 vllm-ascend 进行 DeepSeek-V4 模型 0day 适配时的初版方案，也是我们现在看到的 DeepSeek 自家为 DeepSeek-V4.1-Flash 定制的 [DeepInfer](https://github.com/deepseek-ai/deepinfer) 中的实现方案。

不过这种做法也会有一些问题。如原始 blog 所说，将 Compressor State 排除出 KV Cache 管理机制外后会导致 prefix-cache, pd 分离等特性都需要进行较大的修改。另外，这样也会使得在系统实际并发 < `max_num_seqs` 时造成显存浪费，因此用户需要额外感知到系统的负载情况以配置合理的 `max_num_seqs` 值。因此 vllm 最后选择了在 SWA Cache 的基础上扩展对 Compressor State 的支持，将 Compressor State 也纳入到统一的 KV Cache 管理框架内。

(3) Multiple page_size (UniformType & HMA 的结合)

按照 [#3](#3-hma--hybrid-kv-cache---非线性增长-kv-cache) 部分介绍的 HMA 管理思路，对于上述 DeepSeek-V4 所需的 C4 层 5 个 + C128 层 3 个共 8 个 KV Cache，我们应该将它们分为 8 个 kv cache group，所有 group 通过调整自己的 `block_size` 对齐最终的 `page_size`，然后从 1 个统一的显存池 (raw_kv_cache_tensor) 中按需分配 block。但如果完全将该思路套用到 DeepSeek-V4-Pro 上会出现一个问题：根据 (1) 统一 block_size 部分所述，C128 层压缩率是 C4 层的 32 倍，相应的最后 C128 `page_size` 是 C4 `page_size` 的 1/32。如果我们按这个标准强行调整 `block_size` 来对齐 `page_size`，那一定会导致 C128 `block_size` 需要是 C4 `block_size` 的 32 倍，这两个 `block_size` 总会是类似 128:4096 or 4:128 这样奇怪的配比，要么一个太大，要么另一个太小，最终导致算子性能不佳或根本难以支持。

因此 vllm 最终选择了以 UniformType 的思路在 HMA 基础上进行扩展。跟从 UniformSpec KV Cache 扩展到 UniformType KV Cache 的思路类似：现在 HMA 的同一个 group 内不再要求必须是完全相同的 KV Cache (UniformSpec)，而可以是多个同类型但参数不同的 KV Cache (UniformType)。这里 vllm 会将 C4A Cache, C4I Cache, C128 Cache 这三个线性增长的 KV Cache 都放到 group1 中，它们占用的空间彼此独立互不影响。

<div align='center'>
<img width="600" alt="Image" src="https://raw.githubusercontent.com/zhangsicheng5/zhangsicheng5.github.io/master/images/20260911_vllm_kv_cache/4-1.png" />
</div>

然后其他的 SWA, C4/C128 State 等则还是按照经典 HMA 的方式放到 group2-5 中，与 C4A Cache 共享存储空间。比较特殊的是 C4I Compressor State，它与 C4A Compressor State 位于同一个 group，目的是为了与同一列上的 C4I Cache 共享存储空间。

<div align='center'>
<img width="600" alt="Image" src="https://raw.githubusercontent.com/zhangsicheng5/zhangsicheng5.github.io/master/images/20260911_vllm_kv_cache/4-2.png" />
</div>

最后在层这一维度上，与原始的 HMA 一样，这里会拆散原来层的概念，按 2 层 1 * C4 + 1 * C128 一组组织为一个 layer slot，模型 61 层对应 30 个完整的 slot + 最后一个只包含 1 * C128 的不完整的 slot。

<div align='center'>
<img width="600" alt="Image" src="https://raw.githubusercontent.com/zhangsicheng5/zhangsicheng5.github.io/master/images/20260911_vllm_kv_cache/4-3.png" />
</div>

这时再来看上面这张 DeepSeek-V4-Pro KV Cache 排布图时，我们就能理解其对应的组织方式了：
- 横向看，同一行同一个 group 内的不同 KV Cache 各自拥有独立的显存空间，并共享同一个 single_type_kv_cache_manager, 共用同一份调度结果中的 block_id
- 纵向看，同一列不同 group 相同位置上的 KV Cache 共享显存空间，各自拥有自己的 single_type_kv_cache_manager, 各自按需在同一个显存池中获取自己需要的 block_id

最终 DeepSeek-V4-Pro 61 层 共 30 * 5 (C4 层) + 31 * 3 (C128 层) = 243 个逻辑 kv_cache_tensor，实际上一共需要分配 30 * 3 (30 个完整 layer slot) + 2 (最后一个不完整 slot)  = 92 个独立 raw_kv_cache_tensor。这 243 个逻辑 kv_cache_tensor 按上述方式分为 5 组，部分彼此共享、部分彼此独立地使用这 92 块独立的显存空间，并从对应的 5 个 single_type_kv_cache_manager 中获取到各自的 block 分配结果。通常情况下，一条请求中主要是由包含了线性增长的 C4A/C4I/C128 Cache 的 group1 占用绝大部分 block，其余包含 SWA, Compressor State 的 group2 - group5 只会按需占用固定数量的 block (1-2个，取决于 block_size)。

<div align='center'>
<img width="600" alt="Image" src="https://raw.githubusercontent.com/zhangsicheng5/zhangsicheng5.github.io/master/images/20260911_vllm_kv_cache/4-4.png" />
</div>

最后，这里 UniformType + HMA 部分共享部分独立的排布方式并非是唯一的，这里展示的只是多种可行的排布方式中由于 padding 导致显存浪费最少的一种。我们完全可以将 C4I Compressor State 从 group5 中抽出去单独再开一个 group6，或是把 2 个 SWA Cache 放到同一个 group 内分别与 C4A Cache, C4I Cache 共享，不过这样都会导致更多的 padding、更多的显存浪费。这里具体的推导就不再展开，若有兴趣可以自行分析。

注：在 2026 年中 vLLM 的一系列 kv cache 重构后 (参考 [RFC #42082](https://github.com/vllm-project/vllm/issues/42082) 及相关 PR)，目前 vLLM 对于 DeepSeek-V4 似乎已经不再支持上述的经典 HMA 排布，更换为仅支持 block-outermost 的 packed kv cache。因此本节内容仅供参考，新的 packed kv cache 内容请听下节分解。

# 5: Packed KV Cache - 为优化通信而设计的 Block-outermost 组织方式

如前所述，通过现有的这一套 UniformType KV Cache + HMA KV Cache 组合拳，不论模型 KV Cache 结构如何变化、增长趋势是否线性，我们都能为所有现有模型以及大部分我们能想到的未来的模型结构提供通用的、灵活的、低浪费的 KV Cache 分配，满足实际推理系统中的需求。因此这一节所述 Packed KV Cache (基于笔者当前的理解) 主要是为了性能/框架优化而非功能支持。

提出 Packed KV Cache 的一个主要目的是为了优化例如 PD 分离等场景下 KV Cache 传输时的 KV 碎片化问题。如上一节所述，DeepSeek-V4-Pro 的 61 层 243 个逻辑 kv cache 最终会被存储在 92 块独立的显存空间中，因此当我们需要传输 1 个逻辑 block 时，底层需要进行至多 92 次离散传输，传输次数多而单次传输量少，导致传输带宽利用率低下，这对于 KV Cache 传输无疑是很不友善的。

因此 Packed KV Cache 应运而生。前面提到的 UniformSpec, UniformType, HMA 都是 Layer-outermost layout：layer 在外而 block 在内，UniformSpec 显式地将可用显存分给不同层，UniformType/HMA 也只是用层内的不同 kv cache 来替代了层的概念，但最终的分配方式都是 每一层(或每一个 kv cache) 拥有一片连续显存，不同 kv cache 之间彼此独立互不干扰。同一个 kv cache 内的所有块是连续的，但同一个 block_id 在不同 kv cache 中是非连续的。

与之相对的就是新的 Packed KV Cache，现在在框架中它也有另一个名字叫做 Block-outermost layout，即 block 在外而 layer 在内：一个 block 内存储模型所有层所有 kv cache 所需的 `block_size` 个 token。

这里我们还是接着官方 blog 的思路以 DeepSeek-V4-Pro 来举例。下图左侧是我们上一节提到的旧版 HMA 组织方式，共申请 92 个独立的 `raw_kv_cache_tensor`。下图右侧则是新的 Packed KV Cache：group 分组方式没有变，但是在同一个 group 内的所有 kv cache 存储紧密排列，中间不含 padding。同一个 group 内所有 kv cache 存储 1 个 block 共 `block_size` 个 token 所需的显存大小为 `bytes_per_block`，它与 UniformType KV Cache page_size 基本是同一个概念。不同 group 的 `bytes_per_block` 可能不同，框架侧会取所有 group 的最大值作为最终的 `bytes_per_block`，较小的 group 会在有效数据之后统一补 pad 对齐到最大的 `bytes_per_block`。

<div align='center'>
<img width="600" alt="Image" src="https://raw.githubusercontent.com/zhangsicheng5/zhangsicheng5.github.io/master/images/20260911_vllm_kv_cache/5-1.png" />
</div>

基于现在版本的代码，block-outermost 的布局规则简单来说大概是 [1] 同一个 group 内 `block_size` 必须相同，不同 group 间 `block_size` 可以不同，即跟上一节一样的组内 UniformType 组间 HMA；[2] 在满足前一条约束的前提下调整分组方式使得所有 group 为了对齐 `bytes_per_block` 导致的 padding 之和最少。决定好分组方式并计算出最终的 `bytes_per_block` 后，框架会用所有可用 kv cache 显存**只申请 1 块原始 kv cache tensor**，并将这块原始的显存空间按照 `bytes_per_block` 均匀切块，最终可用块数 `num_blocks` = `available_kv_cache_memory` / `bytes_per_block`。

<div align='center'>
<img width="500" alt="Image" src="https://raw.githubusercontent.com/zhangsicheng5/zhangsicheng5.github.io/master/images/20260911_vllm_kv_cache/5-2.png" />
</div>

模型每一层每一个逻辑 kv cache 都是这个原始 raw kv cache tensor 的切片。例如对于 group1 中的 layer.0.C4A_Cache，它看到自己的 kv_cache_tensor 是这一块：

<div align='center'>
<img width="300" alt="Image" src="https://raw.githubusercontent.com/zhangsicheng5/zhangsicheng5.github.io/master/images/20260911_vllm_kv_cache/5-3.png" />
</div>

而对于 group5 中的 layer.1.C4I_State，它看到自己的 kv_cache_tensor 是这一块：

<div align='center'>
<img width="300" alt="Image" src="https://raw.githubusercontent.com/zhangsicheng5/zhangsicheng5.github.io/master/images/20260911_vllm_kv_cache/5-4.png" />
</div>

在调度时，块分配逻辑与原始 HMA 基本相同：同一行中相同 group 内的所有 kv cache 共用同一个 kv_cache_manager 及调度结果，而不同的 group 之间各自拥有独立的 kv_cache_manager 按需使用不同的 block_id。

<div align='center'>
<img width="450" alt="Image" src="https://raw.githubusercontent.com/zhangsicheng5/zhangsicheng5.github.io/master/images/20260911_vllm_kv_cache/5-5.png" />
</div>

最终的效果对比：旧版的 Layer-outermost layout 存储格式为 LB...，在下图中类似矩阵的列优先存储，在同一个 layer(cache) 内所有 block 连续，但同一个 block_id 中所有 layer(cache) 非连续；新版的 Block-outermost layout 存储格式为 BL...，在下图中类似矩阵的行优先存储，在同一个 layer(cache) 内所有 block 非连续，但同一个 block_id 中所有 layer(cache) 连续。两者刚好相反。

<div align='center'>
<img width="600" alt="Image" src="https://raw.githubusercontent.com/zhangsicheng5/zhangsicheng5.github.io/master/images/20260911_vllm_kv_cache/5-6.png" />
</div>

使用 Block-outermost layout 得到的好处是：在 PD 分离等 KV Cache 传输场景，当我们需要传输 1 个逻辑块时，不论对于哪一个 group，我们都只需要传输 1 块连续显存。根据 [PR #44577](https://github.com/vllm-project/vllm/pull/44577) 中给出的数字，传输次数从 92 次降低到 1 次，单次传输数据量从 ~16 KB 降低到 ~1.48 MB。

# 6: FlashOffloading - Layerwise KV Cache Offload for Prefill - 层间复用 KV Cache

【施工中】

# 7: FlashOffloading - Sparse KV Cache Offload for Decode - 基于 Uniform Type 的扩展

【施工中】

# 8: HiSparse - 上游社区的 Decode KV Offload - 基于 HMA 的扩展

【施工中】
