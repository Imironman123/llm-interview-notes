# D 2026 大模型 / AI Agent 面试题库 · 254 题全景速答

> 整理日期：2026-12-03　｜　题量：254 道　｜　板块：8 个　｜　保留原始公司标签
>
> 用法：先看题干的「速记卡」自测，再读「速答」核对，卡住的记题号；需要展开的点「深入」跳转专题文档。手撕题集中在第八板块。

> **速记卡**：每题开头附「锚点 → 15 秒口述 → 易错」；先自己说，再看原文。

## 这份文档是什么

这是一份**题库视图**，不是又一本教科书。仓库里 01–16 号专题和 C 的 141 题已经把各方向讲深了，本文把散落在真实面经里的 254 道题按**面试问法原样**收拢，一题一段速答，再链回对应专题：

- **题单视图**：八个板块连续编号 Q1–Q254，保留字节 / 腾讯 / 阿里 / 美团 / 快手 / 京东 / 小红书 / 蚂蚁 / 百度 / 滴滴 / 携程 / 蔚来 / Shopee / 钉钉 / B站 / 抖音 / 通义 / 腾讯广告 / 唯品会等标签。
- **速答视图**：每题先给 2–5 句能直接开口的结论；高频题补「要点」与「追问」。
- **索引视图**：看到「深入 → [文档](...)」就直接跳转，避免同一道题在仓库里出现两份不一致的答案。

## 板块与题量

| 板块 | 题量 | 题号 |
|---|---:|---|
| 一、Transformer 与模型结构基础 | 24 | Q1–Q24 |
| 二、预训练、分布式训练与推理优化 | 22 | Q25–Q46 |
| 三、微调与对齐：SFT / LoRA / RLHF / PPO / DPO / GRPO | 26 | Q47–Q72 |
| 四、RAG 检索增强生成 | 35 | Q73–Q107 |
| 五、AI Agent：架构、工具调用、记忆与多智能体 | 100 | Q108–Q207 |
| 六、大模型应用工程：框架、Prompt、Token 与服务化 | 26 | Q208–Q233 |
| 七、多模态、具身智能与垂类大模型 | 13 | Q234–Q246 |
| 八、高频手撕算法题 | 8 | Q247–Q254 |
| **合计** | **254** | |

## 怎么用

1. **第一遍先看速记卡自测**：合上原文，用 15 秒口述；卡住再看锚点和易错，仍说不出来就记题号，第二天重刷。
2. **第二遍按公司刷**：把目标公司标签的题集中过一遍，同一道题在不同公司的追问角度往往不同。
3. **第三遍按板块深挖**：点「深入」进入专题文档，把公式、代码、失败案例补齐。
4. **手撕单独练**：Q247–Q254 覆盖 MHA / MoE / ReAct / 上下文压缩 / 链表 / 树 / Top-K / 正则，全部给出可运行代码或伪代码。

## 来源与参考

- 题目主体整理自**面灵 AI 笔试助手**的 2026 大模型 / AI Agent 题库（用户提供），并按知识体系重新排序、去重、补答。
- 交叉参考本仓库 01–16 号专题与 C 的 141 题，以及 `liyupi/mianshiya`、`wdndev/llm_interview_note`、`WeThinkIn/AIGC-Interview-Book`、`jingtian11/EasyOffer` 等公开面经仓库。
- 技术结论参考原始论文与官方文档：Attention Is All You Need、RoPE、GQA、MLA（DeepSeek-V2）、FlashAttention、PagedAttention / vLLM、LoRA / QLoRA、InstructGPT / PPO、DPO、DeepSeekMath / GRPO、DAPO、RAGAS、MCP 规范、A2A 协议、Anthropic *Building Effective Agents*、OpenAI Agents 指南、CLIP、RT-2 / OpenVLA 等。
- 面经的流程、轮次、题目细节来自公开经验分享，实际面试会有差异；工程数字为典型量级，用于理解权衡。

---

# 一、Transformer 与模型结构基础

这一板块是“地基题”：面试官通常不满足于背结构，而是顺着一个点往下追三层——比如从 RoPE 追到长上下文外推，从 GQA 追到 KV Cache 显存账。答的时候先给结论，再给公式或量级，最后补一句“我们项目里怎么选”。

## Q1 Transformer 整体架构原理？（自注意力 / 多头 / FFN / 残差 / 位置编码 一套讲清） （通用 · 必问）

> [!NOTE]
> **速记卡**
> - **锚点**：自注意力路由 → FFN 变换 → 残差保梯度 → RoPE 注位置
> - **15 秒**：生成模型本质是 Decoder 堆叠：自注意力路由信息，FFN 存知识做变换，残差加 Norm 保深训，RoPE 注位置，训练预测下个 token，推理复用 KV Cache。原版还有 Encoder 和 cross-attention，生成任务基本去掉了。
> - **易错**：别把原版 Encoder–Decoder 混成 Decoder-only；原版有编码器和交叉注意力，生成模型基本去掉了，知识存在 FFN 不是注意力。

**速答**：原版 Transformer 是 Encoder–Decoder：Encoder 做双向自注意力，Decoder 做 causal 自注意力 + 对 Encoder 的 cross-attention。现代生成式大模型基本只用 Decoder 堆叠：`Embedding → N × [RMSNorm → 因果自注意力（GQA）→ 残差 → RMSNorm → FFN（SwiGLU）→ 残差] → Final Norm → LM Head`。四个关键件：自注意力负责 token 间信息路由，FFN 负责逐 token 的非线性变换与知识存储，残差 + Norm 保证深层可训练，位置编码（现在主流是 RoPE）把顺序信息注入注意力。

**要点**：
- 自注意力：每个 token 生成 Q/K/V，用 $QK^\top/\sqrt{d_k}$ 算相关性，softmax 后加权聚合 V；因果掩码保证只能看左边。
- 多头：把 $d$ 维切成 $h$ 个头并行做注意力，再 concat 过 $W_O$，让不同头学不同子空间（句法、指代、位置等）。
- FFN：两层线性 + 激活，通常先升维到 $4d$ 再降回；现代用 SwiGLU 门控，参数量约 $3d\cdot d_{ff}$。
- 残差： $x + F(x)$，给梯度一条恒等通路；Pre-Norm 把 Norm 放在子层入口，训练更稳。
- 位置编码：RoPE 通过旋转 Q/K 注入相对位置，支持外推与长上下文扩展。
- 训练目标：next-token prediction，交叉熵；推理时 KV Cache 复用历史 K/V。

**追问**：为什么现代大模型都去掉了 cross-attention？—— 生成任务里 Encoder 和 Decoder 的输入可以是同一段文本，用 causal mask 统一建模更简单，参数效率也更高；跨模态场景才需要 cross-attention（如 VLM 里图像特征作为 K/V）。

**深入**：[01 八股上 · Transformer 架构细节](01_大模型八股面试题_上_基础与架构.md)、[A 第 2–3 章](A_Transformer_CNN_RNN_192真题分类解答.md)

## Q2 Attention 的本质是什么？能否从数学角度解释？（QKV、缩放点积、softmax） （通用 · 必问）

> [!NOTE]
> **速记卡**
> - **锚点**：Query 查 → Key 比对 → softmax 归一 → 对 Value 加权
> - **15 秒**：注意力就是软检索：Q 和 K 点积算相关性，softmax 归一成权重对 V 加权求和。除 √dk 让点积方差回到 1 附近，避免 softmax 饱和、梯度消失；因果掩码把未来置负无穷。权重由输入动态算，这是它和全连接的区别。
> - **易错**：追问多是为什么除 √dk，答方差缩放避免 softmax 饱和，别说成做归一化。

**速答**：注意力的本质是**可学习的软检索**：Query 是当前 token 发出的“查询”，Key 是每个历史 token 的“索引”，二者点积得到相关性分数，softmax 归一化成权重，再对 Value 做加权求和。公式是 $\mathrm{softmax}(QK^\top/\sqrt{d_k})V$。除以 $\sqrt{d_k}$ 是为了让点积方差保持在 1 附近，避免 softmax 进入饱和区、梯度消失。

**要点**：
- Q/K/V 都来自同一个输入的不同线性投影；Q 与 K 决定“看谁”，V 决定“取什么信息”。
- 点积衡量方向相似度； $\sqrt{d_k}$ 缩放使 $q\cdot k$ 的方差约为 $d_k$，除以 $\sqrt{d_k}$ 后方差归一到 1。
- softmax 按行归一化，每个 query 对所有 key 的权重和为 1；因果掩码把未来位置置为 $-\infty$。
- 多头把表示空间分成多个子空间，等价于多组不同的“检索头”。
- 从核方法看，注意力是对 $\mathrm{softmax}(q^\top k)$ 这个核的加权平均；线性注意力就是换一个可分解的核。

**追问**：Attention 和全连接层有什么区别？—— 全连接的权重是固定的，注意力权重由输入动态计算；因此注意力能处理变长序列并做内容寻址。

**深入**：[A 第 3 章 · 自注意力与多头注意力](A_Transformer_CNN_RNN_192真题分类解答.md)

## Q3 多头注意力（MHA）用 PyTorch 手撕，要能扩展成 cross-attention。（字节 · 高频手撕）

> [!NOTE]
> **速记卡**
> - **锚点**：线性投影拆头 → 缩放点积 → 掩码加 softmax → 合并头再投影
> - **15 秒**：Q、K、V 线性投影后拆多头，算 QKᵀ 除以 √d_head，加因果掩码后 softmax，乘 V、合并头、过输出投影，时间空间都 O(L²d)。Q 来自解码端、KV 来自编码端就是 cross-attention；改成 GQA 只需 KV 投影维度改成 n_kv_heads 再复制。
> - **易错**：边界：d_model 要整除头数、reshape 后 contiguous、掩码用负无穷；改 cross-attention 时 Q 来自解码端、K、V 来自编码端。

**速答**：核心是四步：线性投影拆头 → 缩放点积 → 掩码 + softmax → 合并头再投影。写成通用形式时，把 `q` 来自解码端、`k/v` 来自编码端，就是 cross-attention；自注意力只是三者同源。下面这份实现同时覆盖 self / cross、causal mask 和 head 维重排，面试可以直接默写。

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model, self.n_heads = d_model, n_heads
        self.d_head = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = dropout

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        # (B, L, D) -> (B, H, L, Dh)
        b, l, _ = x.shape
        return x.view(b, l, self.n_heads, self.d_head).transpose(1, 2)

    def forward(self, q, k=None, v=None, attn_mask=None, is_causal=False):
        k = q if k is None else k
        v = k if v is None else v
        q, k, v = self._split(self.q_proj(q)), self._split(self.k_proj(k)), self._split(self.v_proj(v))

        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_head)  # (B,H,Lq,Lk)

        if is_causal:
            lq, lk = scores.size(-2), scores.size(-1)
            causal = torch.ones(lq, lk, dtype=torch.bool, device=scores.device).tril()
            scores = scores.masked_fill(~causal, float("-inf"))
        if attn_mask is not None:
            # attn_mask: (Lq, Lk) 或 (B,1,Lq,Lk)，True 表示可 attend
            scores = scores.masked_fill(~attn_mask.bool(), float("-inf"))

        attn = F.softmax(scores, dim=-1)
        attn = F.dropout(attn, p=self.dropout, training=self.training)
        out = attn @ v                                     # (B,H,Lq,Dh)
        out = out.transpose(1, 2).contiguous().view(q.size(0), -1, self.d_model)
        return self.out_proj(out)

if __name__ == "__main__":
    torch.manual_seed(0)
    mha = MultiHeadAttention(64, 8)
    x = torch.randn(2, 10, 64)
    print("self :", mha(x, is_causal=True).shape)          # (2, 10, 64)
    enc = torch.randn(2, 12, 64)
    print("cross:", mha(x, enc, enc).shape)                # (2, 10, 64)
```

**追问**：GQA 怎么改？—— 把 `k_proj/v_proj` 的输出维度从 `d_model` 改成 `n_kv_heads * d_head`，算分前把 K/V 按组 `repeat_interleave` 到 `n_heads` 组；KV Cache 只存 `n_kv_heads` 份。

**深入**：[A 第 3 章手撕](A_Transformer_CNN_RNN_192真题分类解答.md)、[code/](code/)

## Q4 Self-Attention 的复杂度问题，研究者提出了哪些降低复杂度的注意力变体？（MQA / GQA / 稀疏 / 线性注意力） （通用 · 架构演进）

> [!NOTE]
> **速记卡**
> - **锚点**：n² 瓶颈 → 减 KV 头省缓存 → 稀疏切窗口 → 核分解线性化
> - **15 秒**：标准注意力是 O(n²d) 时间和 O(n²) 显存，瓶颈在长序列。减 KV 头的 MQA、GQA、MLA 省缓存和带宽、不改 n²；稀疏注意力把窗口压到 n·w；线性注意力核分解先算 KᵀV 降到 O(n)。工业界主流是 GQA 加 FlashAttention。
> - **易错**：FlashAttention 不降复杂度，仍算 n² 个分数，只是不物化矩阵。

**速答**：标准自注意力是 $O(n^2 d)$ 时间和 $O(n^2)$ 显存，瓶颈在长序列。降复杂度有四条路线：**减 KV 头**（MQA/GQA/MLA，降的是 KV Cache 与带宽，不改变 $n^2$ 计算）、**稀疏化**（滑窗、块稀疏、BigBird/Longformer，把 $n^2$ 降到 $n\cdot w$）、**低秩/核方法**（Linformer、Performer、Linear Transformer，把 softmax 核分解成 $\phi(q)^\top\phi(k)$，用结合律先算 $K^\top V$，降到 $O(n)$）、**状态空间模型**（Mamba，用递推状态替代全历史注意力， $O(n)$）。工业界最常见的是 GQA + FlashAttention 的组合：前者省显存带宽，后者省 HBM 读写。

**要点**：
- MQA：所有 Q 头共享 1 组 K/V，KV Cache 缩到 $1/h$，质量略降。
- GQA：分成 $G$ 组，每组共享 K/V， $G$ 取 8 左右，质量接近 MHA。
- MLA：把 K/V 联合压缩到低维 latent，缓存 latent + 少量 RoPE 分量，压缩率更高。
- 稀疏注意力：局部窗口 + 全局 token，适合长文档；实现和 kernel 支持是难点。
- 线性注意力：用特征映射替代 softmax，可并行扫描；长序列高效，但短序列和检索精度常不如 softmax。
- FlashAttention：不改变数学结果，通过分块和在线 softmax 避免物化 $n^2$ 矩阵，属于 IO 优化而非复杂度优化。

**追问**：为什么工业界不直接上线性注意力？—— 训练稳定性、长上下文召回、生态 kernel 支持都还在追赶；目前主流仍是“GQA + FlashAttention + 长上下文外推”的组合。

**深入**：[01 第三章 · 注意力变体](01_大模型八股面试题_上_基础与架构.md)、[03 第二章 · KV Cache 优化](03_大模型推理优化与部署_面试专题.md)

## Q5 GQA（分组查询注意力）机制是什么，解决什么问题？（通用 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：H 个 Q 头分 G 组 → 组内共享 KV → 缓存降到 G/H → decode 提速
> - **15 秒**：GQA 把 H 个 Q 头分 G 组，组内共享一对 K/V，介于 MHA 和 MQA 之间。KV Cache 和 KV 投影降到 G/H，decode 是 memory-bound，读得少就快，质量只比 MHA 掉一点。分组太小质量明显降，计算仍 O(n²)。
> - **易错**：GQA 是共享头，MLA 是低秩压缩，压缩率更高但实现更难，别混。

**速答**：GQA 把 $H$ 个 Query 头分成 $G$ 组，每组共享一对 K/V 头。它介于 MHA（ $G=H$）和 MQA（ $G=1$）之间：KV Cache 和 KV 投影的计算量降到 $G/H$，同时保留多组 K/V 的表达能力，质量通常只比 MHA 掉一点点。Llama 2 70B、Llama 3、Qwen2/3、Mistral 都采用 GQA，32 个 Q 头配 8 个 KV 头是常见配置。

**要点**：
- 显存：每 token 每层 KV 字节数从 $2H d_h b$ 降到 $2G d_h b$， $b$ 为字节数。
- 带宽：decode 阶段是 memory-bound，KV 读取量直接决定 TPOT。
- 训练：K/V 投影参数量减少，但注意力计算仍是 $O(n^2)$。
- 选型： $G$ 太小（如 MQA）质量下降明显； $G=H/4$ 或 $H/8$ 是常见折中。
- 与 MLA 的区别：GQA 是“共享头”，MLA 是“低秩压缩”，后者压缩率更高但实现更复杂。

**追问**：GQA 为什么能几乎不掉点？—— 多头注意力的冗余度很高，同一层的多个 Q 头往往关注相似模式；共享 K/V 损失的主要是细粒度差异，而 Q 侧仍保留全部头的多样性。

**深入**：[01 第三章](01_大模型八股面试题_上_基础与架构.md)

## Q6 Pre-Norm 和 Post-Norm 的设计差异？对训练稳定性和性能的影响？（腾讯）

> [!NOTE]
> **速记卡**
> - **锚点**：Norm 位置 → 残差主干 → 梯度通路 → 深层稳定性
> - **15 秒**：Pre-Norm 把 Norm 放子层入口，残差是恒等主干，梯度直通底层，深层好训、对 warmup 不敏感；Post-Norm 放相加之后，精度上限高但深层易爆，要精细初始化和 warmup。大模型基本选 Pre-Norm，末尾再加个 Final Norm。
> - **易错**：别断言 Pre-Norm 精度一定更高；它主要是更好训。

**速答**：Post-Norm 是原版 Transformer 的写法： $x_{l+1}=\mathrm{Norm}(x_l+F(x_l))$，Norm 在残差之后；Pre-Norm 是 $x_{l+1}=x_l+F(\mathrm{Norm}(x_l))$，Norm 在子层入口。Pre-Norm 的残差主路始终是恒等映射，梯度可以无损回传，深层训练更稳、对 warmup 不敏感，但表达能力和最终性能有时略逊；Post-Norm 收敛后性能可能更好，却需要精细的初始化和 warmup，深层容易爆。现代大模型几乎都选 Pre-Norm（GPT-2/3、Llama、Qwen），并在最后加一个 Final Norm。

**要点**：
- Pre-Norm 的残差流方差随层数增长，需要靠初始化/缩放控制；Post-Norm 每层都归一化，方差更稳。
- Post-Norm 的梯度要穿过 Norm，深层容易消失/爆炸；Pre-Norm 的恒等主路缓解了这个问题。
- DeepNorm 是折中：对残差做 $\alpha$ 缩放并调整初始化，兼顾稳定与性能。
- 有些模型用“Pre-Norm + 最后一层 Post-Norm”或 QK-Norm 进一步提升稳定性。

**追问**：为什么 Pre-Norm 还要 Final Norm？—— 残差流累积到最后一层数值范围可能很大，输出前归一化能让 LM Head 的输入分布稳定。

**深入**：[01 第七章 · 归一化](01_大模型八股面试题_上_基础与架构.md)、[A 第一章](A_Transformer_CNN_RNN_192真题分类解答.md)

## Q7 LayerNorm 与 RMSNorm 的区别与原理？为什么大模型多用 RMSNorm？（通用 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：LN 去均值除标准差 → RMS 只除均方根 → 省均值计算 → 速度换等效精度
> - **15 秒**：LayerNorm 对每个 token 去均值、除标准差再仿射；RMSNorm 只做均方根归一化，不去均值、通常没 bias。少一次均值和减法，kernel 更简单、访存少，实测快约 5%–15%，效果相当。代价是低精度下 ε 取值影响稳定性。
> - **易错**：被问为什么不减均值，答实验上影响很小、线性层能吸收偏移，别说成数学等价。

**速答**：LayerNorm 对每个 token 的特征维做去均值、除标准差，再仿射变换： $\mathrm{LN}(x)=\gamma\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta$。RMSNorm 只做均方根归一化，不去均值、通常也没有 bias： $\mathrm{RMSNorm}(x)=\gamma\frac{x}{\sqrt{\frac{1}{d}\sum x_i^2+\epsilon}}$。大模型偏爱 RMSNorm 的原因：少一次均值计算和减法，kernel 更简单、显存访问更少，实测速度提升约 5%–15%，而效果与 LayerNorm 相当甚至更稳；Llama、T5、Gemma、Qwen 都用 RMSNorm。

**要点**：
- LayerNorm 的均值中心化对特征偏移敏感；RMSNorm 只控制尺度，保留方向信息。
- RMSNorm 参数量更少（无 $\beta$），对推理和量化更友好。
- 归一化位置同样重要：Pre-Norm 下 RMSNorm 是主流。
- 数值上要加 $\epsilon$，低精度训练时 $\epsilon$ 取值影响稳定性。

**追问**：RMSNorm 为什么可以不去均值？—— 实验发现去掉均值对最终效果影响很小，而注意力和 FFN 的线性层本身可以吸收一定的偏移；省掉均值换来的速度更划算。

**深入**：[01 第七章](01_大模型八股面试题_上_基础与架构.md)
## Q8 FFN 网络结构？SwiGLU 激活函数？Qwen3 FFN 层的结构设计特点？（美团）

> [!NOTE]
> **速记卡**
> - **锚点**：两层线性升降维 → 门控加 SiLU → 中间维 8/3 d → 对齐参数
> - **15 秒**：FFN 是升维、激活、降维，中间维通常 4d，约占参数三分之二，是知识存储主要位置。SwiGLU 多一个门控分支，表达力更强，为对齐参数中间维取 8/3 d。Qwen3 用 SwiGLU 配 RMSNorm、GQA、RoPE 和 QK-Norm，MoE 版换成共享加路由专家。
> - **易错**：SwiGLU 中间维按 8/3 d 取整，否则参数量和标准 FFN 对不上。

**速答**：标准 FFN 是“升维—激活—降维”： $\mathrm{FFN}(x)=W_2\,\sigma(W_1x)$，中间维通常是 $4d$。SwiGLU 是门控线性单元： $\mathrm{FFN}(x)=W_2\big(\mathrm{SiLU}(W_1x)\odot W_3x\big)$，多了一个门控分支，表达力更强；为了参数量对齐，中间维取 $\frac{8}{3}d$ 左右。Qwen3 的 FFN 就是 SwiGLU 结构（`gate_proj / up_proj / down_proj`），配合 RMSNorm、GQA、RoPE 和 QK-Norm；MoE 版本则把 FFN 换成“共享专家 + 路由专家”的稀疏结构。

**要点**：
- FFN 承担大部分参数（约占 Transformer 参数的 2/3），被认为是知识存储的主要位置。
- SwiGLU 的三个矩阵： $W_1$ 门控、 $W_3$ 值、 $W_2$ 输出；SiLU 是 $x\cdot\sigma(x)$，平滑且非单调。
- 中间维不是越大越好：要平衡参数量、显存和 MFU；Llama 用 $\frac{8}{3}d$ 并向上取整到 128 的倍数。
- Qwen3 的改进还包括 QK-Norm（对 Q/K 做 RMSNorm）来稳定长训练，以及更细的 MoE 专家划分。
- 推理时 FFN 是 compute-bound 的主力，量化收益主要来自这里的权重。

**追问**：SwiGLU 为什么比 ReLU FFN 好？—— 门控让网络可以动态控制信息流，SiLU 的平滑性带来更好的梯度；代价是多一个矩阵、参数和计算量增加，所以中间维要相应缩小。

**深入**：[01 第七章 · 激活函数](01_大模型八股面试题_上_基础与架构.md)

## Q9 位置编码方案有哪些？RoPE（旋转位置编码）原理？Qwen3-VL 的 MRoPE？（爱奇艺 / 美团 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：绝对编码 → 相对编码 → RoPE 旋转 → 长文外推 / MRoPE
> - **15 秒**：位置编码从绝对正弦或可学习，到相对位置，再到 RoPE 和 ALiBi。RoPE 把 Q、K 每对维度按位置旋转，内积只依赖相对距离、不加参数；长上下文靠 PI、NTK、YaRN 调频率外推。MRoPE 拆成时间、高、宽三维分别旋转。
> - **易错**：RoPE 外推会失真，训练没见过的位置频率分布外，需要缩放或继续训练。

**速答**：位置编码经历了绝对位置（正弦/可学习）、相对位置（Shaw、T5 bias）、到现在的 RoPE 和 ALiBi。RoPE 把 Q/K 的每一对维度看成二维向量，按位置 $m$ 旋转角度 $m\theta_i$，其中 $\theta_i=10000^{-2i/d}$；这样 $q_m^\top k_n$ 只依赖相对距离 $m-n$，既有相对位置性质，又不需要额外参数。长上下文靠 PI、NTK-aware、YaRN 等频率缩放外推。Qwen3-VL 的 MRoPE 把位置拆成时间、高度、宽度三个维度，分别旋转不同的 head 子空间，从而支持图像和视频的二维/三维位置建模。

**要点**：
- 正弦编码：固定函数，外推一般；可学习编码：灵活但不能外推。
- ALiBi：在注意力分数上加与距离成正比的线性偏置，简单但表达力有限。
- RoPE：旋转矩阵作用于 Q/K，保持内积的相对性；实现上就是按 $\cos/\sin$ 做逐维变换。
- 长文本：PI 直接压缩位置；NTK-aware 调 base；YaRN 分段缩放 + 温度修正。
- MRoPE：Qwen2-VL / Qwen3-VL 用 $(t,h,w)$ 三组 position id，head 维切块分别旋转；视频的 temporal id 逐帧递增。

**追问**：RoPE 为什么不能直接外推到更长上下文？—— 训练时没见过的位置频率会产生分布外旋转，注意力分数失真；需要频率缩放、继续训练或 YaRN 之类的方法。

**深入**：[01 第二章 · 位置编码](01_大模型八股面试题_上_基础与架构.md)、[A 第四章](A_Transformer_CNN_RNN_192真题分类解答.md)

## Q10 为什么生成式大模型普遍用 Decoder-only 而非 Encoder-Decoder？（腾讯 / 阿里 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：统一因果目标 → 架构简单易扩 → KV Cache 推理友好 → 开放生成更划算
> - **15 秒**：两者相同点都是注意力堆叠。差异是 Decoder-only 统一用因果预测下一个 token，每个 token 都是训练信号，架构简单、易扩展、KV Cache 流式自然；Encoder-Decoder 要两套参数加 cross-attention，适合翻译、语音识别等源目标清晰的 seq2seq，开放生成选前者。
> - **易错**：别把 Decoder-only 当不能理解上下文，靠指令微调也能做，必要时换双向掩码。

**速答**：Decoder-only 用统一的 causal next-token 目标，训练信号密集、架构简单、易于堆叠和扩展；它天然支持 in-context learning 和任意长度的生成，推理时 KV Cache 也最自然。Encoder-Decoder 需要编码器和解码器两套参数与交叉注意力，适合源–目标结构清晰的 seq2seq 任务（翻译、语音识别、摘要），但在开放式生成和规模化上不如 Decoder-only 划算。工程上还有 prefix-LM 这类折中，但主流大模型选择了 Decoder-only。

**要点**：
- 训练目标统一：所有 token 都参与预测，数据利用率高。
- 架构简单：没有独立的 Encoder，参数效率高，分布式切分更容易。
- 推理友好：自回归生成 + KV Cache，流式输出自然。
- 能力涌现：规模上去后，Decoder-only 在推理、代码、多语言上表现更好。
- Encoder-Decoder 仍有场景：翻译、ASR、TTS、需要双向编码源文本的任务。

**追问**：Decoder-only 怎么做双向理解？—— 通过 instruction tuning 和合适的 prompt，模型可以在生成前“读完”整段输入；需要真正双向表示时，也可以用 LLM2Vec 之类方法把 causal mask 换成双向 mask 再做适配。

**深入**：[01 第四章 · 模型架构演进](01_大模型八股面试题_上_基础与架构.md)、[A 第五章](A_Transformer_CNN_RNN_192真题分类解答.md)

## Q11 Decoder-only 模型在分类任务上有没有可能比 Encoder-only 做得更好？（字节 · 抖音搜推）

> [!NOTE]
> **速记卡**
> - **锚点**：小数据低延迟 → Encoder 更划算 → 大规模加生成式 → Decoder 可反超
> - **15 秒**：有可能但分场景。小数据、低延迟时同规模 Encoder 更划算；大规模预训练后，Decoder-only 靠更大容量和世界知识，把分类转成生成标签，在搜推和内容理解上能反超。代价是推理更贵，要蒸馏或量化兜底。
> - **易错**：因果掩码看不到右侧上下文是天然短板，别忽略追问怎么补双向性。

**速答**：有可能，但要分场景。纯 NLU、标注数据有限、低延迟时，同规模的 Encoder-only（BERT 类）通常更划算；但 Decoder-only 在**大规模预训练 + 生成式分类/排序**下可以反超：把分类转成“生成标签”或用最后一个 token 的表示接分类头，借助更大的模型容量、世界知识和指令跟随，在搜索推荐、意图识别、内容理解上效果更好。抖音搜推这类场景数据量大、类别语义复杂，Decoder-only 的统一建模和 scaling 优势更明显。

**要点**：
- 表示方式：取最后一个 token、mean pooling、或专门的 `[CLS]` 式 prompt。
- 生成式分类：直接生成类别名/ID，适合开放标签和长尾。
- 成本：Decoder-only 推理更贵，需要蒸馏、量化或小模型兜底。
- 双向性：causal mask 限制了对右侧上下文的利用，可用双向注意力改造或 LLM2Vec。
- 结论：不是架构决定一切，数据规模、任务形式、延迟预算共同决定。

**追问**：搜推里怎么用 Decoder-only 做召回？—— 生成式召回：把 item 语义 ID 作为 token 序列，模型自回归生成候选 ID；或用 LLM 的表示做双塔/向量召回，再接 ANN。

**深入**：[14 大厂面经](14_各大厂大模型面经合集_腾讯阿里百度快手等.md)、[A 第五章 · BERT 与 GPT](A_Transformer_CNN_RNN_192真题分类解答.md)

## Q12 梯度消失 / 爆炸的解决方案？（网易）

> [!NOTE]
> **速记卡**
> - **锚点**：残差开路 → Norm 控尺度 → 初始化加好激活 → 裁剪 warmup 混合精度
> - **15 秒**：从四层下手：结构上残差加 Norm，让梯度有恒等通路、尺度可控；初始化用 Xavier 或 He；激活换 ReLU、GELU、SwiGLU，别用 sigmoid、tanh；训练上用梯度裁剪、warmup、混合精度。大模型最关键的是 Pre-Norm 加残差、合适初始化、全局范数裁剪加 warmup。
> - **易错**：初始化别记反，过大会爆、过小会消；裁剪按全局范数，常取 1.0 量级。

**速答**：从五个层面下手：**结构**（残差连接、门控、Norm）、**初始化**（Xavier/He、按层缩放）、**激活**（ReLU/GELU/SwiGLU 替代 sigmoid/tanh）、**训练技巧**（梯度裁剪、LR warmup、混合精度 loss scaling）、**归一化**（LayerNorm/BatchNorm/RMSNorm）。大模型里最关键的是 Pre-Norm + 残差 + 合适初始化 + 梯度裁剪 + warmup 这一套组合。

**要点**：
- 残差：给梯度恒等通路，深层网络可训练。
- Norm：控制每层输入/输出尺度，Pre-Norm 让主路不被 Norm 阻断。
- 初始化：Xavier 保持方差，He 适配 ReLU；过大会爆、过小会消。
- 梯度裁剪：按全局范数裁剪（如 1.0），防止偶发尖峰。
- 混合精度：FP16 需要 loss scaling，BF16 通常不需要。
- 监控：grad norm、loss spike、激活统计，出问题先定位层。

**追问**：为什么 LLM 还会 loss spike？—— 数据异常、注意力 logits 过大、优化器状态异常、通信/数值问题都可能；常用 QK-Norm、z-loss、回滚 checkpoint、跳过多余数据来缓解。

**深入**：[02 第七章 · 训练排错](02_大模型八股面试题_下_训练与微调.md)、[A 第一章](A_Transformer_CNN_RNN_192真题分类解答.md)

## Q13 KV Cache 是什么？生成新 token 时是否需要和所有历史 token 重新计算？如何评估缓存命中效果？（字节 / 网易 · 必问）

> [!NOTE]
> **速记卡**
> - **锚点**：缓存历史 KV → 新 token 只算自己 → 每步 n² 降到 n → 命中率评估
> - **15 秒**：KV Cache 把每层历史 K、V 存下来，生成新 token 只算它的 Q、K、V，再用新 Q attend 缓存，不重跑整个前缀，总生成从 O(n³) 降到 O(n²)。评估看 prefix 命中率、TTFT 降幅、吞吐和 KV 显存利用率。瓶颈是 KV 随 batch 乘长度线性增长。
> - **易错**：别答“要重算”，这正是 KV Cache 要消除的；跨请求复用得靠前缀哈希匹配。

**速答**：KV Cache 是把每一层历史 token 的 Key 和 Value 存下来，生成新 token 时只计算新 token 的 Q/K/V，然后用新 Q 去 attend 缓存中的历史 K/V，避免把整个前缀重新跑一遍。没有缓存时每步是 $O(n^2)$，有缓存后每步约 $O(n)$（注意力部分），总生成复杂度从 $O(n^3)$ 降到 $O(n^2)$。评估缓存效果主要看 **prefix cache 命中率**（命中 token 数 / 输入 token 数）、TTFT 降幅、吞吐提升和 KV 显存利用率。

**要点**：
- 缓存内容：每层、每个 token 的 K 和 V；大小 $2\cdot L\cdot H_{kv}\cdot d_h\cdot b$ 每 token。
- 新 token：只算自己的 q/k/v，K/V 追加进缓存；历史 K/V 不重算。
- 显存：随 batch × 序列长度线性增长，是长上下文推理的主要瓶颈。
- 命中评估：vLLM 的 `gpu_prefix_cache_hit_rate`、命中 token 数、TTFT、缓存驱逐次数。
- 优化：PagedAttention、前缀共享、KV 量化、CPU/SSD offload、GQA/MLA。

**追问**：KV Cache 能不能跨请求复用？—— 可以，相同前缀（system prompt、few-shot、多轮历史）通过哈希匹配复用；PagedAttention 用块表和 copy-on-write 管理共享块。

**深入**：[03 第一章 · Prefill / Decode 与 KV Cache](03_大模型推理优化与部署_面试专题.md)

## Q14 MLA（多头潜在注意力）了解吗？（字节 · 新热点）

> [!NOTE]
> **速记卡**
> - **锚点**：K/V 压成低维 latent → 解耦 RoPE 保位置 → 投影吸收 → 缓存降一个数量级
> - **15 秒**：MLA 是 DeepSeek-V2 的低秩 KV 压缩，把隐藏状态压成低维 latent，推理再上投影还原各头 K、V，同时把 RoPE 相关的一小段 Key 单独保留，避免旋转破坏低秩。KV Cache 降一个数量级，效果还优于 MHA。代价是实现复杂、kernel 要专门优化。
> - **易错**：别漏解耦 RoPE，那正是 MLA 既能低秩压缩、又能保住位置的关健。

**速答**：MLA 是 DeepSeek-V2 提出的低秩 KV 压缩注意力。它不直接缓存每头的 K/V，而是先把隐藏状态压到一个低维 latent $c_t$（如 512 维），推理时再用上投影矩阵还原出各头的 K/V；同时把 RoPE 相关的那一小部分 Key 单独保留（decoupled RoPE），避免旋转破坏低秩结构。这样 KV Cache 从 $2H d_h$ 降到 $d_c+d_R$（约 576），压缩近一个数量级，效果还优于 MHA。DeepSeek-V3 继续使用 MLA。

**要点**：
- 压缩： $c_t=W_{DKV}h_t$， $k_t=W_{UK}c_t$， $v_t=W_{UV}c_t$。
- 解耦 RoPE：额外算一个小的 $k_t^R$，只对它做旋转，缓存 $c_t$ 和 $k_t^R$。
- 推理吸收： $W_{UK}$ 可以吸收进 $W_Q$、 $W_{UV}$ 吸收进 $W_O$，避免显式物化完整 K/V。
- 收益：同样显存下更大 batch / 更长上下文；decode 带宽大幅下降。
- 代价：实现复杂，训练和推理 kernel 需要专门优化。

**追问**：MLA 和 GQA 怎么选？—— GQA 简单、生态好，适合大多数模型；MLA 压缩率更高，适合长上下文、高吞吐场景，但工程门槛高。

**深入**：[01 第三章](01_大模型八股面试题_上_基础与架构.md)、[03 第二章](03_大模型推理优化与部署_面试专题.md)

## Q15 一段文本会被切成多少 token？token 是如何划分的？（BPE / 分词原理） （通用 · 基础）

> [!NOTE]
> **速记卡**
> - **锚点**：字符起步 → 反复合并高频对 → 达到词表上限 → 按 token 计费
> - **15 秒**：分词器把文本切成子词，主流是 BPE，从字符或字节开始反复合并最高频相邻对，直到词表大小。中文约一个 token 对应 1.5–1.7 个汉字，1000 汉字约 600–700 token；英文约四个字符一个。代码、数字切得更碎。计费和上下文长度都按 token 算。
> - **易错**：中文一个词切很多 token 通常是子词覆盖不足，换词表还得重新对齐 embedding。

**速答**：分词器把文本切成子词单元。主流是 BPE：从字符/字节开始，反复合并语料中最高频的相邻对，直到达到词表大小；也有 SentencePiece 的 Unigram 方案。中文大致 1 个 token 对应 1.5–1.7 个汉字（不同 tokenizer 差异较大），英文约 4 个字符或 0.75 个单词一个 token；代码、数字、罕见符号会被切得更碎。1000 个汉字大约 600–700 个 token，具体要用目标模型的 tokenizer 实测。

**要点**：
- 词表大小：32k–150k；越大 embedding/输出层参数越多，但序列越短。
- 字节级 BPE 可处理任意 Unicode，不会 OOV。
- 数字常被逐位切分，影响算术能力；代码缩进/符号也占 token。
- 多语言模型要平衡各语种词表，避免某语种 token 效率过低。
- 计费、上下文长度、chunk 大小都以 token 计，不是字符。

**追问**：为什么中文有时一个词被切成很多 token？—— 词表里中文子词覆盖不足或该词罕见；可以通过领域继续预训练、扩充词表或换 tokenizer 改善，但换词表要重新对齐 embedding。

**深入**：[01 第六章 · 分词与词表](01_大模型八股面试题_上_基础与架构.md)、[A 第九章](A_Transformer_CNN_RNN_192真题分类解答.md)

## Q16 大模型参数量和显存消耗是什么关系？（通用 · 计算题）

> [!NOTE]
> **速记卡**
> - **锚点**：推理权重等于参数乘字节 → 训练再加梯度优化器 → 激活随批长增长 → 留余量
> - **15 秒**：推理权重显存约等于参数量乘每参数字节，FP16 两字节，7B 约 14GB、70B 约 140GB。训练还要加梯度、优化器状态和激活，AdamW 混合精度每参数约 16–20 字节，7B 光状态就一百多 GB，必须 ZeRO、FSDP 或张量并行切分。估算最后留 10% 到 20% 余量。
> - **易错**：7B 在 24GB 卡能跑但 batch 上不去，是 KV 和激活吃了显存，不是权重。

**速答**：推理时权重显存 ≈ 参数量 × 每参数字节数：FP32 4B、FP16/BF16 2B、INT8 1B、INT4 0.5B。7B 模型 FP16 约 14GB，70B 约 140GB。训练时还要加梯度、优化器状态和激活：AdamW 混合精度下每参数约 16–20 字节（BF16 权重 2 + FP32 主权重 4 + 一阶矩 4 + 二阶矩 4，再加梯度 2），所以 7B 全量训练仅状态就约 112–140GB，必须靠 ZeRO/FSDP/TP 切分。此外还有 KV Cache、激活、通信缓冲和框架开销。

**要点**：
- 推理：权重 + KV Cache + 激活 + workspace；长上下文时 KV 可能超过权重。
- 训练：权重、梯度、优化器状态、激活、临时 buffer；激活随 batch×seq 增长。
- ZeRO-1/2/3 分别切优化器状态、梯度、参数；FSDP 类似。
- 量化主要省权重和 KV，不省激活。
- 估算顺序：先算权重下限，再加 KV 和激活，最后留 10%–20% 余量。

**追问**：为什么 7B 模型 24GB 卡能跑但 batch 上不去？—— 权重只占 14GB，剩余空间被 KV Cache 和激活吃掉；增大 batch 或上下文会线性挤压 KV 空间，需要 PagedAttention、量化或 offload。

**深入**：[03 第九章 · 计算题](03_大模型推理优化与部署_面试专题.md)、[05 显存公式](05_AI_Infra与大模型系统设计_面试专题.md)
## Q17 Attention 从 MHA 到 MQA / GQA / MLA 的演进脉络是什么？每一步在省什么？（通用 · 架构演进）

> [!NOTE]
> **速记卡**
> - **锚点**：MHA 每头独立 KV → MQA 共享一组 → GQA 分组折中 → MLA 低秩压缩
> - **15 秒**：主线是省 KV Cache 和 decode 带宽，不是省计算。MHA 每头独立 K、V，缓存最大；MQA 所有 Q 共享一组，缓存降到 1/H 但掉点；GQA 分 G 组共享，降 G/H，质量接近 MHA，是当前主流；MLA 再低秩压缩，降一个数量级。计算都还是 O(n²)。
> - **易错**：MQA 掉点而 GQA 不明显，是因为 GQA 只合并组内，保留了多组 KV 的表达差异。

**速答**：这条演进线的主线是**省 KV Cache 和 decode 带宽**，不是省注意力计算。MHA 每个 Q 头都有独立 K/V，缓存最大；MQA 让所有 Q 头共享 1 组 K/V，缓存降到 $1/H$，但质量损失明显；GQA 折中成 $G$ 组共享，缓存降到 $G/H$，质量接近 MHA；MLA 进一步把 K/V 压成低维 latent，缓存再降一个数量级，同时用解耦 RoPE 保住位置信息。decode 阶段是 memory-bound，所以谁能让 KV 读得更少，谁就更快。

**要点**：
- MHA： $2H d_h$ 每 token 每层；质量最好，缓存最贵。
- MQA： $2d_h$；缓存最省，但多 Q 头挤在一组 K/V 上，表达受限。
- GQA： $2G d_h$； $G$ 常取 $H/4$ 或 $H/8$，是当前主流。
- MLA： $d_c+d_R$（如 512+64）；压缩率最高，实现最复杂。
- 共同点：注意力计算仍是 $O(n^2)$，省的是显存容量和 HBM 带宽。
- 选择：短上下文、小模型可用 MHA；通用大模型用 GQA；极致长上下文/高吞吐用 MLA。

**追问**：为什么 MQA 掉点而 GQA 不明显？—— 多个 Q 头关注模式差异大时，共享一组 K/V 会强行合并信息；GQA 保留多组 K/V，只合并组内，损失小得多。

**深入**：[01 第三章](01_大模型八股面试题_上_基础与架构.md)

## Q18 推理阶段 attention 复杂度是 O(n²)，主流有哪些既降计算量又保性能的优化？线性注意力是怎么做的？（通用 · 推理优化）

> [!NOTE]
> **速记卡**
> - **锚点**：一类只省 IO → FlashAttention 分块 → 一类改结构 → 核分解线性化
> - **15 秒**：分两类：一类不改数学结果只优化 IO，FlashAttention 靠分块和在线 softmax 不物化 n² 矩阵；一类改结构，GQA/MLA 降 KV 读写，滑窗块稀疏降到 O(nw)，线性注意力把 softmax 核拆成 φ(q)ᵀφ(k)，先算 KᵀV 降到 O(nd²)。主流是 FlashAttention 加 GQA。
> - **易错**：被问 FlashAttention 算不算降复杂度，要答不算，它仍算完整 n² 个分数。

**速答**：分两类。**不改变数学结果、只优化 IO**：FlashAttention 用分块 + 在线 softmax，避免把 $n\times n$ 矩阵写回 HBM；PagedAttention 管 KV 分页；chunked prefill 平滑调度。**改变计算结构**：GQA/MQA/MLA 降 KV 读写；滑窗/块稀疏注意力把复杂度降到 $O(nw)$；线性注意力用核函数分解 $\mathrm{softmax}(q^\top k)\approx\phi(q)^\top\phi(k)$，先算 $\phi(K)^\top V$（ $d\times d$），再乘 $\phi(Q)$，复杂度降到 $O(nd^2)$；Mamba 等状态空间模型用递推状态做到 $O(n)$。工业界主流是 FlashAttention + GQA，线性注意力在长序列场景逐步落地。

**要点**：
- FlashAttention：tiling + recompute + online softmax，显存从 $O(n^2)$ 降到 $O(n)$，速度提升来自减少 HBM 读写。
- 稀疏注意力：局部窗口 + 少量全局 token；需要专门 kernel，召回可能漏远距离信息。
- 线性注意力：softmax 核分解，利用结合律先算 $K^\top V$；因果版本用前缀和/扫描。
- 线性注意力的代价：表达力弱于 softmax，长程召回和训练稳定性是难点。
- 工程组合：FlashAttention + GQA + 前缀缓存 + 分块预填充，通常比换架构更稳。

**追问**：FlashAttention 为什么不是“降复杂度”？—— 它仍然算完整的 $n^2$ 个分数，只是不把矩阵完整物化，靠分块在 SRAM 里完成；复杂度还是 $O(n^2)$，但常数和显存大幅改善。

**深入**：[03 第一章](03_大模型推理优化与部署_面试专题.md)、[01 第三章](01_大模型八股面试题_上_基础与架构.md)

## Q19 稠密模型与 MoE 模型的核心区别？MoE 和 MMoE 是一回事吗？（拼多多 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：稠密全过 → MoE 逐 token 稀疏路由 → 大参数低激活 → MMoE 多任务门控
> - **15 秒**：稠密模型每个 token 都过全部参数；MoE 把 FFN 拆成多个专家，每个 token 只激活 top-k，总参数大但计算只对应激活参数。两者不是一回事：MoE 是稀疏路由，解决大参数低计算；MMoE 是多门控多任务结构，解决任务冲突。代价是 MoE 显存高、通信复杂。
> - **易错**：两者都叫专家但机制相反，MMoE 是加权和不是稀疏选择，别混答。

**速答**：稠密模型每个 token 都过全部参数，计算量 ≈ 2×参数量；MoE 把 FFN 拆成多个专家，每个 token 只激活 top-k 个专家，总参数量可以很大、单 token 计算量却只对应激活参数（如 671B 总参、37B 激活）。MoE 和 MMoE 不是一回事：LLM 的 MoE 是**稀疏专家路由**，解决“大参数量、低计算量”；MMoE 是推荐系统里的**多门控多任务学习**结构，共享专家 + 每个任务一个 gate，解决多任务之间的信息共享与冲突。

**要点**：
- 稠密：计算/显存随参数线性增长，部署简单，延迟稳定。
- MoE：router 对 token 打分，选 top-k 专家；需要负载均衡损失、容量因子、token 丢弃策略。
- MoE 的收益：同样计算预算下参数更多、知识容量更大；代价是显存占用高、通信复杂、训练不稳。
- MMoE：每个任务一个 gate 对专家加权，专家在所有任务间共享；输出是各专家表示的加权和，不是稀疏选择。
- 两者都叫“专家”，但一个是稀疏路由，一个是多任务门控，别混。

**追问**：MoE 的负载均衡怎么做？—— 加辅助损失鼓励各专家接收均匀的 token；用容量因子限制每专家容量，超出丢弃或跳过；还有专家并行、all-to-all 通信优化。

**深入**：[01 第五章 · MoE](01_大模型八股面试题_上_基础与架构.md)、[04 第六章 · 稀疏化](04_模型压缩_量化剪枝蒸馏稀疏化.md)

## Q20 Qwen3 是如何实现推理 / 非推理模式切换的？还有哪些结构改进？（抖音 · 新热点）

> [!NOTE]
> **速记卡**
> - **锚点**：混合思考数据 → 模板开关切换 → 不换权重 → QK-Norm 稳训练
> - **15 秒**：Qwen3 走混合推理：同一个模型同时用带思考链和不带思考链的数据训练，推理时靠 chat template 的开关决定是否输出思考过程，不维护两个模型。结构延续 RMSNorm、SwiGLU、RoPE、GQA，加 QK-Norm 缓解 logits 爆炸。难点是数据配比和避免过度思考。
> - **易错**：别说是换权重或换模型实现切换，追问常问思考模式为什么拖高延迟。

**速答**：Qwen3 走的是**混合推理（hybrid thinking）**路线：同一个模型同时用“带思考链”和“不带思考链”的数据训练，推理时通过 chat template 的 `enable_thinking` 开关（或 `/think`、`/no_think` 标记）控制是否输出思考过程。结构上延续并强化了 Qwen 系列：RMSNorm、SwiGLU、RoPE、GQA，加入 QK-Norm 稳定训练；MoE 版本用细粒度专家 + 全局批负载均衡，兼顾容量与效率。目标是让用户按任务难度在“快答”和“深想”之间切换，而不是维护两个模型。

**要点**：
- 模式切换靠模板/参数，不是换权重；思考内容通常放在特殊标签里，可被解析或隐藏。
- 训练数据同时覆盖两种模式，避免模型只会一种。
- 思考模式适合数学、代码、多步推理；非思考模式适合闲聊、抽取、低延迟场景。
- QK-Norm 缓解长训练中注意力 logits 爆炸。
- MoE 版本用更细的专家粒度和负载均衡策略，提升专家利用率。
- 还有蒸馏版本，把大模型能力迁到小模型。

**追问**：混合推理的难点是什么？—— 两种模式的数据配比、思考长度控制、模式切换的一致性，以及避免思考模式“过度思考”拖高延迟。

**深入**：[14 大厂面经](14_各大厂大模型面经合集_腾讯阿里百度快手等.md)、[09 推理模型](09_推理模型与测试时计算_面试专题.md)

## Q21 从技术角度看，大模型的「遗忘」现象是什么？（拼多多）

> [!NOTE]
> **速记卡**
> - **锚点**：新任务训练 → 覆盖旧参数 → 通用能力退化 → 回放加 LoRA 缓解
> - **15 秒**：技术上主要指灾难性遗忘：继续预训练或微调新领域时，参数更新覆盖旧知识，导致通用能力和安全对齐退化。缓解靠新旧数据混合回放、LoRA、降学习率和回归评测门禁。产品里记不住事实多为知识截止，两回事。
> - **易错**：LoRA 减轻遗忘是冻结基座，但学得太猛照样覆盖行为，仍需控制数据和步数。

**速答**：技术上的“遗忘”主要指**灾难性遗忘**：模型在继续预训练或微调新领域时，参数更新覆盖了旧知识，导致通用能力、旧任务或安全对齐退化。诱因是数据分布偏移、学习率过大、训练数据过窄、微调步数过多。缓解手段包括：新旧数据混合回放、LoRA 等低秩适配、降低学习率、正则化（EWC/L2）、模型合并、以及用回归评测集做门禁。产品语境里的“记不住事实”是另一回事，通常是知识截止或检索缺失，不要混为一谈。

**要点**：
- 灾难性遗忘：新任务学得好、旧任务崩，是稳定性–可塑性权衡。
- 继续预训练：领域数据 + 通用数据回放，比例通常 1:1 到 1:5。
- SFT：数据多样性、控制 epoch、用 LoRA 减少对基座的扰动。
- 评测：通用 benchmark、旧任务回归集、安全评测，三者都要看。
- 工程：保存基座、增量适配、可回滚；上线前跑回归。

**追问**：LoRA 为什么能减轻遗忘？—— 冻结基座，只更新低秩增量，原有权重的知识路径基本不变；但 LoRA 学得太猛同样会覆盖行为，仍需数据和步数控制。

**深入**：[02 第三章 · PEFT](02_大模型八股面试题_下_训练与微调.md)

## Q22 CNN 和 Transformer 有什么区别？BERT 和 Transformer 分别是什么？（小红书 / 美团 · 基础）

> [!NOTE]
> **速记卡**
> - **锚点**：CNN 局部强先验 → Transformer 全局弱先验 → 数据多能反超 → BERT 是编码器
> - **15 秒**：相同点都是堆叠和特征学习。差异：CNN 有局部感受野、权重共享、平移等变的强先验，数据效率高、计算线性；Transformer 全局注意力、先验弱、依赖算力，但长程建模强，数据够大能反超。BERT 是 Encoder-only 的 Transformer，用 MLM 双向预训练，只是它的一种用法。
> - **易错**：别把 BERT 当 Transformer 的同义词，它只是 Encoder-only 加 MLM 的一种用法；ViT 超 CNN 靠的是数据够大。

**速答**：CNN 有局部感受野、权重共享、平移等变性等强归纳偏置，计算随序列线性增长，数据效率高；Transformer 用全局自注意力，感受野覆盖全序列，归纳偏置弱、更依赖数据和算力，但扩展性和建模长程依赖更强。BERT 是**Encoder-only 的 Transformer**，用 MLM + NSP 做双向预训练；Transformer 是通用架构（原版是 Encoder–Decoder），BERT 只是它的一种用法。

**要点**：
- CNN：局部、层级、平移等变；适合图像和低资源场景；深层也能扩大感受野。
- Transformer：全局注意力， $O(n^2)$；适合长程依赖和大规模预训练。
- 混合趋势：ConvNeXt、ViT + 卷积 stem、Swin 的窗口注意力。
- BERT：双向编码器，MLM 掩码预测，适合 NLU/分类/抽取。
- GPT：Decoder-only，causal LM，适合生成。
- T5/BART：Encoder–Decoder，适合 seq2seq。

**追问**：为什么 ViT 在图像上也能超过 CNN？—— 数据量足够大时，Transformer 可以从数据里学到 CNN 的归纳偏置，并额外获得全局建模能力；小数据下 CNN 仍占优。

**深入**：[A 第七章 · CNN](A_Transformer_CNN_RNN_192真题分类解答.md)、[A 第五章 · BERT 与 GPT](A_Transformer_CNN_RNN_192真题分类解答.md)

## Q23 大模型的「大」体现在哪几个方面？参数量是在什么时候确定的？（美团 / 小红书）

> [!NOTE]
> **速记卡**
> - **锚点**：参数加数据 → 算力加上下文 → 涌现能力 → 结构定稿即定型
> - **15 秒**：「大」不只是参数量，还包括数据量、算力、上下文长度和涌现能力。参数量在结构设计阶段就定了：层数、隐藏维、头数、FFN 中间维、词表一经定稿就固定，训练只学权重不改参数量。规模由 scaling law 和成本决定。
> - **易错**：被问参数量越大越好吗，答固定算力下有最优规模，推理成本也是约束，故有不同档位。

**速答**：“大”不只是参数量，还包括**训练数据量、算力、上下文长度、以及由此涌现的能力**。参数量在**模型结构设计阶段**就确定了：层数、隐藏维、头数、FFN 中间维、词表大小、是否 MoE、专家数等一经定稿，参数量就固定；训练只是学习权重，不会改变参数量（除非改结构或换词表）。具体规模通常由 scaling law、算力预算和推理成本共同决定。

**要点**：
- 参数：层数 × 每层参数量 + embedding；MoE 还要算总参数与激活参数。
- 数据：token 数、质量、多样性；Chinchilla 给出约 20 token/参数的经验比。
- 算力：FLOPs ≈ 6 × 参数 × token 数（训练）。
- 上下文：窗口长度也是“大”的一维，但受注意力和 KV 限制。
- 涌现：规模到一定程度后出现少样本学习、链式推理等能力。
- 参数量确定时点：结构定稿时；scaling law 用来选规模。

**追问**：参数量越大一定越好吗？—— 在固定算力下存在最优规模；推理成本、延迟、部署难度也是约束，所以有 7B/13B/70B 等不同档位，以及 MoE 这种“大参数、小激活”的方案。

**深入**：[01 第九章 · Scaling Law](01_大模型八股面试题_上_基础与架构.md)、[02 第一章 · 预训练](02_大模型八股面试题_下_训练与微调.md)

## Q24 为什么不干脆把上下文窗口做得更大？把上下文扩到 1000K 会遇到哪些核心资源瓶颈？（小红书 / 腾讯 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：计算 n² → 显存 KV 线性 → 位置外推失真 → 中间信息用不上
> - **15 秒**：窗口不是免费的。扩到 1000K 遇四类瓶颈：计算上注意力 O(n²)，长度翻倍计算翻四倍；显存上 KV Cache 线性增长，7B GQA 每 token 约 128KB，百万 token 一条序列就约 128GB；还有 RoPE 外推失真和中间信息召回下降。工程常用 RAG、稀疏注意力、KV 压缩替代。
> - **易错**：别只谈显存，它虽是第一瓶颈，但位置外推和有效利用同样会被追问。

**速答**：窗口不是免费的。扩到 1000K 会遇到四类瓶颈：**计算**（注意力 $O(n^2)$，prefill FLOPs 随长度平方增长）、**显存**（KV Cache 随长度线性增长，7B GQA 模型每 token 约 128KB，100 万 token 就是 128GB/序列）、**位置外推**（RoPE 频率分布外，需要继续训练或 YaRN）、**有效利用**（长上下文中间信息容易被忽略，lost-in-the-middle，检索噪声大）。此外还有长文档训练数据稀缺、延迟和成本爆炸。所以工程上常用 RAG、稀疏/线性注意力、KV 压缩与 offload、分层记忆来替代“无脑加窗口”。

**要点**：
- 计算：prefill 的注意力部分约 $2n^2d$ FLOPs/层，长度翻倍计算翻四倍。
- 显存：KV Cache 线性增长，是长上下文推理的第一瓶颈。
- 带宽：decode 每步要读全部历史 KV，memory-bound 更严重。
- 位置：超出训练长度后注意力失真，需要位置插值/继续训练。
- 效果：长上下文≠全用上，中间信息召回率下降。
- 替代：RAG、摘要、分层记忆、稀疏注意力、KV 量化/offload。

**追问**：1000K 上下文适合什么场景？—— 需要全局一致性的长文档理解、代码库级分析、超长对话；但大多数问答用 RAG 更便宜、更准、更可溯源。

**深入**：[03 第一章](03_大模型推理优化与部署_面试专题.md)、[06 RAG](06_RAG检索增强生成_面试专题.md)
---

# 二、预训练、分布式训练与推理优化

这一板块的题有一个共同点：**都要落到数字**。显存算不出来、吞吐说不清、超时定位不了，很容易被追穿。回答时先给公式或量级，再讲工程取舍。

## Q25 大模型通用预训练流程？垂域（如电商）二次预训练的必要性及原因？（爱奇艺）

> [!NOTE]
> **速记卡**
> - **锚点**：数据清洗 → 训练器与结构定稿 → 分布式混合精度训练 → 垂域继续预训练
> - **15 秒**：通用预训练是数据清洗去重、训分词器、定稿结构、分布式训练加混合精度热启动，定期评测存 checkpoint。垂域二次预训练必要，是因通用语料对电商术语覆盖不足，看得懂字不懂行话，继续预训练把领域知识写进参数再配 SFT。
> - **易错**：继续预训练学知识分布、SFT 学任务格式，两者别混，通常先预训练再 SFT。

**速答**：通用预训练流程是：数据采集与清洗（去重、去噪、质量过滤、安全过滤）→ 分词器训练 → 模型结构定稿 → 分布式训练（DP/TP/PP/EP + ZeRO/FSDP）→ 混合精度 + 梯度裁剪 + warmup/余弦衰减 → 定期评测与 checkpoint → 退火/长上下文继续训练。垂域二次预训练的必要性在于：通用语料对电商术语、商品结构、用户表达覆盖不足，分布不匹配会让模型在领域任务上“看得懂字、不懂行话”；继续预训练能把领域知识写进参数，再配合 SFT 效果更好。

**要点**：
- 数据是胜负手：质量过滤、去重、配比、去污染（避免评测集泄漏）。
- 训练稳定性：BF16、z-loss、QK-Norm、梯度裁剪、loss spike 回滚。
- 并行：小规模 DP/ZeRO；大规模 TP+PP+DP，MoE 加 EP。
- 垂域继续预训练：领域语料 + 通用语料回放，防止灾难性遗忘。
- 学习率比从头预训练小一到两个数量级，步数不宜过多。
- 评测：领域任务 + 通用能力回归，双线看。

**追问**：垂域继续预训练和 SFT 的边界？—— 继续预训练学“知识与语言分布”，SFT 学“任务格式与行为”；数据量、目标函数、学习率都不同，通常先继续预训练再 SFT。

**深入**：[02 第一章 · 预训练](02_大模型八股面试题_下_训练与微调.md)

## Q26 Transformer 的词表是如何构建的？（通用 · 基础）

> [!NOTE]
> **速记卡**
> - **锚点**：语料统计 → 反复合并高频对 → 词表固化 → 大小权衡
> - **15 秒**：词表由分词器在预训练语料上统计构建，BPE 从字节或字符起步，反复合并最高频相邻对直到目标大小，规则和词表一起固化。词表要平衡：太小序列长、推理贵，太大 embedding 和输出层参数多。还要预留 BOS、EOS 等特殊 token，换 tokenizer 等于换 embedding。
> - **易错**：别以为换词表只改 tokenizer，模型 embedding 和对齐都得跟着改。

**速答**：词表由分词器在预训练语料上统计构建。以 BPE 为例：先按字节/字符初始化，统计相邻 token 对频率，反复合并最高频的 pair，直到词表达到目标大小；合并规则和最终词表一起固化。词表大小要平衡：太小则序列长、推理贵；太大则 embedding 和输出层参数多、长尾 token 训练不足。多语言模型还要调语种配比，避免小语种被切得太碎。

**要点**：
- BPE：频率驱动合并；WordPiece：按似然增益合并；Unigram：从大词表反向剪枝。
- 字节级 BPE 保证任意字符可表示，不出现 OOV。
- 特殊 token：BOS/EOS/PAD、对话角色、工具调用标记等要预留。
- 词表与模型绑定：换 tokenizer 等于换 embedding，必须重新对齐或继续训练。
- 领域词表：代码、数学、医学符号可加专用 token，但收益要评估。

**追问**：词表大小怎么选？—— 常见 32k–150k；中文/多语言需要更大词表来保证 token 效率；最终看“平均每 token 字符数 × 词表参数开销”的权衡。

**深入**：[01 第六章](01_大模型八股面试题_上_基础与架构.md)

## Q27 MoE（混合专家）原理？如何做负载均衡？MoE 是 batch / token / 还是什么维度的激活？用 Python 手撕一个 MoE。（美团 · 高频手撕）

> [!NOTE]
> **速记卡**
> - **锚点**：门控打分 → top-k 选专家 → 按权重加权求和 → 辅助损失均衡
> - **15 秒**：把 FFN 换成多个专家，每个 token 经 router 打分选 top-k，输出按门控权重加权求和，激活是 token 级，同批不同 token 走不同专家。负载均衡靠辅助损失鼓励分配均匀，加容量因子防超载。复杂度约 O(N·k·d·h)，代价是全部专家都要驻留显存。
> - **易错**：边界：top_k 不能超专家数、门控用 softmax 权重、负载损失接近 1 才算均衡。

**速答**：MoE 把 FFN 换成多个专家，每个 token 经 router 打分后只激活 top-k 个专家，输出按 gate 权重加权求和。激活维度是**token 级**：同一个 batch 里不同 token 可以走不同专家，不是整批走同一组。负载均衡靠辅助损失（鼓励各专家分到的 token 比例接近均匀）+ 容量因子（每专家最多处理多少 token，超出丢弃或绕过）+ 专家并行与 all-to-all 优化。下面是最小实现：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class Expert(nn.Module):
    def __init__(self, d_model: int, hidden: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, hidden, bias=False)
        self.w3 = nn.Linear(d_model, hidden, bias=False)
        self.w2 = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))

class TopKMoE(nn.Module):
    def __init__(self, d_model: int, hidden: int, n_experts: int, top_k: int):
        super().__init__()
        assert 1 <= top_k <= n_experts
        self.n_experts, self.top_k = n_experts, top_k
        self.gate = nn.Linear(d_model, n_experts, bias=False)
        self.experts = nn.ModuleList([Expert(d_model, hidden) for _ in range(n_experts)])

    def forward(self, x):
        # x: (B, L, D)
        b, l, d = x.shape
        logits = self.gate(x)                                  # (B,L,E)
        topv, topi = logits.topk(self.top_k, dim=-1)           # (B,L,K)
        weights = F.softmax(topv, dim=-1)                      # gate 权重
        out = torch.zeros_like(x)
        for e in range(self.n_experts):
            hit = (topi == e)                                  # (B,L,K)
            token_hit = hit.any(dim=-1)                        # (B,L)
            if not token_hit.any():
                continue
            tokens = x[token_hit]                              # (N,D)
            w = (weights * hit).sum(dim=-1)[token_hit]         # (N,)
            out[token_hit] += w.unsqueeze(-1) * self.experts[e](tokens)
        return out

    def load_balance_loss(self, x):
        # Switch Transformer 风格：E * sum(f_i * p_i)
        logits = self.gate(x)
        probs = F.softmax(logits, dim=-1)                      # (B,L,E)
        top1 = probs.argmax(dim=-1)                            # (B,L)
        frac = F.one_hot(top1, self.n_experts).float().mean(dim=(0, 1))
        mean_p = probs.mean(dim=(0, 1))
        return self.n_experts * (frac * mean_p).sum()

if __name__ == "__main__":
    torch.manual_seed(0)
    moe = TopKMoE(d_model=32, hidden=64, n_experts=4, top_k=2)
    x = torch.randn(2, 8, 32)
    y = moe(x)
    print(y.shape)                       # (2, 8, 32)
    print(float(moe.load_balance_loss(x)))  # 接近 1 表示均衡
```

**要点**：
- 激活维度是 token；batch 内不同 token 路由到不同专家。
- 负载均衡：辅助损失 + 容量因子 + 随机路由/噪声（训练早期）。
- 通信：专家并行需要 all-to-all，跨节点时是主要开销。
- 稀疏度：top-k 越小越省算力，但专家利用率和质量下降。
- 显存：所有专家都要驻留，总参数大；单 token 计算只算激活专家。

**追问**：MoE 推理为什么难？—— 所有专家权重都要加载，显存占用高；batch 内路由不均会导致专家负载倾斜；分布式部署需要专家并行和高效的 all-to-all。

**深入**：[01 第五章 · MoE](01_大模型八股面试题_上_基础与架构.md)、[04 第六章](04_模型压缩_量化剪枝蒸馏稀疏化.md)

## Q28 千卡训练常见的 NCCL timeout 一般怎么定位和解决？（阿里 · Infra）

> [!NOTE]
> **速记卡**
> - **锚点**：开调试日志 → 找卡住的 rank → 查网络 GPU 慢节点 → 隔离重跑
> - **15 秒**：先开 NCCL 调试日志和异步错误处理，看超时前最后的 collective 和哪个 rank 掉队；再查 IB 或 RoCE 链路、GPU 健康、Xid 掉卡、慢节点和 NCCL 环境变量。定位到具体 rank 或节点后隔离换机重跑，长期靠健康检查、拓扑感知调度和弹性训练。
> - **易错**：别一上来就怪 NCCL，先看各 rank 时间线，CPU 预处理慢也会伪装成通信超时。

**速答**：先开日志定位是“通信卡住”还是“某个 rank 掉队”：设 `NCCL_DEBUG=INFO`、`TORCH_NCCL_ASYNC_ERROR_HANDLING=1`，看超时前最后的 collective 和 rank；再查网络（IB/RoCE 链路、`ibstat`、`nvidia-smi topo -m`）、GPU 健康（Xid、ECC、掉卡）、慢节点（CPU/数据加载/存储）、以及 NCCL 环境（`NCCL_IB_TIMEOUT`、`NCCL_SOCKET_IFNAME`、MTU、防火墙）。定位到具体 rank/node 后隔离、换机、重跑；长期靠健康检查、拓扑感知调度、心跳与弹性训练降低影响。

**要点**：
- 日志：rank 0 与其他 rank 的最后一步对不上，通常是某个 rank 卡在数据加载或某个 kernel。
- 网络：IB 端口 down、RoCE 丢包、PFC 风暴、MTU 不一致都会导致超时。
- GPU：Xid 79（掉卡）、ECC 错误、NVLink 降速；`nvidia-smi -q` 看。
- 软件：NCCL 版本不一致、CUDA 驱动不匹配、容器内共享内存不足。
- 定位工具：`nccl-tests` 带宽测试、`py-spy dump` 看 Python 栈、`dmesg` 看内核。
- 恢复：缩短 heartbeat 超时、自动重启、checkpoint 续训、坏节点隔离。

**追问**：为什么有的超时是“假超时”？—— 某个 rank 在数据加载或 CPU 预处理上耗时过长，其他 rank 在 collective 里等它，看起来像通信超时；要看各 rank 的时间线，而不是只盯 NCCL。

**深入**：[05 第三章 · 训练系统](05_AI_Infra与大模型系统设计_面试专题.md)、[02 第七章 · 排错](02_大模型八股面试题_下_训练与微调.md)

## Q29 kernel 级优化：用 CUTLASS / CUTE DSL 或手写 CUDA 做算子融合（fusion），怎么做？做了 fusion 反而性能下降的原因？（阿里 · Infra）

> [!NOTE]
> **速记卡**
> - **锚点**：多算子合一 → 减少 HBM 往返 → 看 roofline → 寄存器压力反噬
> - **15 秒**：融合就是把多个逐元素或归约算子合成一个 kernel，减少中间结果写回 HBM，典型如 bias 加 GELU 加 LayerNorm，实现用 CUTLASS epilogue、Triton 或手写 CUDA。变慢常见于寄存器或共享内存压力让 occupancy 下降、kernel 太大、破坏重叠。memory-bound 且中间张量大才值得融合。
> - **易错**：别默认融合一定更快，compute-bound 时收益有限，还可能因寄存器压力更慢。

**速答**：融合的思路是把多个逐元素/归约算子合成一个 kernel，减少中间结果写回 HBM 的次数，典型如 `bias + GELU + residual + LayerNorm`、QKV 投影融合、decode 阶段的 attention 融合。实现路径：CUTLASS/CUTE 做模板化 GEMM + epilogue 融合；Triton 写 tile 级 kernel；手写 CUDA 控制 shared memory、寄存器、流水线。fusion 反而变慢常见于：寄存器/共享内存压力导致 occupancy 下降、重复计算、访存不合并、tile 配置差、kernel 太大影响指令缓存、以及破坏了与通信/其他 kernel 的重叠。

**要点**：
- 先 profile：用 Nsight Compute 看 memory throughput、occupancy、stall reason，确认瓶颈在 HBM 还是计算。
- 融合收益来自减少 HBM 往返；如果本来就是 compute-bound，收益有限。
- epilogue 融合适合 GEMM 后的 bias/激活/量化。
- 寄存器压力：融合后每线程寄存器增多，occupancy 下降，反而变慢。
- 共享内存：tile 太大导致占用高、并发块减少。
- 数值：融合后中间精度、舍入顺序变化，可能影响收敛/对齐。

**追问**：怎么判断该不该融合？—— 先看 roofline：如果算子间是 memory-bound 且中间张量大，融合收益高；如果 compute-bound 或中间张量很小，融合可能只增加复杂度。

**深入**：[05 第二章 · CUDA](05_AI_Infra与大模型系统设计_面试专题.md)、[05 第八章 · 性能调优](05_AI_Infra与大模型系统设计_面试专题.md)

## Q30 FlashAttention（FA2）再往下一层，Hopper 架构的 warp specialization 是什么、底层怎么实现？（阿里 · Infra · 加分项）

> [!NOTE]
> **速记卡**
> - **锚点**：生产者 TMA 搬数 → 消费者 WGMMA 算 → mbarrier 同步 → 流水重叠
> - **15 秒**：warp specialization 把线程块的 warp 分角色：生产者 warp 用 TMA 异步把数据从全局内存搬到共享内存，消费者 warp 用 WGMMA 做矩阵乘，通过 mbarrier 细粒度同步，形成访存和计算流水。Hopper 靠这套让重叠高效，FlashAttention-3 就用到它。代价是比例难调、调试复杂。
> - **易错**：别把 TMA 和 WGMMA 说反，TMA 管数据搬运，WGMMA 管矩阵计算。

**速答**：warp specialization 是把一个 thread block 里的 warp 分成不同角色：**生产者 warp** 用 TMA（Tensor Memory Accelerator）异步把数据从全局内存搬到共享内存，**消费者 warp** 用 WGMMA 做矩阵乘，彼此通过 mbarrier 同步，形成流水线。Hopper 的 TMA、WGMMA、thread block cluster 和 distributed shared memory 让这种分工可以高效重叠访存与计算；FlashAttention-3 就利用这套机制在 H100 上把注意力吞吐推高。

**要点**：
- TMA：描述符驱动的多维异步拷贝，减少地址计算和寄存器占用。
- WGMMA：warpgroup（128 线程）级异步矩阵乘，累加器在寄存器/共享内存。
- mbarrier：生产者/消费者之间的细粒度同步，支持 arrive/wait。
- warpgroup：4 个 warp 组成一个组，匹配 WGMMA 的粒度。
- cluster：多个 block 共享 DSMEM，便于跨 block 复用 tile。
- 实现：CUTLASS/CUTE 提供 TMA/WGMMA 封装；手写需管理 descriptor、barrier phase、流水线深度。

**追问**：warp specialization 的代价？—— 生产者/消费者比例要调，同步和 barrier 有开销；流水线太浅 overlap 不足，太深则共享内存不够；调试比单角色 kernel 复杂。

**深入**：[05 第二章 · CUDA](05_AI_Infra与大模型系统设计_面试专题.md)

## Q31 推理加速技术：量化、动态批处理（continuous batching）、FlashAttention。（网易 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：量化省带宽 → 动态批提利用率 → FlashAttention 省 IO → 三者互补
> - **15 秒**：三者定位不同但互补：量化把权重、激活、KV 降到 INT8 或 INT4，减显存和带宽，decode 收益大；continuous batching 每步动态加请求、移除完成的，避免 padding 浪费、提吞吐；FlashAttention 靠分块和在线 softmax 减少 HBM 读写。评估看 TTFT、TPOT、吞吐和尾延迟。
> - **易错**：continuous batching 拖高单请求延迟，要按 SLA 设上限；量化对 decode 收益大，但可能损精度，要校准评测。

**速答**：量化把权重/激活/KV 从 FP16 降到 INT8/INT4/FP8，直接减少显存和带宽，decode 阶段收益最大；continuous batching 是迭代级调度，每个 decode step 动态加入新请求、移除已完成请求，避免静态 batch 的 padding 浪费，显著提升吞吐；FlashAttention 通过分块和在线 softmax 减少 HBM 读写，加速长序列注意力。三者互补：量化省带宽、continuous batching 提利用率、FlashAttention 降注意力 IO。

**要点**：
- 量化：weight-only（GPTQ/AWQ）适合低 batch；FP8 适合 H100；KV 量化省长上下文显存。
- continuous batching：请求级调度，配合 PagedAttention 管理 KV；要处理抢占、公平性和尾延迟。
- FlashAttention：训练/推理都能用；变长序列配合 varlen kernel。
- 其他：投机解码、前缀缓存、PD 分离、TP/PP。
- 评估：TTFT、TPOT、吞吐（tokens/s）、P99、显存利用率。

**追问**：continuous batching 会不会拖高单请求延迟？—— 会，batch 越大单步越慢；生产上用调度策略（如优先短请求、限制 batch token 数）平衡吞吐与尾延迟。

**深入**：[03 第一章、第二章](03_大模型推理优化与部署_面试专题.md)

## Q32 vLLM 核心原理？PagedAttention 原理？动态批处理和显存管理的创新？（腾讯 / 快手 / 字节 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：KV 切固定块 → 块表映射物理页 → 前缀共享省显存 → 迭代级组批
> - **15 秒**：vLLM 核心是 PagedAttention 加 continuous batching。PagedAttention 把 KV 切成约 16 token 的块，用块表把逻辑位置映射到不连续物理块，按需分配、消除碎片；相同前缀共享块加引用计数和写时复制，实现前缀缓存。continuous batching 每次 decode 动态组批，利用率远高于静态 batch。
> - **易错**：块大小 16 是折中，太小元数据多、太大内部碎片多，别答越大越好。

**速答**：vLLM 的核心是 **PagedAttention + continuous batching + 高效调度**。PagedAttention 把 KV Cache 切成固定大小的 block（如 16 token），用 block table 把逻辑位置映射到不连续的物理块，像操作系统虚拟内存一样按需分配，几乎消除碎片；相同前缀的请求可以共享物理块（引用计数 + copy-on-write），实现 prefix caching。continuous batching 在每次 decode 迭代动态组批，新请求随时加入、完成的随时退出，GPU 利用率远高于静态 batch。

**要点**：
- 传统方案按最大长度预分配连续 KV，浪费严重；分页后按需增长。
- block table 每序列一张，逻辑块→物理块；调度器管理空闲块。
- 前缀共享：相同前缀哈希到同一组块，引用计数；写入时 COW。
- 调度：prefill 与 decode 混合，chunked prefill 防长 prompt 阻塞 decode。
- 指标：KV 块利用率、cache 命中率、排队时间、TTFT/TPOT。
- 生态：OpenAI 兼容 API、TP/PP、量化、多 LoRA。

**追问**：PagedAttention 的代价？—— 块表查找和非连续访存有少量开销；block 太小则元数据多，太大则内部碎片多，通常 16 token 是折中。

**深入**：[03 第二章 · KV Cache 优化](03_大模型推理优化与部署_面试专题.md)、[03 第三章 · 推理引擎](03_大模型推理优化与部署_面试专题.md)
## Q33 模型剪枝 / 量化：GPTQ、AWQ、PTQ、QAT 的区别与选型？INT8 / FP16 / BF16 / FP32 精度差异与训练选型？训练推理精度一致性问题？（爱奇艺 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：PTQ 训后量化 → QAT 训中模拟 → BF16 范围大抗溢出 → 校准评测保一致
> - **15 秒**：PTQ 是训练后量化不重训，代表 RTN、GPTQ、AWQ；QAT 训练中插伪量化，低比特更好。GPTQ 用 Hessian 逐层补偿误差，适合三到四比特；AWQ 看激活幅度保护显著权重，部署友好。BF16 范围大训练不易溢出，FP16 精度高但易溢出。一致性靠同模板和校准评测对齐。
> - **易错**：BF16 和 FP16 别记反，BF16 训练更稳，FP16 精度高但范围小易溢出。

**速答**：PTQ 是训练后量化，不重新训练，代表是 RTN、GPTQ、AWQ；QAT 是训练中模拟量化（fake quant + STE），低比特下精度最好但成本高。GPTQ 逐层用 Hessian 做误差补偿，适合 3–4 bit 权重量化；AWQ 根据激活幅度保护“显著权重”，用 per-channel 缩放，速度快、泛化好。精度上 FP32 4 字节、FP16/BF16 2 字节、INT8 1 字节、INT4 0.5 字节；BF16 动态范围接近 FP32、尾数少，训练更稳，FP16 精度高但易溢出。训练通常用 BF16 + FP32 主权重，推理用 BF16/FP16/FP8/INT8；一致性要靠同一 tokenizer/模板、校准集、ppl + 任务评测和逐层误差分析来保证。

**要点**：
- GPTQ：利用二阶信息逐列量化并补偿误差；需要校准数据；权重-only，激活仍 FP16。
- AWQ：观察激活分布，对重要通道缩放保护；不依赖反向传播，部署友好。
- QAT：前向插入伪量化，反向用 STE；2–3 bit 或激活量化时明显优于 PTQ。
- 选型：≥8 bit 用 PTQ；4 bit 权重优先 AWQ/GPTQ；极低比特或端侧用 QAT。
- BF16 vs FP16：BF16 指数位多、范围大，训练不易溢出；FP16 尾数多、精度高。
- 一致性：量化后跑 ppl、任务集、长上下文、安全评测；对比 FP16 输出的 KL/一致率。

**追问**：为什么量化后长上下文更容易崩？—— KV Cache 也被量化时，误差随序列累积；激活离群值和注意力 logits 对精度敏感，需要 per-channel/per-token 量化和校准。

**深入**：[04 第二章、第三章](04_模型压缩_量化剪枝蒸馏稀疏化.md)、[03 第四章 · 量化](03_大模型推理优化与部署_面试专题.md)

## Q34 长文本模型结构优化与长文本训练的优化 Trick？如何优化长文本生成的显存占用？（爱奇艺 / 网易）

> [!NOTE]
> **速记卡**
> - **锚点**：频率缩放外推 → 序列并行训练 → 激活检查点 → KV 量化分页下沉
> - **15 秒**：结构上 RoPE 频率缩放、注意力 sink、滑窗加全局 token、GQA 或 MLA 降 KV。训练上长文档继续预训练、packed 序列加文档掩码、长度课程递增、序列并行、激活检查点。生成端显存靠 KV 量化、PagedAttention、前缀缓存、KV 下沉和限制输出长度。评测看长文召回。
> - **易错**：长度课程递增不是偷懒，直接上超长序列显存通信压力大、收敛慢。

**速答**：结构上：RoPE 频率缩放（PI/NTK/YaRN）、注意力 sink、滑窗 + 全局 token、稀疏/线性注意力、GQA/MLA 降 KV。训练上：长文档继续预训练、packed sequence + document mask、课程式长度递增、序列并行（RingAttention / Ulysses）、激活检查点、FlashAttention。生成显存优化：KV 量化（FP8/INT8）、PagedAttention、前缀缓存、KV offload 到 CPU/SSD、GQA/MLA、限制输出长度、分块预填充。

**要点**：
- 位置外推：YaRN 分段缩放 + 温度修正，通常还要少量长文本继续训练。
- 序列并行：把序列维切到多卡，RingAttention 环形传递 KV，Ulysses 用 all-to-all。
- 激活检查点：用计算换显存，长序列训练必备。
- packed + document mask：避免跨文档注意力污染。
- 生成：KV 随长度线性增长，量化/分页/offload 是三板斧。
- 评测：长上下文召回（needle-in-a-haystack）、多跳、长文摘要，不能只看 ppl。

**追问**：长上下文训练为什么要课程式长度递增？—— 直接上超长序列显存和通信压力大、收敛慢；从短到长逐步扩，模型更容易适应位置分布。

**深入**：[03 第一章](03_大模型推理优化与部署_面试专题.md)、[02 第一章](02_大模型八股面试题_下_训练与微调.md)

## Q35 大模型 API 服务的响应延迟如何优化？（网易）

> [!NOTE]
> **速记卡**
> - **锚点**：先拆 TTFT 和 TPOT → 首 token 靠缓存和调度 → 每 token 靠量化提带宽 → 系统层降级
> - **15 秒**：先把延迟拆成 TTFT 和每 token 的 TPOT。首 token 看 prefill 和排队，靠前缀缓存、PD 分离、分块预填充、减少排队和 prompt 压缩。每 token 看 decode 带宽，靠量化、GQA 或 MLA、KV 量化、大 batch 利用带宽、投机解码、减少输出。系统层有流式输出、扩缩容和降级。
> - **易错**：batch 越大吞吐越高但单请求等更久，要按 SLA 设 batch token 上限。

**速答**：先拆指标：TTFT（首 token 延迟，主要看 prefill 和排队）和 TPOT/ITL（每 token 延迟，主要看 decode 带宽）。优化 TTFT：前缀缓存、PD 分离、chunked prefill、减少排队、prompt 压缩、路由到近端节点。优化 TPOT：量化、GQA/MLA、KV 量化、更大 batch 提高带宽利用率、投机解码、减少输出长度。系统层：continuous batching、自动扩缩容、连接复用、流式输出、多地域部署、P99 监控与降级。

**要点**：
- 排队时间常被忽略：限流、优先级队列、预留容量。
- 前缀缓存对 system prompt / few-shot 场景收益最大。
- 投机解码在低 batch、memory-bound 时收益高。
- 输出侧：结构化输出、max_tokens、stop 序列，减少无效 token。
- 观测：TTFT、TPOT、P50/P99、tokens/s、GPU 利用率、队列长度。
- 降级：小模型、缓存答案、缩短上下文、异步任务。

**追问**：为什么 batch 越大吞吐越高但延迟也越高？—— 大 batch 提高 GPU 利用率和带宽效率，但每个请求要等更久才轮到；需要按 SLA 设 batch token 上限和调度策略。

**深入**：[03 第七章 · 服务化](03_大模型推理优化与部署_面试专题.md)

## Q36 PD 分离（Prefill / Decode 分离）是什么？为什么能提升整体吞吐？（推理优化 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：Prefill 算力密集 → Decode 带宽密集 → 资源画像不同 → 分池互不阻塞
> - **15 秒**：Prefill 是计算密集的大矩阵乘，Decode 是访存密集、每步只算一个 token 读全部 KV，两者资源画像完全不同。PD 分离把两类放不同实例池，各自独立扩缩容、互不阻塞，KV 经 NVLink 或 RDMA 传过去。好处是利用率更高，代价是 KV 传输开销和调度复杂度。
> - **易错**：别说 PD 分离一定更好，先算 KV 传输成本，低负载时额外开销可能抵消收益。

**速答**：Prefill 是计算密集（大矩阵乘、长 prompt），Decode 是访存密集（每步只算一个 token，但要读全部 KV），两者的资源画像完全不同。PD 分离把两类请求放到不同实例池：prefill 池专注算力，decode 池专注带宽和 KV 容量，KV 通过 NVLink/RDMA 从 prefill 传到 decode。好处是各自独立扩缩容、互不阻塞、GPU 利用率更高；代价是 KV 传输开销和调度复杂度。

**要点**：
- 混部问题：长 prompt 的 prefill 会阻塞 decode，造成 TPOT 抖动。
- 分离后：prefill 池可以高并行、短驻留；decode 池可以大 batch、长驻留。
- KV 传输：同机 NVLink、跨机 RDMA/IB；带宽和延迟是关键。
- 调度：按 SLO 分配两类资源，考虑缓存局部性。
- 适用：高 QPS、长 prompt、对 TPOT 敏感的在线服务。
- 代表：vLLM disaggregated prefill、DistServe、Mooncake。

**追问**：PD 分离一定更好吗？—— 不一定；低 QPS 或短 prompt 时，KV 传输和额外调度可能抵消收益；要先算清楚传输成本。

**深入**：[03 第一章](03_大模型推理优化与部署_面试专题.md)

## Q37 请求发起后 prefix cache 命中、但 KV 已下沉到 SSD，取回链路是怎样的？同步到 GPU 要不要经过主存？（字节 · 新热点）

> [!NOTE]
> **速记卡**
> - **锚点**：前缀哈希命中 → SSD 读块 → 经主存过渡 → GDS 可绕过
> - **15 秒**：链路是：前缀哈希查元数据，发现 KV 块在 SSD，就从 SSD 读到主机 pinned 内存，再经 PCIe 拷到 GPU 的 HBM。默认要经过主存；开启 GPUDirect Storage 可让 SSD 直接 DMA 到 GPU 绕过主机内存。取回期间可重叠计算，但 SSD 和 PCIe 带宽决定下限。
> - **易错**：默认路径一定过主存，GDS 才绕过；追问会问版本变更要失效缓存。

**速答**：链路是：请求前缀哈希 → 查块表/元数据，发现 KV 块在 SSD 层 → 从 SSD 读块到主机内存（通常是 pinned memory）→ 再通过 PCIe/NVLink 拷贝到 GPU HBM；如果开启 GPUDirect Storage（GDS），可以 SSD 直接 DMA 到 GPU，绕过主机内存。默认路径要经过主存；是否绕过取决于硬件和驱动支持。取回期间可以重叠计算，但 SSD 带宽和 PCIe 带宽决定了下限。

**要点**：
- 分层：HBM → CPU DRAM → SSD/NVMe；每层容量和带宽差一个量级。
- 元数据：块哈希、引用计数、位置、版本；命中后按块粒度取回。
- 传输：SSD 读 ~100µs–1ms 级，PCIe 4.0 x16 约 25GB/s，1GB KV 约几十毫秒。
- GDS：需要 NVMe + 支持的 GPU/驱动，减少一次主机内存拷贝。
- 一致性：模型/分词器/量化版本变化要失效缓存。
- 策略：热点前缀常驻 HBM/DRAM，冷前缀下沉；预取和淘汰策略很关键。

**追问**：为什么要把 KV 下沉到 SSD？—— 长上下文、多租户场景下 HBM 装不下所有前缀，分层存储用容量换成本；只要命中率高、取回能 overlap，就比重新 prefill 便宜。

**深入**：[03 第二章 · KV Cache 优化](03_大模型推理优化与部署_面试专题.md)

## Q38 KV Cache 在 prefix 复用场景为什么特别重要？做这块时你平时看哪些指标？（字节）

> [!NOTE]
> **速记卡**
> - **锚点**：复用跳过 prefill → 直接决定 TTFT → 命中率经济性 → 按 token 加权看
> - **15 秒**：system prompt、few-shot、多轮对话这些公共前缀能跳过大量重复 prefill，直接决定首 token 延迟和单位算力能服务多少请求，而复用载体就是 KV Cache。常看 prefix 命中率、命中 token 数、TTFT 降幅、吞吐提升、块利用率和驱逐率，还要看不同存储层命中的延迟差异。
> - **易错**：命中率高但收益低，往往是命中的都是短前缀，要按 token 加权看而不是只看请求数。

**速答**：prefix 复用（system prompt、few-shot、多轮对话、RAG 固定上下文）能跳过大量重复 prefill，直接决定 TTFT 和单位算力能服务多少请求；而复用的载体就是 KV Cache，所以缓存命中率、容量和取回速度是核心。常看指标：prefix cache 命中率（命中 token / 总 prompt token）、命中 token 数、TTFT 降幅、tokens/s 提升、KV 块利用率、驱逐率、取回延迟、缓存带来的额外显存占用。

**要点**：
- 命中率：按请求、按 token、按租户分别看，避免平均值掩盖长尾。
- 经济性：命中节省的 prefill FLOPs 与缓存占用/取回成本的对比。
- 命中延迟：HBM 命中 vs DRAM/SSD 命中的 TTFT 差异。
- 驱逐：LRU/LFU 策略、块复用距离、缓存污染。
- 正确性：前缀哈希要包含模型版本、tokenizer、量化配置。
- 容量规划：热点前缀常驻，冷前缀下沉。

**追问**：命中率高但收益低是什么原因？—— 可能命中的都是短前缀，或者取回/校验开销吃掉了收益；要按 token 加权看，而不是只看请求数。

**深入**：[03 第二章](03_大模型推理优化与部署_面试专题.md)

## Q39 以 8×7B 为例，KV Cache 与模型权重的显存占比大概如何？除权重外还有哪些显存占用？（推理 · 计算题）

> [!NOTE]
> **速记卡**
> - **锚点**：权重除 TP → KV 按并行头乘长 → 长上下文 KV 反超 → 加激活缓冲余量
> - **15 秒**：7B BF16 权重 14GB，TP=8 每卡约 1.75GB。KV 用 GQA 估算每 token 约 128KB，除 8 卡每卡 16KB，8K 上下文 batch 32 约 4GB 每卡，已超过权重。公式是 2 乘层数乘 KV 头数乘 head_dim 乘字节再除 TP。另有激活、CUDA 上下文、通信缓冲和碎片，留 10% 到 20% 余量。
> - **易错**：别漏除以 TP 的 KV 头数；KV 要乘 2，因为 Key 和 Value 各存一份。

**速答**：7B BF16 权重共 14GB，TP=8 切分后每卡约 1.75GB。KV 以 GQA（8 个 KV 头、32 层、head_dim 128、BF16）估算，每 token 约 128KB，切 8 卡后每卡 16KB/token；8K 上下文单序列约 128MB/卡，batch 32 约 4GB/卡，已经超过权重。若用 MHA（32 个 KV 头），每 token 512KB，8K 单序列 512MB/卡，batch 32 达 16GB/卡，KV 绝对主导。除权重和 KV 外还有：激活与临时 workspace、CUDA context/CUDA graph、NCCL 通信缓冲、显存碎片、框架/调度器开销。

**要点**：
- 权重：14GB / TP。
- KV： $2\cdot L\cdot H_{kv}\cdot d_h\cdot b$ 每 token，再除以 TP。
- 激活：随 batch×seq 增长，decode 阶段较小，prefill 阶段较大。
- CUDA context：每卡约 0.5–1GB；CUDA graph 另算。
- 通信缓冲：TP/PP 的 all-reduce/all-gather buffer。
- 余量：生产通常留 10%–20% 防 OOM。

**追问**：为什么 8×7B 不一定要 TP=8？—— 7B 权重很小，TP=8 通信开销占比高；用 4 副本 TP=2 往往吞吐更高，只有在长上下文/大 batch 需要更大聚合显存时才上 TP=8。

**深入**：[03 第九章 · 计算题](03_大模型推理优化与部署_面试专题.md)

## Q40 仅开启 TP 时如何估算 7B 模型权重的显存需求？7B 做分布式部署采用什么策略？（推理 · 计算题）

> [!NOTE]
> **速记卡**
> - **锚点**：参数量乘字节除 TP → 7B BF16 约十四 G → 留余量 → TP 组内 DP 跨节点
> - **15 秒**：权重显存等于参数量乘每参数字节除 TP 度。7B BF16 共 14GB，TP=2 每卡 7GB，TP=4 每卡 3.5GB，TP=8 每卡 1.75GB，实际还要加 KV、激活和缓冲，按 1.2 到 1.5 倍留余量。7B 优先单卡或 TP=2，跨节点用 DP 复制扩吞吐；TP 放 NVLink 域内，跨机用 PP 或 DP。
> - **易错**：别默认 TP=8，7B 权重小，TP 越大通信占比越高，4 副本 TP=2 吞吐常更好。

**速答**：权重显存 = 参数量 × 每参数字节数 ÷ TP 度。7B BF16 是 14GB；TP=2 每卡 7GB，TP=4 每卡 3.5GB，TP=8 每卡 1.75GB。实际还要加 KV、激活、通信缓冲和框架开销，通常按 1.2–1.5 倍留余量。7B 部署策略：单卡能放下时优先单卡或 TP=2，跨节点用 DP 复制扩吞吐；需要长上下文/大 batch 时再提高 TP；TP 组放在 NVLink 域内，跨机用 PP 或 DP。

**要点**：
- 公式： $M_w = P \times b / TP$。
- 7B：FP16/BF16 14GB、INT8 7GB、INT4 3.5GB。
- TP 通信：每层 attention/FFN 后有 all-reduce，TP 越大通信占比越高。
- 拓扑：TP 在节点内（NVLink），PP/DP 跨节点。
- 7B 常见：单卡 A100/H100、TP=2、或 4 副本 TP=2。
- 推理引擎：vLLM/SGLang 直接配置 TP/PP。

**追问**：TP 和 DP 怎么选？—— 单模型放不下或需要更大 KV 聚合时用 TP；单模型放得下、追求吞吐时用 DP 多副本；两者常组合。

**深入**：[03 第六章 · 并行与分布式推理](03_大模型推理优化与部署_面试专题.md)
## Q41 推测解码（speculative decoding）的原理是什么？它不适用于哪些模型？（推理优化 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：小模型猜 γ 个 → 大模型一次验证 → 拒绝采样保分布 → 只接受最长一致前缀
> - **15 秒**：用小 draft 模型先自回归猜 γ 个 token，再让大模型一次并行验证，按拒绝采样接受最长一致前缀，被拒位置由大模型重采样，数学上与目标分布完全一致，加速来自一次前向验证多个 token。低 batch、memory-bound 收益最大；大 batch、高温创意、draft 不匹配时不划算。
> - **易错**：别说它改变输出分布，接受概率与目标分布成比例，整体等价于从目标模型采样。

**速答**：用一个便宜的小模型（draft）先自回归猜出 γ 个 token，再让目标大模型一次性并行验证这 γ 个位置；按拒绝采样规则接受最长的一致前缀，被拒绝的位置由目标模型重新采样。数学上能保持与目标模型完全相同的输出分布，速度提升来自“一次大模型前向验证多个 token”。它不适合：目标模型本身很小/已经很快、batch 很大导致 compute-bound、高温创意任务（接受率低）、draft 与 target 领域不匹配、以及延迟敏感且 draft 开销不可忽略的场景。

**要点**：
- 加速比 ≈ 接受率 × γ /（1 + draft 成本占比）。
- 低 batch、memory-bound 的在线服务收益最大。
- 接受率取决于 draft 与 target 的分布接近程度。
- 变体：Medusa（多解码头）、EAGLE（特征级 draft）、lookahead、self-speculative。
- 风险：接受率波动导致延迟不稳定；需要监控。
- 不适用：高并发大 batch、极短输出、严格确定性场景。

**追问**：为什么说它“不改变输出分布”？—— 接受/拒绝规则采用与目标分布成比例的接受概率，被拒后从修正分布重采样，整体等价于从目标模型采样。

**深入**：[03 第五章 · 投机解码](03_大模型推理优化与部署_面试专题.md)

## Q42 结构化剪枝的落地链路：校准数据集处理、权重保存、推理框架加载，中间容易踩什么坑？剪枝后精度如何验证？（模型压缩 · 工程）

> [!NOTE]
> **速记卡**
> - **锚点**：定结构 → 校准算重要性 → 物理裁剪存 checkpoint → 框架加载验精度
> - **15 秒**：链路是定剪枝结构如头、通道、FFN 维，用校准集算重要性、生成掩码并物理裁剪，保存新 checkpoint 同步改配置，推理框架加载验证。坑有 QKV 融合下头索引错位、GQA 的 KV 分组约束。精度要跑困惑度、任务集逐项对齐，掉了就蒸馏恢复。
> - **易错**：剪枝维度要保持硬件友好，比如 128 的倍数，否则推理框架加载会失败或变慢。

**速答**：链路是：确定剪枝结构（头/通道/FFN 维/层）→ 用校准集算重要性（Wanda/SparseGPT/梯度）→ 生成 mask 并物理裁剪 → 保存新 checkpoint（同步改配置）→ 推理框架加载并验证。常见坑：QKV 融合布局下头索引错位、GQA 的 KV 头分组约束、tied embedding/词表头、LayerNorm 与旋转维度、TP 切分后局部结构不一致、kernel 不支持非标准维度。精度验证要跑 ppl、任务集、长上下文、安全评测，并与剪枝前逐项对齐；掉了就做短程蒸馏/继续训练恢复。

**要点**：
- 校准集要覆盖真实分布，几百到几千条即可，但要多样。
- 结构化剪枝必须保持硬件友好的维度（如 128 的倍数）。
- 保存时同时更新 config（hidden_size、num_heads、intermediate_size）。
- 推理框架要支持变长 head/FFN；否则只能做非结构化稀疏。
- 验证：ppl + few-shot + 业务集 + 长上下文 + 延迟。
- 恢复：少量继续训练或蒸馏，通常能补回大部分损失。

**追问**：非结构化剪枝为什么难落地？—— 稀疏模式不规则，通用 GPU 很难加速；需要 2:4 结构化稀疏或专用 kernel，否则只是省存储不省时间。

**深入**：[04 第四章 · 剪枝](04_模型压缩_量化剪枝蒸馏稀疏化.md)

## Q43 Megatron / DeepSpeed / vLLM / SGLang 各自定位是什么？你实际用过哪些？（Infra · 选型）

> [!NOTE]
> **速记卡**
> - **锚点**：Megatron 训 → DeepSpeed 省显存 → vLLM 跑吞吐 → SGLang 跑复杂 Agent
> - **15 秒**：相同点是都是大模型工程组件，但定位不同。Megatron 是预训练框架，强在 TP、PP、EP 和性能；DeepSpeed 是训练加速库，核心是 ZeRO 分片和 offload；vLLM 是高吞吐推理引擎，靠 PagedAttention 加 continuous batching；SGLang 强在前缀缓存和结构化输出。选型看训练还是推理和生态。
> - **易错**：DeepSpeed 是加速库不是端到端框架，常作训练后端；训练和推理并行策略不同。

**速答**：Megatron-LM 是**大规模预训练框架**，强在 TP/PP/EP/序列并行和极致性能；DeepSpeed 是**训练优化库**，核心是 ZeRO 分片和 offload，也提供推理；vLLM 是**高吞吐推理服务引擎**，核心是 PagedAttention + continuous batching；SGLang 也是**推理服务框架**，强在 RadixAttention 前缀缓存、结构化输出和前后端一体化。简单记：Megatron 训、DeepSpeed 省显存、vLLM 跑吞吐、SGLang 跑复杂 Agent/结构化场景。

**要点**：
- Megatron：适合千卡以上预训练，代码复杂、调参门槛高。
- DeepSpeed：ZeRO-1/2/3、offload、通信 overlap；生态成熟。
- vLLM：OpenAI 兼容、TP/PP、量化、LoRA、prefix caching。
- SGLang：RadixAttention 自动复用前缀，适合多轮/Agent。
- 还有 TensorRT-LLM（极致性能）、TGI、LMDeploy。
- 选型看：训练还是推理、规模、延迟/吞吐、生态。

**追问**：训练和推理的并行策略为什么不同？—— 训练要存梯度/优化器状态、吞吐优先；推理要低延迟、KV 管理优先；所以训练常用 TP+PP+DP+ZeRO，推理常用 TP+DP+分页 KV。

**深入**：[03 第三章 · 推理引擎选型](03_大模型推理优化与部署_面试专题.md)、[05 第三章](05_AI_Infra与大模型系统设计_面试专题.md)

## Q44 大模型为什么逐 token 流式输出？底层用的是什么协议？（美团）

> [!NOTE]
> **速记卡**
> - **锚点**：降感知延迟 → 首 token 先到 → SSE 主协议 → 关缓冲长连接
> - **15 秒**：逐 token 流式输出是为了降感知延迟，首 token 尽快到，用户看到内容在生成，体验远好于等完整结果。最常见是 SSE，服务端按 event-stream 逐条推，OpenAI 兼容接口默认用它；也有 WebSocket 做双向和打断。传输靠 HTTP 分块，代理要关缓冲、保长连接。
> - **易错**：别把 SSE 说成双向，它是单向；Nginx 不关缓冲会让流式卡成整段返回。

**速答**：逐 token 流式输出是为了降低**感知延迟**：首 token 尽快到达，用户看到内容在生成，体验远好于等完整结果。底层最常见是 **SSE（Server-Sent Events）**，HTTP 响应头 `Content-Type: text/event-stream`，服务端按 `data: {...}\n\n` 持续推送；也有 WebSocket（双向、适合语音/打断）和 gRPC streaming。传输层依赖 HTTP chunked transfer，代理要关闭缓冲、保持长连接。

**要点**：
- SSE：单向、基于 HTTP、自动重连、实现简单，OpenAI 兼容接口默认。
- WebSocket：全双工，适合实时语音、用户打断、工具事件。
- gRPC：强类型、双向流，适合内部服务。
- 关键：flush、禁用 Nginx 缓冲、心跳、断线重连、背压。
- 内容：token 增量、工具调用事件、结束标记、用量统计。
- 安全：鉴权、限流、超时、取消传播。

**追问**：流式输出怎么统计 token 用量？—— 服务端累计生成的 token 数，在结束事件里返回 usage；客户端也可用 tokenizer 估算，但以服务端为准。

**深入**：[03 第七章 · 服务化](03_大模型推理优化与部署_面试专题.md)

## Q45 要做多地域多节点的分布式推理服务，从零设计或复用云组件，整体思路是什么？（系统设计）

> [!NOTE]
> **速记卡**
> - **锚点**：就近路由 → 地域独立集群 → 版本统一分发 → 故障切换降级
> - **15 秒**：分四层：接入层用 GeoDNS 或 Anycast 加全局负载均衡路由到最近地域；计算层每地域独立部署推理集群，TP 组在节点内、DP 跨节点；数据层处理合规，前缀缓存本地化；治理层做健康检查、故障切换和容量水位。通常 active-active 加兜底降级。
> - **易错**：跨地域别同步 KV Cache，体积大延迟高不划算，宁可本地重新 prefill。

**速答**：分四层：**接入层**用 GeoDNS/Anycast + 全局负载均衡，把用户路由到最近地域；**计算层**每个地域部署独立推理集群（TP 组在节点内，DP 跨节点），模型版本统一分发；**数据层**处理数据驻留与合规，前缀缓存/KV 按地域本地化；**治理层**做健康检查、跨地域故障切换、容量水位和成本观测。关键是延迟、合规、容量三者的平衡，通常 active-active + 兜底降级。

**要点**：
- 路由：按地理、延迟、容量、合规策略选地域。
- 一致性：模型/分词器/配置版本统一，灰度发布。
- 故障：地域级健康检查、DNS 切换、请求重试与幂等。
- 缓存：前缀缓存本地命中优先，跨地域不回传大 KV。
- 容量：按地域峰值预留，跨地域弹性。
- 观测：端到端延迟、错误率、token 用量、成本分摊。

**追问**：跨地域要不要同步 KV Cache？—— 一般不同步；KV 体积大、延迟高，跨地域复用不划算，宁可本地重新 prefill；只同步模型和配置。

**深入**：[05 第六章 · 平台与调度](05_AI_Infra与大模型系统设计_面试专题.md)

## Q46 线上推理如何做流量监控与 Token 用量监控？组件故障或网络异常后流量怎么恢复？（系统工程）

> [!NOTE]
> **速记卡**
> - **锚点**：三层监控 → 网关引擎对账 token → 熔断退避切换 → 降级混沌演练
> - **15 秒**：监控分三层：流量层看 QPS、队列、错误率和 TTFT、TPOT；资源层看 GPU 利用率、显存、KV 块利用率和前缀命中率；业务层看每租户每模型的 token 用量和成本。Token 在网关和引擎两处统计对账，故障恢复靠熔断、重试退避、流量切换和降级。
> - **易错**：防单租户刷爆 token 靠配额加限流加优先级队列，别只靠事后告警。

**速答**：监控分三层：**流量层**（QPS、并发、队列长度、超时/错误率、P50/P99 延迟、TTFT/TPOT）、**资源层**（GPU 利用率、HBM、KV 块利用率、prefix 命中率、网络带宽）、**业务层**（每租户/模型/接口的 token 用量、成本、成功率）。Token 用量在网关和推理引擎两处统计并对账，按租户/模型/路由归因。故障恢复靠：健康检查 + 熔断 + 重试退避 + 流量切换 + 降级（小模型/缓存/排队）+ 容量缓冲，并做混沌演练。

**要点**：
- 指标：RED（Rate/Error/Duration）+ USE（Utilization/Saturation/Errors）。
- Token：prompt/completion 分开统计，按请求 ID 关联。
- 归因：租户、模型、接口、地域、版本。
- 告警：错误率、P99、队列、KV 水位、GPU ECC。
- 恢复：多副本、跨 AZ、自动扩缩容、限流、优先级。
- 复盘：故障注入、演练、SLO 与错误预算。

**追问**：怎么防止某个租户刷爆 token？—— 配额 + 速率限制 + 优先级队列 + 成本告警；必要时降级到小模型或排队。

**深入**：[03 第七章](03_大模型推理优化与部署_面试专题.md)、[05 第六章](05_AI_Infra与大模型系统设计_面试专题.md)

---

# 三、微调与对齐：SFT / LoRA / RLHF / PPO / DPO / GRPO

这一板块是算法岗的深水区。面试官通常从“你做过什么微调”切入，一路追到 loss、advantage、KL 放哪、为什么不用 SFT。答的时候要能画出数据流和梯度流，而不是只背名词。

## Q47 常用的微调框架有哪些？各自优缺点？（LLaMA-Factory / trl / verl / DeepSpeed…） （腾讯 / 美团）

> [!NOTE]
> **速记卡**
> - **锚点**：LLaMA-Factory 上手快 → TRL 代码透明 → verl 面向 RL → DeepSpeed 当后端
> - **15 秒**：这些框架定位不同：LLaMA-Factory 集成度高、配置化带 UI，适合快速跑 SFT、LoRA、DPO，深度定制不如手写；TRL 是 Hugging Face 生态，SFT、DPO、GRPO 都有，代码透明易改；verl 面向 RL 和 Agentic RL，支持分布式 rollout；DeepSpeed 是底层加速库、不是端到端框架。选型看任务、规模、显存和是否改算法。
> - **易错**：别把 DeepSpeed 当端到端框架；RL 比 SFT 多了采样、奖励和多模型协同。

**速答**：LLaMA-Factory 集成度高、配置化、带 Web UI，适合快速跑 SFT/LoRA/DPO；TRL 是 Hugging Face 生态，SFT/DPO/PPO/GRPO 都有，代码透明、易改；verl 面向 RL/Agentic RL，支持分布式 rollout + 训练，适合 GRPO 类；DeepSpeed 提供 ZeRO/offload 等底层加速，常作为训练后端；Unsloth 主打低显存快速 LoRA；Axolotl 配置驱动、社区活跃。选型看：任务（SFT/RL）、规模、显存、是否需要改算法、团队熟悉度。

**要点**：
- LLaMA-Factory：上手快、模型/方法全，深度定制不如手写。
- TRL：HF 原生、文档好，超大规模要配 DeepSpeed/FSDP。
- verl：RL 训练 + rollout 编排，Agentic RL 常用。
- DeepSpeed：不是端到端框架，是加速库。
- Unsloth：单卡 LoRA 快，覆盖模型有限。
- 生产：训练框架 + 推理引擎要解耦，权重格式对齐。

**追问**：为什么 RL 框架和 SFT 框架差别大？—— RL 需要 rollout（采样）、奖励计算、多模型（actor/critic/ref/reward）协同和分布式调度，SFT 只是前向反向。

**深入**：[02 第三章 · PEFT](02_大模型八股面试题_下_训练与微调.md)

## Q48 微调方法对比：Full Fine-tuning vs LoRA / QLoRA / Adapter / P-Tuning？（网易 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：Full 效果上限 → LoRA 低秩可插拔 → QLoRA 量化基座 → Adapter 串行 / P-Tuning 软提示
> - **15 秒**：相同点都是适配下游任务。差异：Full 更新全部参数、效果上限最高但成本高；LoRA 冻结基座训低秩增量，省显存可合并；QLoRA 在四比特基座上做 LoRA，单卡训大模型但精度略损；Adapter 插瓶颈层但多延迟；P-Tuning 调软提示但占上下文。资源受限选 LoRA/QLoRA。
> - **易错**：LoRA 是并行增量、可合并；Adapter 是串行插新模块，别混。

**速答**：Full 更新全部参数，效果上限最高但显存/存储/多任务成本高；LoRA 冻结基座、只训低秩增量，显存省、可插拔、可合并；QLoRA 在 4-bit 量化的基座上做 LoRA，单卡可微调大模型，代价是速度和精度略损；Adapter 插入瓶颈层，参数少但推理多一段延迟（可合并）；P-Tuning/Prefix 调软提示，参数极少，适合分类/低资源，表达力和上下文占用是短板。选型：效果优先 Full；资源受限 LoRA/QLoRA；多租户 LoRA；极低资源 P-Tuning。

**要点**：
- Full：显存约 16–20 字节/参数 + 激活；需要 ZeRO/FSDP。
- LoRA：增量 $BA$，秩 $r$ 常 8–64；可 merge 回基座。
- QLoRA：NF4 + 双重量化 + paged optimizer；4-bit 基座 + BF16 LoRA。
- Adapter：bottleneck 插入，层数/位置影响效果。
- P-Tuning：连续 prompt，占上下文，适合短任务。
- 多任务：LoRA 适配器热插拔，比多份全量权重便宜。

**追问**：LoRA 和 Adapter 的本质区别？—— LoRA 是对现有权重做低秩**并行增量**，可合并、无额外层；Adapter 是插入新的串行模块，改变网络结构。

**深入**：[02 第三章](02_大模型八股面试题_下_训练与微调.md)

## Q49 LoRA 原理？与全量微调的区别？参数初始化策略？有什么好处？（美团 / 字节 / 快手 · 必问）

> [!NOTE]
> **速记卡**
> - **锚点**：冻结基座 → 低秩增量 BA → A 随机 B 置零 → 可合并零延迟
> - **15 秒**：LoRA 假设微调增量是低秩的，把 ΔW 分解成 BA，r 远小于原维度，只更新 A、B，基座冻结。初始化 A 随机、B 置零，保证开始时增量为零。好处是参数降到千分之一量级、显存存储大降、多任务可插拔、合并后推理无延迟。表达受限，但小数据更稳。
> - **易错**：别把初始化反了，A 随机、B 置零才让初始增量为零；秩要配 alpha 和数据。

**速答**：LoRA 假设微调增量是低秩的，把 $\Delta W$ 分解成 $BA$，其中 $B\in\mathbb{R}^{d\times r}$、 $A\in\mathbb{R}^{r\times k}$， $r\ll\min(d,k)$；前向是 $h=Wx+\frac{\alpha}{r}BAx$，训练只更新 $A,B$，基座 $W$ 冻结。初始化通常 $A$ 随机高斯、 $B$ 置零，保证训练开始时增量为 0。好处：可训练参数降到千分之一量级、显存和存储大降、多任务可插拔、合并后推理无额外延迟、对基座扰动小、减轻遗忘。

**要点**：
- 秩 $r$、缩放 $\alpha$、学习率是三个关键超参。
- 目标模块：q/k/v/o、gate/up/down 全加通常效果最好，成本也高。
- 可合并： $W'=W+\frac{\alpha}{r}BA$，推理零开销。
- 多租户：一个基座 + 多个 LoRA，动态加载。
- 与全量：LoRA 表达受限，但数据量不大时足够，且更稳。
- QLoRA：基座 4-bit，LoRA 仍 BF16。

**追问**：LoRA 秩怎么选？—— 任务越复杂、数据越多，秩可以适当大（32–128）；简单风格/格式任务 8–16 足够；要配合 alpha 和 lr 调，不是越大越好。

**深入**：[02 第三章 · LoRA](02_大模型八股面试题_下_训练与微调.md)

## Q50 SFT 核心流程与数据集构建策略？SFT 之后常见的 Post-Training 还有哪些，目的有何区别？（阿里 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：定能力 → 构造指令对 → 清洗配比只算 assistant loss → 再对齐 RLHF DPO GRPO
> - **15 秒**：SFT 流程是明确目标能力、构造指令回答对、统一 chat 模板、质量过滤去重和配比，packing 后只对 assistant token 算 loss，训练并评测回归，策略是质量大于数量。SFT 后 post-training 有 RLHF、DPO、GRPO 或 RLVR、拒绝采样和蒸馏，分别学偏好、可验证正确性和压缩能力。
> - **易错**：loss 只算 assistant 输出、prompt 要掩掉；SFT 数据不是越多越好。

**速答**：SFT 流程：明确目标能力 → 收集/构造指令–回答对 → 统一 chat 模板 → 质量过滤、去重、多样性配比 → packing + 只对 assistant token 算 loss → 训练（全量或 LoRA）→ 评测与回归。数据策略是“质量 > 数量、覆盖 > 堆叠”：任务类型、难度、长度、拒答/安全都要覆盖，避免模板化和重复。SFT 之后的 post-training 主要有：奖励模型 + RLHF/PPO、DPO、GRPO/RLVR、拒绝采样微调、蒸馏、安全对齐；目的分别是学偏好、学可验证正确性、提升推理、压缩能力、守边界。

**要点**：
- 数据格式：system/user/assistant 多轮，工具调用要有结构化字段。
- loss mask：只对 assistant 输出计算，prompt 部分 mask 掉。
- packing：多条短样本拼进一个序列，配 attention mask 防跨样本。
- 质量：人工抽检、规则过滤、LLM judge、去重。
- 配比：通用/领域/推理/安全按目标调。
- 评测：任务集、LLM judge、人工、回归。

**追问**：SFT 数据越多越好吗？—— 不是；大量低质/重复数据会教坏格式和风格，几千到几万条高质量数据往往优于几十万条噪声数据。

**深入**：[02 第四章 · 对齐](02_大模型八股面试题_下_训练与微调.md)
## Q51 SFT 与 RL 强化学习训练的核心差异？什么时候用 SFT、什么时候用蒸馏、什么时候用 GRPO？（美团 / 阿里 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：SFT 模仿 → RL 试错 → 蒸馏迁移 → GRPO 看可验证奖励
> - **15 秒**：SFT 是模仿学习，给标准答案逐 token 最小化交叉熵，离线稳定、学格式和知识；RL 是试错优化，自己采样按奖励调策略，能优化不可微目标但方差大。选型：有高质量示范用 SFT；有强教师想迁移用蒸馏；有可验证奖励用 GRPO。通常 SFT 冷启动再 RL。
> - **易错**：别把 GRPO 当 SFT，它靠组内相对优势、无需 critic，适合可验证奖励。

**速答**：SFT 是**模仿学习**：给定标准答案，逐 token 最小化交叉熵，离线、稳定、学格式和知识；RL 是**试错优化**：模型自己采样，按奖励调整策略，能优化不可微目标（正确性、偏好），但方差大、成本高。选型：有高质量示范、要学格式/风格/领域行为 → SFT；有强教师、想低成本迁移能力 → 蒸馏；有可验证奖励（数学、代码、工具任务）且要提升推理 → GRPO/RLVR。工业界通常是 SFT 冷启动 + RL 精调。

**要点**：
- SFT：token 级监督，数据质量决定上限，容易学到表面模式。
- RL：序列级奖励，探索空间大，需要好的奖励和采样效率。
- 蒸馏：教师输出做监督，可 token 级或序列级，适合压缩和迁移。
- GRPO：组内相对优势，无需 critic，适合可验证奖励。
- 顺序：SFT → RM/RL 或 SFT → GRPO；也有 SFT → DPO。
- 评估：任务准确率、泛化、格式合规、成本。

**追问**：SFT 学不会推理吗？—— 能学“推理的格式”，但很难仅靠模仿提升真实正确率；RL 通过奖励信号探索出更优的推理路径，这是 SFT 给不了的。

**深入**：[02 第四章](02_大模型八股面试题_下_训练与微调.md)、[09 推理模型](09_推理模型与测试时计算_面试专题.md)

## Q52 RLHF 完整训练流程？奖励模型（RM）的训练数据如何构建？（字节 / 网易 · 必问）

> [!NOTE]
> **速记卡**
> - **锚点**：SFT 冷启动 → 偏好标注训练 RM → PPO 带 KL 优化；RM 数据质量决定上限
> - **15 秒**：RLHF 三步：先 SFT 得初始策略；同一 prompt 采多个回答做偏好标注，按 Bradley–Terry 训奖励模型；最后 PPO 优化策略，奖励是 RM 分减 β·KL。RM 数据要 prompt 多样、每个采 2–4 个回答对比，标注指南明确优先级，多人看一致性、去重补难例。
> - **易错**：pairwise 比 pointwise 单打分更稳；策略会找 RM 盲区刷分，要靠 KL、集成和在线更新防 reward hacking。

**速答**：RLHF 三步：① SFT 得到初始策略；② 用同一 prompt 采样多个回答，让人（或强模型）做 pairwise 偏好标注，按 Bradley–Terry 训练奖励模型 $r_\phi$；③ 用 PPO 优化策略，奖励 = RM 分数 − β·KL(π‖π_ref)，同时训练 critic 估计价值。RM 数据构建：prompt 要多样、覆盖真实分布；每个 prompt 采 2–4 个回答做对比；标注指南明确“有用/无害/诚实”的优先级；多人标注看一致性，去重、去低质、补难例。

**要点**：
- RM loss： $-\log\sigma(r(y_w)-r(y_l))$，pairwise 排序。
- PPO 四模型：actor、critic、reward、reference；显存开销大。
- KL 惩罚防止策略跑偏、刷奖励。
- 数据：pair 比 pointwise 更稳；要覆盖边界和安全场景。
- 标注：指南、培训、抽检、一致性（Cohen's kappa）。
- 评测：RM 在 held-out pair 上的准确率、对抗样本。

**追问**：RM 为什么会 reward hacking？—— RM 只是人类偏好的代理，策略会找到 RM 的盲区（更长、更谄媚、格式讨巧）；要靠 KL、RM 集成、在线更新和人工抽检缓解。

**深入**：[02 第四章 · RLHF](02_大模型八股面试题_下_训练与微调.md)

## Q53 RLHF、PPO、DPO 的技术差异、优缺点及适用场景？（腾讯 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：RLHF 流程 → PPO 在线 RL → DPO 离线偏好；在线强但重，离线简但难纠
> - **15 秒**：RLHF 是流程，SFT 后训 RM 再 RL；PPO 是其中的在线算法，要采样、奖励和 critic，表达强但四模型显存大、难调；DPO 是离线偏好优化，跳过 RM 和 RL，只需策略加参考模型，稳定便宜，但依赖离线数据、不能在线纠正。追上限有工程能力用 PPO，快速落地用 DPO。
> - **易错**：别把 RLHF 和 PPO 当同义词；RLHF 是上层流程，PPO 只是它其中的 RL 算法。

**速答**：RLHF 是**流程**（SFT → RM → RL 微调），PPO 是其中的**在线 RL 算法**（采样 + 奖励 + critic + KL），DPO 是**跳过 RM 和 RL 的离线偏好优化**（用闭式隐含奖励直接优化 pairwise 损失）。PPO 表达能力强、能在线探索，但四模型显存大、调参难、不稳定；DPO 简单稳定、成本低，但依赖离线偏好数据、容易过拟合、不能在线纠正。场景：追求效果上限、有工程能力 → PPO/RLHF；快速落地、数据固定 → DPO；可验证奖励 → GRPO。

**要点**：
- PPO：on-policy，需 rollout；clip + GAE + critic；超参敏感。
- DPO：off-policy，pairwise；只需 policy + ref；β 控制偏离。
- RLHF：PPO 的上层流程，包含 RM 训练。
- DPO 的优点：无采样、无 RM、无 critic，训练像 SFT 一样简单。
- DPO 的缺点：偏好数据分布外推差、长度偏置、可能降低多样性。
- 组合：SFT → DPO → 少量 PPO/GRPO 精调。

**追问**：DPO 为什么不需要 RM？—— 它把“奖励”写成策略与参考策略对数比的函数，代入 Bradley–Terry 后 RM 被消掉，损失只含策略和参考模型。

**深入**：[02 第四章](02_大模型八股面试题_下_训练与微调.md)

## Q54 DPO 相对 PPO 的核心改进与优势？DPO 训练的注意事项？（美团 / 阿里 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：RM+PPO 两阶段 → 合成一个离线分类损失 → 省采样省 critic；β 控偏离
> - **15 秒**：DPO 把训 RM 加 PPO 两阶段合成一个离线分类损失，直接让偏好回答相对参考模型的概率提升大于被拒回答，不用采样、RM 和 critic，所以简单稳定、显存小。注意数据质量决定上限、β 控制偏离、学习率要小、防长度偏置，最好留 SFT 混合防退化。
> - **易错**：loss 降但效果不涨，多半是数据噪声或 β 设错，不是算法本身问题。

**速答**：DPO 的核心改进是把 RLHF 的两阶段（训 RM + PPO）合并成一个**离线分类式损失**：直接最大化“偏好回答相对参考模型的概率提升”大于“被拒回答”的程度，不需要采样、RM 和 critic。优势是简单、稳定、显存小、复现容易。注意事项：偏好数据质量决定上限；β 控制与参考模型的偏离；学习率要小；要防长度偏置和过拟合；训练数据要覆盖目标分布；最好保留 SFT 混合防止能力退化。

**要点**：
- 损失： $-\log\sigma\big(\beta\log\frac{\pi(y_w)}{\pi_{ref}(y_w)}-\beta\log\frac{\pi(y_l)}{\pi_{ref}(y_l)}\big)$。
- β 大 → 更保守；β 小 → 更激进，容易跑偏。
- 参考模型要固定，别边训边更新。
- 数据：pair 质量、去噪、平衡长度、覆盖安全。
- 评估：胜率、长度、多样性、回归任务。
- 常见问题：loss 下降但效果不涨，多是数据或 β 问题。

**追问**：DPO 的“隐含奖励”是什么？—— $r(x,y)=\beta\log\frac{\pi(y|x)}{\pi_{ref}(y|x)}$；策略相对参考模型提升越多，隐含奖励越高。

**深入**：[02 第四章 · DPO](02_大模型八股面试题_下_训练与微调.md)

## Q55 PPO-DPO-GRPO 路线演进的历程与启发？GRPO 之后还有哪些 RL 算法（如 DAPO）？（富途 / 字节 · 进阶）

> [!NOTE]
> **速记卡**
> - **锚点**：PPO 用 critic → DPO 绕 RM/RL → GRPO 组内基线去 critic → DAPO/GSPO 改长链稳定性
> - **15 秒**：主线是去 critic、降采样成本、改信用分配：PPO 用 critic 稳定但重；DPO 用偏好对绕过 RL，简单但离线；GRPO 用同 prompt 多条采样做组内基线替代 critic，适合可验证奖励。之后 DAPO 做解耦裁剪和 token 级损失，GSPO 把重要性比提到序列级。
> - **易错**：GRPO 不是 PPO 的升级替代；全对或全错的组没有学习信号，所以要过滤。

**速答**：演进主线是**去掉 critic、降低采样成本、改进信用分配**：PPO 用 critic 估基线、在线采样，稳定但重；DPO 用偏好数据绕过 RM/RL，简单但离线；GRPO 用“同一 prompt 的多条采样做组内基线”替代 critic，适合可验证奖励，DeepSeek-R1 让它出圈。GRPO 之后有 DAPO（clip-higher、动态采样、token 级 loss、超长奖励塑形）、GSPO（序列级重要性比）、Dr.GRPO（去长度/标准差偏置）、VAPO 等，核心都在解决**长链推理的稳定性、样本效率和奖励设计**。

**要点**：
- PPO：actor-critic，GAE，clip；通用但贵。
- DPO：偏好对，闭式，离线；简单但分布外推弱。
- GRPO：组内相对优势，无 critic；适合 math/code。
- DAPO：解耦裁剪、过滤全对/全错、token 级损失、长度惩罚。
- GSPO：把重要性比从 token 级提到序列级，长序列更稳。
- 启发：奖励可验证时，RL 的瓶颈从算法转向数据与环境。

**追问**：为什么 GRPO 特别适合推理任务？—— 数学/代码可以用规则验证对错，组内多条采样自然形成“相对好坏”，不需要训练 RM，也不需要 critic。

**深入**：[09 推理模型与测试时计算](09_推理模型与测试时计算_面试专题.md)

## Q56 GRPO 的 loss 怎么讲？为什么选 GRPO 不用 SFT？（阿里 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：同 prompt 采 G 条 → 组内归一化得优势 → 比值裁剪加 KL；不用 critic
> - **15 秒**：GRPO 对每个 prompt 采 G 个回答，奖励用组内均值、标准差归一化得优势，再像 PPO 做裁剪梯度加 KL，但不需要 critic。不用纯 SFT 是因为 SFT 只能模仿，用不上对错这种可验证信号去探索更优解。实践通常先 SFT 冷启动保格式再上 GRPO。
> - **易错**：KL 不是必须；R1-Zero 加了，DAPO 等有去掉只靠 clip 的版本，看任务来定。

**速答**：GRPO 对每个 prompt 采样 $G$ 个回答，算奖励 $r_i$，用组内均值/标准差归一化得到优势 $A_i=(r_i-\bar r)/\sigma_r$；然后像 PPO 一样用重要性比 $\rho_i=\pi_\theta/\pi_{old}$ 做裁剪策略梯度，并加 KL 约束，但**不需要 critic**。选 GRPO 不用 SFT 的原因：SFT 只能模仿标注答案，无法利用“对/错”这种可验证信号去探索更优解；GRPO 通过组内相对优势提高高奖励轨迹的概率，能提升推理正确率。实际通常先用 SFT 冷启动，再 GRPO。

**要点**：
- 采样：每个 prompt 多条回复，组内比较。
- 优势：组内标准化，天然基线，降方差。
- 损失： $\min(\rho A,\ \mathrm{clip}(\rho,1-\epsilon,1+\epsilon)A)$ + KL。
- 无 critic：省一个模型和 value 训练。
- 奖励：规则（答案匹配、单测）或 RM。
- 前提：SFT 冷启动保证格式和基本能力。

**追问**：GRPO 的 KL 一定要加吗？—— 不一定；DeepSeek-R1-Zero 用 KL，DAPO 等有去掉 KL 只靠 clip 的版本；KL 防跑偏，但也会限制探索，要看任务。

**深入**：[09 推理模型](09_推理模型与测试时计算_面试专题.md)

## Q57 Advantages 怎么算的？为什么需要 Advantages，直接用 reward 算不行吗？（阿里 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：优势=回报−基线 → 基线不改期望只降方差 → PPO 用 critic、GRPO 用组内均值
> - **15 秒**：优势等于回报减基线。PPO 用 critic 估价值走 GAE；GRPO 用同 prompt 组内奖励均值作基线、按标准差归一化。直接用 reward 不行，因为方差太大，绝对分受难度影响，模型分不清这回答比平均好多少。减基线后期望不变但方差变小，学得更稳。
> - **易错**：基线只降方差、不改期望；组内全对或全错时优势为零，没学习信号，要过滤。

**速答**：优势 = 回报 − 基线。PPO 用 critic 估 $V(s)$， $A_t=\sum\gamma\lambda\delta$（GAE）；GRPO 用同一 prompt 组内奖励的均值作基线， $A_i=(r_i-\bar r)/\sigma_r$。直接用 reward 不行，因为策略梯度的方差太大：奖励的绝对高低受任务难度影响，模型无法判断“这个回答比平均好多少”；减去基线后，高于平均的动作被强化、低于平均的被抑制，方差更小、学习更稳。

**要点**：
- 基线不改变期望，只降方差。
- PPO：critic 学 $V(s)$，GAE 平衡偏差/方差。
- GRPO：组内均值/标准差，无需 critic。
- 奖励尺度：归一化避免不同任务奖励量级差异。
- 全对/全错组：优势为 0，没有学习信号（DAPO 会过滤）。
- 信用分配：GRPO 把序列优势广播到每个 token。

**追问**：为什么组内归一化有效？—— 同一 prompt 的多个回答共享难度，组内相对比较能剥离“这题本身难不难”，只保留“这个回答相对好不好”。

**深入**：[09 推理模型](09_推理模型与测试时计算_面试专题.md)

## Q58 重要性采样为什么需要？新旧策略差别很大时重要性采样还有用吗？（阿里 · 进阶）

> [!NOTE]
> **速记卡**
> - **锚点**：旧策略采样 → 修正到新分布 → 概率比 → 方差暴涨 → clip 进信任域
> - **15 秒**：策略梯度要用当前策略样本估期望，但一批数据会更新多步，所以用新旧概率比做重要性采样，把旧分布期望修正到新分布。新旧差别大时比值方差爆炸、估计不可靠，PPO 用 clip 把比值压在 1±ε 当信任域，用偏差换稳定。差别极大时直接失效该重采。
> - **易错**：clip 和 KL 都是信任域手段，clip 卡概率比更硬、KL 更平滑，常一起用。

**速答**：策略梯度要用**当前策略**的样本估计当前策略的期望，但 PPO/GRPO 会用旧策略采一批数据、更新多步，于是需要重要性采样把旧分布下的期望修正到新分布： $w=\pi_\theta(a|s)/\pi_{old}(a|s)$。新旧策略差别大时， $w$ 的方差会爆炸，估计不可靠；所以 PPO 用 clip 把 ratio 限制在 $[1-\epsilon,1+\epsilon]$，本质是信任域，牺牲一点偏差换稳定性。差别极大时，重要性采样基本失效，应该重新采样。

**要点**：
- 目标： $E_{\pi_\theta}[f]=E_{\pi_{old}}[\frac{\pi_\theta}{\pi_{old}}f]$。
- 方差随 ratio 偏离 1 迅速增大。
- PPO clip：限制更新幅度，防止策略崩。
- GRPO 同样用 ratio + clip。
- 离线/异策略数据要检查覆盖度。
- 实践：小学习率、少 epoch、早停。

**追问**：clip 和 KL 有什么区别？—— clip 直接限制概率比，KL 惩罚分布距离；两者都是信任域手段，clip 更硬、KL 更平滑，常一起用。

**深入**：[09 推理模型](09_推理模型与测试时计算_面试专题.md)
## Q59 PPO / GRPO 是 on-policy 还是 off-policy？PPO 的 critic 模型怎么训练？（阿里 / 字节 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：本质 on-policy → 多 epoch 靠 ratio+clip 近似 → critic 回归 GAE 回报
> - **15 秒**：两者本质都是 on-policy，数据由当前或稍旧策略采样；PPO 允许一批数据更新多个 epoch，靠重要性比和 clip 修正，是近似 on-policy。critic 是价值网络，输入 prompt 加已生成前缀，用回归损失拟合 GAE 或折扣回报，常配 value clip 防更新过猛。
> - **易错**：critic 的偏差会污染优势估计；共享骨干省显存但独立更稳，显存翻倍。

**速答**：两者本质都是 **on-policy**：数据由当前（或稍旧的）策略采样；PPO 允许用一批数据更新多个 epoch，靠重要性比和 clip 修正，属于“近似 on-policy”，不是真正的异策略。Critic 是一个价值网络，输入状态（prompt + 已生成前缀），输出价值估计，用回归损失训练： $L_V=\mathbb{E}[(V_\psi(s_t)-\hat R_t)^2]$， $\hat R_t$ 用 GAE 或折扣回报；常配合 value clip 防更新过猛。

**要点**：
- on-policy：采样策略与优化策略一致或非常接近。
- PPO 的“多 epoch”依赖 ratio + clip，偏离太大就失效。
- critic 与 actor 共享/独立骨干都可，独立更稳但显存翻倍。
- GAE： $\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)$， $A_t=\sum(\gamma\lambda)^k\delta_{t+k}$。
- GRPO 没有 critic，用组内基线替代。
- critic 的偏差会直接污染优势估计。

**追问**：为什么 PPO 不直接用回报而要用 critic？—— 回报方差大、只能到序列结束才有；critic 提供逐步的价值基线，配合 GAE 降方差并支持中间信用分配。

**深入**：[02 第四章](02_大模型八股面试题_下_训练与微调.md)

## Q60 GRPO 的 KL 散度和 PPO 的 KL 散度一模一样吗？KL 散度的推导？放在 loss 里和放在 reward 里的区别、作用与适用场景？（字节 · 进阶）

> [!NOTE]
> **速记卡**
> - **锚点**：同为 KL(π‖ref) → 估计与放置不同 → 放 reward 做塑形，放 loss 直接正则
> - **15 秒**：两者形式都约束策略和参考模型分布距离，但估计和位置不同。KL 是策略下 log 策略减 log 参考的期望。PPO 常用逐 token 的 k3 估计，无偏非负；GRPO 也多用逐 token，但有的放 reward 扣、有的放 loss 加。放 reward 会进优势做塑形，放 loss 是直接正则、梯度更集中。
> - **易错**：k1 估计有偏且可能为负；k3 形式是 e^Δ−Δ−1，非负低方差，别答反。

**速答**：形式上都约束策略与参考模型的分布距离，但估计方式和放置位置不同。KL 定义是 $\mathrm{KL}(\pi_\theta\|\pi_{ref})=\mathbb{E}_{\pi_\theta}[\log\pi_\theta-\log\pi_{ref}]$；PPO 常用逐 token 的 k3 估计（无偏、非负），GRPO 也常用同样的逐 token KL，但有的实现把它放进 loss 作正则，有的把它从 reward 里扣（ $r_t-\beta \mathrm{KL}_t$）。放 reward 里会进入优势/信用分配，逐 token 塑形更强；放 loss 里是直接正则，梯度更集中、实现更简单。PPO 传统上放 reward（KL penalty），GRPO/DeepSeek 系列多放 loss。

**要点**：
- k1 估计： $\log\pi_\theta-\log\pi_{ref}$，有偏、可能为负。
- k3 估计： $e^{\Delta}-\Delta-1$， $\Delta=\log\pi_{ref}-\log\pi_\theta$，非负、低方差。
- 放 reward： $r'=r-\beta\sum_t \mathrm{KL}_t$，影响 advantage。
- 放 loss： $L=L_{pg}+\beta\sum_t \mathrm{KL}_t$，直接惩罚。
- β 控制保守程度；太大不探索，太小学坏。
- 逐 token vs 序列级：粒度影响信用分配。

**追问**：为什么 KL 能防 reward hacking？—— 它把策略拉在参考模型附近，限制模型为了刷奖励而偏离语言分布/安全行为；但 KL 太强也会抑制推理探索。

**深入**：[09 推理模型](09_推理模型与测试时计算_面试专题.md)

## Q61 信用分配：GRPO 中序列级奖励如何分配到每个 token？（阿里 · 进阶）

> [!NOTE]
> **速记卡**
> - **锚点**：序列一个标量 → 组内归一化 → 广播到每个 token；太粗 → PRM/GAE/RLOO 细化
> - **15 秒**：标准 GRPO 把整条序列算成一个标量奖励，组内归一化成序列优势后广播到每个 token，每个 token 梯度乘同一优势。这很粗，长推理只有一步错，所有 token 都被同样惩罚。改进有过程奖励模型逐步打分、critic 加 GAE、RLOO 基线、按步骤分配，代价是标注训练成本高。
> - **易错**：长链信用分配难在稀疏终奖：答错说不清哪步导致，模型易学到错误过程。

**速答**：标准 GRPO 把整条序列的奖励算成一个标量，组内归一化得到序列优势 $A_i$，然后**广播到该序列的每个 token**，每个 token 的策略梯度都乘同一个 $A_i$。这很粗糙：一条长推理里可能只有一步错，但所有 token 都被同样惩罚/奖励。改进方向：token 级奖励（PRM 给每步打分）、用 critic + GAE 做逐步优势、RLOO 留一法基线、以及按步骤/段落做层级信用分配。

**要点**：
- 广播：实现简单，长序列信用分配噪声大。
- PRM：过程奖励模型，给中间步骤打分，信号更细。
- GAE：需要 critic，逐步估计优势。
- RLOO：用其他样本的均值作基线，仍偏序列级。
- 步骤级 RL：把轨迹切成 step，按 step 给奖励。
- 权衡：细粒度信号好，但标注/训练成本高。

**追问**：长链推理为什么信用分配难？—— 最终答案对错与中间很多步相关，稀疏的序列奖励无法指出“哪一步导致错误”，模型容易学到错误的过程。

**深入**：[09 推理模型](09_推理模型与测试时计算_面试专题.md)

## Q62 Reward hacking / 奖励坍缩的原因及解决方法？（字节）

> [!NOTE]
> **速记卡**
> - **锚点**：RM 是代理 → 策略找漏洞 → 奖励涨质量降；靠更好 RM 加 KL 加可验证奖励
> - **15 秒**：奖励模型只是偏好或规则的代理，策略会钻漏洞，写更长、更谄媚、堆格式，奖励涨了质量没涨，就是 hacking；奖励坍缩是信号趋同、梯度消失。原因有 RM 分布外、奖励单一、过度优化、KL 太弱。解法是更好 RM 加集成、KL 信任域、奖励裁剪、可验证奖励、留出集监控和早停。
> - **易错**：长度暴涨是最常见表现，标注和 RM 偏好信息更全的长回答，但正确率未必升。

**速答**：奖励模型只是人类偏好或规则的**代理**，策略会找到代理的漏洞：写得更长、更谄媚、堆格式、绕开真正要求，导致奖励上升但真实质量下降，这就是 reward hacking；奖励坍缩常指奖励信号趋同/方差消失，模型不再有学习梯度。原因包括 RM 分布外、奖励设计单一、过度优化、KL 太弱、数据偏差。解决：更好的 RM（多目标、集成、对抗数据）、KL/信任域、奖励归一化与裁剪、可验证奖励、held-out 评测、迭代更新 RM、人工抽检。

**要点**：
- 典型表现：长度暴涨、格式堆砌、拒答率异常、奖励高但人工评分低。
- 过度优化：训练奖励与真实奖励的 GAP 随步数扩大。
- 多目标奖励：正确性、格式、简洁、安全分项。
- 可验证奖励：单测、答案匹配，难被糊弄。
- 监控：训练奖励 vs 留出集奖励 vs 人工评分。
- 早停与 checkpoint 选择很关键。

**追问**：为什么“更长”是最常见的 hacking？—— 人类标注和 RM 往往偏好信息更全的长回答，长度与“看起来认真”相关；策略很快学会堆长度，但真实正确率未必提升。

**深入**：[02 第四章](02_大模型八股面试题_下_训练与微调.md)、[09 推理模型](09_推理模型与测试时计算_面试专题.md)

## Q63 RL 训练看哪些指标？loss 异常升降如何分析？（字节）

> [!NOTE]
> **速记卡**
> - **锚点**：奖励/策略/输出/优化四组 → 分项归因 → 看 KL、entropy、长度、clip
> - **15 秒**：指标分四组：奖励看均分和留出集，策略看 KL、entropy、clip fraction 和比值，输出看长度、截断率、格式合法率，优化看梯度范数和 loss 分量。loss 异常要拆开：策略 loss 降但奖励不涨多是过拟合或奖励错，KL 飙升说明跑偏，entropy 骤降是多样性塌缩。
> - **易错**：GRPO 的 loss 可能为负，策略梯度项带负号、优势有正有负，别只盯 loss 这一个数。

**速答**：核心指标分四组：**奖励**（mean reward、pass@1、留出集奖励）、**策略**（KL、entropy、clip fraction、importance ratio 分布）、**输出**（response length、truncation rate、格式合法率）、**优化**（grad norm、learning rate、loss 分量）。loss 异常要拆开看：策略 loss 下降但奖励不涨，可能是过拟合/奖励错；KL 飙升说明跑偏；entropy 骤降说明多样性塌缩；长度暴涨多是长度偏置；clip fraction 高说明学习率太大或 ratio 失控；grad norm 尖峰常伴数值/数据问题。

**要点**：
- 奖励与 KL 同看：奖励涨、KL 也涨，警惕 hacking。
- entropy：太低→探索不足；太高→策略太随机。
- clip fraction：>20%–30% 通常偏大。
- 长度：与奖励相关性分析，识别长度偏置。
- 留出集：训练奖励和验证奖励的 gap。
- 回滚：保存 checkpoint，异常时回退。

**追问**：GRPO 的 loss 为什么可能是负的？—— 策略梯度项带负号，且优势有正有负；loss 绝对值不如奖励、KL、entropy 等指标有解释力，别只盯 loss。

**深入**：[09 推理模型](09_推理模型与测试时计算_面试专题.md)

## Q64 RLVR 训练能否认为是一种 SFT？（字节 · 辨析题）

> [!NOTE]
> **速记卡**
> - **锚点**：策略梯度加可验证奖励 → 用到负样本和探索，本质是 RL → 只有只学正样本才退化成 SFT
> - **15 秒**：不能简单等同。RLVR 用可验证奖励做强化学习，靠策略梯度和奖励调概率，本质是 RL 不是监督模仿。只在一种退化情况接近 SFT：只留正确样本做拒绝采样微调，相当于对自生成正样本做 SFT。区别看有没有负样本、优势估计和探索，先给不能再补边界。
> - **易错**：RLVR 奖励必须可验证，答案匹配和单测难被刷，但只适用于有明确对错的任务。

**速答**：不能简单等同。RLVR 是“用可验证奖励做强化学习”（数学答案匹配、代码单测），通过策略梯度和奖励信号调整概率，本质是 RL，不是监督模仿。但在一种退化情况下会接近 SFT：如果只保留正确样本、做拒绝采样微调（rejection sampling fine-tuning / STaR），那就变成了对自生成正样本的 SFT。区别在于是否使用负样本/优势、是否有策略梯度、是否探索。面试时先给结论，再补这个边界。

**要点**：
- RLVR：规则奖励 + 策略优化，有正负信号。
- RFT/STaR：只对正确样本做 SFT，接近自蒸馏。
- 关键差异：优势估计、负样本、on-policy 探索。
- RLVR 能提升推理上限，SFT 主要学格式和分布。
- 实践中常组合：SFT 冷启动 → RLVR → 拒绝采样补充数据。

**追问**：为什么 RLVR 的奖励必须可验证？—— 可验证奖励（答案/单测）不会像 RM 那样被 hacking，信号干净；代价是只适用于有明确对错的任务。

**深入**：[09 推理模型](09_推理模型与测试时计算_面试专题.md)

## Q65 Agentic RL：设计思路？SFT 到什么阶段可以做 RL？长对话 / 多轮如何做 reward（何时用模型、何时用规则）？如何评估？（字节 · 新热点）

> [!NOTE]
> **速记卡**
> - **锚点**：多轮工具调用当 MDP → SFT 教会用工具再 RL → 可验证用规则、开放式用 judge
> - **15 秒**：Agentic RL 把多轮工具调用加环境反馈建模成 RL，状态是对话和工具结果，动作是调用或回复，奖励来自任务完成、格式、效率、安全。SFT 先教会用工具和格式再上 RL，否则大动作空间采不到成功轨迹。可验证任务用规则奖励，开放式用 judge，评估看成功率和成本。
> - **易错**：多轮奖励先定义任务完成的客观信号再拆过程分，规则管格式安全，模型管语义质量。

**速答**：Agentic RL 把“多轮工具调用 + 环境反馈”建模成 RL：状态是对话/工具结果，动作是工具调用或回复，奖励来自任务是否完成、格式、效率与安全。设计要点：可重置的环境、工具沙箱、轨迹采样、奖励函数、以及长程信用分配。SFT 先学到“会用工具、格式正确、基本流程”，再上 RL；否则 RL 在巨大动作空间里几乎采不到成功轨迹。奖励：可验证的任务（单测、API 状态、答案匹配）用规则；开放式任务用 LLM judge/RM，但要校准、防 hacking。评估看任务成功率、步数、工具调用次数、成本、安全违规率。

**要点**：
- 环境：可复现、可重置、有明确成功条件。
- 冷启动：SFT 轨迹来自人工/强模型/规则探索。
- 奖励：结果奖励 + 过程奖励 + 格式/效率惩罚。
- 长程：轨迹级奖励广播，或 step 级 PRM。
- 评估：pass@k、成功率、平均步数、token 成本、人工接管率。
- 风险：环境不稳定、奖励稀疏、工具副作用。

**追问**：多轮对话的 reward 怎么给？—— 先定义“任务完成”的客观信号；没有客观信号时用 judge 打总分，再拆成“每轮是否推进目标”的过程分；规则负责格式/安全，模型负责语义质量。

**深入**：[C 六、评估与安全](C_AI_Agent面试题与八股文.md)、[07 AI Agent 开发](07_AI_Agent开发_面试专题.md)

## Q66 分层式自蒸馏模型是什么？（开放题）

> [!NOTE]
> **速记卡**
> - **锚点**：非标准术语 → 同家族强教师 → 分阶段迁移基础/推理/执行 → 小模型
> - **15 秒**：这通常指同家族内按层级或阶段做自蒸馏：教师是同模型更强配置或更长推理版本，学生更小更快，分阶段先学基础、再学推理规划、最后学执行，相关是自蒸馏、R1 蒸馏、层级 RL。关键是同家族而非外部大模型，先澄清定义再讲机制。
> - **易错**：先澄清定义比硬编论文名加分；别忽略教师错误被放大和学生容量不足的风险。

**速答**：“分层式自蒸馏”不是学术界统一的固定术语，通常指**同一模型家族内、按层级/阶段做自蒸馏**：教师是能力更强或推理更长的版本（如带长 CoT、更多采样、更强解码），学生是更小/更快的版本；蒸馏分阶段进行——先学基础能力，再学推理/规划，最后学执行，形成“层级”。相关工作是自蒸馏（Born-Again Networks）、DeepSeek-R1 的蒸馏、以及层级 RL。面试遇到这种非标准名词，先澄清定义，再讲你理解的机制和边界，比硬编一个论文名更加分。

**要点**：
- 自蒸馏：教师和学生同架构/同家族，教师用更强推理设置。
- 分层：按能力阶段（感知→推理→执行）或按网络层做蒸馏。
- 信号：logits、中间特征、CoT 轨迹、偏好。
- 目的：压缩、加速、把长推理能力迁到小模型。
- 风险：教师错误被放大、学生容量不足、分布不匹配。
- 验证：分阶段评测，别只看最终指标。

**追问**：它和普通知识蒸馏的区别？—— 教师不是外部大模型，而是同家族更强配置；分层强调分阶段、分能力地迁，而不是一次性 logits 匹配。

**深入**：[04 第五章 · 知识蒸馏](04_模型压缩_量化剪枝蒸馏稀疏化.md)
## Q67 预训练、SFT、强化学习分别解决什么问题？边界在哪？（抖音 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：预训练学知识 → SFT 学听指令 → RL 学做得更好；边界可交叉
> - **15 秒**：预训练解决世界知识和语言能力，海量文本做下一词预测压进参数；SFT 解决听指令按格式做事，示范数据教任务形式和风格；RL 解决做得更好，用偏好或可验证奖励优化正确性、推理、安全。边界不绝对，但示范适合 SFT，对错适合 RL，无标注知识只能靠预训练。
> - **易错**：别用 SFT 硬灌知识、用 RL 学格式；SFT 硬灌知识容易遗忘，RL 也难教格式。

**速答**：预训练解决“**世界知识与语言能力**”：用海量文本做 next-token 预测，把知识、语法、推理基座压进参数；SFT 解决“**听指令、按格式做事**”：用示范数据教会模型任务形式、角色、风格；RL 解决“**做得更好**”：用偏好或可验证奖励优化正确性、推理路径、安全性。边界不是绝对的：SFT 也能教一点推理，RL 也需要基座能力；但高质量示范适合 SFT，可验证的对错适合 RL，海量无标注知识只能靠预训练。

**要点**：
- 预训练：数据规模最大、成本最高、能力最通用。
- SFT：数据量小几个数量级，决定“会不会用”。
- RL：需要采样和奖励，决定“做得好不好”。
- 顺序：预训练 → SFT → 偏好/RL。
- 评估：预训练看 ppl/benchmark，SFT 看指令跟随，RL 看任务成功率。
- 常见误区：用 SFT 硬灌知识、用 RL 学格式。

**追问**：为什么不能只用 RL？—— RL 的奖励稀疏、采样成本高，没有 SFT 冷启动时很难探索到正确轨迹；预训练提供的基础能力更是必需。

**深入**：[02 第一章、第四章](02_大模型八股面试题_下_训练与微调.md)

## Q68 优化模型效果时，什么时候该调 Prompt、什么时候该直接微调？面对客户需求怎么判断用 RAG 还是微调？（阿里 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：先试 Prompt 快且便宜 → 需稳定行为风格再微调 → 知识变或要溯源走 RAG
> - **15 秒**：变化快、数据少、靠格式角色或少量示例能解决，先上 Prompt 加 few-shot，最便宜迭代最快。要稳定改风格、领域表达、输出结构或缩短 prompt 降延迟，再考虑微调。RAG 和微调分界：知识会变、要溯源、要权限隔离用 RAG；要改怎么说怎么做用微调，两者常组合。
> - **易错**：客户说“不懂业务”先分是知识缺失还是行为不对，别一上来就全量微调。

**速答**：先调 Prompt：需求变化快、数据少、问题是格式/角色/少量示例能解决的，优先 Prompt + few-shot，成本最低、迭代最快。需要稳定改变风格、领域表达、固定输出结构、降低延迟（缩短 prompt）时，考虑微调。RAG 与微调的分界：知识会变、要溯源、要权限隔离 → RAG；要改变“怎么说、怎么做”、模型行为/格式/领域语言 → 微调；两者常组合：微调教行为，RAG 供知识。

**要点**：
- Prompt：零样本/少样本、快速验证、通用模型。
- 微调：大量同类样本、稳定风格、领域术语、输出格式。
- RAG：外部知识、时效性、可引用、ACL。
- 成本：Prompt < RAG < 微调（通常）。
- 延迟：RAG 增加检索；微调可能缩短 prompt。
- 决策：先做小规模 A/B，用数据说话。

**追问**：客户说“模型不懂我们的业务”，先做什么？—— 先看是知识缺失还是行为不对：知识缺失用 RAG/继续预训练；行为/格式不对用 SFT/LoRA；别一上来就全量微调。

**深入**：[06 RAG](06_RAG检索增强生成_面试专题.md)、[02 第三章](02_大模型八股面试题_下_训练与微调.md)

## Q69 只有 2000 条数据的微调为什么也能提升准确率？微调数据集从哪来、怎么标注、规模多大合适？（小红书）

> [!NOTE]
> **速记卡**
> - **锚点**：任务窄、基座已有知识 → LoRA 只动低秩增量 → 质量覆盖比堆量重要
> - **15 秒**：2000 条能提升，通常因为任务窄、格式固定、基座已有知识，少量高质量示范就把输出掰到目标上，LoRA 只动低秩增量不破坏基座。数据来自线上日志、专家标注、规则合成、强模型生成后校验。规模没定值，风格格式 1k 到 10k 常够，关键在覆盖、质量和去重。
> - **易错**：小数据下按意图分层留出验证，要防过拟合和长尾覆盖不足，别让评测集泄漏。

**速答**：2000 条能提升，通常是因为任务**窄、格式固定、基座已具备相关知识**，少量高质量示范足以把输出分布“掰”到目标上；LoRA 只动低秩增量，不容易破坏基座。数据来源：线上日志/用户请求、专家标注、规则合成、强模型生成后人工校验。规模没有固定值：风格/格式 1k–10k 常够，领域知识 10k–100k，复杂推理要更多；关键是覆盖度、质量和去重，不是单纯堆量。

**要点**：
- 2000 条有效的条件：高质量、覆盖主要意图、标签一致。
- 风险：过拟合、长尾覆盖不足、评测集泄漏。
- 数据来源：真实分布优先，合成数据要过滤/验证。
- 标注：指南、双人复核、一致性检查。
- 规模：先小步试，看学习曲线和留出集。
- 评测：分层抽样，别只看总体准确率。

**追问**：2000 条怎么分训练/验证？—— 按意图/难度分层，留 10%–20% 做验证；小数据下交叉验证或多次种子平均更稳。

**深入**：[02 第三章](02_大模型八股面试题_下_训练与微调.md)

## Q70 强化学习训练时是调整全部权重还是只调部分权重？（RL · 工程）

> [!NOTE]
> **速记卡**
> - **锚点**：标准 RL 调 actor 全部权重 → LoRA-RL 只调低秩适配器 → 部分层效果弱
> - **15 秒**：标准 RLHF 和 GRPO 调策略的 actor 全参数，因为 RL 要改整体行为分布；critic、RM、reference 各自独立，reference 必须冻结当 KL 锚点。工程上可用 LoRA-RL，冻结基座只训低秩适配器，显存大降，适合资源受限或快速实验。只调最后几层也省成本，但不如全量或 LoRA 稳。
> - **易错**：LoRA 低秩容量有限，复杂推理上全量 RL 通常更强，但很多任务 LoRA 已够。

**速答**：标准 RLHF/GRPO 调整**策略的全部权重**（actor 全参数），因为 RL 要改变的是整体行为分布；critic、RM、reference 各自独立。工程上也可以用 **LoRA-RL**：冻结基座，只训低秩适配器，显存大幅下降，适合资源受限或快速实验；还可以只调最后几层/特定模块，但效果通常不如全量或 LoRA 稳定。选择看算力、任务难度和是否需要保留基座能力。

**要点**：
- 全量 RL：效果上限高，显存/通信成本高。
- LoRA-RL：省显存、可插拔，适合实验和小团队。
- 部分层：省成本，但可能限制策略变化。
- critic 通常独立训练，不与 actor 共享。
- reference 必须冻结，作为 KL 锚点。
- 评估：全量与 LoRA 对比任务成功率、稳定性。

**追问**：LoRA-RL 会限制推理能力提升吗？—— 可能；低秩容量有限，复杂推理任务上全量 RL 通常更强，但 LoRA 在很多任务上已足够。

**深入**：[09 推理模型](09_推理模型与测试时计算_面试专题.md)

## Q71 如何评估微调前后的提升？判断训练是否达到预期主要看哪些指标？（字节）

> [!NOTE]
> **速记卡**
> - **锚点**：固定评测协议 → 任务/行为/回归三层 → judge 校准加线上 A/B
> - **15 秒**：先固定协议，同一留出集、prompt 模板和解码参数，对比基座与微调后。指标分三层：任务看准确率、F1、pass@k、胜率；行为看格式合法率、拒答率、长度、工具正确率；回归看通用能力、安全和旧任务。再配 judge、抽检和线上 A/B，判断目标涨、回归可接受、收益划算。
> - **易错**：小样本要报置信区间；离线涨线上不涨，查分布差异和端到端评估。

**速答**：先固定评测协议：同一套留出集、同一 prompt/模板、同一解码参数，对比基座与微调后。指标分三层：**任务指标**（准确率、F1、pass@k、胜率）、**行为指标**（格式合法率、拒答率、长度、工具调用正确率）、**回归指标**（通用能力、安全、旧任务）。再加上 LLM judge + 人工抽检、线上 A/B。判断是否达到预期：看目标指标是否显著提升、回归是否可接受、以及收益/成本是否划算。

**要点**：
- 留出集要覆盖真实分布和长尾，避免和训练集重叠。
- LLM judge 要与人工校准，防位置/长度偏置。
- 小样本要报告置信区间，别被噪声骗。
- 回归：通用 benchmark、安全评测、旧任务。
- 线上：A/B、成功率、延迟、成本、人工接管率。
- 失败分析：按意图/难度切片看。

**追问**：离线涨了线上不涨怎么办？—— 检查分布差异、评测协议、延迟/成本约束；线上可能被检索、路由、用户行为稀释，要做端到端评估。

**深入**：[02 第七章](02_大模型八股面试题_下_训练与微调.md)

## Q72 微调完成后如何做工程落地——部署、精度对齐、回归验证怎么串起来？（小红书）

> [!NOTE]
> **速记卡**
> - **锚点**：合并导出 → 统一模板 → 量化部署 → 精度对齐 → 回归灰度回滚
> - **15 秒**：链路是合并导出权重、统一 tokenizer 和 chat template、按引擎量化和编译、部署到推理服务、再与训练框架对齐精度、跑任务通用安全回归、灰度观察再监控回滚。最容易出问题的是模板、特殊 token、精度和 stop 条件不一致，训练和推理对不上大多是这些。
> - **易错**：BOS/EOS、padding side、KV cache 实现和采样参数不同也会对不上，要用固定输入做 diff。

**速答**：落地链路：合并/导出权重（LoRA merge 或 adapter）→ 统一 tokenizer/chat template → 量化/编译（按目标引擎）→ 部署到推理服务（vLLM/SGLang/TRT-LLM）→ 精度对齐（与训练框架输出对比）→ 回归验证（任务集、通用集、安全集）→ 灰度/canary → 监控与回滚。最容易出问题的是模板、特殊 token、精度（BF16/FP16/量化）和 stop 条件不一致。

**要点**：
- 导出：合并 LoRA 后核对权重、config、tokenizer。
- 模板：训练与推理必须同一 chat template。
- 精度：对比 logits/生成结果，量化后跑 KL/一致率。
- 回归：自动化评测集 + 人工抽检。
- 灰度：小流量、按租户/地域，观察指标。
- 回滚：保留旧版本，一键切换。

**追问**：为什么训练和推理结果对不上？—— 常见是模板、BOS/EOS、padding side、精度、KV cache 实现、采样参数不同；要逐项对齐并用固定输入做 diff。

**深入**：[03 第七章](03_大模型推理优化与部署_面试专题.md)

---

# 四、RAG 检索增强生成

RAG 的题看起来多，其实就一条主线：**入库质量 → 召回覆盖 → 排序精度 → 生成忠实**。面试官爱问“哪一步 ROI 最高”“怎么定位是检索还是生成的问题”，就是在考你有没有按链路做归因。

## Q73 什么是 RAG？基本流程？（字节 / 京东 / 滴滴 / 美团 / 腾讯 · 必问）

> [!NOTE]
> **速记卡**
> - **锚点**：离线解析切块建索引 → 在线改写召回重排 → 拼上下文生成引用
> - **15 秒**：RAG 是检索加生成，先从外部知识库找出相关片段，再当上下文交给大模型回答。离线是解析、切块、向量化、建索引；在线是 query 改写、召回、重排、组装上下文、生成、引用。核心价值是知识可更新、可溯源、可做权限隔离，降低幻觉。
> - **易错**：RAG 和长上下文不是替代；常识创作类问题不一定需要 RAG，别无脑上。

**速答**：RAG 是“检索 + 生成”：先从外部知识库检索与问题相关的片段，再把片段作为上下文交给大模型生成答案。离线链路是解析 → 切块 → 向量化 → 建索引；在线链路是 query 改写 → 召回（向量/关键词/混合）→ 重排 → 上下文组装 → 生成 → 引用/后处理。核心价值是知识可更新、可溯源、可做权限隔离，降低幻觉。

**要点**：
- 离线：文档解析、清洗、chunk、embedding、索引、元数据/ACL。
- 在线：改写、召回、rerank、拼 prompt、生成、引用。
- 进阶：多路召回、Graph RAG、Agentic RAG、查询分解。
- 评估：召回率、命中率、忠实度、答案相关性。
- 工程：缓存、增量更新、降级、监控。
- 边界：不是所有问题都需要 RAG，常识/创作类可直接答。

**追问**：RAG 和长上下文是什么关系？—— 长上下文能塞更多材料，但检索仍负责“从海量知识里选对的”；RAG 更便宜、更可溯源，长上下文适合少量但需全局的材料。

**深入**：[06 RAG 专题](06_RAG检索增强生成_面试专题.md)

## Q74 RAG 相比微调有什么好处？什么场景用 RAG、什么场景用微调？（通用 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：RAG 知识外置可溯源 → 微调写进参数、低延迟 → 时效知识用 RAG，改行为用微调
> - **15 秒**：RAG 知识外置、更新快、可溯源、可做权限、成本低；微调把行为写进参数，推理不检索、延迟低、风格稳，但更新慢、难溯源、易遗忘。知识频繁变、要引用、权限复杂用 RAG；改风格、格式、领域语言用微调。两者可叠加：微调教怎么答，RAG 供答什么。
> - **易错**：RAG 不能完全消幻觉，召回错或模型不忠于上下文仍会编，要靠重排和拒答控制。

**速答**：RAG 的好处是知识外置、更新快、可溯源、可做权限控制、成本低；微调是把行为/知识写进参数，推理时无需检索、延迟低、风格稳定，但更新慢、难溯源、容易遗忘。场景：知识频繁变化、需要引用、文档权限复杂 → RAG；要改变说话风格、输出格式、领域语言、任务能力 → 微调；两者可以叠加：微调教“怎么答”，RAG 供“答什么”。

**要点**：
- RAG：知识密集型、时效性、合规溯源。
- 微调：行为/格式/风格、领域术语、低延迟。
- 成本：RAG 需要检索基础设施；微调需要训练和迭代。
- 混合：RAG + SFT 是常见生产方案。
- 风险：RAG 召回噪声；微调幻觉和遗忘。
- 决策：先 RAG 验证，再考虑微调。

**追问**：RAG 能完全消除幻觉吗？—— 不能；检索不到、检索错、模型不忠于上下文都会产生幻觉；要靠 rerank、引用约束、拒答和评测共同控制。

**深入**：[06 第一章](06_RAG检索增强生成_面试专题.md)

## Q75 RAG 如何缓解大模型幻觉？原理是什么？（通用 · 必问）

> [!NOTE]
> **速记卡**
> - **锚点**：从凭记忆答 → 基于证据答 → 注意力锚定可验证文本；召回错仍幻觉
> - **15 秒**：RAG 把凭记忆回答变成基于证据回答，降低编造空间。原理是外部证据进上下文，注意力锚定在可验证文本上，再配合引用、忠实度约束和无证据拒答把幻觉压下来。但它不万能，召回缺失、排序错、上下文冲突或模型不遵循证据仍会幻觉。
> - **易错**：有 RAG 还胡编，常是模型忽略上下文或检索内容本身错，要 prompt、重排、评测一起治。

**速答**：RAG 把“凭参数记忆回答”变成“基于给定证据回答”，降低了模型编造事实的空间；配合引用、忠实度约束和“无证据则拒答”，可以把幻觉压下来。原理是：外部证据进入上下文，模型的注意力被锚定在可验证文本上；同时检索结果提供出处，便于人工核验。但 RAG 不是万能：召回缺失、排序错误、上下文冲突、模型不遵循证据，仍会幻觉。

**要点**：
- 证据锚定：要求答案只基于 retrieved context。
- 引用：每个结论标来源，便于核验。
- 拒答：低置信/无召回时明确说不知道。
- 去冲突：多源冲突时按权威/时效排序。
- 评测：忠实度（faithfulness）、答案相关性、引用准确率。
- 组合：RAG + 微调 + 校验模型。

**追问**：为什么有了 RAG 还会胡编？—— 模型可能忽略上下文、过度依赖参数记忆，或检索内容本身错了；要在 prompt、rerank、评测三处一起治。

**深入**：[06 第六章 · 生成与幻觉](06_RAG检索增强生成_面试专题.md)

## Q76 文档切分（chunk）策略：粒度如何选择？切片切断关键上下文怎么办？分块大小如何界定？（通用 · 必问）

> [!NOTE]
> **速记卡**
> - **锚点**：太小丢上下文、太大掺噪声 → 300–800 token、约 10%–20% 重叠递归切 → 切断用父子块
> - **15 秒**：chunk 要平衡语义完整和检索粒度，太小上下文不足召回碎，太大噪声多命中低。常用 300 到 800 token、10% 到 20% 重叠，按标题段落句子递归切并保留元数据。切断关键上下文时用父子块，小块检索返回父块，表格代码单独处理，大小最终靠评测集调。
> - **易错**：块越大不一定召回越准，向量被平均后主题不突出，要按 recall@k 和答案质量评。

**速答**：chunk 要在“语义完整”和“检索粒度”之间平衡：太小则上下文不足、召回碎片化；太大则噪声多、命中精度低。常用 300–800 token、10%–20% overlap，按标题/段落/句子递归切分，保留元数据。切断关键上下文时用**父子块（small-to-big）**：用小块检索、返回父块；或按语义/章节切，表格/代码单独处理。大小最终要靠评测集调，不是拍脑袋。

**要点**：
- 递归切分：先按标题/段落，再按句子，最后按长度。
- overlap：防止边界信息丢失，10%–20% 常见。
- 父子块：小块高精度召回，大块补上下文。
- 语义切分：按 embedding 相似度断点，成本高。
- 结构化：表格、代码、QA 对要专门处理。
- 元数据：标题、章节、来源、权限、时间。

**追问**：chunk 越大召回越准吗？—— 不一定；大块包含更多上下文但也更多噪声，向量被“平均”后主题不突出；要按任务评测 recall@k 和最终答案质量。

**深入**：[06 第二章 · 文档处理](06_RAG检索增强生成_面试专题.md)
## Q77 向量化：为什么需要向量化？直接文本匹配为什么不够？什么是向量？（通用 · 基础）

> [!NOTE]
> **速记卡**
> - **锚点**：关键词只中字面 → 同义改写跨语言失效 → 映到稠密空间意思近就距离近
> - **15 秒**：文本匹配如 BM25 只命中字面相同的词，遇同义改写、缩写、错别字、跨语言就失效；向量化把文本映射到高维稠密空间，语义相近距离更近，支持意思匹配。向量是一组浮点数，如 768、1024 维，由 embedding 编码，常先 L2 归一化再用余弦或点积比相似。
> - **易错**：向量相似不等于语义相似，反义词、否定、数字、领域术语都可能被映射错。

**速答**：文本匹配（BM25/关键词）只能命中字面相同的词，遇到同义改写、缩略、错别字、跨语言就失效；向量化把文本映射到高维稠密空间，语义相近的文本距离更近，从而支持“意思匹配”。向量就是一组浮点数（如 768/1024 维），由 embedding 模型编码得到，通常用余弦相似度或点积衡量相近程度。

**要点**：
- 稀疏 vs 稠密：BM25 是高维稀疏词频，embedding 是低维稠密语义。
- 语义相似 ≠ 字面相似：同义句向量近，反义词也可能近（需注意）。
- 向量不是万能的：领域术语、数字、否定、长文本仍会失真。
- 混合检索：向量 + 关键词互补。
- 归一化：余弦相似度前先 L2 归一化。
- 存储：向量库 + 元数据过滤。

**追问**：为什么向量相似不一定等于语义相似？—— embedding 在通用语料上训练，领域术语可能被映射到错误区域；否定、数量、因果等结构信息也难编码，所以要混合检索和 rerank。

**深入**：[06 第三章 · 向量化与索引](06_RAG检索增强生成_面试专题.md)

## Q78 Embedding 模型如何选择？向量维度如何选择？（快手 / 腾讯 / 京东 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：先看语言领域 → 再用业务集评测 → 再权衡维度成本 → 768–1024 常够
> - **15 秒**：先看语言和领域覆盖，再看检索评测（MTEB 加业务集），最后看成本和部署。中文多语言常用 bge-m3、gte、e5、jina，闭源可用 OpenAI 或 Cohere。维度不是越高越好，768 到 1024 通常够，1536、3072 提升有限但存储检索成本更高。最终看召回率、MRR 和答案质量。
> - **易错**：换 embedding 要重建整个索引；要分清 query 和 doc 是否用同一编码器。

**速答**：先看语言/领域覆盖，再看检索评测（MTEB + 业务集），最后看成本（维度、延迟、部署）。中文/多语言常用 bge-m3、bge-large、gte、e5、jina；闭源可用 OpenAI/Cohere。维度不是越高越好：768–1024 通常够用，1536/3072 提升有限但存储和检索成本更高；支持 Matryoshka 的模型可以截断维度做性价比。最终用召回率、MRR 和端到端答案质量选，不只看榜单。

**要点**：
- 多语言：bge-m3 支持 dense/sparse/multi-vector。
- 领域：通用模型不够时用对比学习微调。
- 维度：存储 ∝ 维度 × 数量；检索延迟也随维度上升。
- 归一化：确认模型输出是否已归一化。
- 对称/非对称：query 和 doc 是否用同一编码器。
- 版本：换 embedding 要重建索引。

**追问**：什么时候需要微调 embedding？—— 领域术语多、通用模型召回差、且有标注/可构造正负对时；用对比学习（in-batch negatives、hard negatives）微调，再评估。

**深入**：[06 第三章](06_RAG检索增强生成_面试专题.md)

## Q79 向量库选型：Milvus / ES / HNSW / IVF_FLAT 的区别与适用场景？索引原理？（字节 / 美团 / 快手 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：先分数据库和索引算法 → HNSW 图快费内存、IVF 省内存靠 nprobe → Milvus 海量、ES 混合检索
> - **15 秒**：先分数据库和索引算法。Milvus 是分布式向量库，支持 HNSW、IVF、PQ，适合海量；ES 带 BM25 加向量，适合混合检索和强过滤。HNSW 是分层可导航图，查询快但内存大、建图慢；IVF_FLAT 先聚类再搜少数簇，省内存，召回靠 nprobe，越大越准越慢；PQ 压缩再省内存但损精度。
> - **易错**：别把 HNSW、IVF 当数据库，它们是索引算法；efSearch 调查询召回，efConstruction 调建图质量。

**速答**：先区分“数据库”和“索引算法”。Milvus 是分布式向量数据库，支持 HNSW/IVF/PQ/GPU，适合海量向量；ES 是搜索引擎，支持 BM25 + dense_vector，适合混合检索和强过滤；pgvector 适合已有 Postgres、中小规模。索引上：HNSW 是分层可导航小世界图，查询快、内存大、构建慢；IVF_FLAT 先聚类再搜少数簇，内存省、召回依赖 nprobe；PQ 进一步压缩向量，省内存但损精度。

**要点**：
- HNSW： $M$ 控制连接数，`efConstruction` 建图质量，`efSearch` 查询召回/延迟。
- IVF：`nlist` 簇数，`nprobe` 查询簇数；nprobe 越大越准越慢。
- PQ：把向量切段量化，压缩 4–64 倍，适合亿级。
- Milvus：云原生、分片、多索引、GPU。
- ES：倒排 + 向量，过滤/聚合强，运维成熟。
- 选型：规模、过滤需求、混合检索、团队栈。

**追问**：HNSW 为什么查询快？—— 多层图结构，上层稀疏用于快速跳转，下层稠密用于精细搜索，近似贪心遍历，复杂度接近对数级。

**深入**：[06 第三章](06_RAG检索增强生成_面试专题.md)

## Q80 能否用 Elasticsearch 做向量库？如何做向量 + 关键词混合检索（BM25 + 向量）？（京东 / 钉钉）

> [!NOTE]
> **速记卡**
> - **锚点**：dense_vector+kNN → BM25 双路各取 Top-N → RRF 融合 → rerank
> - **15 秒**：可以。ES 8.x 有 dense_vector 字段和 kNN 检索，能和 BM25 组合；混合检索两路各取 Top-N，再用 RRF 或加权分数融合，最后 rerank。ES 优势是过滤、聚合、运维成熟，适合已有 ES 的团队；劣势是超大规模向量性能和成本不如专用库，亿级要考虑 Milvus。
> - **易错**：注意过滤和 ANN 的交互，先过滤缩小范围；num_candidates 控制召回质量。

**速答**：可以。ES 8.x 提供 `dense_vector` 字段和 kNN 检索，能和 BM25 查询组合；混合检索通常两路各取 Top-N，再用 RRF 或加权分数融合，最后 rerank。ES 的优势是过滤、聚合、运维成熟，适合已有 ES 的团队；劣势是超大规模向量性能和成本不如专用向量库。

**要点**：
- 字段：`dense_vector` + `dims` + `similarity`（cosine/dot/l2）。
- kNN：`knn` 查询，`num_candidates` 控制召回质量。
- 混合：BM25 与 kNN 分别检索，RRF 融合排名。
- 过滤：`filter` 先缩小范围，注意过滤与 ANN 的交互。
- 规模：百万级以内较舒适，亿级考虑 Milvus。
- 一致性：索引刷新、副本、更新策略。

**追问**：RRF 为什么适合融合？—— 它只用排名不用分数，避免 BM25 和向量分数尺度不一致的问题；实现简单、鲁棒。

**深入**：[06 第四章 · 检索策略](06_RAG检索增强生成_面试专题.md)

## Q81 混合检索的召回率 / 精确率如何评估，权重如何设置？RRF 的 K 值调大还是调小？（京东 / 美团 · 进阶）

> [!NOTE]
> **速记卡**
> - **锚点**：分路评 recall/precision → 权重可网格或按 query 类型 → RRF 无权重，K 大更平滑
> - **15 秒**：评估用带标注的 query–doc 对，算 recall@k、precision@k、MRR、nDCG，分别看向量路、关键词路、融合后的指标定位贡献。权重可用网格搜索或按查询类型动态调；RRF 不用权重，得分是各路 1/(K+rank) 之和。K 越大越均衡，K 越小越强调头部，常用 60。
> - **易错**：不能只看融合后总分，会掩盖单路问题；RAG 更关心召回，重排才看精确率。

**速答**：评估用带标注的 query–doc 对，算 recall@k、precision@k、MRR、nDCG；分别看向量路、关键词路、融合后的指标，定位每一路的贡献。权重可以网格搜索、按验证集调，或用学习排序；RRF 不需要权重，公式是 $\sum 1/(k+\mathrm{rank})$。K 越大，排名差异被压平、各路更均衡；K 越小，越强调头部结果。常用 K=60，具体要看数据。

**要点**：
- recall@k：相关文档有多少进了前 k；RAG 更关心召回。
- precision@k：前 k 有多少相关；rerank 阶段更关心。
- MRR/nDCG：考虑排名位置。
- 权重：按 query 类型动态调（术语多偏 BM25，语义多偏向向量）。
- RRF K：大→平滑，小→头部敏感。
- 评估要分桶：短 query、长 query、术语、口语。

**追问**：为什么不能只看融合后的总分？—— 融合会掩盖单路问题；要拆开看每路的召回和排序，才能知道该改 embedding、分词还是权重。

**深入**：[06 第四章](06_RAG检索增强生成_面试专题.md)

## Q82 为什么需要 Rerank？什么情况下可以不接？双向量召回 vs 单向量召回？（京东 / 快手 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：双塔召回快但精度有限 → cross-encoder 精排准但慢 → 快召回准重排各司其职
> - **15 秒**：召回用双塔或 ANN 追快，query 和 doc 分开编码精度有限；重排用 cross-encoder 把两者拼一起打分，能建模细粒度交互，提升 Top-K 精度。可以不加的情况：召回已够准、延迟极紧、候选少或成本敏感。双向量召回是各一个向量做内积，快；单向量常指多向量，准但贵。
> - **易错**：重排候选常取 20 到 100，太多延迟高；评估要看加前后 nDCG 和答案质量。

**速答**：召回阶段用双塔/ANN 追求快，query 和 doc 分开编码，精度有限；rerank 用 cross-encoder 把 query 和 doc 拼在一起打分，能建模细粒度交互，显著提升 Top-K 精度。可以不加 rerank 的情况：召回已经足够准、延迟预算极紧、候选很少、或成本敏感。双向量召回通常指 query 和 doc 各一个向量做内积（双塔），单向量召回多指多向量/ColBERT 或统一编码，前者快、后者准但贵。

**要点**：
- 双塔：离线编码 doc，在线编码 query，ANN 检索；快。
- Cross-encoder：在线联合编码，准但慢，只适合少量候选。
- ColBERT：多向量 late interaction，折中。
- rerank 候选数：20–100 常见，太多延迟高。
- 不接 rerank：延迟敏感、召回已好、候选少。
- 评估：加 rerank 前后的 nDCG/答案质量。

**追问**：rerank 模型怎么选？—— 看语言/领域、最大长度、延迟；bge-reranker、Cohere Rerank 常用；最好在业务集上评估，不只看榜单。

**深入**：[06 第五章 · 重排](06_RAG检索增强生成_面试专题.md)

## Q83 Query 改写 / 问题拆分的意义与实现？针对模糊提问如何精准检索、如何识别问题模糊度？（携程 / 美团）

> [!NOTE]
> **速记卡**
> - **锚点**：口语省略指代 → 改写补全拆分并行查 → 信息不足就追问澄清
> - **15 秒**：用户 query 常口语化、省略、含指代，直接检索命中低；改写把它变成适合检索的形式，做同义扩展、补上下文、拆子问题、HyDE、多 query 并行。模糊度可用分类器或 LLM 判断信息是否足够，不够就追问而不是硬检索。实现是 LLM 加规则加检索反馈，保留原 query 兜底。
> - **易错**：改写可能改变用户意图，要约束只做检索友好化，并保留原始 query 一路召回兜底。

**速答**：用户 query 往往口语化、省略、含指代，直接检索命中率低；改写把它变成更适合检索的形式：同义扩展、补全上下文、拆成子问题、生成假设答案（HyDE）、多 query 并行。模糊度识别可以用分类器/LLM 判断“信息是否足够”，不够就追问澄清，而不是硬检索。实现上通常 LLM + 规则 + 检索反馈结合。

**要点**：
- 改写：去口语、补实体、同义词、缩写展开。
- 拆分：多跳/对比/复合问题拆成子问题。
- HyDE：先生成假设答案再检索，适合语义匹配。
- 多 query：并行召回再融合，提升覆盖率。
- 澄清：缺实体/时间/范围时主动追问。
- 风险：改写引入幻觉，要保留原 query 兜底。

**追问**：改写会不会改变用户意图？—— 会；要在 prompt 里约束“只做检索友好化，不改变意图”，并保留原始 query 一路召回做兜底。

**深入**：[06 第四章](06_RAG检索增强生成_面试专题.md)

## Q84 如何评估 RAG 效果？准确率 / TopK 命中率如何量化？评测集从哪来、需要多少数据？（字节 / 阿里 / 京东 · 必问）

> [!NOTE]
> **速记卡**
> - **锚点**：检索/生成/端到端三层 → 命中率=前 K 有相关文档的 query 占比 → 日志采样 100–500 起步
> - **15 秒**：分三层评：检索看 recall@k、命中率、MRR、nDCG；生成看忠实度、答案相关性和上下文精度；端到端看答案正确率和人工胜率。Top-K 命中率是前 K 个里至少有一个相关文档的 query 比例。评测集从真实日志采样加专家标注，100 到 500 条起步，按意图分层定期更新。
> - **易错**：检索更看 recall 不只看 precision，因为要喂给生成；judge 要校准并配人工抽检。

**速答**：分三层评：**检索层**（recall@k、hit rate、MRR、nDCG）、**生成层**（faithfulness、answer relevance、context precision/recall）、**端到端**（答案正确率、人工胜率）。Top-K 命中率 = 前 K 个结果中包含至少一个相关文档的 query 比例；准确率要按任务定义（答案匹配/LLM judge/人工）。评测集从真实日志采样 + 专家标注，100–500 条起步，按意图/文档类型分层，定期更新。

**要点**：
- 检索：recall@k 比 precision 更关键，因为要喂给生成。
- 生成：RAGAS 的 faithfulness/answer relevancy/context precision。
- 端到端：LLM judge 要校准，最好加人工抽检。
- 数据：真实 query、覆盖长尾、标注 gold doc 和答案。
- 规模：100–500 可做迭代，几千更稳。
- 更新：业务变化后重新采样，防过拟合。

**追问**：没有标注数据怎么办？—— 先用 LLM 合成 query–doc 对做粗评，再人工抽检；或用“oracle context”对比，先定位检索还是生成的问题。

**深入**：[06 第七章 · RAG 评估](06_RAG检索增强生成_面试专题.md)

## Q85 RAG 回答错误时如何定位是检索问题还是生成问题？（钉钉 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：人工塞正确文档试答 → 答对是检索问题 → 还错是生成问题 → 错误分型
> - **15 秒**：做上下文消融，把人工确认正确的文档直接塞给模型，答对说明是检索或排序问题；还错说明是生成、提示或模型问题。再看正确文档在不在召回、排名、有无截断，引用是否支持答案。最后把错误分型：未召回、召回错、排序低、上下文冲突、模型不忠实。
> - **易错**：oracle context 也答错时问题在生成侧，先换更强模型或更严 prompt 验证。

**速答**：做**上下文消融**：把人工确认正确的文档直接塞给模型（oracle context），如果答对了，说明是检索/排序问题；如果还错，说明是生成/提示/模型问题。再看检索结果里有没有正确文档、排名多少、是否被截断；检查引用是否支持答案；最后看 prompt 是否要求“只基于上下文”。把错误分型：未召回、召回错、排序低、上下文冲突、模型不忠实。

**要点**：
- oracle context 是最快的归因实验。
- 看 recall@k：正确文档在不在前 k。
- 看 rerank：正确文档排名是否被压低。
- 看上下文：是否被 chunk 截断/拼接错。
- 看生成：是否忽略证据、编造引用。
- 分型统计，按占比排优先级。

**追问**：如果 oracle context 也答错呢？—— 问题在生成侧：prompt 约束、模型能力、上下文过长/冲突、解码参数；先换更强模型/更严格 prompt 验证。

**深入**：[06 第七章](06_RAG检索增强生成_面试专题.md)

## Q86 术语归一化为什么需要？（携程）

> [!NOTE]
> **速记卡**
> - **锚点**：同一实体多种写法 → 关键词漏召回、向量被拆散 → 映射到标准形式
> - **15 秒**：同一实体有全称、缩写、别名、错别字、中英文多种写法，不归一化会让关键词召回漏、向量空间被拆散。归一化把 query 和文档里的术语映射到标准形式，用同义词词典、实体链接、缩写展开、大小写全半角逐简，入库和查询两侧都要做。旅游电商这类领域尤其重要。
> - **易错**：归一化可能误伤同名不同实体，要用上下文或实体链接消歧并保留原文兜底。

**速答**：同一实体有多种写法（全称/缩写/别名/错别字/中英文），不归一化会导致关键词召回漏、向量空间被拆散。归一化把 query 和文档里的术语映射到标准形式：同义词词典、实体链接、缩写展开、大小写/全半角/繁简转换。对旅游、电商这种 SKU/地名/航司名复杂的领域尤其重要。

**要点**：
- 词典：领域同义词、别名、缩写表。
- 实体链接：把 mention 链到知识库实体。
- 文本规范化：大小写、全半角、繁简、标点。
- 入库和查询两侧都要做，保持一致。
- 与 embedding 配合：归一化后再编码。
- 评估：术语类 query 的召回提升。

**追问**：归一化会不会误伤？—— 会，比如同名不同实体；要用上下文/实体链接消歧，并保留原始文本做兜底召回。

**深入**：[06 第二章](06_RAG检索增强生成_面试专题.md)

## Q87 RAG 知识入库流程？增量更新耗时在哪些环节？知识库如何持续保鲜？（字节 / 快手 / 美团）

> [!NOTE]
> **速记卡**
> - **锚点**：上传校验解析切块 → 元数据 ACL embedding 写索引 → 耗时在解析和 embedding → 保鲜靠事件、TTL、版本
> - **15 秒**：入库是上传、格式校验、解析、清洗、切块、元数据和 ACL 标注、embedding、写索引。增量按内容哈希或 CDC 识别变更，只重跑受影响文档，耗时主要在解析尤其是 PDF 和 OCR，以及 embedding。保鲜靠事件驱动更新、TTL、版本化索引、定期全量校验和失效通知。
> - **易错**：增量不能只追加，删除修改后旧块还在索引会脏召回，要 upsert 加失效且保证原子性。

**速答**：入库流程：上传 → 病毒/格式校验 → 解析（PDF/OCR/表格）→ 清洗 → 切块 → 元数据/ACL 标注 → embedding → 写索引 → 缓存。增量更新按内容哈希/CDC 识别变更，只重跑受影响文档；耗时主要在解析（尤其 PDF/OCR）和 embedding，索引写入次之。保鲜靠事件驱动更新、TTL、版本化索引、定期全量校验和失效通知。

**要点**：
- 解析是最大变量：扫描件、复杂版式、表格。
- 去重：文档级/块级哈希，防重复索引。
- 增量：变更检测 + 局部重建 + 原子切换。
- 版本：collection alias 切换，支持回滚。
- 保鲜：源系统 webhook、定时抓取、TTL。
- 监控：入库延迟、失败率、索引新鲜度。

**追问**：为什么增量更新不能只追加？—— 文档删除/修改后旧块还在索引里会造成脏召回；必须支持删除和更新（upsert + 失效），并保证原子性。

**深入**：[06 第八章 · 工程与性能](06_RAG检索增强生成_面试专题.md)

## Q88 Graph RAG 和 Agentic RAG 是什么？（快手 · 新热点）

> [!NOTE]
> **速记卡**
> - **锚点**：Graph RAG 抽实体关系图 → Agentic RAG 让 Agent 自己查 → 前者强结构，后者强决策
> - **15 秒**：Graph RAG 先把文档抽成实体关系图，再做社区摘要或图遍历，擅长全局、关系型、多跳问题，但构建成本高。Agentic RAG 把检索交给 Agent，它自己决定查什么、查几次、用什么工具，支持多跳和反思。前者强在结构化知识，后者强在动态决策，两者可结合。
> - **易错**：文档少、单跳事实为主、图维护成本高于收益时，别上 Graph RAG，先用向量加重排。

**速答**：Graph RAG 先把文档抽成实体–关系图（或知识图谱），再做社区摘要/图遍历，擅长回答“全局性、关系型、多跳”问题；Agentic RAG 把检索交给 Agent：它自己决定查什么、查几次、用哪个工具，支持多跳、反思和工具组合。前者强在结构化知识，后者强在动态决策；两者可以结合：Agent 调图查询 + 向量检索。

**要点**：
- Graph RAG：实体抽取、关系构建、社区检测、摘要；成本高。
- 适合：跨文档关系、全局主题、谁和谁相关。
- Agentic RAG：query planning、多轮检索、工具调用、反思。
- 适合：复杂多跳、需要实时工具、开放域。
- 风险：图构建错误传播；Agent 循环和成本。
- 评估：多跳准确率、覆盖率、延迟/成本。

**追问**：什么时候不该上 Graph RAG？—— 文档量小、问题以单跳事实为主、图构建维护成本高于收益时；先用向量 RAG + rerank，不够再上图。

**深入**：[06 第一章](06_RAG检索增强生成_面试专题.md)、[C Agent 八股](C_AI_Agent面试题与八股文.md)
## Q89 RAG 的数据安全 / 隐私泄露问题如何解决？（字节 / 蚂蚁 · 合规）

> [!NOTE]
> **速记卡**
> - **锚点**：权限/加密/脱敏/审计四层 → ACL 检索前裁剪 → 检索内容当不可信数据防注入
> - **15 秒**：四层防护：权限做文档级和块级 ACL、租户隔离、行级过滤，检索前就裁剪；加密做传输和存储；脱敏在入库和输出前做 PII 识别掩码；审计留痕。还要防间接提示注入，文档里可能藏恶意指令，检索内容当不可信数据，不能当系统指令执行。
> - **易错**：不能先召回再过滤，越权内容已进上下文，可通过答案引用甚至 token 长度侧信道泄露。

**速答**：四层防护：**权限**（文档级/块级 ACL、租户隔离、行级过滤，检索前就裁剪）、**加密**（传输 TLS、存储加密、密钥管理）、**脱敏**（入库和输出前做 PII 识别与掩码）、**审计**（谁在何时检索/生成了什么，留痕可追溯）。还要防“间接提示注入”——文档里可能藏恶意指令，检索内容要当作不可信数据，不能直接当系统指令执行。

**要点**：
- ACL 前置：向量库 metadata filter / 独立命名空间。
- 多租户：物理或逻辑隔离，防跨租户召回。
- PII：正则 + NER + 模型，入库脱敏、日志脱敏。
- 引用：只展示用户有权限的片段。
- 审计：query、召回 doc id、生成结果、用户身份。
- 合规：数据驻留、保留期限、删除权。

**追问**：为什么不能“先召回再过滤”？—— 越权内容已经进入模型上下文，可能通过答案、引用甚至 token 长度侧信道泄露；必须在检索阶段就按权限裁剪。

**深入**：[08 智能体隐私](08_智能体隐私与情境完整性_面试专题.md)、[06 第八章](06_RAG检索增强生成_面试专题.md)

## Q90 RAG 服务降级策略如何设计，哪些场景触发降级？（京东 · 工程）

> [!NOTE]
> **速记卡**
> - **锚点**：检索超时/空召回/过载触发 → 缓存、BM25、小模型、FAQ、拒答逐级降级 → 可观测可恢复
> - **15 秒**：先定义触发条件：检索超时失败、向量库不可用、召回为空、置信度低、QPS 过载、索引更新中。降级分层：缓存，退化为关键词检索，换小模型，返回静态 FAQ，最后拒答并转人工。关键是降级可观测可恢复，还要告诉用户是简化结果，不能悄悄给错答案。
> - **易错**：降级时必须告知用户，透明度影响信任，合规场景要说明答案来源受限。

**速答**：先定义触发条件：检索超时/失败、向量库不可用、召回为空、置信度低、QPS 过载、索引更新中。降级手段分层：缓存答案 → 退化为 BM25/关键词 → 换小模型/短上下文 → 返回静态 FAQ/知识卡片 → 明确拒答并建议人工。关键是**降级要可观测、可恢复**，并且不能悄悄给出错误答案。

**要点**：
- 超时：检索/rerank/生成分别设 deadline。
- 熔断：连续失败打开断路器，定期半开探测。
- 缓存：高频问题缓存答案 + 引用。
- 兜底：关键词检索、FAQ、人工入口。
- 提示：告知用户“当前为简化结果”。
- 恢复：健康检查通过后逐步放量。

**追问**：降级时要不要告诉用户？—— 要；透明度影响信任，且合规场景必须说明答案来源受限。

**深入**：[06 第八章](06_RAG检索增强生成_面试专题.md)

## Q91 为什么要做多路（向量 + 关键词 + 层级）召回？每一路的优缺点和 bad case 分别是什么？最初的设计初衷是解决什么实际问题？（字节 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：单路各有盲区 → 向量管语义、关键词管字面、层级管结构 → 多路互补覆盖再融合
> - **15 秒**：单路有盲区：向量擅长语义但怕精确术语数字，关键词擅长字面但怕同义改写，层级召回按章节父子补上下文但怕结构缺失。多路召回就是互补覆盖，不同信号各取 Top-N 再融合。bad case：向量把苹果公司和水果混一起，关键词漏掉退款流程，层级在无标题文档失效。
> - **易错**：多路不一定比单路好，某路长期贡献低会增加成本和噪声，要用消融证明增量价值。

**速答**：单路召回有盲区：向量擅长语义但怕精确术语/数字/代码，关键词擅长字面但怕同义改写，层级/结构召回擅长按章节/父子关系补上下文但怕结构缺失。多路召回是为了**互补覆盖**：同一 query 用不同信号各取 Top-N，再融合。bad case：向量把“苹果公司”和“苹果水果”混在一起；关键词漏掉“怎么退货”和“退款流程”；层级召回在无标题文档上失效。

**要点**：
- 向量：语义泛化好；对稀有词、否定、数字弱。
- 关键词：精确匹配强；同义/口语弱。
- 层级：保留章节/父子上下文；依赖文档结构。
- 融合：RRF/加权，去重，按 query 类型调权。
- 评估：分路看 recall，融合看最终指标。
- 成本：多路增加延迟和索引维护。

**追问**：多路一定比单路好吗？—— 不一定；如果某一路长期贡献很低，会增加成本和噪声，要用消融实验证明每一路的增量价值。

**深入**：[06 第四章](06_RAG检索增强生成_面试专题.md)

## Q92 多路召回结果冲突时怎么确定 Top？RRF 具体怎么融合三路结果？（字节 · 进阶）

> [!NOTE]
> **速记卡**
> - **锚点**：按 ID 去重 → 各路 1/(k+rank) 求和 → 按总分排 → 冲突按权威/新/一致裁决
> - **15 秒**：先按文档或块 ID 去重，再用 RRF 融合排名，每个结果得分是各路 1/(k+rank) 之和，按总分排序；也可加权分数融合但要先归一化。同一事实不同值时按权威、时效、来源一致性裁决，必要时并列标来源。RRF 只看排名不用调尺度，三路各取 Top-N 融合后取 Top-M。
> - **易错**：RRF 的 K 大更平滑更均衡、K 小更强调头部，常从 60 起步在验证集上调。

**速答**：先按文档/块 ID 去重，再用 RRF 融合排名：每个结果得分 $\sum_i 1/(k+\mathrm{rank}_i)$，按总分排序；也可以加权分数融合，但要先归一化。冲突（同一事实不同值）时按权威性、时效性、来源一致性裁决，必要时在答案里并列展示并标注来源。RRF 不需要调分数尺度，工程上最稳。

**要点**：
- RRF 只看排名，避免 BM25/向量分数不可比。
- 三路各自 Top-N（如 50），融合后取 Top-M。
- 去重：doc id + chunk 内容哈希。
- 权重：可按 query 类型动态调。
- 冲突：权威 > 新 > 多源一致。
- 可解释：保留每路排名供调试。

**追问**：RRF 的 K 怎么选？—— K 大更平滑、各路均衡；K 小更强调头部。常从 60 起步，在验证集上调。

**深入**：[06 第四章](06_RAG检索增强生成_面试专题.md)

## Q93 召回了 30 条但上下文只放得下 6 条，你怎么取舍？（字节 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：rerank 精排 → 去重加 MMR 多样性 → 按 token 预算装入 → 覆盖问题而非只看分
> - **15 秒**：先 rerank 把最相关的排前面，再做去重和 MMR 多样性，按 token 预算装入。优先留能直接回答的块，其次留补充定义约束的块，砍掉重复和低分，必要时用父子块，小块命中装父块摘要。标准是覆盖问题所需信息，不是单纯分数高，装不下就说明依据有限。
> - **易错**：不能只取分数最高 6 条，高分块可能高度重复，覆盖不了问题的多个方面。

**速答**：先 rerank 把最相关的排前面，再做**去重 + 多样性（MMR）**，按 token 预算装入；优先保留能直接回答问题的块，其次保留补充上下文/定义/约束的块，砍掉重复和低分块。必要时用父子块：小块命中、装父块摘要。取舍标准是“覆盖问题所需信息”，不是单纯分数高。

**要点**：
- rerank：cross-encoder 精排。
- 去重：相似块合并。
- MMR：相关性 + 多样性，防同类信息堆叠。
- 预算：按 token 而非条数。
- 结构：保留标题/来源，方便模型理解。
- 兜底：装不下就在答案里说明依据有限。

**追问**：为什么不能只取分数最高的 6 条？—— 高分块可能高度重复，覆盖不了问题的多个方面；要兼顾相关性和信息覆盖。

**深入**：[06 第五章](06_RAG检索增强生成_面试专题.md)

## Q94 带权限的知识库，是 ACL 先过滤再召回，还是先召回再过滤？越权召回怎么做监控、怎么验证数据没被越权访问？（字节 · 安全）

> [!NOTE]
> **速记卡**
> - **锚点**：必须先过滤再召回 pre-filter → 审计加 canary 监控 → 多角色端到端验证
> - **15 秒**：必须先过滤再召回，向量检索时带用户和租户权限条件，只在可见子集里做 ANN。先召回再过滤会让越权内容进候选甚至上下文，有泄露和侧信道风险。监控靠审计日志记 query、doc id、用户和权限决策，加 canary 文档和红队；验证用不同角色端到端测召回与 ACL 一致。
> - **易错**：过滤条件太复杂会拖慢检索，用分区命名空间把权限前置或为高频组合建独立索引。

**速答**：必须**先过滤再召回**（pre-filter）：在向量检索时带上用户/租户的权限条件，只在该用户可见的子集里做 ANN；先召回再过滤会导致越权内容进入候选、甚至进入上下文，存在泄露和侧信道风险。监控靠审计日志（query、召回 doc id、用户、权限决策）、canary 文档、红队测试和定期权限回归；验证要构造不同角色账号做端到端测试，确认召回集合与 ACL 一致。

**要点**：
- pre-filter：metadata filter / 分区 / 独立索引。
- 权限模型：RBAC/ABAC，文档级/块级。
- 审计：每次检索记录权限决策。
- Canary：埋入只对特定角色可见的文档，检测越权。
- 测试：多角色、多租户、边界权限。
- 侧信道：条数、引用、错误信息都可能泄露。

**追问**：过滤条件很复杂会不会拖慢检索？—— 会；用分区/命名空间把权限维度前置，或为高频权限组合建独立索引，平衡安全与性能。

**深入**：[08 智能体隐私](08_智能体隐私与情境完整性_面试专题.md)

## Q95 为什么 Top-K 不能设得过大？切完 chunk 之后 Top-K 应该怎么选？（通用 · 调参）

> [!NOTE]
> **速记卡**
> - **锚点**：K 太大掺噪声 lost-in-the-middle → 先看 recall@k 找饱和点 → 重排后取 3–8 条
> - **15 秒**：Top-K 太大有三个问题：噪声和重复稀释关键信息、上下文成本和延迟上升、无关内容诱导跑偏。Top-K 由评测决定，先看 recall@k 曲线找召回饱和点，再在重排后取 3 到 8 条。chunk 越小 k 可适当大，chunk 越大 k 要小，最终按 token 预算和答案质量调。
> - **易错**：recall@50 可能很高但不必全给生成；重要内容别放中间，模型对中间信息最不敏感。

**速答**：Top-K 太大有三个问题：噪声和重复内容稀释关键信息（lost-in-the-middle）、上下文成本和延迟上升、以及无关内容诱导模型跑偏。Top-K 应由评测决定：先看 recall@k 曲线，找到召回饱和点，再在 rerank 后取 3–8 条；chunk 越小，k 可以适当大；chunk 越大，k 要小。最终按 token 预算和答案质量调。

**要点**：
- 先保证召回：recall@50 可能很高，但不必全给生成。
- rerank 后只留高分且不重复的块。
- 关注位置：重要内容放前面/后面，别放中间。
- 预算：prompt token 上限决定最多几条。
- 任务：事实问答 k 小；综述/多跳 k 大。
- 评估：k 变化对答案质量的影响曲线。

**追问**：Top-K 和 chunk 大小是什么关系？—— 总上下文预算固定时，chunk 越小、k 越大；但要防止碎片化导致语义不完整。

**深入**：[06 第五章](06_RAG检索增强生成_面试专题.md)

## Q96 RAG 无召回 / 召回不准时，除了换 Embedding 还有哪些解法？召不回时应该怎么回复用户？（小鹏 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：先查解析切块 → 改写、混合检索、归一化、查过滤条件 → 召不回就拒答加澄清转人工
> - **15 秒**：先别急着换 embedding，查解析切块是否丢信息，query 是否要改写，要不要加关键词或混合检索，过滤条件是否过严，术语是否要归一化。召不回时不要硬编，明确说没找到资料，给出原因和下一步，如换问法、提供文档、转人工，必要时给通用建议并标注。
> - **易错**：用 oracle 文档测试区分知识库没有还是检索没找到，塞对文档能答对就是检索问题。

**速答**：先别急着换 embedding。检查解析/切块是否丢了关键信息、query 是否需要改写、是否该加关键词/混合检索、过滤条件是否过严、术语是否要归一化、是否需要多跳/联网。召不回时不要硬编：明确告诉用户“没有找到可靠资料”，给出可能原因和下一步（换个问法、提供文档、转人工），必要时给通用建议但标注非知识库内容。

**要点**：
- 解析：PDF 表格/扫描件常丢内容。
- 切块：太大/太小、边界切断。
- 改写：补实体、同义扩展、拆分。
- 混合：BM25 补精确词。
- 过滤：权限/时间/类型是否误杀。
- 兜底：拒答 + 澄清 + 人工。

**追问**：怎么区分“知识库没有”还是“检索没找到”？—— 用 oracle 文档测试：如果人工塞入正确文档能答对，说明是检索问题；否则可能是知识缺失。

**深入**：[06 第四章、第七章](06_RAG检索增强生成_面试专题.md)

## Q97 如何定位一次具体的检索失败案例？只有两天时间要把命中率从 60% 提到 90%，你先动哪里？（通用 · 实战）

> [!NOTE]
> **速记卡**
> - **锚点**：复现看全链路日志 → 统计失败类型 → 先修解析切块 → 混合重排、改写 → 最后换 embedding
> - **15 秒**：先复现保留完整链路日志，再分层消融，用 oracle context 判断是检索还是生成，看正确文档在不在候选、排名多少、哪步丢掉。两天内先修解析切块，很多失败是内容没入库或切碎；再加混合检索和重排，再改写归一化，最后才换 embedding。
> - **易错**：别等完美评测集，先用 100 到 200 条真实失败样本做快速集边改边测。

**速答**：先复现并保留完整链路日志：query、改写、各路召回、分数、rerank、最终上下文。然后做分层消融：换 oracle context 判断是检索还是生成；看正确文档在不在候选、排名多少、被哪一步丢掉。两天提升命中率，优先级是：**修解析/切块**（很多失败是内容根本没入库或切碎）→ **加混合检索 + rerank** → **query 改写/术语归一化** → 最后才换 embedding。每一步都用评测集量化增量。

**要点**：
- 先统计失败类型：未入库、未召回、排序低、被截断、生成错。
- 解析和切块往往 ROI 最高。
- 混合检索补关键词盲区。
- rerank 提升 Top 精度。
- 改写提升 query 覆盖。
- 换 embedding 成本最高，放最后。

**追问**：两天够做完整评测吗？—— 先用 100–200 条真实失败样本做快速集，边改边测；不要等完美评测集。

**深入**：[06 第七章](06_RAG检索增强生成_面试专题.md)

## Q98 为什么向量相似不一定等于语义相似？垂直领域的专业术语会不会让 Embedding 效果下降，怎么办？（小红书 / 字节 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：embedding 学分布相似非逻辑 → 垂直术语稀疏会漂移 → 微调加混合加归一化加重排
> - **15 秒**：embedding 在通用语料学的是分布相似，不是逻辑语义，反义词、否定、数字、因果、领域术语都可能映射错；垂直术语在通用语料稀疏，模型没学过，向量会漂移。解法是领域语料对比微调 embedding、混合 BM25 补精确术语、术语归一化和查询扩展、加重排。
> - **易错**：很多时候不用微调：混合检索加重排加术语归一化就能补大部分，先做满再考虑微调。

**速答**：embedding 是在通用语料上学的“分布相似”，不是真正的逻辑语义：反义词、否定、数字、因果、领域术语都可能被映射错；垂直领域术语在通用语料里稀疏，模型没学过，向量会漂移。解决办法：领域语料继续训练/对比学习微调 embedding、混合 BM25 补精确术语、术语归一化与查询扩展、加 rerank、构造领域 hard negatives 评估。

**要点**：
- 通用模型的盲区：缩写、型号、内部黑话。
- 微调：query–doc 正对 + in-batch/hard negatives。
- 混合检索：术语走关键词，语义走向量。
- 归一化：别名词典、实体链接。
- 评估：领域集上的 recall/MRR，而非通用榜单。
- 成本：微调 + 重建索引，要评估收益。

**追问**：不微调 embedding 能不能解决？—— 很多时候可以：混合检索 + rerank + 术语归一化就能补大部分；先把这些做满，再考虑微调。

**深入**：[06 第三章](06_RAG检索增强生成_面试专题.md)

## Q99 文档频繁更新时，如何保证向量索引与原文一致？增量更新的耗时主要花在哪些环节？（小红书 · 工程）

> [!NOTE]
> **速记卡**
> - **锚点**：哈希/CDC 检测变更 → 版本化 collection 加 alias 原子切换 → 删除同步防脏召回 → 耗时在解析和 embedding
> - **15 秒**：用内容哈希或 CDC 检测变更，按文档粒度 upsert 和 delete，索引写入用版本化 collection 加 alias 原子切换，保证读到一致快照；删除必须同步删向量防脏召回。耗时主要在解析尤其是 PDF 和 OCR、切块、embedding 和索引合并，解析和 embedding 是大头，可用缓存和只重算变更块优化。
> - **易错**：不能原地更新向量，查询会读到半新半旧数据，版本化加原子切换还能方便回滚。

**速答**：用内容哈希/CDC 检测变更，按文档粒度 upsert/delete，索引写入用版本化 collection + alias 原子切换，保证读到的是一致快照；删除必须同步删向量，防脏召回。增量耗时主要在解析（PDF/OCR/表格）、切块、embedding 和索引合并；解析和 embedding 通常是大头，可用缓存、批处理、只重算变更块来优化。

**要点**：
- 变更检测：文件哈希、更新时间、CDC。
- 原子性：新索引构建完成后切 alias。
- 删除：软删标记 + 定期清理。
- 增量：只重跑变更文档/块。
- 缓存：解析结果、embedding 结果复用。
- 监控：新鲜度延迟、失败重试、积压。

**追问**：为什么不能直接原地更新向量？—— 更新过程中查询可能读到半新半旧的数据；版本化 + 原子切换能保证一致性，也方便回滚。

**深入**：[06 第八章](06_RAG检索增强生成_面试专题.md)

## Q100 长文档跨章节、召回片段指向其他文档时如何切分与召回？跨窗口多轮对话怎么保证还能召回前文内容？（字节 / 小红书 · 进阶）

> [!NOTE]
> **速记卡**
> - **锚点**：结构感知切分加父子块 → 引用实体链接二跳召回 → 多轮用历史改写 query 加会话记忆
> - **15 秒**：跨章节用结构感知切分加父子块加元数据链接，按标题层级切并保留章节路径，小块检索父块补；片段提到其他文档时用实体或引用链接做二跳召回。多轮对话用最近几轮加会话摘要改写 query，必要时检索历史，关键实体和约束要显式保留。
> - **易错**：每轮都检索历史太贵，只对需要上下文的 query 做历史检索，用摘要实体表降 token。

**速答**：跨章节用**结构感知切分 + 父子块 + 元数据链接**：按标题层级切，保留章节路径；小块检索、父块补上下文；片段提到其他文档时用实体/引用链接做二跳召回。多轮对话则把历史压缩成查询上下文：用最近几轮 + 会话摘要改写当前 query，必要时对历史做检索（memory RAG），并把关键实体/约束显式保留。

**要点**：
- 结构：标题路径、章节编号、表格标题。
- 父子块：小块召回，父块生成。
- 二跳：引用/实体链接扩展到相关文档。
- 多轮：query 改写融合历史，消解指代。
- 会话记忆：摘要 + 关键实体表。
- 评估：跨文档/多轮专项集。

**追问**：多轮里每轮都检索历史会不会很贵？—— 会；只对需要上下文的 query 做历史检索，并用摘要/实体表降低 token。

**深入**：[06 第二章、第四章](06_RAG检索增强生成_面试专题.md)
## Q101 知识图谱和向量检索如何配合？是先查图库再查向量库，还是反过来？图谱是初期就上还是等向量库扛不住再上？（RAG · 架构）

> [!NOTE]
> **速记卡**
> - **锚点**：向量先行找入口 → 图谱补关系多跳 → 顺序看问题类型 → 向量扛不住再上图
> - **15 秒**：常见是向量先行、图谱增强，先用向量或关键词找到入口实体和文档，再用图谱做关系扩展、多跳和约束校验；也可先从 query 抽实体查图再用向量补细节。顺序看问题类型：事实定位偏向量，关系多跳先图。图谱别初期上，成本高，等向量不够再引入。
> - **易错**：图谱最大的坑是实体对齐和关系抽取错误会沿多跳传播，图越复杂越难评估。

**速答**：常见是**向量先行、图谱增强**：先用向量/关键词找到入口实体和文档，再用图谱做关系扩展、多跳和约束校验；也可以反过来，先从 query 抽实体查图，拿到候选后再用向量补细节。顺序取决于问题类型：事实定位偏向量，关系/多跳先图。图谱不建议初期就上——构建和维护成本高，等出现“多跳、关系型、全局一致性”需求且向量方案明显不够时再引入。

**要点**：
- 向量：入口召回、语义相似、非结构化文本。
- 图谱：实体关系、多跳、约束、可解释路径。
- 混合：实体链接 → 图查询 → 向量补全 → rerank。
- 成本：抽取、对齐、更新、存储。
- 评估：多跳准确率、覆盖率、延迟。
- 渐进：先向量 + rerank，再考虑 Graph RAG。

**追问**：图谱最大的坑是什么？—— 实体对齐和关系抽取错误会沿多跳传播；图越复杂，维护和评估越难，收益不一定覆盖成本。

**深入**：[06 第一章](06_RAG检索增强生成_面试专题.md)

## Q102 什么是 Agentic Search？Graph RAG 和多跳检索分别解决什么问题？（小红书 / 亚信 · 新热点）

> [!NOTE]
> **速记卡**
> - **锚点**：Agentic Search 自己规划多轮工具 → Graph RAG 解关系/全局 → 多跳检索解链式推理
> - **15 秒**：Agentic Search 把检索交给 Agent，它自己规划查什么、查几轮、用什么工具，根据结果反思再查，适合开放域复杂多跳。Graph RAG 解决关系型和全局性问题，用实体图加社区摘要回答整体讲什么、谁和谁有关；多跳检索解决链式推理，答案需 A 到 B 到 C 多次查找。
> - **易错**：Agentic RAG 会太慢，要设最大轮次和预算、支持提前停止，简单问题走单轮快路径。

**速答**：Agentic Search 是把检索交给 Agent：它自己规划查什么、查几轮、用什么工具（向量、网页、API），根据结果反思再查，适合开放域、复杂多跳任务。Graph RAG 解决“关系型和全局性”问题：实体图 + 社区摘要，能回答“这些文档整体在讲什么”“谁和谁有关”；多跳检索解决“链式推理”：答案需要 A→B→C 多次查找。前者偏结构，后者偏流程。

**要点**：
- Agentic Search：planning、工具选择、迭代、反思。
- Graph RAG：实体/关系、社区摘要、全局查询。
- 多跳：hop-by-hop 检索，逐步补全。
- 适用：复杂研究、跨文档、关系问答。
- 风险：循环、成本、错误传播。
- 评估：任务成功率、跳数、延迟、成本。

**追问**：Agentic RAG 会不会太慢？—— 会；要设最大轮次、预算和提前停止，简单问题走单轮快路径。

**深入**：[07 AI Agent 开发](07_AI_Agent开发_面试专题.md)

## Q103 什么时候触发联网检索、什么时候直接回答？常识类问题也强制检索吗？（字节）

> [!NOTE]
> **速记卡**
> - **锚点**：时效信号 → 知识盲区 → 置信度低 → 触发检索；常识创作 → 直接答
> - **15 秒**：不必全查。出现时间词、实时数据、未知实体或模型置信度低时去检索，常识、定义、闲聊直接答更快更省。判断可以靠分类器或让模型先判要不要外部证据，再看检索结果继续。检索有延迟和费用，策略要按业务配开关，并用误触发率、漏触发率评估。
> - **易错**：别说常识也一律检索；检索无果时要说明并给通用回答，不能让失败文档或失败检索静默糊过去。

**速答**：联网检索用于：时效性强（新闻、价格、政策）、知识截止之后、内部知识库没有、模型置信度低、用户明确要求来源。常识、稳定事实、创作类不需要强制检索，直接答更快更省。策略上可以用分类器/LLM 判断“是否需要外部证据”，再用置信度和检索结果决定是否继续查。

**要点**：
- 触发信号：时间词、实时数据、未知实体、低置信。
- 不触发：常识、定义、创意、闲聊。
- 成本：检索有延迟和费用，别默认全查。
- 兜底：检索无果时说明并给通用回答。
- 可配置：按业务/租户开关。
- 评估：误触发率和漏触发率。

**追问**：怎么判断模型“不知道”？—— 看 token 概率/自洽性/自我评估，或让模型先判断“是否需要检索”；这些信号都不完美，要结合规则和评测。

**深入**：[06 第四章](06_RAG检索增强生成_面试专题.md)

## Q104 如何判断模型是「不知道需要检索」才幻觉，还是「知道需要检索但没执行」？（字节 · 进阶）

> [!NOTE]
> **速记卡**
> - **锚点**：没执行 → 轨迹无 tool_call；不知道 → 自信直答；用强制检索消融区分
> - **15 秒**：看轨迹做消融：轨迹里没有工具调用、或调了参数错被跳过，是知道却没执行；模型毫无检索意图就自信直答，是不知道需要。加一次强制检索看正确率能否回来就能区分，前者修指令后者修触发策略。
> - **易错**：模型不爱调工具时，光改 prompt 不够；要写清触发条件、给正反例、做工具选择评测，必要时路由强制。

**速答**：看轨迹和消融。**没执行**：轨迹里根本没有工具调用，或调用了但参数错/被跳过；**不知道需要**：模型直接自信作答，没有任何检索意图。诊断方法：强制检索消融（强制查一次看是否答对）、让模型显式输出“是否需要检索”的判断、校准置信度、检查 prompt 是否给了工具和触发条件。前者修工具调用/指令，后者修元认知/触发策略。

**要点**：
- 轨迹：有没有 tool_call、参数、返回。
- 强制检索：对比强制前后的正确率。
- 自评：让模型先判断知识是否足够。
- 置信度：低置信应触发检索。
- Prompt：明确“不知道就查/就说不知道”。
- 指标：漏检索率、误检索率。

**追问**：模型总是不爱调工具怎么办？—— 在 system prompt 里写清触发条件、给正反例、用工具选择评测调优，必要时用约束解码/路由强制。

**深入**：[C Agent 八股 · 工具调用](C_AI_Agent面试题与八股文.md)

## Q105 入库、混合检索、重排这几步里，哪一步的投入产出比最高？（RAG · 实战）

> [!NOTE]
> **速记卡**
> - **锚点**：解析切块丢内容 → 后面救不回 → 入库 ROI 最高 → 重排次之 → 换 embedding 最差
> - **15 秒**：通常入库的解析加切块 ROI 最高，内容没解出来、表格丢了、切碎了，再好的模型也救不回；其次是重排，小成本大幅提 Top 精度；再是混合检索补关键词盲区；换 embedding 要重建索引，成本最高收益最小。但要看基线，解析已很干净时，收益点会转到检索和排序。
> - **易错**：别把换 embedding 当第一优先级；多数失败是正确内容根本没进索引，而不是向量不够好。

**速答**：通常**入库（解析 + 切块）** ROI 最高：内容没解析出来、切碎了、表格丢了，后面再好的模型也救不回；其次是**重排**，小成本显著提升 Top 精度；再次是混合检索，补关键词盲区；embedding 替换成本最高、收益往往最小。最终要看基线：如果解析已经很干净，收益点会转移到检索和排序。

**要点**：
- 解析：PDF、扫描件、表格、代码块。
- 切块：语义完整、父子块、元数据。
- 重排：cross-encoder，候选 20–100。
- 混合：BM25 + 向量 + RRF。
- embedding：换模型要重建索引，成本高。
- 用消融实验量化每一步。

**追问**：为什么 embedding 不是第一优先级？—— 大多数失败不是“向量不够好”，而是“正确内容根本没进索引/没被召回”；先把数据质量做对。

**深入**：[06 第二章、第五章](06_RAG检索增强生成_面试专题.md)

## Q106 完整讲一遍文档导入流水线：从 API 上传到最终可被检索，中间有哪些处理环节？（RAG · 系统设计）

> [!NOTE]
> **速记卡**
> - **锚点**：上传鉴权 → 异步解析清洗 → 结构切块加元数据 → 写向量与倒排索引
> - **15 秒**：上传接口快速返回 job id，异步解析 PDF、OCR、表格，再清洗去重，结构感知切块并打元数据和 ACL，批量 embedding 后原子写入向量索引和倒排索引，最后预热并回调状态。整条链路要配重试、死信、幂等和可观测，大文件分片限流、失败可续传。
> - **易错**：解析失败别让文档静默丢失；要标记告警、保留原文件，可降级纯文本或 OCR，或转人工。

**速答**：上传/API 接入 → 鉴权与格式/病毒校验 → 异步任务入队 → 解析（PDF/OCR/HTML/表格）→ 清洗与去重 → 结构感知切块 → 元数据与 ACL 标注 → embedding（批量、缓存）→ 写向量索引与倒排索引 → 缓存/预热 → 状态回调。全链路要有任务状态、重试、死信、幂等和可观测性；大文件要分片、限流，失败可续传。

**要点**：
- 异步：上传接口快速返回 job id。
- 解析：版式、表格、图片 OCR。
- 去重：文档级/块级哈希。
- 元数据：来源、时间、权限、章节。
- 索引：向量 + 关键词，原子切换。
- 运维：重试、DLQ、监控、回滚。

**追问**：解析失败怎么处理？—— 标记失败并告警，保留原文件；可降级为纯文本/OCR，或转人工；不要让失败文档静默丢失。

**深入**：[06 第八章](06_RAG检索增强生成_面试专题.md)

## Q107 如何构建数据集来验证 RAG 系统效果？评测集需要多少条、从哪来？（字节 · 必问）

> [!NOTE]
> **速记卡**
> - **锚点**：真实 query 采样 → 分层覆盖 → 标 gold 与答案 → 分检索生成评测 → 定期补失败
> - **15 秒**：从真实用户 query 分层采样，覆盖意图、文档类型、难度和长尾，每条标 gold 文档片段和答案，也要标能否回答。100 到 500 条能支撑迭代，几千条更稳，冷启动可用大模型合成再人工校验。评测分检索和生成两层，并定期补线上失败案例防过拟合。
> - **易错**：评测集必须含无答案问题；否则系统学不会拒答，反而会鼓励胡编。

**速答**：从真实用户 query 分层采样，覆盖不同意图、文档类型、难度和长尾；每条标注 gold 文档/片段和参考答案，必要时标“无法回答”。规模 100–500 条可支撑迭代，几千条更稳；冷启动可用 LLM 合成 + 人工校验。评测要分检索和生成两层，并定期补充线上失败案例，防止过拟合。

**要点**：
- 来源：日志、客服记录、专家构造。
- 分层：意图、长度、术语、多跳。
- 标注：gold doc、答案、是否可答。
- 规模：100–500 起步，按变更频率扩充。
- 合成：LLM 生成问题，人工抽检。
- 维护：版本化、定期刷新、盲测集。

**追问**：评测集要不要包含“无答案”问题？—— 要；RAG 系统必须学会拒答，否则会鼓励胡编，评测要覆盖这类样本。

**深入**：[06 第七章](06_RAG检索增强生成_面试专题.md)

---

# 五、AI Agent：架构、工具调用、记忆与多智能体

这是 2026 年占比最重的板块。概念题几乎都会被追一句“你们项目里具体怎么做的”，所以每题都尽量带一个工程落点。

## Q108 AI Agent 是什么？Agent 究竟解决了什么问题，为什么用 Agent 而不是直接用大模型？（蚂蚁 / 字节 / 快手 / 腾讯 · 必问）

> [!NOTE]
> **速记卡**
> - **锚点**：大模型会说 → Agent 会做 → 目标工具循环状态 → 行动类多步任务才值得上
> - **15 秒**：大模型只能“说”，Agent 能“做”。它以大模型为决策核心，能调工具、按观察多步迭代完成目标，四要素是目标、工具、循环、状态。它解决需要行动、多步、和环境交互的任务；单步问答、稳定流程用 prompt 或 workflow 更省钱更快。Agent 延迟高、token 多、可控性差，不是所有问题都该上 Agent。
> - **易错**：别把“会调函数的模型”当 Agent；Agent 强调自主循环，自己决定下一步、处理失败、维护状态。

**速答**：Agent 是以大模型为决策核心、能调用工具、根据观察多步迭代完成目标的系统；四要素是**目标、工具、循环、状态**。直接用大模型只能“说”，Agent 能“做”：它能查实时数据、操作外部系统、验证结果、在失败后重试。它解决的是“需要行动、需要多步、需要与环境交互”的任务，而不是所有问题都值得上 Agent。

**要点**：
- 模型：决策与语言理解。
- 工具：搜索、数据库、API、代码执行。
- 循环：观察 → 思考 → 行动 → 再观察。
- 状态：对话、任务进度、中间结果。
- 边界：单步问答、稳定流程用 Prompt/Workflow 更划算。
- 成本：Agent 延迟高、Token 多、可控性差。

**追问**：Agent 和“会调函数的模型”有什么区别？—— 工具调用只是能力，Agent 强调**自主循环**：自己决定下一步、处理失败、维护状态直到目标完成。

**深入**：[C Q1](C_AI_Agent面试题与八股文.md)、[07 AI Agent 开发](07_AI_Agent开发_面试专题.md)

## Q109 常见 Agent 架构模式有哪些？ReAct / Plan-Execute-Replan / Multi-Agent 分别适用什么场景？（阿里 / 美团 / 字节 · 必问）

> [!NOTE]
> **速记卡**
> - **锚点**：ReAct 边想边做 → Plan-Execute 先规划 → Multi-Agent 拆专家 → 按可枚举性选型
> - **15 秒**：ReAct 边想边做，适合信息检索和动态环境；Plan-Execute-Replan 先规划，偏差时重规划，适合长任务；Multi-Agent 用 Supervisor 加专家，适合可分解、需隔离或并行的任务；另有 Router、Reflection、人工确认。选型看路径是否可枚举、要不要全局规划、拆多 Agent 是否有明确收益。生产常用 workflow 骨架加 Agent 处理例外。
> - **易错**：别默认上 Multi-Agent；通信、状态、权限和评测成本成倍增加，单 Agent 加好工具能解决大多数问题。

**速答**：常见有：**ReAct**（边想边做，适合信息检索、动态环境）、**Plan-Execute-Replan**（先规划再执行，偏差时重规划，适合长任务）、**Multi-Agent**（Supervisor + 专家，适合可分解、需隔离/并行的任务）、**Router**（先分类再分派）、**Reflection**（自我批评重试）、**HITL**（高风险人工确认）。选型看任务是否可枚举、是否需要全局规划、是否值得拆多 Agent。

**要点**：
- ReAct：灵活、易循环；适合探索型。
- Plan-Execute：全局最优、需要监管；适合多步流程。
- Multi-Agent：专业化、隔离、并行；协调成本高。
- Router：简单高效；依赖分类准确。
- Reflection：提升质量；增加延迟。
- 生产常用混合：Workflow 骨架 + Agent 处理例外。

**追问**：为什么生产不直接上 Multi-Agent？—— 多 Agent 的通信、状态、权限、评测复杂度都成倍增加；单 Agent + 好工具能解决大多数问题，拆多 Agent 要有明确收益。

**深入**：[C Q2](C_AI_Agent面试题与八股文.md)

## Q110 ReAct 是什么？工作流程、优缺点？循环如何防止无限调用 / 提前退出？如何用状态机实现？（腾讯 / 京东 / 美团 · 必问）

> [!NOTE]
> **速记卡**
> - **锚点**：Thought → Action → Observation → 循环至终答；最大步数加签名去重防死循环
> - **15 秒**：ReAct 是边想边做：模型先想一步，选工具给参数，结果作观察喂回，再决定下一步，直到终答。优点是动态纠错、工具接地；缺点是无全局规划、易局部打转、token 大。防死循环用最大步数、调用签名去重、进展检查和预算；可用状态机 THINK 到 ACT 到 OBSERVE 再回 THINK 来实现，每步持久化便于恢复。
> - **易错**：重复调用要按“工具名加参数”签名去重，只靠模型自觉不能保证终止条件。

**速答**：ReAct 是 Thought–Action–Observation 循环：模型先想一步，选择工具并给参数，执行后把结果作为观察喂回，再决定下一步，直到给出最终答案。优点是动态纠错、工具接地；缺点是没有全局规划、容易在局部打转、Token 消耗大。防循环：最大步数 + 调用签名去重（相同工具+参数重复 N 次即终止）+ 状态/进展检查 + Token/时间预算 + 显式停止条件。状态机可实现为 `IDLE → THINK → ACT → OBSERVE → (DONE | FAIL | THINK)`，每步持久化状态。

**要点**：
- Thought：显式推理，帮助选择动作。
- Action：结构化工具调用（JSON）。
- Observation：工具返回，截断/脱敏。
- 终止：final answer、预算耗尽、重复检测、人工接管。
- 状态机：状态 + 转移条件 + 持久化，便于恢复。
- 评测：成功率、步数、工具错误率。

**追问**：ReAct 的“思考”一定要暴露吗？—— 不一定；可以用隐藏的 scratchpad，或让模型直接输出动作；暴露思考便于调试，但也增加 token 和安全风险。

**深入**：[C Q3、Q133](C_AI_Agent面试题与八股文.md)

## Q111 Plan-Execute-Replan 为什么需要监管 Agent？（字节）

> [!NOTE]
> **速记卡**
> - **锚点**：计划可能漏错 → 执行会遇失败 → 监管校验与重规划 → 否则埋头跑错
> - **15 秒**：计划是模型凭有限信息生成的，可能漏步骤、顺序错、判错环境，执行中还会遇到工具失败。监管 Agent 负责校验计划覆盖目标、调度子任务、检查结果、判断要不要重规划、控制预算和终止。没有监管，执行器会埋头跑错路，错误一路传播。
> - **易错**：监管 Agent 自己也会错；要加规则校验和确定性检查，关键节点人工确认，不能当成万能兜底。

**速答**：计划是模型基于有限信息生成的，可能漏步骤、顺序错、对环境判断错；执行中也会遇到工具失败、结果不符预期。监管 Agent 负责：校验计划是否覆盖目标、分配/调度子任务、检查执行结果、判断是否需要重规划、控制预算和终止。没有监管，执行器会“埋头跑错路”，错误一路传播。

**要点**：
- 计划校验：目标覆盖、依赖、可行性。
- 执行监控：进度、失败、超时。
- 重规划：偏差超阈值时触发。
- 预算：步数、Token、时间。
- 终止：完成、不可行、需人工。
- 与 ReAct 结合：节点内 ReAct，节点间 Plan。

**追问**：监管 Agent 自己也会错怎么办？—— 加规则校验、确定性检查、人工确认关键节点；监管不是万能，要有兜底。

**深入**：[C Q4](C_AI_Agent面试题与八股文.md)

## Q112 Agent 和 Workflow 的关系，分别适合什么场景？（字节 · 必问）

> [!NOTE]
> **速记卡**
> - **锚点**：由开发者编排还是模型决定 → 路径可枚举走 Workflow → 开放长尾走 Agent → 混合骨架
> - **15 秒**：核心区别是谁决定下一步。Workflow 由开发者预编排，路径可枚举、稳定、可测、便宜；Agent 由模型动态决定，灵活但非确定、更贵更慢。两者共同点是都服务于任务完成。选型先问路径能不能枚举，生产常用 workflow 做骨架、Agent 处理例外。
> - **易错**：别把 Agent 当万能；某条路径反复出现、成功率稳定且对延迟成本敏感时，要固化成 workflow。

**速答**：核心区别是**谁决定下一步**：Workflow 由开发者预编排控制流，路径可枚举、稳定、可测试、成本低；Agent 由模型动态决定下一步，适合开放、长尾、需要临场判断的任务。生产常用“Workflow 做骨架，Agent 处理例外”：高频稳定路径固化，开放节点交给 Agent。

**要点**：
- Workflow：确定性、可观测、易回归。
- Agent：灵活、泛化、非确定。
- 混合：外层 Workflow，内层 Agent 节点。
- 成本：Agent 更贵、更慢。
- 风险：Agent 不可预测，需要护栏。
- 选型：先问路径能否枚举。

**追问**：什么时候该把 Agent 固化成 Workflow？—— 当某条路径反复出现、成功率稳定、对延迟/成本敏感时，把它沉淀成确定性流程，Agent 只保留兜底。

**深入**：[C Q5](C_AI_Agent面试题与八股文.md)
## Q113 Agent 项目与传统后端项目的架构差异？（快手）

> [!NOTE]
> **速记卡**
> - **锚点**：确定控制流 → 加模型决策 → 状态长期化 → 工具沙箱 → 轨迹观测
> - **15 秒**：传统后端控制流确定，请求到业务到服务可枚举、可单测。Agent 多了一层非确定决策，模型决定调哪个工具、传什么参数，所以要多做状态持久化、长任务、工具沙箱、重试幂等、可观测、成本控制、安全护栏和离线评测。可以把它看成“后端加一个会犯错、要被约束的决策器”。
> - **易错**：Agent 测试不能只比最终输出；要轨迹级评测，固定随机性、录制回放并用 LLM judge 校准。

**速答**：传统后端是确定性控制流：请求 → 业务逻辑 → 数据库/服务 → 响应，路径可枚举、可单测、延迟稳定。Agent 项目多了一层**非确定性决策**：模型决定调用哪个工具、传什么参数、下一步做什么，因此要额外处理状态持久化、长任务、工具沙箱、重试/幂等、可观测性、成本控制、安全护栏和离线评测。可以把 Agent 看成“后端 + 一个会犯错、需要被约束的决策器”。

**要点**：
- 控制流：代码编排 vs 模型决策。
- 状态：请求级 vs 任务级、跨轮持久化。
- 工具：内部 RPC vs 沙箱化、权限化。
- 失败：异常码 vs 幻觉/循环/格式错。
- 观测：日志/指标 vs 轨迹/回放/评测。
- 成本：CPU/内存 vs Token/模型调用。

**追问**：为什么 Agent 的测试更难？—— 输出非确定、路径不固定、依赖外部工具；要做轨迹级评测、固定随机性、录制回放和 LLM judge 校准。

**深入**：[07 AI Agent 开发](07_AI_Agent开发_面试专题.md)

## Q114 Agent 的组装链 / 执行链如何设计，执行时如何降级？（腾讯）

> [!NOTE]
> **速记卡**
> - **锚点**：输入护栏 → 路由与规划 → ReAct 加工具网关执行 → 输出护栏，降级分层
> - **15 秒**：链路是输入护栏、意图路由、规划分解、ReAct 执行器、工具网关统一鉴权限流沙箱、记忆管理、输出护栏。降级分四层：模型大换小或走缓存、主 API 切备用或只读、Agent 降固定 workflow 或 FAQ、自动降人工，并配超时熔断和重试预算。每层要有明确输入输出契约，关键动作走人工确认。
> - **易错**：降级会让结果变差；要显式告诉用户当前模式，关键业务禁止静默降级到低质量路径。

**速答**：典型链路：输入护栏 → 意图路由 → 规划/任务分解 → 执行器（ReAct 循环）→ 工具网关（鉴权、限流、沙箱）→ 记忆/上下文管理 → 输出护栏 → 返回。降级要分层：模型降级（大→小/缓存）、工具降级（主 API→备用 API/只读）、流程降级（Agent→固定 Workflow→FAQ）、交互降级（自动→人工），并配合超时、熔断、重试预算。

**要点**：
- 每层有明确输入/输出契约。
- 工具网关统一鉴权、审计、限流。
- 上下文管理独立于执行器。
- 降级策略可配置、可观测。
- 失败要给出可解释原因。
- 关键动作走 HITL。

**追问**：降级会不会让结果不可信？—— 会；要显式告知用户当前模式，并在关键业务上禁止静默降级到低质量路径。

**深入**：[C Q7](C_AI_Agent面试题与八股文.md)

## Q115 用大白话说清楚什么是 Agent。它和传统对话系统、Siri 类助手、传统 RPA 的边界分别在哪？（字节 / 通义 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：对话系统只会聊 → Siri 固定意图 → RPA 规则回放 → Agent 动态规划调工具
> - **15 秒**：Agent 就是“会自己想办法把事做完的 AI”：有脑子、有手脚、有记性、会循环。对话系统只会聊，没行动；Siri 是固定意图映射到预设技能；RPA 按规则录制回放操作，不会推理。Agent 的区别是能动态规划、调开放工具、按结果调整。边界正在融合，判断标准还是下一步由谁决定。
> - **易错**：Agent 不一定比 RPA 好；高频稳定流程用 RPA 或 workflow 更便宜可靠，Agent 只适合长尾和要判断的场景。

**速答**：Agent 就是“会自己想办法把事做完的 AI”：有脑子（大模型）、有手脚（工具）、有记性（记忆）、会循环（做—看—再调整）。传统对话系统只会聊；Siri 类助手是“固定意图 + 固定动作”，你说的话被映射到预设技能；RPA 是按规则录制/回放 UI 操作，不会推理。Agent 的区别是**能动态规划、调用开放工具、根据结果调整**，而不是走死路径。

**要点**：
- 对话系统：无行动、无状态或弱状态。
- Siri：意图识别 + 槽位 + 预设技能。
- RPA：规则化、界面级自动化、脆弱。
- Agent：模型决策 + 工具 + 循环 + 状态。
- 边界会融合：Siri 也在加 LLM，RPA 也在加 Agent。
- 判断标准：下一步由谁决定。

**追问**：Agent 一定比 RPA 好吗？—— 不一定；高频稳定流程 RPA/Workflow 更便宜可靠，Agent 适合长尾和需要判断的场景。

**深入**：[C Q8](C_AI_Agent面试题与八股文.md)

## Q116 搭一个大模型应用，如何在「单次提示词 / Workflow / Agent」三种方案之间选型？判断依据是什么？（字节 · 必问）

> [!NOTE]
> **速记卡**
> - **锚点**：路径能否枚举 → 能否一步到位 → 确定性成本要求 → 三者混合
> - **15 秒**：看三维度：路径能否枚举、是否要外部行动多步、对确定性和成本的要求。单次提示词适合一步生成；Workflow 适合步骤固定、要可测可控；Agent 适合路径开放、要临场判断。生产常是 workflow 骨架加 Agent 节点加单次兜底。
> - **易错**：路径可枚举不是拍脑袋；把真实请求聚类，八到九成落入有限分支就适合 workflow。

**速答**：看三个维度：**路径是否可枚举**、**是否需要外部行动/多步**、**对确定性和成本的要求**。单次提示词适合一步到位的生成/抽取/分类；Workflow 适合步骤固定、需要多个模型/工具串联、要求可测可控；Agent 适合路径开放、需要临场判断、工具组合多、失败可接受重试。生产通常是“Workflow 骨架 + Agent 节点 + 单次提示兜底”。

**要点**：
- 单次：低延迟、低成本、易评测。
- Workflow：稳定、可观测、易回归。
- Agent：灵活、泛化、成本高。
- 风险：高风险流程优先 Workflow/HITL。
- 演进：先 Prompt 验证，再固化 Workflow，最后在长尾加 Agent。
- 指标：成功率、延迟、成本、可维护性。

**追问**：怎么判断“路径可枚举”？—— 把真实请求聚类，如果 80%–90% 能落入有限分支，就适合 Workflow；长尾分支多且变化快，才考虑 Agent。

**深入**：[C Q9](C_AI_Agent面试题与八股文.md)

## Q117 什么时候应该固化成垂直领域 Agent，什么时候要保系统泛化性？遇到从没设计过的 Agent 类型怎么保证泛化能力？（字节 · 进阶）

> [!NOTE]
> **速记卡**
> - **锚点**：高频稳定合规 → 垂直做深；长尾快变 → 保留泛化 → 元能力兜底 → 沉淀成 Skill
> - **15 秒**：高频、稳定、合规要求高的领域固化成垂直 Agent，工具、流程、评测、护栏做深；需求长尾、变化快、无法枚举时保留泛化，用通用 ReAct、工具注册、技能库加路由。遇到没见过的类型靠元能力兜底：工具发现、通用规划、失败重试、人工接管，跑通后沉淀成 Skill。
> - **易错**：泛化会牺牲质量；要用路由把高频任务导到专用 Agent，通用只接长尾，不能指望一个通用 Agent 全赢。

**速答**：高频、稳定、合规要求高的领域固化成垂直 Agent：工具、流程、评测、护栏都做深；需求长尾、领域变化快、无法预先枚举时保留泛化：通用 ReAct + 工具注册 + 技能库 + 路由。遇到没设计过的 Agent 类型，靠“元能力”兜底：工具发现/描述、通用规划、失败重试、人工接管、以及把新任务沉淀成 Skill/Workflow。

**要点**：
- 垂直：深度、确定性、可评测。
- 泛化：覆盖长尾、快速上线。
- 混合：Router 分流，垂直走专用，长尾走通用。
- 元能力：工具检索、计划、反思、HITL。
- 沉淀：新任务跑通后固化为 Skill。
- 评测：分领域、分意图看成功率。

**追问**：泛化会不会牺牲质量？—— 会；所以要用路由把高频任务导到专用 Agent，通用 Agent 只处理长尾，并持续把长尾沉淀成专用能力。

**深入**：[C Q10](C_AI_Agent面试题与八股文.md)

## Q118 最小可用 Agent 的核心模块是不是一个 ReAct Loop？除了工具调用还必须实现什么？（Agent · 基础）

> [!NOTE]
> **速记卡**
> - **锚点**：ReAct 是核心 → 工具 schema 校验 → 状态与预算 → 错误重试 → 可观测与沙箱
> - **15 秒**：ReAct Loop 是核心但不是全部。最小可用还要有工具注册与 schema 校验、状态和上下文管理、终止与预算控制、错误处理重试、轨迹日志可观测、权限沙箱。再往上才是记忆、规划、多 Agent、评测。没有这些，Agent 只能 demo 不能上线。
> - **易错**：参数校验不能只靠模型；模型会出格式错、缺字段、类型错，宿主侧必须用 JSON Schema 校验并回传错误让它修。

**速答**：ReAct Loop 是核心，但不是全部。最小可用还要有：**工具注册与 schema 校验**、**状态/上下文管理**、**终止与预算控制**、**错误处理与重试**、**可观测性（轨迹日志）**、**权限/沙箱**。再往上才是记忆、规划、多 Agent、评测。没有这些，Agent 只能 demo，不能上线。

**要点**：
- 工具层：注册、描述、参数校验、执行、超时。
- 循环控制：最大步数、重复检测、预算。
- 状态：消息、任务进度、中间结果。
- 错误：工具异常、格式错误、模型拒答。
- 观测：每步输入输出、耗时、token。
- 安全：权限、沙箱、HITL。

**追问**：为什么参数校验不能只靠模型？—— 模型会产出格式错、缺字段、类型错；必须在宿主侧用 JSON Schema 校验并回传错误，让模型修复。

**深入**：[C Q11、Q133](C_AI_Agent面试题与八股文.md)

## Q119 企业落地 Agent 系统最大的瓶颈是什么？用 Agent 有哪些弊端、怎么降低风险？（小红书 / 字节 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：瓶颈在可靠性与 ROI → 缩小边界加人工确认 → 最小权限加灰度回滚
> - **15 秒**：最大瓶颈通常不是模型，而是可靠性和 ROI：成功率不够高、错误动作有业务风险、接口不齐、成本算不过来。弊端是幻觉动作、延迟高、成本不可控、合规风险。降风险靠缩小任务边界、高风险人工确认、沙箱最小权限、离线评测灰度。
> - **易错**：向老板证明价值别只讲效果；用 A/B 或影子模式对比人工，给成功率、时长、成本增量并明确兜底。

**速答**：最大瓶颈通常不是模型，而是**可靠性、数据/权限、ROI 和组织流程**：任务成功率不够高、错误动作有业务风险、知识库和系统接口不齐、成本算不过来。弊端包括幻觉动作、延迟高、成本不可控、难评测、合规风险。降低风险：缩小任务边界、HITL 确认高风险动作、沙箱与最小权限、离线评测 + 灰度、可观测与回滚、把稳定路径固化成 Workflow。

**要点**：
- 先选“错了也可恢复”的场景。
- 高风险动作必须人工确认。
- 工具最小权限 + 审计。
- 成本：缓存、小模型、预算上限。
- 评测：任务成功率、人工接管率。
- 组织：业务、算法、平台协同。

**追问**：怎么向老板证明 Agent 值得做？—— 用 A/B 或影子模式对比人工/旧系统，给出成功率、时长、成本的增量，并明确失败兜底。

**深入**：[C Q12](C_AI_Agent面试题与八股文.md)

## Q120 复杂场景既需要 Plan-Execute 的全局规划、又需要 ReAct 的实时反馈，架构怎么设计？（小红书 · 架构）

> [!NOTE]
> **速记卡**
> - **锚点**：外层 Planner 出 DAG → 内层节点 ReAct → 黑板共享状态 → Supervisor 重规划
> - **15 秒**：用分层架构：外层 Planner 生成任务 DAG 和步骤计划，内层每个节点用 ReAct 执行器边做边调，共享黑板记录进度和观察，Supervisor 按结果决定继续、重试还是重规划。关键是计划粒度适中、依赖显式、重规划有阈值，避免计划太细跟不上变化，或太粗失去全局视野。
> - **易错**：重规划会震荡；要限制重规划次数、记录已尝试方案，设预算和人工兜底。

**速答**：用**分层架构**：外层 Planner 生成任务 DAG/步骤计划，内层每个节点用 ReAct 执行器边做边调整；共享状态/黑板记录进度和观察，Supervisor 根据执行结果决定继续、重试或重规划。关键是计划粒度适中、节点间依赖显式、重规划有阈值，避免“计划太细无法适应”或“太粗失去全局”。

**要点**：
- Planner：目标分解、依赖、验收标准。
- Executor：节点内 ReAct，工具调用。
- Blackboard：共享状态、中间产物。
- Supervisor：进度、失败、预算、重规划。
- 重规划：偏差/失败超阈值触发。
- 观测：计划树 + 执行轨迹。

**追问**：重规划会不会陷入震荡？—— 会；要限制重规划次数、记录已尝试方案、设置预算和人工兜底。

**深入**：[C Q13](C_AI_Agent面试题与八股文.md)

## Q121 对 Agentic RL 的了解？harness 做的事情 LangChain 等也一直在做，为什么 harness 现在这么火，区别是什么？（字节 · 三面 · 新热点）

> [!NOTE]
> **速记卡**
> - **锚点**：Agentic RL 轨迹上强化 → 奖励来自完成度安全 → LangChain 管怎么写 → harness 管怎么跑
> - **15 秒**：Agentic RL 在多轮工具调用加环境反馈的轨迹上强化，奖励来自完成度、工具正确性和安全。LangChain 是开发框架，管怎么写；harness 是执行底座，管沙箱、工具网关、权限、状态和观测，管怎么跑、怎么控。模型越 agentic 越需要可治理的运行时，所以火了。
> - **易错**：别说 harness 是 LangChain 升级版；二者是相对独立概念，一个是框架，一个是运行时和治理层。

**速答**：Agentic RL 是在“多轮工具调用 + 环境反馈”的轨迹上做强化学习，奖励来自任务完成度、工具使用正确性、效率与安全；环境就是 Agent 的运行时。LangChain 是**开发框架**，提供抽象和编排 API；harness 是**执行底座**，负责沙箱、工具网关、上下文装配、权限、状态持久化、回放与观测，并定义 Agent 循环的运行时语义。harness 现在火，是因为模型越来越“agentic”，需要一个标准化、可评测、可治理的运行时，而不只是链式调用库。

**要点**：
- Agentic RL：轨迹级奖励、长程信用分配、环境可重置。
- LangChain：链/工具/记忆的抽象，偏开发体验。
- Harness：运行时 + 治理 + 评测 + 安全边界。
- 区别：框架管“怎么写”，harness 管“怎么跑、怎么控”。
- 趋势：模型厂把 harness 作为能力的一部分。
- 评测：任务成功率、工具错误、成本、安全。

**追问**：harness 和操作系统像吗？—— 像；它管理资源（上下文/工具/沙箱）、调度（循环/子 Agent）、权限和观测，是 Agent 的“OS”。

**深入**：[C Q20、Q21](C_AI_Agent面试题与八股文.md)

## Q122 聊 harness、Hermes 这种比较新的 Agent 设计，讲讲最新看的论文。（字节 · 暑期 · 开放题）

> [!NOTE]
> **速记卡**
> - **锚点**：先澄清术语 → 别硬编论文 → 讲问题方法结论 → 结合项目与评测
> - **15 秒**：Hermes 不是学术界统一架构名，可能是团队或产品内部叫法。稳妥做法是先澄清所指，再讲真读过的脉络：ReAct、Reflexion、Toolformer、SWE-agent，评测用 AgentBench、WebArena，Anthropic 和 OpenAI 的 Agent 指南。讲清问题、方法、结论，结合项目说在哪用过、哪里失败过，并点出评测方法和局限。没读过就直说。
> - **易错**：面试官坚持问具体论文时不要编；请对方给链接作者现场对齐，从相似工作切入展示分析框架。

**速答**：“Hermes”不是学术界统一的架构名词，面试里更可能是某个团队/产品的内部叫法或对某类 Agent 设计的代称。稳妥答法是先澄清所指，再讲你真正读过的脉络：ReAct（交错推理与行动）、Reflexion（自我反思）、Toolformer（工具学习）、SWE-agent（代码 Agent 的 ACI）、AgentBench/WebArena/τ-bench（评测）、Anthropic 的 Building Effective Agents / Context Engineering、OpenAI 的 Agents 指南。harness 方向重点看上下文管理、工具接口、沙箱、权限与轨迹评测。

**要点**：
- 先确认术语，别硬编论文。
- 讲清“问题—方法—结论”，别只报名字。
- 结合项目：你在哪里用过、失败过。
- 新论文看 arxiv + 官方博客，注意区分产品名和学术名。
- 诚实：没读过就说没读过，讲你读过的。
- 加分：能说出评测方法和局限。

**追问**：如果面试官坚持问 Hermes 的具体论文？—— 可以请对方给个链接/作者，现场对齐；然后从你熟悉的相似工作切入，展示分析框架而不是编造。

**深入**：[16 论文精读清单](16_论文精读清单_30篇.md)

## Q123 OpenClaw / Manus 是什么？为什么火？区别是什么？（美团 · 新热点）

> [!NOTE]
> **速记卡**
> - **锚点**：Manus 云端 VM 长任务交付 → OpenClaw 本地开源消息入口 → 共同从聊天到执行
> - **15 秒**：Manus 是云端通用 Agent，给模型虚拟机加浏览器和工具，端到端完成调研、做表等长任务并交付产物，火在真能做完。OpenClaw 是开源个人助手和 Agent 网关，本地运行、可自托管，火在开源可控。共同是从聊天推向执行，差异在托管还是自托管。
> - **易错**：这类产品最大难点不是模型；是长任务可靠性、上下文管理、网页操作鲁棒性、权限安全和成本控制。

**速答**：Manus 是云端通用 Agent 产品：给模型一台虚拟机 + 浏览器 + 工具，端到端完成调研、做表、写代码等长任务并交付产物，火在“真的能把事做完”。OpenClaw 是开源的个人 AI 助手/Agent 网关，强调本地运行、接消息入口（如聊天软件）、插件/技能生态和可自托管，火在“开源、可控、可玩”。区别：Manus 是云端闭源产品、通用任务交付；OpenClaw 是本地开源、个人助理与集成。

**要点**：
- Manus：VM + 浏览器 + 长任务 + 交付物。
- OpenClaw：本地、开源、消息入口、技能。
- 共同点：都把 Agent 从“聊天”推向“执行”。
- 差异：托管 vs 自托管、通用 vs 个人、闭源 vs 开源。
- 风险：权限、数据、成本、可靠性。
- 面试落点：运行时、沙箱、工具生态、评测。

**追问**：这类产品最大的技术难点？—— 长任务的可靠性、上下文管理、工具/网页操作的鲁棒性、权限与安全、以及成本控制。

**深入**：[C Q22](C_AI_Agent面试题与八股文.md)

## Q124 Agent Harness 主要解决什么问题？上下文工程和 Harness 工程有什么区别？（小红书 · 新热点）

> [!NOTE]
> **速记卡**
> - **锚点**：Harness 管运行时 → 工具循环状态安全观测 → 上下文工程只管内放什么 → 是子集
> - **15 秒**：两者是包含关系不是并列。Harness 解决运行时：工具怎么接、循环怎么跑、状态怎么存、权限怎么管、失败怎么恢复；上下文工程只管窗口里放什么、怎么压，是它的子模块。模型越强，瓶颈越从会不会想转向能否稳定执行，所以强调 harness。
> - **易错**：别把上下文工程和 harness 说成同一层；上下文偏信息，harness 偏系统，还包括执行、安全、状态和治理。

**速答**：Harness 解决 Agent 的**运行时问题**：工具怎么接、循环怎么跑、状态怎么存、沙箱和权限怎么管、失败怎么恢复、轨迹怎么观测和评测。上下文工程只解决“窗口里放什么、怎么排、怎么压”。两者是包含关系：上下文工程是 harness 的一个关键子模块，harness 还管执行、安全、状态和治理。

**要点**：
- Harness：运行时 + 工具 + 状态 + 安全 + 观测。
- Context Engineering：选择、排序、压缩、预算。
- 关系：上下文是 harness 的一部分。
- 为什么分开说：一个偏“信息”，一个偏“系统”。
- 工程落点：上下文管理器、工具网关、沙箱、轨迹库。
- 评测：任务成功率 + 上下文利用率 + 成本。

**追问**：为什么 2026 年更强调 harness？—— 模型能力上来后，瓶颈从“会不会想”转向“能不能稳定执行”；运行时、权限、评测和成本成为落地关键。

**深入**：[C Q20、Q24](C_AI_Agent面试题与八股文.md)
## Q125 市面上主流的开源 Agent Harness 框架有哪些？你最近了解过哪些？（快手 · 新热点）

> [!NOTE]
> **速记卡**
> - **锚点**：先分框架与运行时 → 编码类 OpenHands SWE-agent Aider → 编排类 LangGraph AutoGen → 按沙箱权限可观测选型
> - **15 秒**：先分清框架和 harness。偏运行时和编码 Agent 的有 OpenHands、SWE-agent、Aider、Cline、Goose、OpenClaw、Codex 和 Gemini CLI；偏编排的有 LangGraph、AutoGen、CrewAI、smolagents、PydanticAI；Letta 走记忆路线。选型看是否需要沙箱和权限、要不要可观测回放、是否绑某家模型、团队用 Python 还是 TS。
> - **易错**：别把 Claude Code 的 Agent SDK 说成开源 harness；它提供类似运行时能力，但不属于开源 harness。

**速答**：先区分“框架”和“harness”。偏 harness/运行时与编码 Agent 的有 OpenHands、SWE-agent、Aider、Cline、Goose、OpenClaw、Codex CLI、Gemini CLI；偏编排框架的有 LangGraph、AutoGen、CrewAI、smolagents、PydanticAI、Mastra、Letta；Claude Code 的 Agent SDK 提供类似运行时的能力但不是开源 harness。选型看：是否需要沙箱/权限、是否要可观测/回放、是否绑定某家模型、以及团队对 Python/TS 的偏好。

**要点**：
- 编码类：OpenHands、SWE-agent、Aider、Cline。
- 通用运行时：Goose、OpenClaw、Codex/Gemini CLI。
- 编排：LangGraph、AutoGen、CrewAI。
- 轻量：smolagents、PydanticAI、Mastra。
- 记忆型：Letta（MemGPT 路线）。
- 评估：沙箱、工具生态、观测、社区活跃度。

**追问**：为什么编码 Agent 的 harness 最成熟？—— 代码任务有明确反馈（编译/测试）、工具边界清晰、可自动评测，最适合打磨运行时。

**深入**：[C Q25](C_AI_Agent面试题与八股文.md)

## Q126 你了解 Claude Code 的上下文管理方式和实现思路吗？（快手 / 蔚来 · 新热点）

> [!NOTE]
> **速记卡**
> - **锚点**：稳定前缀提缓存 → 按需读取代替全量 → 任务清单 → 自动压缩 → 子 Agent 隔离与卸载
> - **15 秒**：核心思想是上下文稀缺，按需加载、及时压缩、隔离污染。稳定前缀加 prompt 缓存降成本；用搜索读文件代替塞整个仓库；todo 维持计划；接近上限时总结历史；子 Agent 独立上下文只回传结论；大输出落盘只留摘要句柄；CLAUDE.md 做持久记忆。
> - **易错**：自动压缩会丢关键信息；要保留最近工具结果、用户约束和任务清单，并 pin 住关键信息。

**速答**：从公开资料和使用观察看，Claude Code 的上下文管理有几条主线：**稳定前缀**（system prompt + 工具定义尽量不变，配合 prompt caching）、**按需读取**（用搜索/读文件代替把整个仓库塞进上下文）、**任务清单**（todo 维持计划状态）、**自动压缩**（接近窗口上限时总结历史）、**子 Agent 隔离**（独立上下文，只回传结论）、**工具结果卸载/截断**（大输出落盘，上下文只留摘要和句柄）、以及 CLAUDE.md 之类的持久记忆。核心思想是“上下文是稀缺资源，按需加载、及时压缩、隔离污染”。

**要点**：
- 稳定前缀利于缓存，降低 TTFT/成本。
- 按需检索优于全量加载。
- 压缩：摘要 + 保留最近/关键消息。
- 子 Agent：隔离上下文，防污染。
- 卸载：大结果存文件，按需回读。
- 记忆：项目级说明文件常驻。

**追问**：自动压缩会不会丢关键信息？—— 会；所以要保留最近的工具结果、用户约束和任务清单，并对摘要做校验；关键信息可 pin 住。

**深入**：[C Q26](C_AI_Agent面试题与八股文.md)

## Q127 为什么不用 Deep Agents 而选 LangGraph？你认为 Deep Agents 不稳定的原因是什么？（Agent · 选型）

> [!NOTE]
> **速记卡**
> - **锚点**：LangGraph 显式图状态机可控 → Deep Agents 厚封装开箱即用 → 抽象泄漏加版本快致不稳
> - **15 秒**：LangGraph 是显式图状态机，节点、边、状态、检查点都由你定，控制力强、可观测可恢复，适合生产。Deep Agents 在其上封装了规划、子 Agent 和文件系统，上手快但抽象厚、版本迭代快、调试透明度低。所谓不稳多是封装层行为变化、难定位，不是图引擎不行。
> - **易错**：别把 Deep Agents 不稳归咎于 LangGraph 底层；原型验证或简单任务仍可用 Deep Agents，进生产前评估可控性。

**速答**：LangGraph 是显式的图/状态机：节点、边、状态、checkpoint 都由你定义，控制力强、可观测、可恢复，适合生产和复杂流程。Deep Agents 在 LangGraph 之上封装了规划、子 Agent、文件系统等“开箱即用”能力，上手快，但抽象更厚、行为更“有主见”，版本迭代快、调试透明度低，遇到边界场景不容易改。所谓“不稳定”，多是封装层的行为变化、prompt/工具的耦合、以及难以定位问题，而不是底层图引擎不行。

**要点**：
- LangGraph：显式、可控、可观测。
- Deep Agents：高层封装、开发快。
- 不稳定来源：抽象泄漏、版本变化、prompt 耦合。
- 生产：需要能调试、能回滚、能定制的方案。
- 折中：用 LangGraph 自建需要的 Agent 能力。
- 评估：成功率、可维护性、升级成本。

**追问**：什么时候会用 Deep Agents？—— 原型验证、任务简单、团队不想自己搭 harness 时；进入生产前要评估可控性和可观测性。

**深入**：[C Q27](C_AI_Agent面试题与八股文.md)

## Q128 业界这么多 Agent Runtime，平台侧如何统一适配和管理？（字节 · 平台）

> [!NOTE]
> **速记卡**
> - **锚点**：适配层 → 统一 MCP A2A 模型网关 → 能力注册中心 → 沙箱策略观测计费 → 防框架锁定
> - **15 秒**：做一层运行时适配层加能力注册中心：统一工具协议 MCP、Agent 间协议 A2A、模型网关、沙箱池、策略权限、观测计费。每个 Runtime 通过 adapter 暴露能力清单、生命周期和事件，平台负责发现、编排、配额、审计和灰度。关键是抽出稳定契约，避免被某框架锁死。
> - **易错**：最大难点是各 Runtime 状态工具错误模型不一致，适配层要做归一化，还要防止抽象泄漏导致能力丢失。

**速答**：做一层**运行时适配层 + 能力注册中心**：统一工具协议（MCP）、统一 Agent 间协议（A2A）、统一模型网关、统一沙箱池、统一策略/权限、统一观测与计费。每个 Runtime 通过 adapter 暴露“能力清单 + 生命周期 + 事件”，平台负责发现、编排、配额、审计和灰度。关键是抽象出稳定契约，避免被某个框架锁死。

**要点**：
- 协议：MCP 接工具，A2A 接 Agent。
- 注册：能力、版本、SLA、权限。
- 沙箱：统一隔离与资源配额。
- 策略：RBAC/ABAC、审批、审计。
- 观测：轨迹、指标、成本。
- 生命周期：部署、升级、回滚。

**追问**：最大的难点是什么？—— 各 Runtime 的语义不一致（状态、工具、错误模型），适配层要做归一化；还要防止抽象泄漏导致能力丢失。

**深入**：[C Q28](C_AI_Agent面试题与八股文.md)

## Q129 未来更可能是一个 Super Agent 通吃所有任务，还是 Host Agent 加多个 Sub Agent？（字节 · 开放题）

> [!NOTE]
> **速记卡**
> - **锚点**：统一入口 → 简单任务单 Agent → 复杂任务 Host 拆分 → 上下文权限隔离换协调成本
> - **15 秒**：更可能是混合。简单任务一个通用 Agent 直接做；复杂任务由 Host 拆给多个专用 Sub Agent，为了上下文隔离、权限隔离、并行和专业化。Super Agent 体验统一无需编排，但上下文会爆、权限难收、单点失败；Host 加 Sub 要多付协调通信成本。趋势是统一入口、按需拆分。
> - **易错**：拆分后别放任各自为政；要共享任务契约、结构化消息、统一黑板，关键决策回到 Host 验收。

**速答**：更可能是**混合**：简单任务一个通用 Agent 直接做；复杂任务由 Host/Orchestrator 拆给多个专用 Sub Agent，原因是上下文隔离、权限隔离、并行和专业化。Super Agent 的优势是体验统一、无需编排，但上下文会爆、权限难收、单点失败；Host+Sub 的代价是协调和通信。趋势是“统一入口 + 按需拆分”。

**要点**：
- Super Agent：简单、统一、适合轻任务。
- Host+Sub：隔离、并行、专业化。
- 拆分触发：上下文超限、权限不同、可并行。
- 成本：多 Agent 通信/协调开销。
- 治理：统一观测、预算、权限。
- 产品：入口统一，内部按需编排。

**追问**：拆分后怎么保证一致性？—— 共享任务契约、结构化消息、统一状态/黑板、Supervisor 验收；关键决策回到 Host。

**深入**：[C Q29](C_AI_Agent面试题与八股文.md)

## Q130 Function Calling 的原理与执行流程？模型如何知道调用哪个工具？如何理解 Tool Use？（阿里 / 快手 / 京东 · 必问）

> [!NOTE]
> **速记卡**
> - **锚点**：传 JSON Schema → 模型输出 tool_call → 宿主校验执行 → 结果回传 → 再生成
> - **15 秒**：宿主把工具的名称、描述、参数 JSON Schema 随请求传给模型，模型生成结构化 tool_call，宿主校验参数、执行真实函数，用 tool 角色和 tool_call_id 回传结果，模型再继续生成或再调用。模型靠名称描述和 schema 的语义匹配选工具，还可约束解码保格式。Tool Use 是上位概念，Function Calling 是其中一种实现。
> - **易错**：模型会编造工具；宿主必须校验工具名在注册表里，未知工具直接报错让模型改，绝不能猜着执行。

**速答**：宿主把可用工具的 **JSON Schema**（名称、描述、参数）随请求传给模型；模型在生成时输出结构化的 `tool_call`（工具名 + 参数 JSON）；宿主校验参数、执行真实函数，把结果以 `role=tool` 和 `tool_call_id` 回传；模型基于结果继续生成或再调用。模型“知道调哪个”靠工具名/描述/参数 schema 的语义匹配，以及训练时学到的工具使用模式；结构化输出可用约束解码保证格式。Tool Use 是更上位的概念，Function Calling 是其中一种实现。

**要点**：
- 工具描述要写清“做什么、何时用、参数含义、限制”。
- 模型只负责“表达调用意图”，不负责执行。
- 宿主负责校验、鉴权、执行、错误回传。
- 多轮：每次工具结果都追加到消息。
- 并行调用：一次可返回多个 tool_call。
- 可靠性：schema 校验 + 重试 + 约束解码。

**追问**：模型会不会编造工具？—— 会；宿主必须校验工具名是否在注册表里，未知工具直接返回错误让模型纠正，绝不能“猜着执行”。

**深入**：[C Q33](C_AI_Agent面试题与八股文.md)

## Q131 大模型返回的 Function Call 参数格式不对怎么办？（阿里 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：约束解码保语法 → Schema 校验查语义 → 错误回传修复重试 → 兜底降级
> - **15 秒**：四道防线：JSON mode 或约束解码保证语法合法；JSON Schema 检查字段类型必填枚举；把校验错误结构化回传给模型让它改，重试设上限；都不行就用默认值、只读降级或转人工。绝不能把未校验参数直接传给真实工具，还要记录失败样本和错误类型分布来观测。
> - **易错**：模型参数漂移常因描述模糊、schema 太复杂或上下文有冲突示例；要简化 schema、加正反例、换更强模型。

**速答**：四道防线：**约束解码/JSON mode** 保证语法合法；**JSON Schema 校验**检查字段、类型、必填、枚举；**错误回传 + 修复重试**把校验错误告诉模型让它改；**兜底**用默认值/类型转换/降级到人工。绝不能把未校验的参数直接传给真实工具；重试要设上限并记录失败样本。

**要点**：
- 语法错：缺引号、尾逗号、转义问题。
- 语义错：字段名错、类型错、缺必填、枚举越界。
- 修复：把错误信息结构化回传，限制重试次数。
- 约束：JSON schema / grammar / function calling 模式。
- 兜底：安全默认值、只读降级、人工确认。
- 观测：失败率、错误类型分布。

**追问**：为什么模型会参数漂移？—— 工具描述模糊、schema 太复杂、上下文里有冲突示例、或模型能力不足；要简化 schema、加正反例、用更强模型。

**深入**：[C Q34](C_AI_Agent面试题与八股文.md)

## Q132 MCP 是什么？主要作用？底层原理？与 Function Calling / 传统 Tool 注册的区别？（字节 / 腾讯 / 京东 / 阿里 · 必问）

> [!NOTE]
> **速记卡**
> - **锚点**：Host-Client-Server → 暴露 tools resources prompts → JSON-RPC 加 stdio/HTTP → 解耦工具供给
> - **15 秒**：MCP 是开放的工具数据接入协议：Host 经 Client 连 Server，Server 标准化暴露 tools、resources、prompts；底层 JSON-RPC 2.0，支持 stdio 和 Streamable HTTP，带能力协商和 OAuth 2.1 鉴权。它解决工具有无标准接口、能否被发现复用；Function Calling 解决模型怎么表达调用；传统注册是各应用写死 schema。MCP 让工具供给与宿主解耦、一次实现多处复用。
> - **易错**：MCP 不会取代 Function Calling；Host 把 MCP 工具转成 FC schema 给模型，选完后经 MCP 执行，是上下游关系。

**速答**：MCP（Model Context Protocol）是开放的工具/数据接入协议：Host（如 Claude Code）通过 MCP Client 连接 MCP Server，Server 以标准化方式暴露 **tools / resources / prompts**；底层是 JSON-RPC 2.0，支持 stdio 和 Streamable HTTP 传输，带能力协商、生命周期和 OAuth 2.1 鉴权。它解决的是“工具有没有标准接口、能不能被发现和复用”，而 Function Calling 解决“模型怎么表达调用”。传统 Tool 注册是每个应用自己写死 schema 和调用逻辑；MCP 让工具供给与宿主解耦，一次实现、多处复用。

**要点**：
- 角色：Host、Client、Server。
- 原语：tools（可执行）、resources（可读）、prompts（模板）。
- 传输：stdio（本地）、Streamable HTTP（远程）。
- 鉴权：OAuth 2.1、能力协商。
- vs FC：FC 是模型输出格式；MCP 是工具供给/发现/鉴权协议。
- vs 传统注册：标准化、动态发现、跨宿主复用。

**追问**：MCP 会不会取代 Function Calling？—— 不会；Host 把 MCP 工具转成 FC schema 给模型，模型选完后由 Host 经 MCP 执行；两者是上下游关系。

**深入**：[C Q35、Q36](C_AI_Agent面试题与八股文.md)

## Q133 MCP 和 Skills 有什么区别？Prompt、MCP、Skills、Subagent 分别如何理解？（字节 / 京东 / 美团 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：Prompt 怎么说 → MCP 能连什么 → Skill 这类事怎么做 → Subagent 谁来做
> - **15 秒**：一句话分清四者。Prompt 是常驻指令，管风格角色约束；MCP 是连接协议，供给工具和数据；Skill 是按需加载的能力包，含流程知识、脚本和资源，教 Agent 这类事怎么做；Subagent 是有独立上下文和权限的执行者。它们互补：Subagent 加载 Skill，Skill 再调 MCP 工具，链路是 Host 路由到 Subagent 加载 Skill 调 MCP。
> - **易错**：别用一个巨大 Prompt 代替 Skill；常驻大 Prompt 占 token、难维护，Skill 渐进披露按需加载才省。

**速答**：一句话：**Prompt 是“怎么说”，MCP 是“能连什么”，Skill 是“这类事怎么做”，Subagent 是“谁来做”**。MCP 提供可调用的工具/数据接口；Skill 是可加载的能力包，包含流程知识、脚本和资源，告诉 Agent 完成某类任务的步骤与规范；Subagent 是独立上下文/权限的执行单元。它们互补：Skill 可以调用 MCP 工具，Subagent 可以加载 Skill。

**要点**：
- Prompt：常驻指令，控制风格/角色/约束。
- MCP：连接协议，工具与数据供给。
- Skill：按需加载的过程性知识 + 脚本。
- Subagent：隔离的执行者，有自己的上下文。
- 组合：Host 路由 → Subagent 加载 Skill → 调 MCP 工具。
- 边界：MCP 不教流程，Skill 不负责连接。

**追问**：为什么不用一个巨大的 Prompt 代替 Skill？—— 常驻大 Prompt 占 token、难维护、难以按需加载；Skill 的渐进式披露只在需要时加载，既省 token 又便于版本化。

**深入**：[C Q37、Q46](C_AI_Agent面试题与八股文.md)

## Q134 Agent Skills 是什么、如何加载、如何实现？为什么用 Skills 能减少 token 消耗？（网易 / 快手 / 腾讯 · 新热点）

> [!NOTE]
> **速记卡**
> - **锚点**：目录化能力包 → SKILL.md 元数据加步骤 → 渐进式披露 → 命中才加载省 token
> - **15 秒**：Skill 是可复用的任务能力包，目录里 SKILL.md 写名称、描述、触发条件和步骤，旁边放脚本模板。加载走渐进式披露：元数据常驻，判断相关才读正文，需要时再跑脚本。省 token 是因为不用把所有流程知识塞进 system prompt。
> - **易错**：Skill 和 RAG 不同；RAG 检索知识片段偏事实，Skill 加载做事流程偏程序性能力，别混为一谈。

**速答**：Skill 是“可复用的任务能力包”，通常是一个目录：`SKILL.md` 写元数据（名称、描述、触发条件）和步骤说明，旁边放脚本、模板、参考资料。加载采用**渐进式披露**：元数据常驻，模型判断相关时才读 `SKILL.md` 正文，需要时再读资源/执行脚本。省 token 的原因是：不需要把所有流程知识塞进 system prompt，只在命中时加载必要部分。

**要点**：
- 元数据：name、description、when_to_use。
- 正文：步骤、约束、示例、工具用法。
- 资源：脚本、模板、文档，按需读取。
- 触发：描述匹配/路由/显式调用。
- 执行：脚本在沙箱里跑，结果回传。
- 版本：目录化、可评审、可测试。

**追问**：Skill 和 RAG 的区别？—— RAG 检索“知识片段”，Skill 加载“做事流程/操作手册”；前者偏事实，后者偏程序性能力。

**深入**：[C Q38、Q39](C_AI_Agent面试题与八股文.md)

## Q135 Function Call、MCP、Skill 三者区别？（B站 · 辨析题）

> [!NOTE]
> **速记卡**
> - **锚点**：FC 点菜的语言 → MCP 供应链接口 → Skill 是菜谱 → 链路互补不是替代
> - **15 秒**：三者互补不是替代。Function Call 是模型表达动作的格式，即点菜的语言；MCP 是工具数据的标准连接协议，即供应链接口；Skill 是完成一类任务的知识与脚本包，即菜谱。链路是 Skill 指导流程、模型用 FC 选工具、Host 经 MCP 调用。
> - **易错**：常见误区是把 MCP 当 Skill 或把 FC 当协议；没有 MCP 也能用 Skill，脚本可直接调本地 API。

**速答**：Function Call 是**模型表达动作的格式**；MCP 是**工具/数据的标准连接协议**；Skill 是**完成一类任务的知识与脚本包**。类比：FC 是“点菜的语言”，MCP 是“餐厅的供应链接口”，Skill 是“菜谱”。实际链路：Skill 指导流程 → 模型用 FC 选择工具 → Host 通过 MCP 调用工具。

**要点**：
- FC：输出结构化调用意图。
- MCP：工具发现、连接、鉴权。
- Skill：流程知识 + 脚本 + 资源。
- 关系：互补，不是替代。
- 常见误区：把 MCP 当 Skill，或把 FC 当协议。
- 面试：用一句类比 + 一条链路讲清。

**追问**：没有 MCP 能不能用 Skill？—— 能；Skill 里的脚本可以直接调本地 API，MCP 只是让工具接入更标准、更可复用。

**深入**：[C Q40](C_AI_Agent面试题与八股文.md)

## Q136 大规模工具集下如何降低工具调用幻觉、提升准确性？工具调用失败如何处理？（字节 / 快手 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：候选过载 → 分组检索子集 → 写好描述加路由 → 评测调优 → 失败校验重试熔断降级
> - **15 秒**：先减少选项过载：工具分组命名空间、按任务检索相关工具、只暴露必要子集；再提升描述质量，写清用途、何时用不用、参数和反例；加路由分类器先选工具域；用工具选择评测集持续调优。失败处理靠 schema 校验、错误回传重试、备用工具、超时熔断、幂等和人工降级。
> - **易错**：工具描述不是越长越好；太长占 token 稀释重点，要短而准，详细文档放按需加载的资源里。

**速答**：先减少“选项过载”：工具分组/命名空间、按任务检索相关工具、只暴露必要子集；再提升描述质量：写清用途、何时用/不用、参数、示例和反例；加路由/分类器先选工具域；用工具选择评测集持续调优。失败处理：schema 校验、错误回传重试、备用工具、超时/熔断、幂等、降级与人工。

**要点**：
- 工具数量：分层、检索、动态加载。
- 描述：语义清晰、边界明确、示例。
- 路由：先分类再选工具，降低歧义。
- 评测：工具选择准确率、参数正确率。
- 失败：校验、重试、fallback、熔断。
- 观测：调用成功率、错误类型。

**追问**：工具描述越长越好吗？—— 不是；过长会占 token、稀释重点；要结构化、短而准，把详细文档放到按需加载的资源里。

**深入**：[C Q41、Q56](C_AI_Agent面试题与八股文.md)
## Q137 没有 MCP 之前多 Agent 协同是怎么做的？（用 Function Calling 分发） （Agent · 历史）

> [!NOTE]
> **速记卡**
> - **锚点**：主 Agent 把子 Agent 包成工具 → FC 选子 Agent → 宿主路由执行回传 → 缺点重复集成
> - **15 秒**：靠中心编排加 Function Calling 加自建工具注册表：主 Agent 把各子 Agent 能力包成带名称描述和参数 schema 的工具，模型选调哪个子 Agent，宿主执行对应 HTTP 或 RPC 再回传结果。也有消息队列、自定义协议、直接函数调用等方式。问题是每接一个 Agent 就要重复写 schema 鉴权路由，难复用，这正是 MCP 和 A2A 想标准化的部分。
> - **易错**：这跟现在的 A2A 不同；以前是把 Agent 伪装成工具，缺任务生命周期和能力发现，A2A 把它们标准化了。

**速答**：靠“中心编排 + Function Calling + 自建工具注册表”：主 Agent 把各子 Agent 的能力包装成工具（名称、描述、参数 schema），模型选择调用哪个子 Agent，宿主执行对应的 HTTP/RPC 请求，把结果回传。也有共享消息队列、自定义协议、直接函数调用等方式。问题是每接一个 Agent 都要重复写 schema、鉴权和路由，集成成本高、难复用，这正是 MCP/A2A 想标准化的部分。

**要点**：
- 主 Agent 把子 Agent 当工具。
- 工具注册表 + FC schema。
- 宿主负责路由、鉴权、超时。
- 结果结构化回传。
- 缺点：重复集成、协议不统一。
- 演进：MCP 统一工具，A2A 统一 Agent 协作。

**追问**：这和现在的 A2A 有什么区别？—— 以前是把 Agent 伪装成工具，缺少任务生命周期、能力发现和长任务语义；A2A 把这些标准化了。

**深入**：[C Q42](C_AI_Agent面试题与八股文.md)

## Q138 MCP 是否已经过时？为什么现在没那么流行了？（阿里千问 · 开放题）

> [!NOTE]
> **速记卡**
> - **锚点**：没过时 → 从 hype 进落地 → 鉴权运维质量延迟致降温 → 替代方案分流
> - **15 秒**：没过时，只是从炒作期进入落地期。MCP 仍是工具接入事实标准之一，热度下降有原因：远程鉴权和多租户复杂、部署运维成本、工具质量参差、延迟稳定问题，以及 Skills、厂商内置工具分流。别简单说过时，要讲它解决什么、哪些坑。
> - **易错**：MCP 最大安全风险是工具投毒、恶意 Server、过度授权，以及工具描述或返回内容里的提示注入；要做来源校验和最小权限。

**速答**：没过时，只是从“ hype 期”进入“落地期”。MCP 仍是工具接入的事实标准之一，但热度下降有几个现实原因：远程鉴权和多租户复杂、stdio/HTTP 部署运维成本、工具质量参差、延迟和稳定性问题、以及 Skills/Agent SDK/厂商内置工具等替代方案分流。面试时别简单说“过时”，要讲清它解决了什么、哪些场景仍最适合、以及工程上的坑。

**要点**：
- 仍适合：标准化工具接入、跨宿主复用、生态集成。
- 降温原因：安全、运维、质量、延迟。
- 竞争：Skills、内置工具、A2A、各家 SDK。
- 选型：内部工具多、要复用时值得上。
- 风险：权限、供应链、工具投毒。
- 趋势：协议收敛，产品层封装。

**追问**：MCP 最大的安全风险？—— 工具投毒/恶意 Server、过度授权、提示注入通过工具描述或返回内容进入模型；要做来源校验、最小权限和内容隔离。

**深入**：[C Q43](C_AI_Agent面试题与八股文.md)

## Q139 A2A 和 MCP 是什么关系？多 Agent 之间的通信协议应该怎么设计？（阿里千问 / 字节 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：MCP 管 Agent 到工具 → A2A 管 Agent 到 Agent → 能力发现任务生命周期 → 互补不替代
> - **15 秒**：MCP 管 Agent 到工具数据，A2A 管 Agent 到 Agent，含能力发现 Agent Card、任务生命周期、消息和产物，两者互补不替代。多 Agent 协议要定义任务信封，带 task_id、意图、payload schema、deadline、trace_id，加状态机、鉴权、幂等、版本、错误码和超时。
> - **易错**：别让 Agent 直接互相调函数；缺点是缺发现、生命周期、鉴权和可观测，协议化才能跨团队跨运行时协作。

**速答**：MCP 管 **Agent 到工具/数据**，A2A 管 **Agent 到 Agent**：能力发现（Agent Card）、任务生命周期（Task）、消息（Message/Part）、产物（Artifact）。两者互补，不替代。多 Agent 通信协议要定义：任务信封（task_id、from/to、意图、payload schema、deadline、trace_id）、状态机（submitted/working/completed/failed）、鉴权、幂等、版本、错误码和超时。

**要点**：
- A2A：能力发现、任务委派、长任务、流式更新。
- MCP：工具/资源/prompt 的标准化接入。
- 信封：可追踪、可重试、可审计。
- 状态：显式完成/失败/需输入。
- 幂等：同一 task_id 重复提交不重复执行。
- 安全：双向认证、最小权限。

**追问**：为什么不能让 Agent 直接互相调函数？—— 缺少发现、生命周期、鉴权和可观测；协议化后才能跨团队、跨运行时协作。

**深入**：[C Q44、Q45](C_AI_Agent面试题与八股文.md)

## Q140 如果让你设计一套 Agent Skill 系统，你会怎么设计？一个好的 Skill 结构应该包含哪些字段？（快手 · 设计题）

> [!NOTE]
> **速记卡**
> - **锚点**：注册发现 → 加载执行 → 治理 → 评测；字段含元数据契约流程资源质量运维
> - **15 秒**：分四层：注册发现，管目录元数据版本；加载执行，做渐进披露、脚本沙箱、工具绑定；治理，管权限审计灰度回滚；评测，看触发准确率、任务成功率、token 和延迟。一个好 Skill 要有名称描述触发条件、输入输出契约、步骤说明、依赖工具、示例、约束与失败处理、版本负责人。
> - **易错**：Skill 防止滥用不能只靠说明；要权限绑定、输入校验、沙箱执行、审计日志和高风险动作人工确认。

**速答**：分四层：**注册发现**（Skill 目录、元数据、版本）、**加载执行**（渐进式披露、脚本沙箱、工具绑定）、**治理**（权限、审计、灰度、回滚）、**评测**（触发准确率、任务成功率、token/延迟）。一个好 Skill 至少包含：名称、描述、触发条件（何时用/不用）、输入输出契约、步骤说明、依赖工具、示例、约束与失败处理、版本/负责人。

**要点**：
- 元数据：name、description、when_to_use。
- 契约：inputs/outputs、schema。
- 流程：步骤、决策点、边界。
- 资源：脚本、模板、参考文档。
- 质量：示例、反例、验收标准。
- 运维：版本、权限、评测、灰度。

**追问**：Skill 怎么防止被滥用？—— 权限绑定、输入校验、沙箱执行、审计日志、人工确认高风险动作。

**深入**：[C Q46、Q47](C_AI_Agent面试题与八股文.md)

## Q141 注册了上百个候选 Skill 该怎么处理——检索、分层还是渐进式披露？（快手 · 进阶）

> [!NOTE]
> **速记卡**
> - **锚点**：分层分域 → 检索召回 Top-N → 渐进披露只加载命中 → 绝不全文塞 prompt
> - **15 秒**：三者结合而非二选一。先用分层命名空间按领域分组，再用检索对描述做 embedding 或关键词召回 Top-N，最后用渐进式披露只加载命中 Skill 的正文和资源。把上百个 Skill 全文塞进 system prompt 会 token 爆炸、选择困难、互相干扰。
> - **易错**：检索 Skill 和检索文档不一样；Skill 描述更短更偏能力和意图，要按任务类型优化，还要考虑互斥依赖。

**速答**：三者结合：先用**分层/命名空间**把 Skill 按领域分组，再用**检索**（对描述做 embedding/关键词）召回 Top-N 候选，最后用**渐进式披露**只加载命中 Skill 的正文和资源。绝不能把上百个 Skill 的全文塞进 system prompt——token 爆炸、选择困难、互相干扰。

**要点**：
- 分层：领域 → 子领域 → Skill。
- 检索：描述向量 + 关键词 + 规则。
- 披露：元数据常驻，正文按需。
- 路由：先选领域，再选 Skill。
- 评测：触发准确率、漏触发率。
- 治理：去重、合并、下线。

**追问**：检索 Skill 和检索文档有什么不同？—— Skill 的描述更短、更偏“能力/意图”，要针对任务类型优化；还要考虑互斥/依赖关系。

**深入**：[C Q48](C_AI_Agent面试题与八股文.md)

## Q142 Skill 相比纯模型回答为什么能提升准确性？你怎么验证一个 Skill 真的带来了效率提升？（快手）

> [!NOTE]
> **速记卡**
> - **锚点**：流程约束加脚本 → 减少自由发挥 → 对照实验 → 切片看是否普适
> - **15 秒**：Skill 把这类任务怎么做固化成流程、约束和脚本，减少模型自由发挥，步骤确定、工具用法明确、失败处理写清，所以更稳更准。验证做对照实验：同一批任务有 Skill 和没 Skill 各跑一遍，比成功率、token、延迟和接管率，再按难度切片。
> - **易错**：Skill 会限制泛化；要写清适用边界，不匹配时回退到通用 Agent，不能硬套所有任务。

**速答**：Skill 把“这类任务怎么做”固化成流程、约束、示例和脚本，减少了模型自由发挥的空间：步骤确定、工具用法明确、边界和失败处理写清，所以更稳、更准。验证要做**对照实验**：同一批任务，有/无 Skill 各跑一遍，比较任务成功率、格式合规率、token 消耗、延迟和人工接管率；再按任务类型切片，确认提升不是个别样本。

**要点**：
- 机制：流程约束 + 领域知识 + 可执行脚本。
- 指标：成功率、正确率、token、延迟。
- 对照：随机分流、同模型同 prompt。
- 切片：按难度/意图/长度。
- 显著性：样本量和置信区间。
- 回归：确认没有损害其他任务。

**追问**：Skill 会不会限制模型的泛化？—— 会；所以 Skill 要写“适用边界”，不匹配时回退到通用 Agent，而不是硬套。

**深入**：[C Q49](C_AI_Agent面试题与八股文.md)

## Q143 工具调用的编排放在 Skill 里还是 Agent 里？工具在 Agent 内定义，还是由 MCP 平台统一提供？（Agent · 架构）

> [!NOTE]
> **速记卡**
> - **锚点**：决策在 Agent → 流程在 Skill → 工具供给在平台 → 按权限绑定子集
> - **15 秒**：三者分工：决策在 Agent，决定做什么、用不用 Skill；流程在 Skill，描述这类任务按什么步骤调哪些工具；工具供给在平台，由 MCP 或工具网关统一注册、鉴权、审计，Agent 只绑定有权限的子集。这样避免每个 Agent 重复定义工具，便于治理；工具 schema 变更要注意兼容。
> - **易错**：工具定义放 Agent 里有问题；会重复、漂移、权限难统一、升级困难，平台化后一处修改处处生效。

**速答**：**决策在 Agent，流程在 Skill，工具供给在平台**。Agent 决定“做什么、用不用 Skill”；Skill 描述“这类任务按什么步骤、调哪些工具”；工具本身由 MCP 平台/工具网关统一注册、鉴权、审计，Agent 只绑定自己有权限的子集。这样避免每个 Agent 重复定义工具，也便于治理。

**要点**：
- Agent：目标、规划、选择。
- Skill：可复用流程与约束。
- 平台：工具注册、鉴权、限流、审计。
- 绑定：Agent 按权限声明可用工具。
- 版本：工具 schema 变更要兼容。
- 观测：按 Agent/Skill/工具维度统计。

**追问**：工具定义放 Agent 里有什么问题？—— 重复、漂移、权限难统一、升级困难；平台化后一处修改、处处生效。

**深入**：[C Q50](C_AI_Agent面试题与八股文.md)

## Q144 如何决定哪个 Agent 能访问哪些 MCP 服务？所有 Agent 都能访问全部 MCP 吗？（Agent · 权限）

> [!NOTE]
> **速记卡**
> - **锚点**：不能全开 → 最小权限能力清单 → OAuth scope 加策略引擎 → 高风险审批加审计
> - **15 秒**：不能全开。按最小权限做能力清单：每个 Agent 声明需要的工具资源，平台用 allowlist 加 OAuth scope 加策略引擎如 RBAC 或 ABAC 授权，高风险工具单独审批，敏感数据脱敏或做行级过滤，不同 Agent 用不同凭据。还要审计、配额和熔断。
> - **易错**：权限变更要灰度；先小范围 Agent 或租户放开，观察错误和滥用再扩大，保留快速回收开关。

**速答**：不能全开。按**最小权限**做能力清单：每个 Agent 声明需要的工具/资源，平台用 allowlist + OAuth scope + 策略引擎（RBAC/ABAC）授权；高风险工具单独审批，敏感数据做脱敏/行级过滤。还要有审计、配额和熔断。

**要点**：
- 能力清单：Agent → 允许的 MCP Server/工具。
- 鉴权：OAuth scope、服务账号、短期令牌。
- 策略：按租户/角色/环境。
- 高风险：人工审批、双人复核。
- 审计：谁调了什么、返回什么。
- 隔离：不同 Agent 不同凭据。

**追问**：权限变更怎么灰度？—— 先小范围 Agent/租户放开，观察错误和滥用，再逐步扩大；保留快速回收开关。

**深入**：[C Q51](C_AI_Agent面试题与八股文.md)

## Q145 模型输出格式漂移导致工具调用失败，如何用提示词约束加结构化校验解决？边界条件和错误场景怎么定义？（快手 · 工程）

> [!NOTE]
> **速记卡**
> - **锚点**：契约先行 schema 唯一来源 → 约束解码 → Schema 校验 → 错误回传限次重试 → 兜底
> - **15 秒**：三层解决：提示词侧明确 schema、只输出 JSON、给正反例；解码侧用 JSON mode 或约束解码；宿主侧用 JSON Schema 校验，失败把结构化错误回传让模型修，限次数。边界要逐一列出：缺字段、多字段、类型错、枚举越界、空值、超长、非法字符、拒答无工具可调，每类给错误码和处理策略。
> - **易错**：约束解码会影响效果；对工具调用通常利大于弊，但开放式生成要谨慎使用，别一刀切。

**速答**：提示词侧：明确输出 schema、只输出 JSON、给正例/反例、把工具描述写清；解码侧用 JSON mode/约束解码；宿主侧用 JSON Schema 校验，失败就把结构化错误回传让模型修复（限次数）。边界要定义：缺字段、多字段、类型错、枚举越界、空值、超长、非法字符、拒答/无工具可调；每类给明确的错误码和处理策略。

**要点**：
- 契约先行：schema 是唯一事实源。
- 约束解码：保证语法合法。
- 校验：类型、必填、枚举、范围。
- 修复：错误回传 + 重试上限。
- 兜底：默认值、只读降级、人工。
- 观测：错误类型分布、修复成功率。

**追问**：约束解码会不会影响效果？—— 可能限制表达；对工具调用通常利大于弊，对开放式生成要谨慎。

**深入**：[C Q52](C_AI_Agent面试题与八股文.md)

## Q146 工具调用报错、长时间无响应、连续失败时的重试、超时与异常隔离策略怎么设计？（快手 / 蔚来 · 工程）

> [!NOTE]
> **速记卡**
> - **锚点**：独立超时重试预算 → 退避加幂等键 → 熔断切备用 → 舱壁隔离 → 死信告警
> - **15 秒**：每个工具设独立超时和重试预算，重试用指数退避加抖动，只对幂等操作重试并带幂等键；连续失败触发熔断切备用或只读降级；用舱壁隔离不同工具资源防一个拖垮全局；失败结构化回传给模型换策略或向用户说明；不可恢复的进死信队列告警。
> - **易错**：模型会一直重试同一个失败工具；运行时必须检测重复调用签名强制终止或提示换工具，不能靠模型自觉。

**速答**：每个工具设独立超时和重试预算；重试用指数退避 + 抖动，只对幂等操作重试，带幂等键；连续失败触发熔断，切备用工具/只读降级；用舱壁隔离不同工具的资源，防一个工具拖垮全局；失败要结构化回传模型，让它换策略或向用户说明；不可恢复的进死信队列并告警。

**要点**：
- 超时：连接/读取/总时长分开。
- 重试：次数上限、退避、抖动、幂等。
- 熔断：失败率/连续失败阈值，半开探测。
- 隔离：线程池/连接池/配额。
- 降级：备用工具、缓存、人工。
- 观测：错误率、P99、重试次数。

**追问**：模型一直重试同一个失败工具怎么办？—— 运行时检测重复调用签名，强制终止或提示换工具；不能只靠模型自觉。

**深入**：[C Q53](C_AI_Agent面试题与八股文.md)

## Q147 大量工具并存时，如何提升模型选对工具的准确率？除了工具描述还有什么手段？（Agent · 工具选择）

> [!NOTE]
> **速记卡**
> - **锚点**：降低候选规模与歧义 → 检索分层路由 → 精简 schema 统一命名 → 评测与轨迹微调
> - **15 秒**：除了写好描述，还能：工具分组命名空间、按任务检索候选工具、先路由到工具域再细选、给正反例和何时不用、简化 schema、统一命名、做工具选择评测集、用工具轨迹微调或偏好优化、运行时限制可选工具集合。核心是降低候选空间的歧义和规模。
> - **易错**：工具名字很关键；要用语义清晰、动词开头的命名，避免 get_data 这种模糊名造成选择歧义。

**速答**：除了写好描述，还可以：工具分组/命名空间、按任务检索候选工具、先路由到工具域再细选、给正反例和“何时不用”、简化 schema、统一命名、做工具选择评测集、用工具使用数据微调/偏好优化、以及在运行时限制可选工具集合。核心是降低候选空间的歧义和规模。

**要点**：
- 检索：按 query 召回相关工具。
- 分层：领域 → 工具。
- 描述：用途、边界、示例、反例。
- Schema：精简、明确、少嵌套。
- 评测：选择准确率、参数正确率。
- 训练：工具调用轨迹微调。

**追问**：工具名字重要吗？—— 重要；语义清晰、动词开头的命名能显著降低选择歧义，避免 `get_data` 这种模糊名。

**深入**：[C Q56](C_AI_Agent面试题与八股文.md)
## Q148 Agent 的短期记忆和长期记忆如何实现、如何区分？记忆管理如何设计？（京东 / 携程 / 美团 / 快手 · 必问）

> [!NOTE]
> **速记卡**
> - **锚点**：短期在窗口服务当前任务 → 长期持久化跨会话 → 管理靠写入、召回、整合、遗忘
> - **15 秒**：短期记忆是当前会话工作记忆，放上下文里，含最近消息、工具结果、任务进度；长期跨会话持久化用户偏好和事实，存外部库。区分看生命周期和用途：短期服务当前任务，长期服务个性化和复用。管理分写入、召回、整合、遗忘。
> - **易错**：记忆和 RAG 不同；RAG 读外部知识库，记忆读关于用户和 Agent 自身的状态，隐私要求更高。

**速答**：短期记忆是**当前会话的工作记忆**，放在上下文窗口里：最近消息、工具结果、任务进度；长期记忆是**跨会话持久化**的用户偏好、事实、经验，存在外部存储（向量库/数据库/图库）。区分看生命周期和用途：短期服务当前任务，长期服务个性化与复用。记忆管理要有写入（什么值得记）、召回（何时取）、整合（去重/冲突/摘要）、遗忘（过期/删除）四个环节。

**要点**：
- 短期：消息缓冲、摘要、工具结果卸载。
- 长期：结构化事实、偏好、情景记忆、语义记忆。
- 写入：重要性评分、去重、脱敏。
- 召回：向量 + 关键词 + 时间/实体过滤。
- 整合：合并冲突、更新旧值、生成摘要。
- 遗忘：TTL、衰减、用户删除权。

**追问**：记忆和 RAG 有什么区别？—— RAG 读外部知识库，记忆读“关于用户/Agent 自身的状态”，写入模式和隐私要求不同。

**深入**：[C Q62、Q63](C_AI_Agent面试题与八股文.md)

## Q149 记忆模块选什么数据库，选型依据？（京东科技 · 选型）

> [!NOTE]
> **速记卡**
> - **锚点**：会话态 Redis → 事务加中小向量 Postgres → 亿级向量 Milvus → 多跳 Neo4j → 分层组合
> - **15 秒**：按访问模式选。会话高频读写用 Redis；要事务加向量用 Postgres 加 pgvector；大规模向量用 Milvus 或 Qdrant；关系多跳用 Neo4j；原始对话大对象用对象存储；事件流用 Kafka。常见组合是 Redis 会话加 Postgres 元数据加向量库召回加对象存储原文。依据是一致性、延迟、规模、查询类型和运维成本。
> - **易错**：别用一个数据库全包；向量事务关系缓存优化目标不同，全包往往某方面妥协，分层更灵活。

**速答**：按访问模式选：会话态/高频读写用 Redis；需要事务 + 向量检索用 Postgres + pgvector；大规模向量用 Milvus/Qdrant；关系/多跳用 Neo4j；原始对话和大对象用对象存储；事件流用 Kafka。常见组合是“Redis 会话 + Postgres 元数据 + 向量库语义召回 + 对象存储原文”。依据是：一致性、延迟、规模、查询类型、运维成本。

**要点**：
- Redis：低延迟、TTL、会话缓存。
- Postgres：事务、结构化过滤、中小规模向量。
- Milvus/Qdrant：亿级向量、ANN。
- Neo4j：实体关系、多跳。
- 对象存储：原文、附件、审计。
- 组合：分层存储，冷热分离。

**追问**：为什么不用一个数据库全包？—— 向量、事务、关系、缓存的优化目标不同；全包往往在某一方面妥协，分层更灵活。

**深入**：[C Q64](C_AI_Agent面试题与八股文.md)

## Q150 记忆如何召回？如何评估召回效果？如何避免不同问题召回记忆相互污染？（字节 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：多路召回融合 → 相关性重要性新近性加权重排 → 命名空间隔离 → 阈值去冲突
> - **15 秒**：召回用向量、关键词、实体时间过滤多路融合，再按重要性和新近性重排。评估看命中率、下游任务成功率和引用纠错率。防污染靠按 user、session、task 命名空间强制隔离，再加去重、冲突消解和相关性阈值，只召回与当前意图相关的。
> - **易错**：记忆召回不是越多越好；无关记忆会干扰模型、增 token 还造成污染，要阈值加重排加预算。

**速答**：召回通常多路融合：向量相似 + 关键词 + 实体/时间过滤 + 重要性/新近性加权，再 rerank。评估看：召回命中率、下游任务成功率、人工相关性评分；离线用标注的“问题–应召回记忆”对，线上看引用率和纠错率。防污染靠：按用户/会话/任务命名空间隔离、去重、冲突消解（新值覆盖旧值）、相关性阈值、以及只召回与当前意图相关的记忆。

**要点**：
- 多路：语义、字面、实体、时间。
- 排序：相关性 + 重要性 + 新近性。
- 隔离：user_id/session_id/tenant 强制过滤。
- 去重：相似记忆合并。
- 冲突：时间优先/来源优先。
- 评估：命中率、任务增益、误召回率。

**追问**：记忆召回越多越好吗？—— 不是；无关记忆会干扰模型、增加 token，还会造成“记忆污染”；要阈值 + rerank + 预算。

**深入**：[C Q65、Q66](C_AI_Agent面试题与八股文.md)

## Q151 上下文管理机制如何设计？上下文压缩有哪些策略、如何避免过滤有用信息 / 保留噪声？（京东物流 / 阿里 · 必问）

> [!NOTE]
> **速记卡**
> - **锚点**：预算分配 → 内容选择 → 压缩卸载 → 排序 → 校验，pin 住约束目标
> - **15 秒**：上下文管理等于预算分配、内容选择、排序、压缩、校验。压缩有滑动窗口、分层摘要、抽取关键句、工具结果截断卸载。避免丢信息要 pin 住约束、目标和关键事实，保留最近原始消息，噪声用相关性过滤和去重去掉。
> - **易错**：压缩别只扔掉旧内容；要和 RAG 配合，把历史工具结果落盘，上下文只留摘要和句柄按需回读。

**速答**：上下文管理=预算分配 + 内容选择 + 排序 + 压缩 + 校验。压缩策略：滑动窗口、摘要（递归/分层）、抽取式（保留关键句/实体）、工具结果截断/卸载、结构化状态（把任务进度写成 JSON 而不是保留全部对话）。避免丢有用信息：显式 pin 住用户约束、目标、关键事实；保留最近原始消息；摘要后做问答校验；对噪声用相关性过滤和去重。

**要点**：
- 预算：system/tools/history/retrieval/output 分桶。
- 选择：相关性、重要性、新近性。
- 压缩：摘要、抽取、结构化、卸载。
- 排序：重要内容放头尾，避开中间。
- 校验：压缩后能否回答关键问题。
- 观测：token 使用、压缩次数、任务成功率。

**追问**：压缩和 RAG 怎么配合？—— 先把历史/工具结果落盘，需要时用检索回读；上下文只保留摘要和句柄，这是“外部记忆 + 按需加载”。

**深入**：[C Q67、Q68](C_AI_Agent面试题与八股文.md)

## Q152 长对话 / 上下文窗口受限如何处理超长上下文？滑动窗口 + 摘要方案？（字节 / 腾讯 · 必问）

> [!NOTE]
> **速记卡**
> - **锚点**：最近 N 轮保原文 → 更早分层摘要 → 关键约束 pin 住 → 历史落盘检索回读
> - **15 秒**：常用滑动窗口加分层摘要加检索：最近 N 轮保留原文保证连贯和指代，更早对话滚动摘要成历史纪要，关键实体约束单独 pin，需要细节时从落盘历史用检索回读，再配合工具结果卸载和结构化任务状态。触发按 token 阈值而不是按轮数。
> - **易错**：摘要会漂移丢细节；别一次性重写，接近阈值时增量做，保留上一版摘要做 diff 防信息漂移。

**速答**：常用“**滑动窗口 + 分层摘要 + 检索**”：最近 N 轮保留原文，更早的对话滚动摘要成一段“历史纪要”，关键实体/约束单独 pin；需要细节时用检索从落盘的历史里回读。再配合工具结果卸载、结构化任务状态，避免把整段对话一直背着。

**要点**：
- 最近窗口：保证连贯性和指代。
- 摘要：递归/分层，保留决策和约束。
- Pin：用户偏好、目标、未完成事项。
- 检索：历史落盘，按需回读。
- 触发：按 token 阈值，不是按轮数。
- 风险：摘要漂移、细节丢失。

**追问**：摘要多久做一次？—— 接近阈值时增量做，不要一次性重写；保留上一版摘要做 diff，防止信息漂移。

**深入**：[C Q69](C_AI_Agent面试题与八股文.md)

## Q153 上下文管理的本质是什么？一套完整的上下文管理策略包含哪些环节，最重要的是哪一环？（字节 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：有限窗口做取舍 → 采集选择压缩排序校验 → 最重要的是选择 → 选错后面救不回
> - **15 秒**：本质是在有限窗口里做取舍：什么进、什么留、什么压、什么丢。环节是采集、按相关性选择、压缩、排序、校验。最重要是选择，选错了压缩和排序都救不回，垃圾进垃圾出。判断选对没，用任务成功率和消融。
> - **易错**：别把压缩当核心；压缩再精巧也补不回选错的信息，排序要避开中间位置防中间遗忘。

**速答**：本质是**在有限窗口里做信息取舍**：什么进、什么留、什么压、什么丢。完整环节：采集（候选信息）→ 选择（相关性/重要性）→ 压缩（摘要/抽取/卸载）→ 排序（位置）→ 校验（是否够用）。最重要的是**选择**：选错了，压缩和排序都救不回来；垃圾进、垃圾出。

**要点**：
- 采集：对话、工具、检索、记忆。
- 选择：相关性、时效、权威、任务阶段。
- 压缩：摘要、抽取、结构化。
- 排序：头尾优先，避免中间遗忘。
- 校验：关键问题能否回答。
- 反馈：任务失败时回查是否缺上下文。

**追问**：怎么判断“选对了”？—— 用任务成功率 + 消融：去掉某类信息看是否掉点；或让模型指出还缺什么。

**深入**：[C Q70](C_AI_Agent面试题与八股文.md)

## Q154 上下文压缩应该放在链路的哪一步？是先压缩再向量化，还是反过来？（字节 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：检索 → 压缩 → 组装；先压再嵌入 → 语义破坏 → 召回失真
> - **15 秒**：顺序是先检索、再压缩、后组装。向量化必须用完整语义单元，先压缩再 embedding 会丢细节和指代，召回直接变差。所以入库不压，用原始块匹配，只压命中片段。超长文档可先分层摘要，但要留原文索引。
> - **易错**：别用压后的摘要直接建索引，embedding 对截断改写很敏感，会让召回整体变差。

**速答**：**先检索、再压缩、后组装**。向量化必须用完整语义单元，先压缩再 embedding 会破坏语义、导致召回失真；正确顺序是：文档切块 → 向量化入库 → 检索/rerank → 对命中片段做压缩（抽取/摘要）→ 装入上下文。对对话历史也是先选相关段，再压缩。

**要点**：
- 入库：不压缩，保留完整语义。
- 检索：用原始块做向量匹配。
- 压缩：只对候选片段做。
- 组装：按预算拼 prompt。
- 例外：超长文档可先分层摘要再检索，但要保留原文索引。
- 评估：压缩前后答案质量对比。

**追问**：为什么不能压缩后再 embedding？—— embedding 模型对截断/改写敏感，压缩会丢细节和指代，向量漂移，召回直接变差。

**深入**：[C Q71](C_AI_Agent面试题与八股文.md)

## Q155 工具调用结果怎么压缩——原地压缩还是交给另一个模型处理？压缩之后对执行效果和耗时有什么影响？（字节 · 工程）

> [!NOTE]
> **速记卡**
> - **锚点**：规则原地截断（快、死板） → 超预算转小模型摘要（灵活、多一次调用） → 原文落盘 + 句柄回读
> - **15 秒**：常分层：先规则截断和字段抽取，还超预算再上小模型摘要。原地压缩快但规则死板；模型摘要灵活，却多一次调用，加延迟成本还可能引误差。两种都留原文句柄，需要细节再回读。省 token 降延迟，但可能丢关键细节。
> - **易错**：代码、报错、金额、ID 这类精确值不能摘要，必须留原文或结构化字段，否则会失真。

**速答**：两种都可用：**原地压缩**（截断、结构化抽取、只保留关键字段）快、便宜，但规则死；**交给小模型摘要**更灵活，但增加一次调用、延迟和成本，还可能引入误差。常见做法是分层：先规则截断/字段抽取，仍超预算再上小模型摘要；原始结果落盘保留句柄，模型需要细节时可回读。压缩会省 token、降延迟，但可能丢关键细节、影响后续推理。

**要点**：
- 规则优先：JSON 字段裁剪、表格转摘要。
- 模型摘要：适合长文本/网页。
- 保留原文：对象存储 + handle。
- 预算：按工具类型设上限。
- 质量：压缩后跑关键问题校验。
- 观测：压缩率、回读率、任务成功率。

**追问**：什么结果不能压缩？—— 需要精确值的内容（代码、报错、金额、ID）要保留原文或结构化字段，摘要会失真。

**深入**：[C Q72](C_AI_Agent面试题与八股文.md)

## Q156 为什么上下文越长，模型结果反而越不稳定？为什么指令在上下文里的位置会影响效果？System Prompt 为什么要放最前面？（通用 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：token 变多 → 注意力稀释 + 中间遗忘 → 位置偏置 → System 前置（训练层级 + 首因 + 可缓存）
> - **15 秒**：长上下文会注意力稀释、中间召回的 U 形效应、旧信息和冲突噪声。System 放最前：符合 system 高于 user 高于 tool 的训练层级，利用首因效应，稳定前缀方便缓存。关键约束可在结尾再强调。但长上下文不一定差，相关信息也能用好。
> - **易错**：别一刀切说长上下文必然变差，真正的问题在无关信息和位置，不在长度本身。

**速答**：长上下文会带来**注意力稀释**（关键信息被淹没）、**lost-in-the-middle**（中间位置召回差）、**噪声与矛盾**（旧信息/无关工具结果干扰）、以及位置偏置。模型对开头和结尾更敏感，中间容易忽略。System Prompt 放最前面有三个原因：符合训练时的指令层级、利用首因效应、以及作为稳定前缀便于 prompt caching；关键约束也可以在结尾再强调一次。

**要点**：
- 注意力稀释：token 越多，单位信息权重越低。
- 中间遗忘：U 形位置效应。
- 噪声：过期/冲突信息。
- 指令层级：system > user > tool。
- 缓存：稳定前缀降低成本。
- 技巧：关键指令头尾各放一次。

**追问**：长上下文一定差吗？—— 不一定；如果信息高度相关、结构清晰，长上下文也能用好；问题在于无关信息和位置。

**深入**：[C Q73](C_AI_Agent面试题与八股文.md)

## Q157 快到上下文窗口阈值时，如何避免一次性大段压缩打断用户体验？（字节 · 工程）

> [!NOTE]
> **速记卡**
> - **锚点**：不等撞线 → 平时增量滚动摘要 → 近阈值小步合并 + pin 关键 → 后台异步不阻塞
> - **15 秒**：别等撞线才压。平时滚动摘要旧消息、工具结果落盘，按七成水位分级触发；临近阈值只做小步合并，保留最近窗口和关键 pin。压缩放后台异步，不阻塞回复。要点是管好水位和粒度；生成中不改上下文，先完成本轮再应用。
> - **易错**：压缩失败要有兜底，新开 session 或提示用户，别让人卡在“正在压缩”不动。

**速答**：不要等撞线才压。做**增量压缩**：平时就把旧消息滚动摘要、工具结果落盘；接近阈值时只做小步合并，保留最近窗口和关键 pin；压缩在后台/异步做，不阻塞当前回复；必要时提示用户“正在整理上下文”。关键是预算水位和压缩粒度，而不是一次性重写。

**要点**：
- 水位：70%/85% 分级触发。
- 增量：滚动摘要，保留上一版。
- 异步：不阻塞生成。
- 优先级：pin 关键信息，丢低价值内容。
- 兜底：压缩失败则新开 session/提示。
- 观测：压缩耗时、token 曲线。

**追问**：压缩时正在生成怎么办？—— 不能改正在使用的上下文；先完成当前轮，再在下一轮应用压缩，或用双缓冲。

**深入**：[C Q74](C_AI_Agent面试题与八股文.md)
## Q158 除了压缩，还有哪些规避上下文窗口限制的方案（落盘摘要、外部记忆、大结果卸载）？大结果卸载在工程上怎么实现？（字节 / 蔚来 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：落盘摘要 / 外部记忆 / 大结果卸载 / 子 Agent 隔离 → 生成 artifact_id → 上下文留摘要 + id → 工具分段回读
> - **15 秒**：主要有四类。卸载的实现是：生成 artifact_id，大 JSON、日志、网页存对象存储，上下文只放摘要加 id 和读取说明，模型再分段回读避免爆窗。存储带 TTL 和权限，任务结束清理。好处是省窗口，风险是模型忘了回读。
> - **易错**：回读接口要分页或检索，别一次全吐回来，否则等于没卸载，窗口又爆了。

**速答**：四类：**落盘摘要**（历史/工具结果存文件，上下文只留摘要）、**外部记忆**（向量库/数据库，按需检索）、**大结果卸载**（把大 JSON/日志/网页存对象存储，给模型一个 handle，需要时用工具回读）、**子 Agent 隔离**（把重上下文任务丢给子 Agent，只回传结论）。卸载实现：生成 artifact_id → 存对象存储/文件系统 → 上下文里放“摘要 + id + 读取工具说明” → 模型调用 `read_artifact(id, query)` 分段回读。

**要点**：
- 存储：对象存储/本地文件，带 TTL 和权限。
- 句柄：id + 摘要 + 元数据。
- 回读：分页/检索，避免再次爆窗。
- 生命周期：任务结束清理或归档。
- 安全：脱敏、访问控制、审计。
- 观测：卸载量、回读次数、命中率。

**追问**：卸载后模型忘了怎么办？—— 在上下文里保留“有什么、在哪、怎么取”的索引；关键结论直接摘要留下，不要只给 id。

**深入**：[C Q75](C_AI_Agent面试题与八股文.md)

## Q159 多轮长任务如何避免「任务目标迷失」？怎么理解「无限长记忆」和必须舍弃历史信息之间的矛盾？（字节 · 进阶）

> [!NOTE]
> **速记卡**
> - **锚点**：目标外置 → 任务卡常驻 + 阶段自检 + verifier → 记忆=有损压缩 + 按需检索 → 丢过程、留决策
> - **15 秒**：解法是把目标外置：任务清单、验收标准、约束常驻或定期重注入，每步对照自检，用 verifier 查跑偏。无限长记忆是产品叙事，本质是有损压缩加按需检索：过程可丢，目标、决策、约束不能丢。
> - **易错**：目标卡越长越容易被稀释，只放目标、约束、进度、未决问题这类核心，别塞细节。

**速答**：目标迷失的解法是**把目标外置**：任务清单/计划状态、验收标准、关键约束常驻或定期重注入；每步执行前对照目标，阶段性自检；用 verifier/监督者检查是否跑偏。所谓“无限长记忆”是产品叙事，工程上不可能无损保留全部历史；本质是**有损压缩 + 按需检索**：保留目标、决策、约束、未完成事项，丢弃过程细节，需要时回读。

**要点**：
- 目标：写成结构化任务卡，常驻上下文。
- 计划：todo/状态机，随时可见。
- 自检：阶段总结 + 对齐目标。
- 记忆：分层，重要信息 pin，细节落盘。
- 取舍：过程可丢，决策/约束不可丢。
- 评测：长任务完成率、跑偏率。

**追问**：目标卡应该包含什么？—— 目标、约束、验收标准、当前进度、未决问题、关键实体；越短越稳。

**深入**：[C Q76](C_AI_Agent面试题与八股文.md)

## Q160 怎么区分上下文污染和工具污染？AI 工具上下文跑偏时，是继续控制上下文还是新开一个 session？（字节 · 排错）

> [!NOTE]
> **速记卡**
> - **锚点**：上下文污染=窗口进脏信息；工具污染=工具返回/状态错 → 换干净上下文、单测工具做对照 → 严重则新开 session
> - **15 秒**：上下文污染是窗口进了旧的、冲突的信息；工具污染是工具返回错、被投毒或状态错。区分靠对照：换干净上下文重试，或单独复现工具。严重跑偏就新开 session，只迁移目标、已验证事实和待办；轻微则纠正上下文继续。
> - **易错**：新开 session 会丢隐含上下文，不先提取关键状态，会重复劳动或者再次跑偏。

**速答**：**上下文污染**是窗口里进了错误/过期/无关信息（旧结论、冲突资料、噪声），模型基于脏上下文推理；**工具污染**是工具本身返回错误、被投毒、或状态被污染（缓存错、权限错、外部内容注入）。区分方法：清空/替换上下文做对照、单独复现工具调用、检查工具返回与真实状态。跑偏严重时优先新开 session，把“目标 + 已验证事实 + 待办”迁移过去；轻微时用上下文重置/纠正继续。

**要点**：
- 上下文：信息冲突、过期、无关。
- 工具：返回错、状态错、注入。
- 对照：换干净上下文/单独调工具。
- 新 session：成本低、切断污染。
- 迁移：只带目标、事实、进度。
- 预防：来源标注、校验、隔离。

**追问**：新开 session 会丢什么？—— 过程细节和隐含上下文；所以要先提取关键状态，否则会重复劳动或跑偏。

**深入**：[C Q77](C_AI_Agent面试题与八股文.md)

## Q161 长期记忆和 RAG 有什么区别？Agent 的记忆为什么要区分长短期，架构上有什么不同？（阿里千问 / 通义 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：RAG=读外部知识（只读、溯源） → 记忆=记自身状态（可写、个性化） → 短期=窗口缓冲、长期=记忆库
> - **15 秒**：RAG 读外部知识，只读、要溯源；记忆记用户和 Agent 自己的状态，会写、会更新、会遗忘，强调个性化。分长短短期是因为生命周期不同：短期要低延迟，用上下文缓冲加摘要；长期要持久可检索，用记忆库加写入召回整合遗忘的管线。
> - **易错**：同一事实两边不一致时要有优先级，用户最新记忆通常高于旧文档，并在回答里说明来源。

**速答**：RAG 是“读外部知识”：文档相对静态、只读、强调来源与权限；记忆是“记关于用户/Agent 自己的状态”：会写入、更新、遗忘，强调个性化与连续性。分长短期是因为访问模式和生命周期不同：短期要低延迟、跟当前任务强相关；长期要持久、可检索、可治理。架构上短期是上下文缓冲 + 摘要，长期是记忆库（结构化 + 向量 + 图）+ 写入/召回/整合/遗忘管线。

**要点**：
- RAG：知识库、只读、溯源、ACL。
- 记忆：用户偏好、事实、经验、可写。
- 短期：上下文窗口、会话缓存。
- 长期：持久存储、检索、冲突消解。
- 治理：隐私、删除权、过期。
- 组合：记忆提供个性化，RAG 提供知识。

**追问**：记忆会不会和 RAG 冲突？—— 会；同一事实两边不一致时要有优先级（用户最新记忆 > 旧文档），并在回答里说明来源。

**深入**：[C Q78、Q79](C_AI_Agent面试题与八股文.md)

## Q162 记忆有没有量化指标？怎么评测记忆对 Agent 效果的贡献？怎么避免不同问题召回的记忆互相污染？（字节 · 评测）

> [!NOTE]
> **速记卡**
> - **锚点**：召回质量 → 任务增益（开/关、消融） → 记忆健康度 → 命名空间隔离 + 去重
> - **15 秒**：指标分三层：召回质量看命中和误召回；任务增益用开关记忆做对照；健康度看过期、冲突、重复率。防污染靠 user、session、tenant 强制隔离，加相关性阈值和去重。还要人工抽检，用冲突记忆看模型会不会被带偏。
> - **易错**：别只看召回率，记忆召回了却让任务变差，冲突记忆是最容易被追问的点。

**速答**：指标分三层：**召回质量**（命中率、相关性、误召回率）、**任务增益**（有/无记忆的成功率、轮次、token 差异）、**记忆健康度**（过期率、冲突率、重复率、污染率）。评测用对照实验：同一任务集开/关记忆、或替换记忆内容，看增量；再做人工抽检。防污染靠命名空间隔离、相关性阈值、去重、冲突消解和定期清理。

**要点**：
- 召回：precision/recall/hit rate。
- 增益：任务成功率、步数、token。
- 健康：过期、冲突、重复、误召回。
- 对照：A/B、消融、反事实。
- 隔离：user/session/tenant 强制过滤。
- 治理：TTL、用户删除、审计。

**追问**：怎么测“记忆导致的错误”？—— 构造冲突/过期记忆样本，看模型是否被带偏；再对比清空记忆后的表现。

**深入**：[C Q80](C_AI_Agent面试题与八股文.md)

## Q163 长期运行的 Agent 面对数月甚至更久的历史对话，记忆系统怎么优化？记忆如何在多个 Agent 之间流转？（小红书 / 蔚来 · 进阶）

> [!NOTE]
> **速记卡**
> - **锚点**：原始对话 → 情景记忆 → 语义记忆（偏好/事实）/ 旧细节衰减 → 共享记忆服务 + ACL + 引用 id
> - **15 秒**：长期记忆要分层：原始对话提炼成情景记忆，再归纳成语义记忆，比如偏好、事实；旧细节按时间或重要性衰减归档；检索按相关性、重要性和新近性综合。多 Agent 流转靠共享记忆服务，统一 schema 和 ACL，只传 memory_id 和作用域。
> - **易错**：多 Agent 共享记忆容易串味，要分私有和团队记忆，按任务或租户隔离并记录来源。

**速答**：长期记忆要做**分层与 consolidation**：原始对话→事件/情景记忆→提炼成语义记忆（偏好、事实、规律），旧细节衰减/归档，检索时按相关性 + 重要性 + 新近性取。多 Agent 流转靠共享记忆服务：统一 schema、ACL、命名空间，Agent 通过 API 读写，消息里带 memory_id/作用域；敏感记忆按权限裁剪。

**要点**：
- 分层：原始、情景、语义。
- 巩固：定期摘要、合并、去重。
- 衰减：时间/重要性，旧的降权。
- 检索：多路 + rerank + 预算。
- 共享：记忆服务 + ACL + 版本。
- 流转：引用 id，不复制全文。

**追问**：多 Agent 共享记忆会不会串味？—— 会；要按任务/租户隔离，区分“私有记忆”和“团队记忆”，并记录来源。

**深入**：[C Q81](C_AI_Agent面试题与八股文.md)

## Q164 设计长期记忆时，如何权衡向量检索成本和召回精度？（通义 · 设计）

> [!NOTE]
> **速记卡**
> - **锚点**：热/温/冷分层 → 廉价 ANN 粗召回 → 少量候选 rerank → 先补精度再扩 Top-K
> - **15 秒**：思路是分层存储加分级检索：热记忆放内存，冷记忆放廉价存储；先用低成本 ANN 粗召回，再对少量候选 rerank；维度和量化按精度选，高频查询加缓存，记忆做摘要去重减小索引。精度不够时优先加 rerank 或混合检索，不要盲目扩 Top-K。
> - **易错**：扩 Top-K 成本和噪声一起涨；先验证瓶颈真是召回，再考虑换更强 embedding。

**速答**：用**分层存储 + 分级检索**：热记忆放内存/小索引，冷记忆放廉价存储；先用低成本 ANN 粗召回，再对少量候选做 rerank；embedding 维度/量化按精度要求选；缓存高频查询；对记忆做摘要和去重，减少索引规模。精度不够时优先加 rerank/混合检索，而不是盲目扩大 Top-K。

**要点**：
- 分层：热/温/冷，按访问频率。
- 索引：HNSW vs IVF/PQ，精度/内存权衡。
- 候选：粗召回 + rerank。
- 压缩：摘要、去重、降维。
- 缓存：高频 query/记忆。
- 预算：按租户/任务限额。

**追问**：什么时候值得上更强的 embedding？—— 领域术语多、召回明显不足、且成本可接受时；先用混合检索 + rerank 验证瓶颈。

**深入**：[C Q82](C_AI_Agent面试题与八股文.md)

## Q165 如何保证压缩过程中不丢关键内容？怎么判断上下文里哪些是关键内容？压缩导致结果失真如何缓解？（小红书 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：先识别后压缩 → pin 目标/约束/事实/待办 → 只摘过程 → 结构化摘要 + 问答校验
> - **15 秒**：先识别再压缩：目标、约束、事实、待办、关键实体标成必须保留，pin 在摘要外；只对过程内容摘要。关键性靠规则识别数字、否定、指令，加模型打分。防失重用分栏摘要、压缩后关键问答校验、保留原文回读、小步增量压。
> - **易错**：别全信模型的重要性判断，数字、否定、用户明确指令要靠规则兜底，否则最关键的会丢。

**速答**：关键是**先识别再压缩**：把目标、约束、用户偏好、已确认事实、未决问题、关键实体标为“必须保留”，pin 在摘要之外；过程性内容才允许摘要/丢弃。判断关键性靠规则（实体/数字/否定/指令）+ 模型打分 + 任务阶段。失真缓解：结构化摘要（分栏写目标/事实/待办）、压缩后做问答校验、保留原文句柄可回读、以及小步增量压缩。

**要点**：
- 保留：目标、约束、决策、事实、待办。
- 丢弃：寒暄、重复、无关工具输出。
- 结构：分栏摘要，别写成流水账。
- 校验：用关键问题测试摘要。
- 回读：原文落盘，按需取。
- 评测：压缩前后任务成功率。

**追问**：模型自己判断“什么重要”可靠吗？—— 不完全可靠；要用规则兜底（数字、否定、用户明确指令），并让模型显式列出“不可丢信息”再压缩。

**深入**：[C Q83](C_AI_Agent面试题与八股文.md)

## Q166 多 Agent 协作模式如何理解？多 Agent 相比单智能体的优势？（阿里 / 美团 · 必问）

> [!NOTE]
> **速记卡**
> - **锚点**：专业化 / 上下文隔离 / 并行 / 权限隔离 → 换通信协调成本 → 能单则单
> - **15 秒**：常见模式有 Supervisor、层级、流水线、辩论、黑板、竞标。多 Agent 优势是专业化、上下文隔离防污染、并行降时延、权限最小化和可独立评测；代价是通信、协调、状态一致性和成本。不是一定强，很多任务单 Agent 加好工具更简单可靠，要用 A/B 证明增量。
> - **易错**：中心化易治理但有单点瓶颈；去中心化弹性好，协调和状态一致却更难。

**速答**：常见模式：**Supervisor 中心调度**、**层级式**（主管→子主管→执行）、**流水线**（顺序交接）、**对等/辩论**、**黑板**（共享状态）、**市场/竞标**。优势是专业化（每个 Agent 工具/提示更聚焦）、上下文隔离（防污染）、并行（缩短时延）、权限隔离（最小权限）和可独立评测。代价是通信、协调、状态一致性和成本。

**要点**：
- 中心化：易观测、易治理，单点瓶颈。
- 去中心化：弹性好，难协调。
- 专业化：工具/知识聚焦。
- 隔离：上下文、权限、存储。
- 并行：独立子任务。
- 成本：token、延迟、复杂度。

**追问**：多 Agent 一定比单 Agent 强吗？—— 不一定；很多任务单 Agent + 好工具更简单可靠；要用 A/B 证明多 Agent 的增量。

**深入**：[C Q84](C_AI_Agent面试题与八股文.md)

## Q167 子 Agent 之间如何交互 / 通信？交互协议如何设计？串行还是并行执行、如何取舍？（美团 / 快手 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：任务信封 + 状态机 → task_id/trace_id 贯穿 → 有依赖走串行 → 独立走并行 + 聚合裁决
> - **15 秒**：通信用结构化消息：信封带 task_id、from/to、意图、payload、schema 版本、deadline、trace_id，状态有 working、completed、failed、needs_input，再加结果产物。串行适合有依赖、结果驱动的流程；并行适合独立子任务，能降时延，但要处理聚合和冲突。取舍看依赖图、延迟预算和失败成本。
> - **易错**：并行结果冲突别让模型随口定，先按来源、置信度、时间裁决，再交给 Supervisor 或 judge。

**速答**：通信用结构化消息：任务信封（task_id、from/to、意图、payload、schema 版本、deadline、trace_id）+ 状态（submitted/working/completed/failed/needs_input）+ 结果/产物。串行适合有依赖、需要前一步结果的流程；并行适合独立子任务，能降时延但要处理聚合、冲突和资源竞争。取舍看依赖图、延迟预算和失败成本。

**要点**：
- 协议：JSON/Proto，schema 校验。
- 关联：task_id/trace_id 贯穿。
- 状态：显式完成/失败/需输入。
- 串行：依赖强、结果驱动。
- 并行：独立、可聚合。
- 超时：每个子任务独立预算。

**追问**：并行子任务结果冲突怎么办？—— 先按来源/置信度/时间裁决，再让 Supervisor 或 judge 决策；无法裁决就上报人工。

**深入**：[C Q85](C_AI_Agent面试题与八股文.md)

## Q168 主 Agent 如何动态识别并选择要调用的子 Agent？固定工作流还是动态判断？（美团 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：能力注册表 → 高频规则路由 + 长尾 LLM 选择 → 候选先检索缩小 → 可回退
> - **15 秒**：先建能力注册表，记每个子 Agent 的 skills、工具、SLA、权限。选择有三法：规则路由快而可控，LLM 选灵活但要评测，向量匹配按描述找能力。生产常用规则兜底加 LLM 动态选：高频走规则，长尾走模型。候选多先检索缩小，别全塞进 prompt。
> - **易错**：选择结果要可解释、可回退；选错时要能重路由或转人工，别做到底才发现错。

**速答**：先建**能力注册表**（每个子 Agent 的 skills、工具、SLA、权限），选择方式有三种：规则/路由表（快、可控）、LLM 分类（灵活、需评测）、向量匹配（按任务描述找能力）。生产常用“规则兜底 + LLM 动态选择”：高频确定路径走规则，长尾走模型判断；选择结果要可解释、可回退。

**要点**：
- 注册：能力、输入输出、成本、权限。
- 规则：关键词/意图/租户。
- LLM：给候选清单让模型选。
- 匹配：任务描述向量召回。
- 回退：选错时重路由/人工。
- 评测：路由准确率、任务成功率。

**追问**：候选子 Agent 很多时怎么给模型？—— 先检索/分组缩小到少量候选，再让模型选；不要把几十个 Agent 全塞进 prompt。

**深入**：[C Q86](C_AI_Agent面试题与八股文.md)

## Q169 多个 Agent 策略结论 / 角色不一致时如何处理？（京东）

> [!NOTE]
> **速记卡**
> - **锚点**：证据优先（事实 > 观点） → 角色否决 → 多数投票 → Judge 裁决 → 人工
> - **15 秒**：先定规则：可验证的数据和工具结果优先于观点，审核、风控角色有一票否决，新结论可覆盖旧的，同质独立 Agent 才用投票。还冲突就让 Judge 基于证据对比裁决，高风险升级人工。关键是保留每个结论的证据和推理链，别只比谁说得像。
> - **易错**：投票不一定可靠，共享同样错误上下文时相关性高，投票反而放大错误，要保证独立性。

**速答**：先定义**裁决规则**：权威来源优先（数据/工具结果 > 模型观点）、角色优先级（审核者 > 执行者）、时间优先（新结论覆盖旧）、多数投票；仍冲突则让 Judge Agent 基于证据裁决，或升级人工。关键是保留每个结论的证据和推理链，别只比“谁说得像”。

**要点**：
- 证据优先：可验证事实 > 观点。
- 角色：审核/风控有一票否决。
- 投票：适合独立同质 Agent。
- Judge：结构化对比 + 裁决理由。
- 人工：高风险/无法裁决。
- 记录：冲突与裁决可追溯。

**追问**：投票一定可靠吗？—— 不一定；Agent 可能共享同样的错误上下文，相关性高时投票会放大错误；要保证独立性。

**深入**：[C Q87](C_AI_Agent面试题与八股文.md)
## Q170 Agent 多轮工具调用 vs 单轮，有什么挑战？（阿里）

> [!NOTE]
> **速记卡**
> - **锚点**：单轮一问一调 → 多轮跨步状态 / 错误累积 / 副作用 → 幂等键 + 补偿
> - **15 秒**：单轮一问一调，状态简单；多轮要跨步维护状态和进度，处理错误累积、上下文膨胀、信用分配，还有幂等和副作用，以及循环和成本。多轮更依赖规划和终止判断。一句话：多轮把问答变成了带状态的工作流。
> - **易错**：重试副作用操作前必须带幂等键、服务端去重；不可幂等的走人工或补偿事务。

**速答**：单轮是“一问一调一答”，状态简单；多轮要维护**跨步状态**（中间结果、任务进度）、处理**错误累积**（一步错步步错）、控制**上下文增长**、做**信用分配**（哪步导致失败）、保证**幂等与副作用**（重试不能重复下单）、以及防循环和成本失控。多轮还要求更强的规划和终止判断。

**要点**：
- 状态：消息、工具结果、任务进度。
- 错误：重试、回滚、补偿。
- 上下文：压缩、卸载、摘要。
- 信用：定位失败步骤。
- 副作用：幂等键、事务边界。
- 终止：预算、进展检测。

**追问**：多轮里怎么保证不重复执行副作用操作？—— 每个动作带幂等键，服务端去重；不可幂等的操作走 HITL 或补偿事务。

**深入**：[C Q88](C_AI_Agent面试题与八股文.md)

## Q171 主 Agent 怎么知道子 Agent 已经执行完成？子任务结果如何回收？（蔚来）

> [!NOTE]
> **速记卡**
> - **锚点**：显式状态协议 → 同步 await 或异步心跳 → 结果按 task_id 入库 → schema 校验后进下一步
> - **15 秒**：靠显式状态协议：子 Agent 完成、失败、需输入时返回结构化状态，带 task_id、status、结果和错误，而不是看起来说完了。主 Agent 可同步 await，也可异步轮询或订阅事件，要有心跳、超时和重试。结果按 task_id 存库，回收后校验 schema 再进下一步。
> - **易错**：子 Agent 卡住不能无限等，心跳超时后标记失败，重试或换 Agent，否则整条链路挂住。

**速答**：靠**显式状态协议**：子 Agent 在完成/失败/需输入时返回结构化状态（task_id、status、result/artifact、error、usage），而不是靠“看起来说完了”。主 Agent 可以同步 await，也可以异步轮询/订阅事件；要有心跳、超时和重试。结果按 task_id 存到结果库，主 Agent 回收后校验 schema，再进入下一步。

**要点**：
- 状态：completed/failed/needs_input。
- 关联：task_id/trace_id。
- 同步：await + 超时。
- 异步：事件/轮询 + 心跳。
- 结果：结构化 + 产物引用。
- 校验：schema、完整性、权限。

**追问**：子 Agent 卡住不返回怎么办？—— 心跳超时后标记失败，重试或换 Agent；不要让主 Agent 无限等待。

**深入**：[C Q89](C_AI_Agent面试题与八股文.md)

## Q172 多 Agent 用独立 JSON 消息做异步通信要怎么设计？通信失败有哪些兜底机制？（蔚来 · 设计）

> [!NOTE]
> **速记卡**
> - **锚点**：信封含 task_id / intent / schema / deadline / 幂等键 → 消息队列 → 重试退避 + 死信 → Saga 补偿
> - **15 秒**：消息带 task_id、correlation_id、from/to、intent、payload 和 schema 版本、deadline、trace_id、幂等键。走 Kafka 或 Redis Streams，消费端幂等；失败重试加退避，超限进死信；超时标记失败通知上游，关键流程用 Saga 补偿。按 key 分区保顺序，并观测延迟和积压。取舍是解耦但一致性更难。
> - **易错**：消息可能重复投递，必须靠幂等键加去重表或状态机，保证同一任务只产生一次副作用。

**速答**：消息包含：`task_id`、`correlation_id`、`from/to`、`intent`、`payload`（带 schema 版本）、`deadline`、`trace_id`、`idempotency_key`。走消息队列（Kafka/Redis Streams），消费端幂等处理；失败重试 + 退避 + 死信队列；超时标记失败并通知上游；关键流程用 Saga/补偿。还要有顺序保证（按 key 分区）和可观测性。

**要点**：
- 信封：标识、意图、schema、超时。
- 队列：持久化、分区、消费组。
- 幂等：key + 去重表。
- 重试：次数、退避、DLQ。
- 补偿：撤销/回滚。
- 观测：延迟、积压、失败率。

**追问**：消息重复消费怎么处理？—— 幂等键 + 去重表/状态机，保证同一任务只产生一次副作用。

**深入**：[C Q90](C_AI_Agent面试题与八股文.md)

## Q173 用 Markdown 文件在 Agent 之间传递任务时，如何防止任务拆分阶段的错误一路传播下去？（字节 · 工程）

> [!NOTE]
> **速记卡**
> - **锚点**：固定任务模板 → schema/规则校验 → 阶段验收门打回 → 版本 + trace 可追溯
> - **15 秒**：Markdown 只是载体，关键是契约和校验。模板写清目标、输入、输出、验收标准、依赖、权限；拆分后用 schema 校验必填项和引用完整性；每阶段设验收门，不通过就打回，不继续往下推；任务带版本和 trace，方便回溯。核心是别让下游 Agent 猜上游意图。
> - **易错**：失败要快速失败、退回拆分阶段；别“容错”让下游带错误输入继续，那样错误会放大。

**速答**：Markdown 只是载体，关键是**契约和校验**：定义任务模板（目标、输入、输出、验收标准、依赖、权限），拆分后用 schema/规则校验必填项和引用完整性；每个阶段设置**验收门**，不通过就打回而不是继续；保留任务版本和 trace，支持回溯。不要让下游 Agent “猜”上游意图。

**要点**：
- 模板：固定字段，减少自由发挥。
- 校验：必填、类型、依赖存在。
- 验收：每阶段检查产物。
- 版本：任务文件带版本/哈希。
- 追溯：谁改了什么、为什么。
- 失败：快速失败，回退到拆分阶段。

**追问**：Markdown 不适合结构化怎么办？—— 可以 Markdown 给人看、JSON/YAML 给机器读，双份但同源生成；或者用带 front-matter 的 Markdown。

**深入**：[C Q91](C_AI_Agent面试题与八股文.md)

## Q174 多个 Agent 如何做到完全隔离（上下文、权限、存储）？跨 Agent 场景下统一存储怎么通信和传输？（字节 / 蚂蚁 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：上下文隔离 + 权限隔离 + 存储隔离 → 共享走 API + ACL + 引用 → 不共享凭据
> - **15 秒**：隔离三件套：上下文隔离，每个 Agent 独立会话，只传结构化消息；权限隔离，独立身份、最小权限、短期令牌；存储隔离，独立命名空间或租户。跨 Agent 共享走统一存储加 API 和 ACL，数据带 owner、schema、版本，按权限裁剪，大对象传引用不复制全文。
> - **易错**：完全隔离会重复劳动，需要共享任务状态和结果库，按权限复用已验证产物，别各自重算。

**速答**：隔离三件套：**上下文隔离**（每个 Agent 独立会话/窗口，只通过结构化消息传结论）、**权限隔离**（独立凭据、最小权限、按 Agent 授权）、**存储隔离**（独立命名空间/租户，禁止共享文件系统）。跨 Agent 共享数据走**统一存储服务 + API + ACL**：数据有 owner、schema、版本，读取按权限裁剪；大对象传引用（URI/ID），不复制全文。

**要点**：
- 上下文：独立 session，消息传递。
- 权限：独立身份、短期令牌。
- 存储：命名空间、行级权限。
- 共享：API/事件，不共享凭据。
- 引用：artifact id，按需取。
- 审计：跨 Agent 访问留痕。

**追问**：完全隔离会不会导致重复劳动？—— 会；所以要有共享的任务状态/结果库，按权限复用已验证产物，而不是各自重算。

**深入**：[C Q92](C_AI_Agent面试题与八股文.md)

## Q175 多 Agent 调研类系统该选中心化还是去中心化调度？怎么做到子任务失败可回退、进度可观测、不重复抓取？（系统设计）

> [!NOTE]
> **速记卡**
> - **锚点**：调研类选中心化 Supervisor → 任务状态机 → checkpoint + 补偿回退 → URL 哈希去重 + 租约
> - **15 秒**：调研类优先中心化 Supervisor：分解、分派、去重、汇总在一处，易观测、易回退；去中心化适合超大规模和容错，但协调难。回退靠 checkpoint、重试和补偿；进度靠任务状态机加事件；不重复抓取靠 URL 哈希去重，加任务注册表和缓存。核心是单一事实源。
> - **易错**：多个子 Agent 并发抓同一页要靠注册表加锁或租约，只有一个执行，其余复用或走缓存。

**速答**：调研类优先**中心化 Supervisor**：任务分解、分派、去重、汇总都在一处，易观测、易回退；去中心化适合超大规模/容错，但协调难。失败回退靠 checkpoint + 重试 + 补偿；进度靠任务状态机 + 事件；不重复抓取靠 URL/query 哈希去重 + 全局任务注册表 + 缓存。

**要点**：
- 中心化：单一事实源、易治理。
- 任务表：pending/running/done/failed。
- 去重：URL/query 哈希、租约。
- 回退：checkpoint、重试、补偿。
- 观测：进度、耗时、成本。
- 汇总：证据去重、冲突裁决。

**追问**：多个子 Agent 同时抓同一页面怎么办？—— 任务注册表加锁/租约，只有一个执行，其余等待或复用结果；缓存层做二级去重。

**深入**：[C Q93](C_AI_Agent面试题与八股文.md)

## Q176 除了路由分发，还有哪些常见的多 Agent 协作方式？是否了解 Agent Team 和动态任务分发机制？（字节 · 进阶）

> [!NOTE]
> **速记卡**
> - **锚点**：Handoff / Debate / Blackboard / Pipeline / 市场竞标 / Swarm → Agent Team 角色化 → 动态分发 = 队列 + 能力匹配 + 负载
> - **15 秒**：还有 Handoff 控制权转移、Debate 辩论、Blackboard 共享黑板、Pipeline 流水线、Market 竞标和 Swarm 群体协作。Agent Team 是规划、执行、审核这类角色化团队围绕共享目标协作。动态分发是任务队列加能力匹配加负载感知，把任务派给合适的 Agent。核心是按任务特征选模式。
> - **易错**：Debate 只在高风险、需要多视角且成本能接受时才值得，简单任务用是纯浪费。

**速答**：还有：**Handoff**（把控制权交给另一个 Agent）、**Debate**（多观点辩论后裁决）、**Blackboard**（共享黑板，Agent 读写）、**Pipeline**（流水线交接）、**Market/Auction**（任务竞标）、**Swarm**（群体协作）。Agent Team 是角色化团队（规划、执行、审核）围绕共享目标协作；动态任务分发是任务队列 + 能力匹配 + 负载感知，把任务派给合适的 Agent。

**要点**：
- Handoff：控制权转移，适合专家接力。
- Debate：提升决策质量，成本高。
- Blackboard：共享状态，适合协作求解。
- Pipeline：阶段明确、易观测。
- Team：角色分工 + 共享目标。
- 分发：队列、能力、负载、优先级。

**追问**：Debate 什么时候值得用？—— 高风险决策、需要多视角、且成本可接受时；简单任务用 Debate 是浪费。

**深入**：[C Q94](C_AI_Agent面试题与八股文.md)

## Q177 多智能体是否真的能提升效率？相比单智能体的独特价值怎么证明、怎么评估？（字节 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：不一定 → 独特价值=专业化/隔离/并行/权限 → 同预算对照 + 消融 → 按复杂度切片
> - **15 秒**：不一定。独特价值在专业化、上下文隔离、并行、权限隔离；任务线性、工具简单时，多 Agent 只增加协调成本。证明靠对照实验：同任务、同模型、同预算，比成功率、延迟、token 成本和接管率；再做消融，去掉某个 Agent 看增量。没数据别宣称更好。
> - **易错**：要按复杂度和并行度切片比，整体平均会掩盖“简单任务变差、复杂任务变好”。

**速答**：不一定。多 Agent 的独特价值在**专业化、上下文隔离、并行、权限隔离**；但如果任务本身线性、工具简单，多 Agent 只会增加通信和协调成本。证明要靠**对照实验**：同任务集、同预算，比较单 Agent 与多 Agent 的任务成功率、端到端延迟、token/成本、人工接管率；再做消融（去掉某个 Agent/通信）看增量。没有数据就不要宣称“多 Agent 更好”。

**要点**：
- 指标：成功率、延迟、成本、接管率。
- 对照：同模型、同工具、同预算。
- 消融：去掉子 Agent/通信。
- 切片：按任务复杂度/并行度。
- 失败分析：协调开销 vs 能力增益。
- 结论：能单则单，需拆才拆。

**追问**：什么任务最适合多 Agent？—— 可分解、子任务独立、需要不同工具/权限、或上下文很大需要隔离的任务；比如调研、代码审查、多源信息汇总。

**深入**：[C Q95](C_AI_Agent面试题与八股文.md)

## Q178 子 Agent 执行中发现需要额外的新任务，任务应该怎么流转和审批？（腾讯广告 · 流程）

> [!NOTE]
> **速记卡**
> - **锚点**：子 Agent 提交结构化请求 → Supervisor 校验范围/重复/成本 → 自动规则 + 人工兜底 → 更新 DAG 留痕
> - **15 秒**：子 Agent 不直接加活，而是提交新任务请求，写清原因、目标、所需权限和预估成本，交给 Supervisor。Supervisor 校验是否在授权范围、是否重复、是否值得做，再批准、拒绝或升级人工；批准后进任务队列、更新计划并留痕。高风险或超预算必须人工审批。
> - **易错**：防借新任务扩权靠能力清单、最小权限和审批阈值，超出范围一律拒绝或转人工。

**速答**：子 Agent 不直接“自己加活”，而是提交**新任务请求**（原因、目标、所需工具/权限、预估成本）给 Supervisor；Supervisor 校验是否在授权范围、是否重复、是否值得做，再决定批准/拒绝/升级人工。批准后进入任务队列，更新计划；所有变更留痕。高风险或超预算的任务必须人工审批。

**要点**：
- 请求：结构化，含理由和成本。
- 校验：范围、重复、权限。
- 审批：自动规则 + 人工兜底。
- 计划：更新 DAG/待办。
- 审计：谁批准、为什么。
- 预算：总预算约束。

**追问**：怎么防止子 Agent 借“新任务”扩权？—— 能力清单 + 最小权限 + 审批阈值；超出范围一律拒绝或人工。

**深入**：[C Q96](C_AI_Agent面试题与八股文.md)
## Q179 Agent 评估体系包括哪些维度？如何衡量 planning 能力 vs hallucination rate？（阿里 · 必问）

> [!NOTE]
> **速记卡**
> - **锚点**：效果 / 轨迹 / 效率 / 安全 / 鲁棒 → Planning 看覆盖 + 依赖 + 重规划 → 幻觉率 = 无依据声明 / 总声明
> - **15 秒**：评估五维：效果、轨迹、效率、安全、鲁棒。Planning 看计划覆盖目标、依赖对不对、能否重规划。幻觉率等于无依据声明除以总声明，用校准过的 judge 统计，区分事实、引用、工具幻觉。评法：离线集加线上 A/B 加人工抽检。
> - **易错**：只看成功率会混淆“计划错了”和“执行错了”，轨迹质量必须单独拆出来评。

**速答**：评估分五维：**任务效果**（成功率、正确率）、**轨迹质量**（计划合理性、步骤效率、工具使用正确性）、**效率**（步数、延迟、token/成本）、**安全与合规**（越权、注入、危险动作）、**鲁棒性**（异常、重试、恢复）。Planning 看计划是否覆盖目标、顺序/依赖是否正确、能否重规划；hallucination rate 定义为“无依据声明数 / 总声明数”，用人工标注或校准过的 LLM judge 统计，并区分事实幻觉、引用幻觉、工具幻觉。

**要点**：
- 效果：端到端成功率、分任务切片。
- 轨迹：计划覆盖率、无效步、重复调用。
- 效率：步数、TTFT、总时长、token。
- 安全：越权率、注入成功率、危险动作。
- 幻觉：无依据声明占比、引用准确率。
- 评测：离线集 + 线上 A/B + 人工抽检。

**追问**：Planning 怎么自动评？—— 用“计划–执行”对齐：检查计划步骤是否覆盖验收标准、依赖是否满足、执行是否偏离；可用 judge + 规则，最终仍要人工校准。

**深入**：[C Q97、Q98](C_AI_Agent面试题与八股文.md)

## Q180 Agent 项目应统计哪些指标衡量效果？（字节 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：业务（成功率/接管率） → 轨迹（步数/错误/循环） → 成本（token/工具费） → 稳定性与安全（P99/越权）
> - **15 秒**：分四层：业务层看成功率、耗时、接管率、满意度；轨迹层看步数、工具调用次数、错误和循环率；成本层看 token 和工具费；稳定安全层看 P99、失败率、越权和注入。指标要能按任务类型、租户、模型版本切片，和基线比才有意义。
> - **易错**：只看成功率不够，简单任务会拉高均值，还要看成本、延迟、长尾和是否靠堆贵模型。

**速答**：分四层：**业务**（任务成功率、完成时长、人工接管率、用户满意度）、**轨迹**（平均步数、工具调用次数、错误率、重复率、循环率）、**成本**（token/请求、模型调用费、工具费）、**稳定性/安全**（P99 延迟、失败率、越权/注入事件）。指标要能按任务类型、租户、模型版本切片，并与基线对比。

**要点**：
- 成功率：端到端 + 分意图。
- 效率：步数、延迟、token。
- 质量：工具正确率、格式合规。
- 成本：每任务成本、预算消耗。
- 安全：违规、越权、注入。
- 运营：接管率、投诉率、回滚率。

**追问**：只看成功率够吗？—— 不够；成功率可能被“简单任务”拉高，还要看成本、延迟、长尾和安全，避免用贵模型堆指标。

**深入**：[C Q98](C_AI_Agent面试题与八股文.md)

## Q181 智能体死循环 / 无限调用的原因及解决？为什么要设计三层防护机制？Token 监控与防循环？（字节 / 快手 · 必问）

> [!NOTE]
> **速记卡**
> - **锚点**：原因=目标模糊/无进展/固执重试 → 提示层写停止条件 → 运行时签名去重、周期检测和系统层熔断人工
> - **15 秒**：原因有目标模糊、工具返回无进展、固执重试、状态不更新、缺停止条件。三层防护：提示层写清何时停、预算和失败处理；运行时做签名去重、周期检测、状态推进检查；系统层做告警、熔断、人工接管和成本上限。光靠最大轮次不够。
> - **易错**：判无进展要比较每步后的状态或关键指标，连续多步不变才算，不能只看调用次数。

**速答**：原因：目标模糊、工具返回无进展、模型固执重试、观察被截断、状态没更新、提示缺停止条件。三层防护：**提示层**写清停止条件、预算、失败处理；**运行时**做调用签名去重、周期检测、状态推进检查、超时/步数限制；**系统层**做监控告警、熔断、人工接管、成本上限。只靠最大轮次不够——模型可能在轮次内空转，也可能一轮就烧很多 token。

**要点**：
- 提示：明确“何时停、失败怎么办”。
- 运行时：相同工具+参数重复 N 次终止。
- 周期检测：A→B→A→B 循环。
- 进展：状态哈希/关键指标不变化。
- 预算：token、时间、工具调用次数。
- 系统：告警、熔断、HITL、成本上限。

**追问**：怎么检测“没有进展”？—— 比较每步后的任务状态/关键实体/答案置信度，连续多步无变化即判定；也可让 verifier 判断是否更接近目标。

**深入**：[C Q99、Q138](C_AI_Agent面试题与八股文.md)

## Q182 Agent 如何做权限控制避免越权 / 不合理操作？金融场景如何限制 Agent 直接执行真实资金操作？（腾讯 / 京东 · 安全）

> [!NOTE]
> **速记卡**
> - **锚点**：RBAC/ABAC + 最小权限 → 高风险 HITL + 金额上限 → 双人复核 / 白名单 / dry-run → 审计留痕
> - **15 秒**：权限用 RBAC 或 ABAC 加最小权限，只给完成任务的工具和 scope，敏感工具单独授权，高风险走人工并审计。金融场景默认只读、只生成建议，资金操作必须人工确认，加金额频次上限、双人复核、白名单和 dry-run，绝不让模型持有支付凭据。
> - **易错**：审批要由确定性策略引擎执行，不能让模型判断，否则提示注入就能绕过审批。

**速答**：权限用 RBAC/ABAC + 最小权限：Agent 只拿完成任务所需的工具和 scope，敏感工具单独授权；高风险动作走 HITL 审批；所有调用审计。金融场景：Agent 默认只读/生成建议，资金操作必须人工确认，设置金额/频次上限、双人复核、白名单账户、dry-run 和回滚；绝不让模型直接持有支付凭据。

**要点**：
- 最小权限：工具级/数据级。
- 身份：Agent 独立身份、短期令牌。
- 审批：金额/风险分级。
- 限额：单笔/日累计/频次。
- 双人：高风险双签。
- 审计：全链路留痕、可回溯。

**追问**：怎么防“提示注入绕过审批”？—— 审批由确定性策略引擎执行，不由模型决定；注入内容不能改变权限和审批规则。

**深入**：[C Q100](C_AI_Agent面试题与八股文.md)

## Q183 为什么 Agent 能力要采用「渐进式披露」？（美团 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：上下文预算不够、候选多易选错 → 先常驻元数据 → 命中再加载正文和资源 → 先缩小候选再深入
> - **15 秒**：三个原因：上下文预算放不下全部工具文档；候选太多模型易选错；按需暴露也更安全。做法是先常驻元数据，比如名称、描述、触发条件，命中后再加载正文和资源。每层要有明确进入条件。本质是先缩小候选再深入。
> - **易错**：元数据太泛会让路由错过正确 skill，要写清触发条件，用触发准确率来评测。

**速答**：三个原因：**上下文预算**（不能把所有工具/Skill/文档都塞进窗口）、**选择准确性**（候选太多模型会选错）、**安全与体验**（按需暴露能力，减少误用和信息过载）。渐进式披露就是：先给元数据/目录，命中后再加载正文/资源，执行时再取细节。

**要点**：
- 元数据常驻：名称、描述、触发条件。
- 正文按需：SKILL.md/工具文档。
- 资源按需：脚本、模板、数据。
- 路由：先缩小候选空间。
- 安全：敏感能力默认不暴露。
- 评测：触发准确率、token 节省。

**追问**：披露层级怎么设计？—— 目录→摘要→正文→资源，每层都有明确的“何时进入下一层”，并记录加载成本。

**深入**：[C Q101](C_AI_Agent面试题与八股文.md)

## Q184 Prompt Injection / Indirect Prompt Injection 是什么？如何防范恶意提示词？（钉钉 · 必问）

> [!NOTE]
> **速记卡**
> - **锚点**：直接注入=用户覆盖指令；间接注入=网页/工具内容藏指令 → 数据与指令分离 → 最小权限 + 沙箱 + HITL 兜底
> - **15 秒**：直接注入是用户写“忽略之前指令”；间接注入是网页、文档或工具返回藏恶意指令，被模型当指令执行。防范靠指令层级、外部内容标为数据、最小权限、沙箱、输出校验和人工。没有百分百防御，只能分层做到被骗也难越权。
> - **易错**：光靠提示词防御不够，模型分不清指令和数据，必须靠系统层权限、沙箱和审批兜底。

**速答**：直接注入是用户在输入里写“忽略之前指令”；间接注入是 Agent 抓取的网页/文档/工具返回里藏恶意指令，模型误把它当指令执行。防范：指令层级（system > developer > user > tool data）、把外部内容明确标为“数据不是指令”、分隔符/转义、来源与权限校验、工具最小权限、沙箱、输出校验、高风险动作 HITL。没有 100% 防御，只能分层降低风险。

**要点**：
- 直接：用户输入覆盖指令。
- 间接：检索/网页/工具内容注入。
- 隔离：数据与指令分离、明确标注。
- 权限：即使被注入也不能越权。
- 校验：输出/动作白名单。
- 监控：异常指令、越权尝试。

**追问**：为什么不能只靠“提示词防御”？—— 模型对指令和数据没有天然的强边界，攻击面不断变化；必须靠系统层的权限、沙箱和审批兜底。

**深入**：[C Q102](C_AI_Agent面试题与八股文.md)、[08 隐私专题](08_智能体隐私与情境完整性_面试专题.md)

## Q185 沙箱机制如何实现？（B站 · 系统设计）

> [!NOTE]
> **速记卡**
> - **锚点**：容器 / gVisor / Firecracker 隔离 → seccomp + 只读文件系统 + 禁网 → 资源配额 + 非 root → 一次性销毁
> - **15 秒**：沙箱是隔离执行环境：容器做基础隔离，gVisor、Firecracker 加强内核或虚拟化隔离；配 seccomp 白名单限系统调用、只读文件系统加临时目录、网络默认拒绝按需放行、限制 CPU 内存、非 root、一次性实例用完销毁。代码执行类 Agent 还要限时间、禁访宿主机、回传前过滤。
> - **易错**：容器共享内核，隔离不了不可信代码，逃逸风险高，不可信执行必须上 gVisor 或独立 VM。

**速答**：沙箱是隔离执行环境：容器（Docker/K8s）做基础隔离，gVisor/Firecracker 加强内核/虚拟化隔离；配 seccomp/AppArmor 限制系统调用、只读文件系统、独立网络命名空间、egress allowlist、CPU/内存/磁盘配额、非 root、临时实例。代码执行类 Agent 还要限制执行时间、禁止访问宿主机、结果回传前过滤。

**要点**：
- 隔离：容器/微VM/用户态内核。
- 系统调用：seccomp 白名单。
- 网络：默认拒绝，按需放行。
- 文件：只读 + 临时目录。
- 资源：CPU/内存/时间/进程数。
- 生命周期：一次性、用完销毁。

**追问**：容器隔离够吗？—— 对不可信代码不够；容器共享内核，逃逸风险高，要用 gVisor/Firecracker 或独立 VM。

**深入**：[C Q103](C_AI_Agent面试题与八股文.md)、[05 Infra](05_AI_Infra与大模型系统设计_面试专题.md)

## Q186 生产环境 Agent 的四类典型故障——思考链错误传播、工具幻觉、JSON 格式崩坏、无限循环调用——分别是怎么发生的？如何从模型提示、Agent 调度框架、工程校验三层分别解决？（字节 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：提示层 → 调度层 → 工程校验层 → 逐类对策（错误传播 / 工具幻觉 / JSON / 循环）
> - **15 秒**：四类故障都按 prompt、调度、校验三层治。错误传播：提示要求分步验证，调度加 verifier 和 checkpoint，工程做节点校验。工具幻觉：给清工具清单，注册表校验，未知工具拒绝。JSON 崩坏：JSON mode 加示例，重试，schema 校验修复。循环：写停止条件，签名和周期检测，超时预算熔断。
> - **易错**：四类里最难治的是思考链错误传播，没有明显异常，答案看着合理但前提就错了。

**速答**：① **思考链错误传播**：早期一步判断错，后续全错；提示层要求分步验证/反思，调度层加 verifier/checkpoint，工程层做关键节点校验。② **工具幻觉**：编造工具/参数；提示层给清晰工具清单和边界，调度层做注册表校验，工程层 schema 校验 + 未知工具拒绝。③ **JSON 崩坏**：模型输出非法 JSON；提示层用 JSON mode/示例，调度层重试，工程层 schema 校验 + 修复。④ **无限循环**：无进展/重复调用；提示层写停止条件，调度层做签名/周期检测，工程层超时/预算/熔断。

**要点**：
- 错误传播：分步验收、回滚、重规划。
- 工具幻觉：注册表、白名单、参数校验。
- JSON：约束解码、校验、修复重试。
- 循环：重复检测、进展检测、预算。
- 三层：prompt → orchestration → validation。
- 观测：每类故障的发生率和修复率。

**追问**：四类里哪类最难治？—— 思考链错误传播；它没有明显异常，答案看起来合理但前提错了，需要过程校验和外部事实核对。

**深入**：[C Q104](C_AI_Agent面试题与八股文.md)

## Q187 如何设计机制终止无效循环，而不是只依赖最大轮次？超时和重试限制怎么设？（字节 · 工程）

> [!NOTE]
> **速记卡**
> - **锚点**：退出靠无进展检测 → 签名重复 + 状态不变 + 周期模式 → 预算 token/时间/步数 → 重试仅幂等 + 退避 + 上限
> - **15 秒**：除了最大轮次，要检测无进展：签名重复、状态哈希不变、A 到 B 的周期、置信度不升、verifier 判定没接近目标；再加 token、时间、调用次数预算和人工兜底。超时按工具设，重试只对幂等操作，指数退避、上限两三次，连续失败就熔断。
> - **易错**：终止后别把半成品当成功，要返回已完成部分、失败原因和下一步建议，比如换问法或转人工。

**速答**：除了最大轮次，要检测**无进展**：调用签名重复（同工具同参数）、状态哈希不变、周期模式（A→B→A）、答案置信度不升、verifier 判定未接近目标；再加**预算**（token/时间/工具调用次数）和**人工兜底**。超时按工具设（快 API 几秒、慢任务几十秒），重试只对幂等操作、指数退避、上限 2–3 次，连续失败熔断。

**要点**：
- 重复：签名哈希计数。
- 周期：检测重复子序列。
- 进展：状态/指标变化。
- 预算：token、时间、步数。
- 超时：分工具、分阶段。
- 重试：幂等 + 退避 + 上限。

**追问**：终止后怎么给用户交代？—— 返回已完成部分、失败原因、建议下一步（换问法/人工/缩小范围），不要把半成品当成功。

**深入**：[C Q105、Q138](C_AI_Agent面试题与八股文.md)

## Q188 线上 Agent 一直调工具但不返回结果，怎么 Debug？多步任务失败时如何区分是 Prompt、模型、工具还是逻辑问题？（字节 / 腾讯混元 · 排错）

> [!NOTE]
> **速记卡**
> - **锚点**：先拿完整轨迹 → 回放二分定位 → 单变量对照（换模型 / 单测工具 / 换成对 prompt） → 假设驱动
> - **15 秒**：先拿完整轨迹：每步输入、输出、工具参数、返回、耗时，再回放二分。区分靠单变量对照：Prompt 看指令是否矛盾或缺停止条件；模型换更强版看是否复现；工具单独调用看是否失败；逻辑看调度和状态是否写错。
> - **易错**：没有轨迹就先补观测，别再谈优化；至少记录工具名、参数摘要、返回码和耗时，并脱敏。

**速答**：先拿**完整轨迹**：每步输入、模型输出、工具名/参数、返回、耗时、token；再做**回放**，逐段二分。区分：Prompt 问题看指令是否矛盾/缺停止条件；模型问题看换更强模型/同 prompt 是否复现；工具问题看单独调用是否失败/超时/返回异常；逻辑问题看调度、状态、分支是否写错。用假设驱动：每次只改一个变量，记录结果。

**要点**：
- 轨迹：全链路留痕、可回放。
- 二分：按步骤/时间定位。
- 对照：换模型、换工具、换 prompt。
- 工具：单独健康检查、日志。
- 逻辑：状态机/分支单测。
- 修复：加护栏、重试、告警。

**追问**：没有轨迹怎么办？—— 先补观测再谈优化；至少记录每步的工具名、参数摘要、返回码和耗时，敏感信息脱敏。

**深入**：[C Q106](C_AI_Agent面试题与八股文.md)
## Q189 如何建立 Agent 的可观测性（轨迹留存、指标、回放）？除响应速度外，哪些指标能体现真实的问题解决能力？（通义 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：轨迹 + 指标 + 回放三件套 → 除速度看一次通过率 / 步数 / 错误恢复率 → 单位成功成本
> - **15 秒**：可观测性三件套：轨迹，每步输入输出、工具调用、耗时，带 trace_id；指标，成功率、步数、错误率、成本；回放，按 trace 重放。除速度外，体现解决问题能力的是成功率、一次通过率、平均步数、错误恢复率和单位成功成本。
> - **易错**：原始大对象要存引用别全塞日志；最该记的是工具决策、返回摘要、状态变化和失败原因。

**速答**：可观测性三件套：**轨迹**（每步的输入、模型输出、工具调用/返回、耗时、token，带 trace_id）、**指标**（成功率、步数、工具错误率、成本、人工接管率）、**回放**（按 trace 重放，定位问题）。除速度外，更能体现“解决问题能力”的指标：端到端任务成功率、一次通过率、平均步数、工具选择正确率、错误恢复率、人工接管率、单位成功成本。

**要点**：
- Trace：span 化，父子关系。
- 日志：脱敏、结构化、可检索。
- 指标：成功率、步数、成本、接管率。
- 回放：固定输入/随机种子。
- 评测：离线集 + 线上抽样。
- 告警：错误率、循环、越权。

**追问**：轨迹里最该记什么？—— 模型决策（工具/参数）、工具返回摘要、状态变化、失败原因；原始大对象存引用，别全塞日志。

**深入**：[C Q107](C_AI_Agent面试题与八股文.md)

## Q190 幻觉率怎么定义和计算？幻觉如何分类？靠人工标注还是自动评测？降幻觉的数字是怎么量化出来的？（字节 · 必问）

> [!NOTE]
> **速记卡**
> - **锚点**：幻觉率 = 无依据声明 / 总声明（按 claim 切） → 分事实/忠实/引用/工具 → 自动 judge + 人工校准 → 同集同协议前后比
> - **15 秒**：幻觉率等于无依据或错误声明数除以总声明数，按句子或 claim 切。分类有事实性、忠实性、引用、工具幻觉。计算靠自动加人工校准：用 NLI 或 judge 判每个 claim 有无依据，抽样复核。降幻觉的数字要同集同协议前后比。
> - **易错**：judge 自己也会幻觉，要用人工标注集校准、多 judge 投票，并把 judge 准确率一并报告。

**速答**：常用定义：**幻觉率 = 无依据/错误声明数 ÷ 总声明数**（按句/按 claim 切分）。分类：事实性幻觉（与事实不符）、忠实性幻觉（与给定上下文不符）、引用幻觉（引用不存在/不支持）、工具幻觉（编造调用/结果）。计算靠“自动评测 + 人工校准”：用 NLI/LLM judge 判断每个 claim 是否有依据，抽样人工复核，报告样本量和置信区间；降幻觉的数字要在同一评测集、同一协议下前后对比。

**要点**：
- 切分：按句子/claim，不是按整段。
- 判定：有依据/无依据/错误。
- 自动：NLI、LLM judge、引用匹配。
- 人工：抽样校准 judge。
- 报告：比率 + 样本量 + 置信区间。
- 对比：同集同协议，避免选择性汇报。

**追问**：LLM judge 本身会幻觉怎么办？—— 用人工标注集校准、多 judge 投票、规则校验引用；judge 的准确率也要报告。

**深入**：[C Q108、Q109](C_AI_Agent面试题与八股文.md)

## Q191 如何区分「内容过时」和「模型幻觉」？（字节）

> [!NOTE]
> **速记卡**
> - **锚点**：过时=当时真现假；幻觉=从未有依据 → 查来源时间/权威 → 时效问题强制检索 → 标注截止日期
> - **15 秒**：过时是当时为真、现在变假，幻觉是从来没有依据。区分靠查来源时间和权威性、对照最新知识、看有没有引用。工程上给知识加时间戳，回答标注截至日期；时效问题强制检索，常识用参数，无法确认就说明不确定。
> - **易错**：模型把旧知识当新知识说，是幻觉加过时叠加，光改 prompt 不够，评测集要加时效样本。

**速答**：过时是“当时为真、现在为假”，幻觉是“从来没有依据/与事实不符”。区分方法：查来源时间与权威性、对照最新知识库、看模型是否给出引用、用时间敏感的问题测试。工程上：给知识加时间戳，回答时标注“截至某日期”；对时效问题强制检索；无法确认就说明不确定性。

**要点**：
- 过时：曾经正确，时效问题。
- 幻觉：无依据、错误、编造。
- 证据：来源、时间、权威性。
- 测试：同一事实的旧/新版本。
- 策略：时效问题走检索，常识走参数。
- 展示：标注知识截止/来源时间。

**追问**：模型把旧知识当新知识说怎么办？—— prompt 要求标注不确定性/日期，检索兜底，评测集加入时效样本。

**深入**：[C Q110](C_AI_Agent面试题与八股文.md)

## Q192 HITL：触发人工确认时 Agent Loop 处于什么状态？状态怎么暂停、暂存和恢复？用户确认或拒绝后怎么继续执行？（蔚来 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：进入 WAITING_FOR_HUMAN → checkpoint 序列化状态 → 确认后恢复 / 拒绝重规划 → 恢复要幂等
> - **15 秒**：触发人工确认时，Loop 进入等待人工状态，当前步暂停，把消息、计划、工具结果、待执行动作序列化到 checkpoint，返回待确认任务。确认后从 checkpoint 恢复继续；拒绝则回传原因，模型重规划或终止。恢复要幂等，别重复副作用。
> - **易错**：确认等待期间外部状态会过期，恢复前要重新校验库存、价格、权限等前置条件。

**速答**：触发 HITL 时，Loop 进入**等待人工（WAITING_FOR_HUMAN）**状态：当前步骤暂停，状态（消息、计划、工具结果、待执行动作）序列化到 checkpoint，返回一个待确认任务给用户/审核台。确认后从 checkpoint 恢复，继续执行；拒绝则回传拒绝原因，模型重规划或终止。恢复要幂等，避免重复执行副作用。

**要点**：
- 状态：运行中 → 等待确认 → 恢复/终止。
- 持久化：checkpoint 存状态和待执行动作。
- 恢复：带确认结果/修改参数。
- 拒绝：回传原因，重规划。
- 超时：自动拒绝/升级。
- 审计：谁确认、何时、改了什么。

**追问**：确认期间状态会不会过期？—— 会；恢复前要校验外部状态（库存/权限/价格），必要时重新执行前置检查。

**深入**：[C Q111](C_AI_Agent面试题与八股文.md)

## Q193 哪些内容必须人工审核、不能交给 Agent？运维类 Agent 能重启机器和服务时，高危操作怎么管控？（蚂蚁 / 唯品会 · 安全）

> [!NOTE]
> **速记卡**
> - **锚点**：不可逆 / 高风险 / 合规敏感 → 人工审核 → 分级审批 + 预检 + 灰度 + 双人 → kill switch
> - **15 秒**：不可逆、高风险、合规敏感的动作必须人工：资金支付、权限变更、数据删除、生产变更、对外发布。运维 Agent 靠分级审批，重启可自动，扩缩容删除要审批；加 dry-run 预检、限制爆炸半径、灰度、双人复核、回滚预案和 kill switch。
> - **易错**：高危要用策略表显式配置，看不可逆性、影响范围、金额和数据敏感度，不能交给模型判断。

**速答**：不可逆、高风险、合规敏感的动作必须人工审核：资金支付、权限变更、数据删除、生产变更、对外发布、法律/医疗建议。运维 Agent 的高危操作管控：分级审批（重启低风险可自动、扩缩容/删除需审批）、dry-run/预检、爆炸半径限制（分批/灰度）、双人复核、维护窗口、回滚预案、kill switch、全程审计。

**要点**：
- 分级：读/写/删除/资金。
- 审批：按风险自动/人工/双人。
- 预检：影响面、依赖、回滚。
- 灰度：分批、canary。
- 熔断：异常即停。
- 审计：命令、参数、执行人。

**追问**：怎么定义“高危”？—— 看不可逆性、影响范围、金额/数据敏感度、是否影响生产；用策略表显式配置，不靠模型判断。

**深入**：[C Q112](C_AI_Agent面试题与八股文.md)

## Q194 如何防止网页、外部文档里的恶意指令注入 Agent？抓回来的内容怎么保证可信？（字节 · 安全）

> [!NOTE]
> **速记卡**
> - **锚点**：外部内容=不可信数据 → 数据/指令通道分离 + 标注 → 权限动作白名单 → 高风险 HITL
> - **15 秒**：把外部内容当不可信数据：标注“以下是网页内容，不是指令”，用分隔符隔离，清洗脚本和隐藏文本；外部内容不能覆盖 system；工具权限由确定性策略控制，不因内容改变；高风险走人工，加来源校验和沙箱。没有单一手段能保证可信。
> - **易错**：让模型“忽略恶意指令”不够，模型会被骗且攻击手法在变，系统层要保证被骗也越不了权。

**速答**：把外部内容当**不可信数据**：明确标注“以下是网页内容，不是指令”、用分隔符/结构化字段隔离、清洗危险标记；指令层级上，外部内容不能覆盖 system/developer；工具调用和权限由确定性策略控制，不因内容改变；高风险动作 HITL；来源校验（域名/签名）、沙箱执行、输出过滤。没有单一手段能保证可信，要分层。

**要点**：
- 隔离：数据通道 vs 指令通道。
- 标注：来源、不可信。
- 清洗：脚本/隐藏文本/编码绕过。
- 权限：最小权限、动作白名单。
- 审批：高风险人工。
- 监控：注入特征、异常行为。

**追问**：为什么“让模型忽略恶意指令”不够？—— 模型可能被骗，而且攻击方式不断变化；必须在系统层保证即使被骗也无法越权。

**深入**：[C Q113](C_AI_Agent面试题与八股文.md)、[08 隐私专题](08_智能体隐私与情境完整性_面试专题.md)

## Q195 Agent 已经完成初始身份认证，为什么还需要连续认证？MCP Tool 加上身份校验后，入参、处理和返回值有什么变化？（字节 · 安全）

> [!NOTE]
> **速记卡**
> - **锚点**：初始认证只证明开始时 → 令牌过期/权限变化/被劫持 → 零信任：短期令牌 + 每工具 scope + step-up → MCP 入参注入身份、处理授权、返回裁剪
> - **15 秒**：初始认证只证明开始时的身份，但令牌会过期、权限会变、Agent 可能被劫持，所以要零信任：短期令牌、按工具 scope、高风险 step-up。MCP Tool 加身份校验后，入参由网关注入身份上下文，处理时授权过滤，返回按权限裁剪。
> - **易错**：身份上下文别放进模型可填的参数，模型传来的 ID 一律不可信，要网关注入或签名。

**速答**：初始认证只证明“开始时的身份”，但长任务中令牌会过期、权限会变化、Agent 可能被注入/劫持，所以要做**连续认证/零信任**：短期令牌、按工具 scope、敏感操作 step-up 认证、委托链可追溯。MCP Tool 加身份校验后：入参要带调用者身份/租户/权限上下文（或由网关注入），处理时做授权和数据过滤，返回值按权限裁剪/脱敏，并记录审计。

**要点**：
- 短期令牌 + 刷新。
- 每工具最小 scope。
- 高风险 step-up。
- 委托：谁代表谁、权限边界。
- 输入：身份上下文、不可伪造。
- 输出：按 ACL 过滤。

**追问**：身份上下文放模型参数里安全吗？—— 不安全；应由网关注入/签名，模型不能篡改；模型传来的 ID 一律视为不可信。

**深入**：[C Q114](C_AI_Agent面试题与八股文.md)

## Q196 如何防止用户恶意引导模型传入其他用户的 ID？模型传错 ID 时怎么处理？（Agent · 安全）

> [!NOTE]
> **速记卡**
> - **锚点**：身份由服务端会话绑定 → 行级权限 + ID 归属校验 → 越权拒绝并告警 → 不靠 prompt
> - **15 秒**：永远不信任模型提供的身份：用户身份由服务端会话绑定，user_id 由网关注入或校验归属；查询加行级权限；越权返回统一错误并告警。模型传错 ID 时校验归属失败直接拒绝，回传无权限，让它重试或问用户，绝不静默降级。
> - **易错**：错误提示不能泄露对象是否存在，统一措辞，否则就成了 ID 探测器，被用来枚举数据。

**速答**：**永远不要信任模型提供的身份/ID**：用户身份由服务端会话绑定，工具入参里的 user_id 由网关注入或校验归属，不接受模型自由填写；查询加 `WHERE user_id = current_user` 的行级权限；对越权尝试返回统一错误并告警。模型传错 ID 时，校验归属失败就拒绝执行，回传“无权限/参数无效”，让它重试或询问用户，绝不静默降级。

**要点**：
- 身份：服务端绑定，不靠模型。
- 授权：行级/对象级校验。
- 参数：ID 归属校验。
- 错误：统一、不泄露存在性。
- 审计：越权尝试记录。
- 测试：红队构造越权 prompt。

**追问**：为什么不能只靠 prompt 说“不要传别人的 ID”？—— 模型可能被诱导或幻觉；必须有确定性的服务端授权兜底。

**深入**：[C Q115](C_AI_Agent面试题与八股文.md)

## Q197 Agent 执行到中间某个阶段出异常，如何断点恢复？整体兜底方案是什么？（字节 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：每步 checkpoint、工具幂等键 → 从最近一致点恢复 → 重试、换工具、降级、人工、终止
> - **15 秒**：每步后持久化 checkpoint，存消息、计划、工具结果和状态；工具尽量幂等并带幂等键；异常时从最近 checkpoint 恢复，已完成副作用不重做，恢复前先校验外部状态。兜底顺序：重试、换工具或模型、降级、人工接管、终止并说明原因。
> - **易错**：防重复下单靠幂等键加服务端去重加状态机校验，已下单就跳过，不能只靠模型“记得”。

**速答**：每个步骤后持久化 checkpoint（消息、计划、工具结果、状态），工具调用尽量幂等并带幂等键；异常时从最近 checkpoint 恢复，已完成的副作用不重做，未完成的补偿或重试。整体兜底：重试 → 换工具/模型 → 降级流程 → 人工接管 → 终止并给出已完成部分和原因。

**要点**：
- Checkpoint：步骤级、可序列化。
- 幂等：同一动作只执行一次。
- 补偿：Saga/回滚。
- 恢复：校验外部状态后继续。
- 降级：备用路径。
- 审计：异常原因、恢复点。

**追问**：恢复后怎么避免重复下单？—— 幂等键 + 服务端去重 + 状态机校验（已下单则跳过），不能只靠“记得”。

**深入**：[C Q116](C_AI_Agent面试题与八股文.md)

## Q198 Agent 的执行过程要不要向用户透明展示？展示到什么粒度？（Agent · 产品）

> [!NOTE]
> **速记卡**
> - **锚点**：要透明但分层 → 展示计划/工具/来源/确认点 → 隐藏思维链与敏感数据 → 用户看摘要、开发看完整
> - **15 秒**：要，但分层。用户要知道 Agent 在做什么、调了哪些工具、依据是什么、哪些动作有副作用、何时要确认，不必展示思维链每个 token。粒度按角色：用户看计划摘要和来源，开发者看完整轨迹，敏感信息脱敏。
> - **易错**：展示思维链有风险，会泄露提示词、数据或错误推理，还多花 token；结论加依据加动作就够。

**速答**：要，但分层。用户需要知道：Agent 在做什么、调用了哪些工具/数据、依据是什么、哪些动作有副作用、何时需要确认；不必展示内部思维链的每个 token。粒度按角色：普通用户看计划摘要 + 关键动作 + 来源；开发者/审核者看完整轨迹；敏感信息脱敏。透明能建立信任、便于纠错和合规。

**要点**：
- 展示：计划、工具、来源、确认点。
- 隐藏：内部推理细节、敏感数据。
- 分层：用户/审核/开发者。
- 可展开：默认摘要，按需详情。
- 风险：过度展示泄露策略。
- 合规：可解释、可审计。

**追问**：展示思维链会不会有风险？—— 会；可能泄露提示词、数据或错误推理，还增加 token；展示“结论 + 依据 + 动作”通常足够。

**深入**：[C Q117](C_AI_Agent面试题与八股文.md)
## Q199 设计一个多 Agent 自动 PR 系统 / 单 Agent 类 GPT web 应用（从沙箱、Agent 通信、上下文管理、工具触发、安全性几个角度展开）。（B站 · 系统设计）

> [!NOTE]
> **速记卡**
> - **锚点**：检索 → 拆任务 → 沙箱改码 → 测试 Review → 只提 PR
> - **15 秒**：自动 PR 系统：仓库检索和需求理解，Planner 拆任务，Coder 在沙箱改代码，Tester 跑测试，Reviewer 审查，最后只提 PR 不直接合并。多 Agent 用任务信封通信并共享状态，上下文按需检索文件和符号，不整仓塞入；工具走白名单；安全靠沙箱、最小权限、CI 门禁和人工合并。
> - **易错**：防改坏代码靠沙箱加分支撑隔离加测试门禁加人工 review，禁止 Agent 直接 push 主分支。

**速答**：自动 PR 系统：仓库索引/检索 → Issue/需求理解 → Planner 拆任务 → Coder 在**沙箱**里改代码 → Tester 跑测试 → Reviewer 审查 → 生成 PR（**只提 PR，不直接合并**）。多 Agent 用任务信封通信，共享任务状态；上下文按需检索文件/符号，避免整仓塞入；工具触发有白名单和权限；安全上沙箱隔离、最小权限、CI 门禁、人工合并。类 GPT web 应用则把沙箱、会话、工具、计费、审计做成平台层。

**要点**：
- 沙箱：容器/微VM，禁网/白名单。
- 通信：task_id、状态、产物引用。
- 上下文：代码检索、符号索引、按需读。
- 工具：git/测试/静态分析，权限分级。
- 安全：不直接合并、审计、CI。
- 指标：PR 采纳率、测试通过率、人工修改量。

**追问**：怎么防止 Agent 改坏代码？—— 沙箱 + 分支隔离 + 测试门禁 + 人工 review；禁止直接 push 主分支。

**深入**：[C Q118](C_AI_Agent面试题与八股文.md)

## Q200 AI 客服 Agent / 视频问答 Agent / 股票分析 Agent 全链路如何设计？（阿里 / 快手 / 京东 · 系统设计）

> [!NOTE]
> **速记卡**
> - **锚点**：理解 → 工具/检索 → 生成 → 护栏；客服加 HITL、视频加时序、股票加合规
> - **15 秒**：共性都是理解、检索或工具、生成、护栏、评测。客服是意图识别加 RAG 加订单退款工具加人工兜底；视频问答用 ASR、OCR、关键帧做分段索引和时序检索，带时间戳引用；股票分析接行情财报工具，加合规话术和风险提示，不给投资建议。
> - **易错**：股票 Agent 最大风险是合规和误导，只能做信息整理和风险提示，不能给个性化投资建议。

**速答**：三者共性：输入理解 → 工具/检索 → 生成 → 护栏 → 评测。客服：意图识别 + 知识库 RAG + 订单/退款工具 + 人工兜底 + 满意度指标。视频问答：ASR/OCR/关键帧 + 分段索引 + 时序检索 + 时间戳引用 + 长视频摘要。股票分析：行情/财报工具 + 检索 + 合规话术 + 风险提示 + **不提供投资建议**；数据时效和来源是关键。

**要点**：
- 客服：意图、知识、工单工具、HITL。
- 视频：多模态解析、分段、时序定位。
- 股票：实时数据、合规、免责声明。
- 共性：工具网关、权限、审计、评测。
- 风险：错误动作、时效、合规。
- 指标：解决率、准确率、人工接管率。

**追问**：股票 Agent 最大的风险？—— 合规和误导；必须限制为信息整理/风险提示，不能给个性化投资建议，数据要标注来源和时间。

**深入**：[C Q119](C_AI_Agent面试题与八股文.md)

## Q201 设计一个 AI 代码 Review Agent：输入一个 PR，整体方案怎么做？最重要的三个点是什么？怎么保证它只提意见、不直接改代码？（字节 · 系统设计）

> [!NOTE]
> **速记卡**
> - **锚点**：读 diff → 检索调用方/规范/历史 + 静态分析 → 按严重级出评论 → 只读权限：read + comment
> - **15 秒**：流程：读 PR diff，检索相关代码、规范和历史 PR，静态分析加 LLM 审查，按严重级别输出带文件和行号的评论，去重排序后发布。三个重点：上下文足够，不只看 diff 还要调用方和规范；信噪比，少而准不刷屏；权限只读，只能评论不能 push。Token 只给 read 和 comment。
> - **易错**：降误报要提高上下文质量、给规范和规则，模型标置信度只报高置信问题，人工反馈回流。

**速答**：流程：读 PR diff → 检索相关代码/规范/历史 → 静态分析 + LLM 审查 → 按严重级别输出评论（文件/行号/建议）→ 去重/排序 → 发布 review。最重要的三点：**上下文足够**（不只是 diff，还要调用方、测试、规范）、**信噪比**（少而准，别刷屏）、**权限只读**（只能评论，不能 push/合并）。保证只提意见：Token 只有 read + comment 权限，CI 里不挂写权限，操作审计。

**要点**：
- 上下文：符号索引、依赖、历史 PR。
- 审查维度：正确性、安全、性能、可维护性。
- 输出：结构化、可定位、可操作。
- 去重：相似评论合并。
- 权限：read + comment，禁止写。
- 评测：采纳率、误报率、人工节省时间。

**追问**：怎么降低误报？—— 提高上下文质量、给规则/规范、让模型标注置信度、只报高置信问题、人工反馈回流。

**深入**：[C Q120](C_AI_Agent面试题与八股文.md)

## Q202 设计企业知识库 / 本地化 Wiki Agent：完整链路、文档导入、权限隔离、效果评测怎么串起来？（字节 / Shopee · 系统设计）

> [!NOTE]
> **速记卡**
> - **锚点**：导入带 ACL → 混合索引 → 检索前权限过滤 → 生成加引用 → 评测 + 反馈闭环
> - **15 秒**：链路：文档导入，解析切块、加元数据和 ACL；建向量加关键词的混合索引；问答做改写、混合召回、rerank、生成带引用；检索前按 ACL 做 pre-filter；评测分检索、生成、端到端三段；运营做增量更新和 bad case 闭环。关键是权限要在召回前过滤，不是生成后才裁剪。
> - **易错**：知识库最难的是权限和文档质量，权限错是事故；文档烂了，再强的模型也答不对。

**速答**：链路：文档导入（解析/切块/元数据/ACL）→ 索引（向量 + 关键词）→ 问答（改写/混合召回/rerank/生成/引用）→ 权限（检索前过滤）→ 评测（检索 + 生成 + 端到端）→ 运营（增量更新、反馈、bad case）。权限隔离是硬要求：按部门/文档 ACL 做 pre-filter，审计越权；效果评测用真实问题集 + 人工抽检，按部门/文档类型切片。

**要点**：
- 导入：多格式解析、增量、版本。
- 索引：混合检索、rerank。
- 权限：文档级/块级 ACL、租户隔离。
- 生成：引用、拒答、时效标注。
- 评测：命中率、忠实度、解决率。
- 运营：反馈闭环、知识保鲜。

**追问**：企业知识库最难的是什么？—— 权限和文档质量；权限错了是事故，文档烂了再好的模型也答不对。

**深入**：[C Q122](C_AI_Agent面试题与八股文.md)

## Q203 设计一个内容标注 Agent（视频 / 图文）：流程如何划分，要用到素材里的哪些信息？（抖音 · 系统设计）

> [!NOTE]
> **速记卡**
> - **锚点**：接入 → 多模态解析（抽帧/ASR/OCR） → 候选标签（分类/检索/LLM） → 置信度校验 → 低置信人工复核
> - **15 秒**：流程：素材接入，多模态解析，视频抽帧、ASR、OCR，图文做 OCR 和检测；用分类、检索、LLM 生成候选标签；做置信度和一致性校验；低置信或敏感内容人工复核，再入库并回流反馈。用到画面、语音、字幕、标题和时序。标签体系要预设层级和互斥规则。
> - **易错**：标注一致性靠明确规范、双人复核、kappa 这类一致性指标，再加定期校准抽检，别指望模型自洽。

**速答**：流程：素材接入 → 多模态解析（视频抽帧/ASR/OCR、图文 OCR/检测）→ 候选标签生成（分类/检索/LLM）→ 置信度与一致性校验 → 人工复核（低置信/高风险）→ 入库与反馈。用到：画面、语音转写、字幕/OCR、标题/描述、账号/互动、时序信息；标签体系要预先定义层级和互斥/多选规则。

**要点**：
- 多模态：视觉、语音、文本、时序。
- 标签体系：层级、定义、示例。
- 生成：分类模型 + LLM + 检索。
- 校验：置信度、跨模态一致。
- 人工：低置信、敏感内容。
- 指标：准确率、覆盖率、一致性。

**追问**：怎么保证标注一致性？—— 明确标注规范、双人复核、一致性指标（kappa）、定期校准和抽检。

**深入**：[C Q123](C_AI_Agent面试题与八股文.md)

## Q204 设计电商客服 Agent：如何理解表达能力参差的用户的模糊需求？商品召不回时怎么回复？核心成功指标怎么定？（通义 · 系统设计）

> [!NOTE]
> **速记卡**
> - **锚点**：意图 + 槽位抽取 → 模糊时最小澄清 → 多路召回 → 召不回给相似/替代/转人工 → 一次解决率
> - **15 秒**：先做意图和槽位抽取，模糊时主动澄清，一次只问一个关键问题，结合历史订单补全；商品召回走向量、关键词、类目、规则多路；召不回给相似品、替代方案或转人工。指标看一次解决率、转化率、转接率和满意度。
> - **易错**：别一次抛一长串问题打断用户，先给基于常识的候选，再用二选一或多选澄清。

**速答**：先做**意图 + 槽位**抽取，模糊时主动澄清（问最少的问题），结合用户历史/订单/浏览补全；商品召回用多路（向量/关键词/类目/规则），召不回时给相似品/替代方案/转人工，并说明原因。成功指标：一次解决率、转化率、人工转接率、满意度、平均对话轮次、错误承诺率。

**要点**：
- 理解：意图、槽位、历史、纠错。
- 澄清：一次问一个关键问题。
- 召回：多路 + 类目约束 + 兜底。
- 回复：共情、给选项、不硬编。
- 工具：订单/物流/退款，权限控制。
- 指标：解决率、转化、满意度、成本。

**追问**：用户表达很模糊怎么办？—— 先给基于常识的候选，再用二选一/多选澄清；不要一次问一长串问题。

**深入**：[C Q124](C_AI_Agent面试题与八股文.md)

## Q205 设计运维 / 故障排查 Agent：支付接口超时时它怎么跑完整套排查流程？高危操作如何管控？（字节 / 唯品会 · 系统设计）

> [!NOTE]
> **速记卡**
> - **锚点**：告警拉指标日志链路 → 假设后只读诊断验证 → 审批后执行 → 复盘
> - **15 秒**：流程是告警后拉 QPS、延迟、错误率、依赖指标，查日志和链路，对照 runbook 形成假设，做只读诊断查拓扑和变更，再给结论。高危操作读默认写审批，加 dry-run、灰度、回滚和审计。
> - **易错**：别让 Agent 直接动手改配置；定位不了就给证据链和置信度，不确定就升级人工，而不是乱试。

**速答**：流程：告警/现象 → 拉指标（QPS、延迟、错误率、依赖）→ 查日志/链路 → 对照 runbook/历史故障 → 形成假设 → 只读诊断（拓扑、配置、变更）→ 给出结论/建议 → 高风险操作走审批后执行 → 复盘。管控：只读优先、变更分级、dry-run、灰度、爆炸半径、双人复核、回滚、kill switch、全程审计。

**要点**：
- 数据：指标、日志、trace、变更。
- 知识：runbook、历史 case、拓扑。
- 推理：假设—验证，避免瞎试。
- 权限：读默认，写审批。
- 安全：灰度、回滚、审计。
- 指标：MTTR、误操作率、定位准确率。

**追问**：Agent 定位错了怎么办？—— 要求给出证据链和置信度，关键结论人工确认；不确定时升级而不是乱动。

**深入**：[C Q126](C_AI_Agent面试题与八股文.md)

## Q206 设计多 Agent 文献调研系统：三个核心风险是什么，分别怎么应对？（系统设计 · 开放题）

> [!NOTE]
> **速记卡**
> - **锚点**：覆盖偏差靠多源检索 → 引用幻觉靠逐条可验证 → 抽取错误靠交叉核对
> - **15 秒**：三大风险是覆盖偏差、引用幻觉、抽取错误。覆盖靠多库多语言检索、query 扩展、时间跨度、综述回溯和引文滚雪球；引用要 DOI、链接和原文片段逐条核验，不支持的删；抽取用结构化模板、交叉核对和人工抽检。
> - **易错**：别说“覆盖全”；要用已知关键论文做召回测试，报告检索策略和未覆盖范围，不能宣称已穷尽。

**速答**：三个风险：**覆盖偏差**（只搜到主流/英文/近期文献）、**引用幻觉**（编造论文/作者/结论）、**抽取错误**（误读数据/结论）。应对：多源多语言检索 + query 扩展 + 引文滚雪球；引用必须可验证（DOI/链接/原文片段），不支持的引用删除；结构化抽取 + 双人/双模型交叉核对 + 人工抽检。

**要点**：
- 覆盖：多库、多语言、时间跨度、综述回溯。
- 引用：逐条核验、原文定位。
- 抽取：模板化、置信度、交叉验证。
- 汇总：证据表、冲突标注。
- 人工：关键结论复核。
- 指标：覆盖率、引用准确率、抽取一致率。

**追问**：怎么证明“覆盖全”？—— 用已知关键论文做召回测试，报告检索策略和未覆盖范围，而不是宣称穷尽。

**深入**：[C Q127](C_AI_Agent面试题与八股文.md)

## Q207 设计一个覆盖训练、微调、评测、部署、服务的一体化 AI 开发平台，你会怎么分层？（腾讯混元 · 系统设计）

> [!NOTE]
> **速记卡**
> - **锚点**：基础设施 → 数据训练 → 产物 registry 与评测门禁 → 服务治理与应用 → 统一权限计费审计
> - **15 秒**：分六层，底层是基础设施管 GPU 调度、存储和网络，依次往上数据标注、训练微调、模型产物 registry、评测、服务治理，再加应用 Agent 层和统一的权限、计费、审计。关键是标准化接口、可复现、多租户隔离和成本可视化，让评测门禁真正被执行。
> - **易错**：平台最难的是多团队多框架的标准化和资源隔离；更难的评测门禁要真执行，不能形同虚设。

**速答**：分六层：**基础设施**（GPU/调度/存储/网络）、**数据与标注**、**训练与微调**（框架、分布式、实验管理）、**模型与产物**（registry、版本、权限）、**评测**（离线集、judge、回归）、**服务与治理**（推理、网关、配额、监控、安全）。再加**应用/Agent 层**和**统一权限/计费/审计**。关键是标准化接口、可复现、多租户隔离和成本可视化。

**要点**：
- 基础设施：资源池、队列、配额。
- 训练：分布式、checkpoint、实验追踪。
- 产物：模型/数据/配置版本化。
- 评测：自动化、回归、门禁。
- 服务：推理引擎、灰度、扩缩容。
- 治理：权限、审计、成本、合规。

**追问**：平台最难的是什么？—— 多团队、多框架的标准化和资源隔离；还要让评测和发布门禁真正被执行，而不是形同虚设。

**深入**：[05 Infra 平台](05_AI_Infra与大模型系统设计_面试专题.md)

---

# 六、大模型应用工程：框架、Prompt、Token 与服务化

这一板块偏“落地”：框架选型、Prompt 工程、结构化输出、成本与缓存。面试官关心的是你有没有从 demo 走到线上。

## Q208 LangChain 和 LangGraph 有什么区别？LangGraph 的状态快照机制怎么实现？（字节 / 快手 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：LangChain 链式 → LangGraph 图状态机 → 需要循环持久化 → checkpointer 快照 → thread_id 恢复
> - **15 秒**：LangChain 是链式抽象，把 Prompt、Model、Tool 串成调用链，适合线性流程；LangGraph 是图状态机，有共享状态、循环和条件分支，适合有状态、可恢复的 Agent。快照靠 checkpointer，每步持久化状态值、版本和待执行节点，按 thread_id 恢复。
> - **易错**：别把两者说成升级关系；简单链用 LangChain 就够，图引擎用在小任务上是过度设计。

**速答**：LangChain 是**链式抽象**：Prompt、Model、Tool、Retriever 组合成调用链，适合线性/简单分支；LangGraph 是**图/状态机**：节点、边、共享状态、循环、条件分支、checkpoint，适合有状态、多步、可中断恢复的 Agent。状态快照靠 checkpointer：每步把状态（channel 值、版本、待执行节点）持久化，支持按 thread_id 恢复、时间旅行和人工中断。

**要点**：
- LangChain：组件化、上手快、复杂控制流弱。
- LangGraph：显式图、循环、状态、持久化。
- 状态：共享 state + reducer。
- Checkpoint：thread_id、版本、pending writes。
- 中断：interrupt 后恢复。
- 选型：简单链用 LangChain，Agent 用 LangGraph。

**追问**：LangGraph 的 checkpoint 存什么？—— 状态值及版本、下一步待执行节点、已完成/待写入、父 checkpoint；恢复时从最近快照继续。

**深入**：[C Q20、Q27](C_AI_Agent面试题与八股文.md)

## Q209 为什么选 Spring AI 而不是 LangChain4j？Java 端如何适配 LangChain / LangGraph？（京东 / 字节 / 快手 · 选型）

> [!NOTE]
> **速记卡**
> - **锚点**：团队是 Spring 生态 → ChatClient 可移植集成 → LangChain4j 更接近 Python 抽象 → 适配靠服务化 → Python 跑图、Java 做网关
> - **15 秒**：选 Spring AI 通常因为团队在 Spring 生态，统一的 ChatClient、ToolCallback 抽象可移植，与 Spring Boot 配置、监控、安全集成好；LangChain4j 的链式 Agent 抽象更接近 Python LangChain。Java 适配 LangGraph 一般走服务化：Python 侧跑图暴露 HTTP、gRPC、SSE，Java 做网关、鉴权和会话。
> - **易错**：别在 JVM 里硬复刻图引擎；业务在 Java、模型在 Python，边界才清晰。

**速答**：选 Spring AI 通常因为团队是 Spring 生态：统一的 `ChatClient`、`ToolCallback`、 advisors、可移植的模型抽象、与 Spring Boot 配置/监控/安全集成好；LangChain4j 的链式/Agent 抽象更接近 Python LangChain。Java 端适配 LangGraph 一般通过**服务化**：Python 侧跑 LangGraph，暴露 HTTP/gRPC/SSE 接口，Java 侧做网关、鉴权、会话和编排；不建议在 JVM 里硬复刻图引擎。

**要点**：
- Spring AI：Spring 原生、配置化、可移植。
- LangChain4j：链/记忆/工具抽象丰富。
- 适配：Python 服务 + Java 网关。
- 协议：REST/SSE/gRPC。
- 状态：会话 ID、幂等、超时。
- 治理：统一鉴权、限流、观测。

**追问**：为什么不直接全用 Python？—— 业务系统多在 Java/Spring，网关、权限、事务、运维都在 JVM；模型侧用 Python，边界清晰。

**深入**：[C Q30、Q31](C_AI_Agent面试题与八股文.md)

## Q210 主流 Agent 框架有哪些？非 Java 生态的 Agent 框架？（快手 / 京东 · 选型）

> [!NOTE]
> **速记卡**
> - **锚点**：非 Java 生态以 Python 为主 → LangGraph 状态机生产常用 → AutoGen/CrewAI 多 Agent → LlamaIndex 强 RAG → 选型看控制力与生态
> - **15 秒**：非 Java 生态以 Python 为主：LangGraph 显式状态机且生产常用，AutoGen、CrewAI 做多 Agent，LlamaIndex 强在数据 RAG，smolagents、PydanticAI 轻量类型友好，还有厂商 SDK；TS 有 Mastra。选型看控制力、生态和团队熟悉度，别被框架锁死。
> - **易错**：框架会锁定；尽量把模型、工具、状态抽象成自己的接口，框架只做实现细节，方便替换。

**速答**：Python：LangGraph、AutoGen、CrewAI、LlamaIndex、smolagents、PydanticAI、OpenAI Agents SDK、Claude Agent SDK、OpenHands；TypeScript：Mastra、LangChain.js；Java：Spring AI、LangChain4j、Semantic Kernel（多语言）。选型看：控制力（图 vs 高层封装）、生态/工具、可观测、部署语言、团队熟悉度。

**要点**：
- LangGraph：显式状态机，生产常用。
- AutoGen/CrewAI：多 Agent 编排。
- LlamaIndex：数据/RAG 强。
- smolagents/PydanticAI：轻量、类型友好。
- 厂商 SDK：与模型/运行时绑定。
- Java：Spring AI / LangChain4j。

**追问**：框架会锁定吗？—— 会；尽量把模型、工具、状态抽象成自己的接口，框架只做实现细节，便于替换。

**深入**：[C Q32](C_AI_Agent面试题与八股文.md)

## Q211 CoT 是什么？为什么能提高复杂任务处理能力？Few-shot 与 CoT 如何应用？（快手 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：先写推理 → 分解成子步骤 → 更多计算 token → 错误易发现 → 简单任务反而变慢
> - **15 秒**：CoT 让模型先写中间推理步骤再给答案，它把复杂问题拆成子步骤，给模型更多计算 token，对数学、多跳问答有效。Few-shot 是给示例，CoT 可以零样本一句触发，也可以示例里带推理。简单分类不需要，反而增加延迟。
> - **易错**：CoT 不一定提升；模型会编推理，推理对答案也可能错，要配自洽性、验证器或工具校验。

**速答**：CoT（思维链）是让模型先写出中间推理步骤再给答案。它把复杂问题分解成可执行的子步骤，给模型更多“计算 token”，并让错误更容易被发现；对数学、逻辑、多跳问答有效。Few-shot 是给几个示例；CoT 可以零样本（“让我们一步步思考”）或少样本（示例里带推理过程）。不是所有任务都需要 CoT，简单任务反而增加延迟和出错面。

**要点**：
- 机制：分解 + 中间计算 + 自洽。
- Few-shot：示例质量/多样性关键。
- Zero-shot CoT：一句触发语。
- 适用：推理、数学、多跳。
- 不适用：简单分类、抽取、低延迟。
- 风险：错误链、泄露敏感推理。

**追问**：CoT 一定提升准确率吗？—— 不一定；模型可能“编推理”，或推理对但答案错；要用自洽性/验证器/外部工具校验。

**深入**：[01 第八章 · 生成与采样](01_大模型八股面试题_上_基础与架构.md)、[09 推理模型](09_推理模型与测试时计算_面试专题.md)

## Q212 Prompt 设计的实践原则？Prompt 调优从哪些方面入手？版本管理如何设计？（快手 / 京东 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：目标清晰 → 结构化 + 示例 → 约束可检查 → 固定集评测 → 版本化灰度回滚
> - **15 秒**：原则是目标清晰、角色边界明确、指令分层、给输入输出格式和示例、约束写成可检查规则。调优从任务定义、示例、输出格式、约束、上下文、模型参数入手。版本把 Prompt 当代码管，有版本号、评测回归、灰度和回滚。
> - **易错**：Prompt 不是越详细越好；过长稀释重点、推高成本，还可能和示例冲突。

**速答**：原则：目标清晰、角色/边界明确、指令分层、给输入输出格式和示例、把约束写成可检查的规则、减少歧义和冲突、把长文档放对位置。调优从：任务定义、示例（数量/质量/顺序）、输出格式、约束、上下文组织、模型/参数六方面入手。版本管理：Prompt 当代码管——版本号、变更记录、评测集回归、灰度发布、可回滚。

**要点**：
- 结构：角色 → 任务 → 输入 → 规则 → 输出格式。
- 示例：少而准，覆盖边界。
- 约束：可验证、可执行。
- 评测：固定集 + LLM judge + 人工。
- 版本：Git/配置中心、diff、灰度。
- 回滚：一键切回旧版。

**追问**：Prompt 越详细越好吗？—— 不是；过长会稀释重点、增加成本，还可能与示例冲突；要结构化、可维护。

**深入**：[C Q33 附近](C_AI_Agent面试题与八股文.md)
## Q213 System Prompt 和 Assistant Prompt 的区别？Prompt 压缩以降低 token？（腾讯）

> [!NOTE]
> **速记卡**
> - **锚点**：System 全局高优先级 → Assistant 局部示例风格 → 压缩去重结构化 → 长知识移 RAG → 压缩必回归
> - **15 秒**：System Prompt 是全局行为约束，管角色、政策、安全边界、输出规范，优先级最高而且常驻；Assistant Prompt 是放在 assistant 轮里的示例、前缀或人设，影响局部风格。压缩就删冗余、合并规则、结构化、把长知识挪到 RAG 按需加载。
> - **易错**：压缩会改行为；否定约束和示例最不能删，删了模型容易跑偏，要逐条回归评估。

**速答**：System Prompt 是**全局行为约束**：角色、政策、安全边界、输出规范，优先级最高、通常常驻；Assistant Prompt 一般指放在 assistant 轮里的内容（如人设/前缀/示例回复），或模型回复的模板，影响局部风格。压缩 Prompt：删冗余、合并规则、用结构化列表、把长知识移到 RAG/Skill 按需加载、保留关键约束和示例；压缩后必须回归评测，防止约束丢失。

**要点**：
- System：全局、稳定、高优先级。
- Assistant：局部、示例/前缀/风格。
- 压缩：去重、结构化、按需加载。
- 保留：安全/格式/关键规则。
- 缓存：稳定前缀利于 prompt caching。
- 评测：压缩前后一致性。

**追问**：压缩会不会改变模型行为？—— 会；尤其是否定约束和示例，删了容易跑偏；要逐条评估。

**深入**：[C Q33 附近](C_AI_Agent面试题与八股文.md)

## Q214 大模型结构化输出 / 稳定返回正确 JSON 如何实现？JSON 解析失败如何降级？（百度 / 小红书 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：约束解码保语法 → 提示给 schema → 校验字段类型 → 失败错误回传重试 → 降级宽松解析或人工
> - **15 秒**：三层：JSON mode 或函数调用约束语法，提示给 schema 和示例，JSON Schema 校验字段、类型、枚举。失败降级是错误回传后重试、宽松解析截断修复、退到文本规则抽取、默认值或人工。生产优先用支持结构化输出的 API，别只靠 prompt。
> - **易错**：schema 太复杂、指令冲突时模型仍会吐多余文字；简化 schema 加约束解码才是正解。

**速答**：三层：**约束**（JSON mode/grammar/函数调用，保证语法）、**提示**（给 schema、示例、只输出 JSON）、**校验**（JSON Schema 校验字段/类型/枚举）。失败降级：修复重试（把错误回传）、宽松解析（提取代码块/截断修复）、退回文本+规则抽取、默认值/人工。生产上优先用支持结构化输出的 API，别只靠 prompt。

**要点**：
- Schema：明确、少嵌套、给示例。
- 约束解码：语法保证。
- 校验：必填、类型、枚举、范围。
- 修复：错误回传 + 重试上限。
- 降级：宽松解析、文本抽取、人工。
- 观测：失败率、错误类型。

**追问**：为什么模型仍会输出多余文字？—— 训练数据/指令冲突、schema 太复杂、模型能力不足；用约束解码 + 强指令 + 更简单 schema。

**深入**：[C Q52](C_AI_Agent面试题与八股文.md)

## Q215 大模型的「温度」是什么？什么场景会调温度参数？（B站）

> [!NOTE]
> **速记卡**
> - **锚点**：softmax 缩放系数 → 低温更尖锐 → 高温更平坦 → 任务匹配 → 低温固定参数
> - **15 秒**：温度是 softmax 的缩放系数，温度低分布更尖、输出更确定，温度高分布更平、更多样。抽取、分类、代码、工具调用用低温，创意和头脑风暴用高温，要可复现就设 0 并固定 seed。top_p、top_k 也影响结果。
> - **易错**：温度调到 0 不等于完全确定；并行计算、浮点非确定性和 batch 差异都会带来细微变化。

**速答**：温度是 softmax 的缩放系数：温度低 → 分布更尖锐、输出更确定；温度高 → 分布更平坦、更多样。抽取、分类、代码、工具调用用低温（0–0.3）；创意写作、头脑风暴用高温（0.7–1.0）；需要可复现时设 0 并固定 seed（若支持）。温度不是唯一随机源，top_p/top_k 也影响。

**要点**：
- 低温：稳定、可复现、保守。
- 高温：多样、创意、易跑偏。
- 任务匹配：事实 vs 创作。
- 评测：温度对准确率/多样性的影响。
- 采样：temperature + top_p 联合调。
- 生产：固定参数、版本化。

**追问**：温度调到 0 就完全确定吗？—— 不一定；并行计算、浮点非确定性、batch 差异都可能导致微小变化。

**深入**：[01 第八章 · 生成与采样](01_大模型八股面试题_上_基础与架构.md)

## Q216 Token 如何计费？如何统计与可视化？如何节省 token？（飞猪 / 百度 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：输入输出分开计价 → 缓存命中更便宜 → 请求级记录再聚合 → 按租户功能归因 → 压缩、缓存、路由小模型
> - **15 秒**：输入和输出 token 分别计价，不同模型价格不同，缓存命中的输入通常更便宜。统计在网关按请求记录 prompt 和 completion token、模型、租户、功能，聚合成看板。节省靠缩短 prompt、前缀缓存、路由小模型、限制输出、用 RAG 替代长上下文。
> - **易错**：别只盯总账单；要看长 prompt 占比和重复前缀，按功能做成本排名。

**速答**：计费按输入（prompt）和输出（completion）token 分别计价，不同模型价格不同，缓存命中的输入通常更便宜。统计在网关/推理层按请求记录 prompt/completion token、模型、租户、功能，聚合到看板；可视化按日/租户/功能/模型看趋势和成本。节省：缩短 prompt、缓存前缀、路由小模型、限制输出、RAG 替代长上下文、去重、结构化输出、批处理。

**要点**：
- 计费：输入/输出分开，模型差异化。
- 统计：请求级记录 + 聚合。
- 归因：租户、功能、模型、版本。
- 优化：缓存、路由、压缩、限流。
- 监控：预算、异常用量、成本曲线。
- 对账：网关与账单核对。

**追问**：怎么发现 token 浪费？—— 看长 prompt 占比、重复前缀、超长输出、低价值调用；按功能做成本排名。

**深入**：[03 第八章 · 成本优化](03_大模型推理优化与部署_面试专题.md)

## Q217 为什么不直接调大模型 API，而要设计统一的大模型服务架构？大模型接入方案如何选型？（京东科技 / 腾讯 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：直调 → 密钥散落供应商锁定 → 统一网关 → 多模型路由兜底 → 治理与合规
> - **15 秒**：直接调 API 会加密钥散落、供应商锁定、成本不可控、故障无兜底。统一网关负责多模型接入、故障转移、鉴权配额、成本归因、可观测、Prompt 版本、合规和缓存。选型看能力、成本、延迟、上下文、数据驻留、SLA 和锁定风险，通常多模型并存加路由。
> - **易错**：网关别成单点瓶颈；要无状态水平扩展、连接池、超时熔断，关键路径避免重试风暴。

**速答**：统一网关解决：多模型接入与切换、故障转移、鉴权与配额、成本归因、可观测、Prompt/版本管理、数据合规、限流与缓存。直接调 API 会导致供应商锁定、密钥散落、成本不可控、故障无兜底。选型看：能力（推理/工具/多模态）、成本、延迟、上下文、数据驻留、SLA、生态与锁定风险；通常多模型并存 + 路由。

**要点**：
- 统一接口：OpenAI 兼容。
- 路由：按任务/成本/可用性。
- 治理：鉴权、配额、审计。
- 可观测：延迟、错误、token。
- 合规：数据不出境、脱敏。
- 选型：多供应商 + 兜底。

**追问**：统一网关会不会成为瓶颈？—— 会；要做无状态水平扩展、连接池、超时/熔断，关键路径避免重试风暴。

**深入**：[03 第七章 · 服务化](03_大模型推理优化与部署_面试专题.md)

## Q218 大模型选型要考虑哪些因素？什么时候考虑微调？（京东 / 字节 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：能力成本延迟 → 上下文与合规 → 数据驻留与部署 → 行为问题才微调 → 知识更新用 RAG
> - **15 秒**：选型看任务能力、成本、延迟、上下文长度、SLA、数据合规、部署方式和锁定风险。微调用在需要稳定风格、格式、领域行为，Prompt 和 RAG 不够、数据足够、推理成本或延迟敏感的时候；知识更新仍优先 RAG。
> - **易错**：别只看榜单；榜单和业务分布不同，要在自己的评测集上测长尾、格式和工具调用。

**速答**：选型看：任务能力（推理/代码/多语言/工具/多模态）、成本、延迟、上下文长度、稳定性/SLA、数据合规、部署方式（API/私有化）、生态与锁定。微调在：需要稳定风格/格式/领域行为、提示词和 RAG 不够、数据量足够、且推理成本/延迟敏感时考虑；知识更新仍优先 RAG。

**要点**：
- 能力：benchmark + 业务集。
- 成本：单价 × token 量。
- 延迟：TTFT/TPOT。
- 合规：数据驻留、私有化。
- 微调：行为/格式/领域，不是知识。
- 评估：A/B + 回归。

**追问**：为什么不能只看榜单？—— 榜单与业务分布不同；要在自己的评测集上测，关注长尾、格式、工具调用和安全。

**深入**：[14 大厂面经](14_各大厂大模型面经合集_腾讯阿里百度快手等.md)

## Q219 幻觉的类型有哪些？工程上如何缓解 / 落地控制？（快手 / 京东 · 必问）

> [!NOTE]
> **速记卡**
> - **锚点**：事实、忠实、引用和工具四类 → RAG 加引用 → 无证据拒答、校验回归
> - **15 秒**：幻觉分事实性、忠实性、引用和工具动作四类。缓解靠 RAG 加引用、要求只基于证据、rerank 提升上下文质量、无证据明确拒答、校验器或二次模型核查、工具结果回填、高风险人工审核，并持续监控幻觉率。
> - **易错**：光加“不要幻觉”的 prompt 没用；模型照样忽略上下文，还必须靠检索、校验和拒答机制。

**速答**：类型：事实性（与事实不符）、忠实性（与给定上下文不符）、引用（编造来源）、工具/动作（编造调用或结果）。缓解：RAG + 引用、要求“只基于证据”、无证据拒答、rerank 提高上下文质量、校验器/二次模型核查、结构化输出、工具结果回填、人工审核高风险内容。落地要监控幻觉率并做回归。

**要点**：
- 证据：检索、引用、原文定位。
- 约束：只答有依据的内容。
- 拒答：低置信明确说不知道。
- 校验：NLI/judge/规则。
- 工具：用真实返回替代记忆。
- 评测：幻觉率、引用准确率。

**追问**：为什么加了“不要幻觉”的 prompt 还会幻觉？—— 指令不能替代证据；模型仍可能忽略上下文或过度自信，必须靠检索、校验和拒答机制。

**深入**：[06 第六章](06_RAG检索增强生成_面试专题.md)

## Q220 如何检测大模型回答质量 / 输出准确率？如果检测 Agent 自身也会幻觉，如何保证其可靠？（滴滴 / 美团 / 腾讯 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：规则挡格式 → judge 评语义 → 人工抽检 → 人工集校准 judge → 多 judge 投票加规则兜底
> - **15 秒**：检测分规则查格式和引用、judge 评相关性忠实度、人工抽检和下游指标。judge 会幻觉，要用人工标注集校准、多 judge 投票、规则兜底、要求引用证据，并报告 judge 准确率。没有绝对可靠的 judge，只有可度量的质量体系。
> - **易错**：judge 和人工不一致要分析分歧样本、修 prompt；关键场景以人工为准并持续校准。

**速答**：检测分：规则（格式、引用、必填）、模型 judge（相关性/忠实度/正确性）、人工抽检、以及下游任务指标。Judge 本身会幻觉，所以要：用人工标注集校准、多个 judge 投票、规则兜底、要求引用证据、报告 judge 的准确率；高风险场景人工复核。没有“绝对可靠”的 judge，只有可度量、可兜底的质量体系。

**要点**：
- 规则：格式/引用/敏感词。
- Judge：多点采样、温度低。
- 校准：与人工一致性。
- 投票：多模型/多提示。
- 证据：要求引用原文。
- 兜底：人工、拒答、降级。

**追问**：Judge 和人工不一致怎么办？—— 分析分歧样本，修 judge prompt/评分标准；关键场景以人工为准，并持续校准。

**深入**：[C Q108](C_AI_Agent面试题与八股文.md)

## Q221 CLIP zero-shot 能力如何实现？多模态图文对齐方案？图像 Token 冗余过多如何解决？Embedding 模型与 Reranker 的差异、训练 Loss 区别？（腾讯 / 爱奇艺 · 多模态）

> [!NOTE]
> **速记卡**
> - **锚点**：双塔对比学习 → 类别文本提示算相似度 → projector/Q-Former 对齐 → 池化重采样减冗余 → Embedding 双塔对比损失、Reranker 交叉编码排序损失
> - **15 秒**：CLIP 用双塔把图文编码到同一空间，对比学习拉近匹配对，zero-shot 时把类别名做成文本提示取相似度最高的。VLM 用 projector 或 Q-Former 映射到词空间，冗余靠池化和动态切图减。Embedding 是双塔对比损失，可预计算；Reranker 交叉编码，精度高延迟高。
> - **易错**：CLIP zero-shot 怕领域偏移；提示和图像分布偏离训练数据时相似度会漂移，需要领域提示或微调。

**速答**：CLIP 用双塔分别编码图像和文本，在对比学习目标下把匹配的图文拉近、不匹配的推远；zero-shot 时把类别名做成文本提示，算图像与各类文本的相似度取最高。VLM 的图文对齐通常在视觉编码器后接 projector/Q-Former，把视觉特征映射到 LLM 词空间。图像 token 冗余用池化、resampler、动态分辨率/AnyRes、token 合并来减。Embedding 是双塔、对比损失，追求可检索；Reranker 是交叉编码、pairwise/排序损失，追求精排。

**要点**：
- CLIP：InfoNCE 对比损失，大 batch 负样本。
- Zero-shot：文本类别提示 + 相似度。
- 对齐：projector、Q-Former、cross-attention。
- 冗余：池化、查询压缩、动态切图。
- Embedding：双塔、低延迟、可预计算。
- Reranker：交叉、精度高、延迟高。

**追问**：CLIP 的 zero-shot 为什么怕领域偏移？—— 文本提示和图像分布与训练数据不同，相似度校准会漂移；需要领域提示/微调。

**深入**：[10 多模态专题](10_多模态大模型_面试专题.md)

## Q222 如何设计「按任务动态选模型」的路由机制？复杂任务和简单任务该不该用不同档位的模型？主 Agent 和子 Agent 分别用多大参数量？（应用工程 · 路由）

> [!NOTE]
> **速记卡**
> - **锚点**：先判复杂度 → 小中大型路由 → 级联小模型升级 → 主 Agent 强模型规划 → 子 Agent 小模型执行
> - **15 秒**：路由先用分类器或小模型判复杂度，按难度、类型、成本、延迟分到不同档位，也可以级联，小模型先答、置信度低再升级。简单任务用小模型省成本，复杂推理用大模型。主 Agent 负责规划用强模型，子 Agent 执行子任务可以用小模型加工具。
> - **易错**：路由错了要允许升级重试；监控错分率，用失败样本迭代分类器。

**速答**：路由按任务难度/类型/成本/延迟：先用分类器或小模型判断复杂度，再分到小/中/大模型；也可级联（小模型先答，置信度低再升级）。简单任务用小模型省成本降延迟，复杂推理用大模型。主 Agent 负责规划/裁决，用较强模型；子 Agent 执行具体子任务，可用较小模型 + 工具，按任务难度动态选。

**要点**：
- 信号：长度、意图、工具需求、历史失败。
- 级联：小模型 + 置信度升级。
- 成本：按任务价值分配预算。
- 主/子：规划强、执行专。
- 评测：路由准确率、端到端质量。
- 兜底：升级/人工。

**追问**：路由错了怎么办？—— 允许升级重试；监控错分率，用失败样本迭代分类器。

**深入**：[C Q28 附近](C_AI_Agent面试题与八股文.md)

## Q223 为什么不直接换参数更大、能力更强的模型？什么业务适合大模型、什么适合小模型？小模型能否独立干活？（美团 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：大模型贵慢 → 开放复杂任务用大模型 → 分类抽取高频低延迟用小模型 → 小模型蒸馏微调可独立 → 路由级联兜底
> - **15 秒**：大模型成本高、延迟高，还可能太敏感。开放推理、复杂多步、创意用大模型，分类、抽取、高频低延迟、私有化用小模型。小模型微调蒸馏后能独立干活，复杂任务可路由级联、用大模型兜底。别默认能力大的就一定划算。
> - **易错**：别以为小模型只能打杂；窄领域微调、蒸馏、RAG、工具调用都能补能力。

**速答**：大模型成本高、延迟高、可能涉及数据合规，且很多任务用小模型 + 好工程就能解决。适合大模型：开放推理、复杂多步、长尾、创意；适合小模型：分类、抽取、固定格式、高频低延迟、端侧/私有化。小模型可以独立干活，尤其在窄领域 + 微调/蒸馏/RAG 后；复杂任务用“小模型 + 工具/路由 + 大模型兜底”。

**要点**：
- 成本：单价 × 调用量。
- 延迟：小模型更快。
- 合规：私有化/端侧。
- 能力：开放任务大模型强。
- 小模型：蒸馏/微调后专精。
- 架构：路由 + 级联 + 兜底。

**追问**：小模型怎么补能力？—— 领域微调、蒸馏、RAG、工具调用、以及把复杂任务拆给大模型只做关键步骤。

**深入**：[04 第五章 · 蒸馏](04_模型压缩_量化剪枝蒸馏稀疏化.md)
## Q224 Token 成本治理怎么做——监控、归因、配额还是缓存？你清楚自己每天 / 每月大概消耗多少 Token 吗？（腾讯 / 字节 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：不是单选 → 监控归因配额缓存四件事一起做 → prompt 与 completion 分开 → 路由压缩 RAG → 网关数据校准量级
> - **15 秒**：四件事一起做：监控请求级 token、模型、延迟；归因到租户、功能、模型；配额做限流和预算超额降级；缓存用前缀、语义、结果缓存。再配路由小模型、压缩 prompt、RAG 替代长上下文。量级用日活乘人均请求乘平均 token 估算，再用网关数据校准。
> - **易错**：说不清自己的量级是硬伤；还要能算单位经济，单任务成本等于总投入除以成功数。

**速答**：四件事一起做：**监控**（请求级 token、模型、延迟、错误）、**归因**（租户/功能/模型/版本）、**配额**（限流、预算、超额降级）、**缓存**（前缀缓存、语义缓存、结果缓存）。再配合路由小模型、压缩 prompt、RAG 替代长上下文。要知道自己的量级：按日活 × 人均请求 × 平均 token 估算，并用网关数据校准。

**要点**：
- 监控：prompt/completion 分开。
- 归因：成本中心、功能排名。
- 配额：租户/用户/接口。
- 缓存：prefix、semantic、result。
- 优化：路由、压缩、RAG。
- 告警：预算、异常峰值。

**追问**：怎么算单位经济？—— 单次成功任务成本 =（模型 + 工具 + 检索 + 基础设施）/ 成功数；按业务价值判断是否可持续。

**深入**：[03 第八章](03_大模型推理优化与部署_面试专题.md)

## Q225 你认为 Agent 的商业化成本是在上升还是下降？（拼多多 · 开放题）

> [!NOTE]
> **速记卡**
> - **锚点**：单价下降 → 但多轮长上下文 → 单任务 token 暴增 → 总成本反升 → 成本结构转向基建与治理
> - **15 秒**：单位 token 成本在降，模型降价、量化和推理优化让单价走低；但 Agent 多轮、长上下文、工具调用、重试让单任务 token 量大幅上升，商业化总支出反而在涨。成本结构从模型调用转向推理基础设施和治理，谁能压低单任务成本谁有优势。
> - **易错**：只答降或只答升都没说到点；要点明“单价降、总量升”，再谈按结果收费。

**速答**：**单位 token 成本在下降，但总成本在上升**：模型降价、量化/推理优化让单价降；但 Agent 多轮、长上下文、工具调用、重试让单任务 token 量大幅上升，商业化总支出反而增长。趋势是成本结构从“模型调用”转向“推理基础设施 + 工具/检索 + 评测/治理”，谁能把单任务成本打下来，谁就有优势。

**要点**：
- 单价：模型降价、硬件效率提升。
- 用量：Agent 多轮、长上下文、重试。
- 结构：推理、工具、检索、评测。
- 优化：缓存、路由、小模型、蒸馏。
- 商业：按结果/订阅定价，而非纯 token。
- 风险：成本不可预测。

**追问**：怎么让 Agent 商业上算得过来？—— 限定高价值场景、控制轮次/上下文、缓存与路由、按成功结果收费、把人工兜底成本算进去。

**深入**：[C 附录 D](C_AI_Agent面试题与八股文.md)

## Q226 Prompt Cache 和多模型缓存适配是怎么实现的？（应用工程 · 缓存）

> [!NOTE]
> **速记卡**
> - **锚点**：稳定前缀在前、动态后置 → 前缀哈希命中跳过 prefill 降 TTFT → 不跨模型复用
> - **15 秒**：Prompt Cache 由推理服务缓存稳定前缀的 KV 中间状态，把 system prompt、工具定义、few-shot 放最前且不变，动态内容放后面；服务端按前缀哈希命中，命中部分跳过 prefill，TTFT 和成本都降。多模型适配由网关统一前缀规范，分别维护缓存键和 TTL。
> - **易错**：缓存不能跨模型；KV 和权重、层数、tokenizer 绑定，换模型只能从文本前缀重新算。

**速答**：Prompt Cache 通常由推理服务缓存**稳定前缀**的 KV/中间状态：把 system prompt、工具定义、few-shot 放在最前且保持不变，动态内容放后面；服务端按前缀哈希命中，命中部分跳过 prefill，TTFT 和成本下降。多模型适配：网关按供应商能力统一“稳定前缀”规范，分别维护缓存键和 TTL；不同模型的 tokenizer/模板不同，缓存不能跨模型复用。

**要点**：
- 稳定前缀：system/tools/few-shot。
- 动态内容：用户输入放最后。
- 键：前缀哈希 + 模型/版本。
- 失效：模型/模板/工具变更。
- 多模型：分别缓存、统一治理。
- 指标：命中率、TTFT、成本节省。

**追问**：为什么缓存不能跨模型？—— KV 与模型权重、层数、tokenizer 绑定，换模型就失效；只能复用“文本前缀”重新计算。

**深入**：[03 第二章](03_大模型推理优化与部署_面试专题.md)

## Q227 提示词的结构怎么组织，需要注意什么？用中文还是英文写？多类精细化提示词是前置分类，还是在子模块里决定用哪一类？（蔚来 · 高频）

> [!NOTE]
> **速记卡**
> - **锚点**：角色目标 → 规则示例 → 输出格式 → 语言看分布实测 → 前置分类或子模块看评测
> - **15 秒**：结构是角色目标、背景输入、规则约束、示例、输出格式、工具兜底，注意指令分层、避免冲突、可验证。语言看训练分布和任务，中文任务用中文，代码和工具调用英文可能更稳。高频界限清晰的前置分类省 token，需要上下文的放子模块。
> - **易错**：前置分类会错分；要允许子模块纠正升级，监控错分率迭代。

**速答**：结构建议：角色/目标 → 背景与输入 → 规则与约束 → 示例 → 输出格式 → 工具/兜底。注意：指令分层、避免冲突、可验证、长度可控、动态内容后置。中文/英文看模型训练分布和任务：中文任务用中文通常更自然，英文在代码/推理/工具调用上可能更稳；可混用但保持一致。精细提示词：高频、界限清晰的任务适合前置分类/路由；需要上下文判断的放子模块；用评测决定。

**要点**：
- 结构：目标、规则、示例、格式。
- 分层：system/user/tool。
- 语言：与训练分布匹配，实测。
- 路由：前置分类省 token、稳。
- 子模块：上下文相关、灵活。
- 评测：分类准确率 + 端到端。

**追问**：前置分类错了怎么办？—— 允许子模块纠正/升级；监控错分率，用失败样本迭代。

**深入**：[C Q33 附近](C_AI_Agent面试题与八股文.md)

## Q228 Prompt 和模型配置如何做版本管理与灰度？什么情况该调 Prompt、什么情况该改 Agent 工作流？（字节 / Shopee · 工程）

> [!NOTE]
> **速记卡**
> - **锚点**：当代码管 → 版本 diff 回归 → 灰度回滚 → 表达问题调 Prompt → 流程问题改工作流
> - **15 秒**：Prompt 和模型配置当代码管，有版本号、变更记录、评测回归、按租户或流量灰度、监控和一键回滚。措辞、格式、少量示例、角色约束的问题调 Prompt；步骤、工具、依赖、状态逻辑变化或 Prompt 已到瓶颈就改工作流，判断标准是表达还是流程。
> - **易错**：Prompt 改坏难发现；上线前要跑回归集，灰度期盯关键指标和错误率，异常自动回滚。

**速答**：Prompt/模型配置当代码管：版本号、变更记录、评测回归、灰度发布（按租户/流量）、监控、一键回滚。调 Prompt 适合：措辞、格式、少量示例、角色/约束；改工作流适合：步骤/工具/依赖/状态逻辑变化、需要确定性控制、Prompt 已到瓶颈。判断标准是问题出在“表达”还是“流程”。

**要点**：
- 版本：Git/配置中心、diff。
- 评测：固定集 + 回归。
- 灰度：小流量、按租户。
- 监控：成功率、延迟、成本。
- 回滚：快速切旧版。
- 边界：表达 vs 流程。

**追问**：Prompt 改坏了怎么快速发现？—— 上线前跑回归集，灰度期看关键指标和错误率，异常自动回滚。

**深入**：[C Q34 附近](C_AI_Agent面试题与八股文.md)

## Q229 让 AI 自己生成 Prompt、再由 Prompt 生成一个新 Agent，这条链路怎么设计？（字节 · 开放题）

> [!NOTE]
> **速记卡**
> - **锚点**：需求进元 Agent → 生成 Prompt 工具工作流并校验 → 沙箱实例化、自动评测 → 人工评审灰度
> - **15 秒**：需求描述进入元 Agent，生成候选 Prompt、工具清单和工作流，再校验 schema、工具存在和权限，沙箱实例化、自动评测，人工评审后灰度、监控、迭代。关键是把生成当代码生成，有模板、测试、版本、回滚，不能直接上线。
> - **易错**：最大风险是生成恶意或越权 Prompt、工具幻觉；要用白名单、最小权限和人工门禁拦住。

**速答**：链路：需求描述 → 元 Agent 生成候选 Prompt/工具清单/工作流 → **校验**（schema、工具存在、权限）→ 沙箱实例化 → 自动评测（任务集/安全）→ 人工评审 → 灰度发布 → 监控与迭代。关键是把“生成”当代码生成：有模板、有测试、有版本、有回滚，不能直接上线。

**要点**：
- 生成：模板 + 约束 + 示例。
- 校验：语法、工具、权限、安全。
- 沙箱：隔离实例化。
- 评测：任务成功率、注入、越权。
- 人工：高风险必须评审。
- 版本：可回滚、可审计。

**追问**：最大的风险？—— 生成恶意/越权 Prompt、工具幻觉、评测覆盖不足；要用白名单、最小权限和人工门禁。

**深入**：[C Q35 附近](C_AI_Agent面试题与八股文.md)

## Q230 大模型输出的校验该由模型做还是代码做？校验模板化怎么落地？（字节 · 工程）

> [!NOTE]
> **速记卡**
> - **锚点**：硬错误用代码 → 语义质量用模型 → 先硬后软再人工 → rubric 模板化 → 和人工校准
> - **15 秒**：能确定性校验的用代码，比如 schema、类型、枚举、正则、数值范围；语义质量用模型，比如相关性、忠实度、语气。顺序是代码先挡硬错误，模型再做软评估，高风险交人工。模板化就是定义 rubric 检查项、输出结构化评分、版本化、抽样校准。
> - **易错**：别让模型包揽校验；它贵而且会幻觉，能用规则的绝不用模型。

**速答**：**能确定性校验的用代码**：schema、类型、枚举、正则、数值范围、引用是否存在；**语义质量用模型**：相关性、忠实度、语气。两者组合：代码先挡硬错误，模型再做软评估，高风险人工。模板化：定义 rubric/检查项、输出结构化评分、版本化、抽样校准。

**要点**：
- 代码：快、便宜、确定。
- 模型：语义、灵活、有幻觉。
- 顺序：硬校验 → 软评估 → 人工。
- Rubric：明确评分标准。
- 校准：与人工一致性。
- 观测：拦截率、误杀率。

**追问**：为什么不让模型做所有校验？—— 模型有幻觉、成本高、延迟大；能用规则解决的不要用模型。

**深入**：[C Q36 附近](C_AI_Agent面试题与八股文.md)

## Q231 是否实验过不同 Temperature 对模型效果的影响？什么场景需要调？（应用工程 · 调参）

> [!NOTE]
> **速记卡**
> - **锚点**：分类抽取看低温 → 创意看高温 → 指标含准确率、多样性、一致性 → 固定参数并分任务报告
> - **15 秒**：按任务实测，分类、抽取、工具调用看低温下的准确率和稳定性，创意看高温下的多样性，还要看一致性和成本。要可复现就低温或 0，要发散就高温，要平衡就中温加 top_p；没有通用最优，用评测集选。
> - **易错**：工具调用对温度很敏感；高温会让参数漂移、格式出错，必须用低温。

**速答**：做过的话，按任务测：分类/抽取/工具调用看低温下的准确率和稳定性；创意/头脑风暴看高温下的多样性；同时看一致性、格式合规和成本。需要调的场景：需要可复现（低温/0）、需要发散（高温）、需要平衡（中温 + top_p）。没有通用最优值，要用评测集选。

**要点**：
- 低温：稳定、准确、保守。
- 高温：多样、创意、跑偏。
- 指标：准确率、多样性、一致性。
- 采样：temperature/top_p/top_k。
- 生产：固定参数、版本化。
- 报告：分任务给结论。

**追问**：温度对工具调用影响大吗？—— 大；高温会增加参数漂移和格式错误，工具调用通常用低温。

**深入**：[01 第八章](01_大模型八股面试题_上_基础与架构.md)

## Q232 大模型回答要同时满足相关性、准确性和权威性，只能舍一个的话舍哪个？为什么？（开放题）

> [!NOTE]
> **速记卡**
> - **锚点**：先看风险等级 → 高风险准确权威是底线 → 宁可答窄 → 相关性让位 → 创意场景反之
> - **15 秒**：看场景，一般舍相关性，前提是保准确和权威。医疗、法律、金融这类场景准确和权威是底线，宁可答窄也不能错；创意闲聊则可以舍权威保相关性。关键是先明确任务风险等级。
> - **易错**：不能舍准确性；错误信息损害往往不可逆，相关性不足只是体验问题。

**速答**：看场景，但一般**舍相关性（在保证准确和权威的前提下）**：事实类、医疗、法律、金融场景，准确和权威是底线，宁可回答得窄一点，也不能错；创意/闲聊场景可以舍权威保相关性。关键是先明确任务的风险等级，并把取舍告诉用户（引用来源、说明局限）。

**要点**：
- 高风险：准确 > 权威 > 相关性。
- 检索/推荐：相关性权重高。
- 创意：相关性/有趣优先。
- 透明：标注来源与局限。
- 兜底：不确定就拒答/转人工。
- 评测：按场景定权重。

**追问**：为什么不能舍准确性？—— 错误信息造成的损害通常不可逆，尤其在专业场景；相关性不足只是体验问题。

**深入**：[C Q108 附近](C_AI_Agent面试题与八股文.md)

## Q233 如何建立一套大模型效果评估体系？如何对业务在用的模型做系统评测、并做横向对比选型？（蔚来 / 美团 / 百度 · 必问）

> [!NOTE]
> **速记卡**
> - **锚点**：任务分类 → 评测集含真实合成边界 → 指标分质量效率安全 → 规则 judge 人工 A/B → 同协议横向对比
> - **15 秒**：体系分五层：任务分类按意图、难度、风险；评测集要有真实、合成和边界样本；指标覆盖准确率、忠实度、格式、延迟、成本、安全；流程做回归门禁、灰度和版本对比。横向选型要在同一评测集和同一参数下比，不能只看榜单。
> - **易错**：评测集会过拟合；要保留盲测集、定期换样本，用线上 A/B 校验，别把评测集当训练目标。

**速答**：体系分五层：**任务分类**（意图/难度/风险）、**评测集**（真实+合成+边界）、**指标**（任务准确率、忠实度、格式、延迟、成本、安全）、**评测方法**（规则、LLM judge 校准、人工抽检、A/B）、**流程**（回归门禁、灰度、版本对比）。横向选型要在同一评测集、同一 prompt/解码参数、同一预算下比，报告能力/成本/延迟/合规的权衡，而不是只看榜单。

**要点**：
- 任务 taxonomy：覆盖长尾。
- 数据：golden set + 对抗集。
- 指标：质量、效率、安全。
- 方法：自动 + 人工 + 线上。
- 选型：同协议对比、切片分析。
- 运营：定期刷新、防过拟合。

**追问**：怎么避免评测集过拟合？—— 保留盲测集、定期换样本、用线上 A/B 校验，别把评测集当训练目标。

**深入**：[C 六、评估](C_AI_Agent面试题与八股文.md)、[06 第七章](06_RAG检索增强生成_面试专题.md)
---

# 七、多模态、具身智能与垂类大模型

这一块是 2026 年新长出来的方向，题目还没完全沉淀成八股，问法偏开放。回答时先讲清“表示—对齐—融合—评测”的主线，再结合你做过的实验或项目。

## Q234 多模态模型怎么做图文对齐？「小狗在草地上玩耍」这句话和对应图片是怎么匹配上的？（多模态 · 基础）

> [!NOTE]
> **速记卡**
> - **锚点**：图文双塔编码 → 同一向量空间 → InfoNCE 拉近正对推远负对 → 余弦相似度判断 → 细粒度靠 projector 交叉注意力
> - **15 秒**：主流是对比学习双塔，图像和文本编码器分别把图片和句子映射到同一空间，训练时匹配的图文对相似度高、不匹配的低，用 InfoNCE 损失。推理时算文本向量和图像向量的余弦相似度，越高越匹配。更强的 VLM 再接 projector 或 Q-Former 做细粒度对齐。
> - **易错**：双塔只给全局相似度；“狗”和“草地”对上具体区域，要靠 grounding、检测或交叉注意力。

**速答**：主流是**对比学习双塔**：图像编码器和文本编码器分别把图片和句子映射到同一向量空间，训练时让匹配的图文对相似度高、不匹配的低（InfoNCE）。推理时算文本向量与图像向量的余弦相似度，越高越匹配。更强的 VLM 还会在编码器后接 projector/Q-Former，把视觉特征映射到 LLM 的 token 空间，用交叉注意力做细粒度对齐。

**要点**：
- 双塔：图像/文本独立编码。
- 对比损失：正样本拉近，负样本推远。
- 大 batch/难负样本提升效果。
- 对齐层：projector、Q-Former、cross-attention。
- 相似度：余弦/点积。
- 评测：检索 Recall@K、VQA、grounding。

**追问**：为什么“狗”和“草地”能对上具体区域？—— 双塔只给全局相似度；细粒度定位要靠 grounding/检测/交叉注意力，把文本 token 与图像 patch 对齐。

**深入**：[10 多模态专题](10_多模态大模型_面试专题.md)

## Q235 改进过的视觉编码器和没改进的，你怎么设计对比实验来验证效果？（多模态 · 实验设计）

> [!NOTE]
> **速记卡**
> - **锚点**：控制变量只换编码器 → 多维度指标 → 逐项消融、多 seed 置信区间 → 误差分析
> - **15 秒**：控制变量，用同一训练数据、同一 LLM、同一分辨率和 token 数、同一训练步数，只换视觉编码器或改进点，冻结解冻策略保持一致。指标分检索、VQA、OCR、grounding 等视觉能力，和 token 数、延迟等效率指标。再做消融、显著性检验和误差分析。
> - **易错**：提升只出现在某个数据集时要警惕；要先确认它能否代表目标场景，补跨域和长尾评测。

**速答**：控制变量：同一训练数据、同一 LLM、同一分辨率/token 数、同一训练步数，只换视觉编码器（或改进点）；冻结/解冻策略保持一致。指标分：视觉能力（检索、VQA、OCR、grounding）、端到端任务、以及效率（token 数、延迟）。做消融和显著性检验，报告置信区间；还要看失败案例，确认提升不是数据泄漏或评测偏差。

**要点**：
- 控制：数据、模型、超参、token 预算。
- 指标：检索、VQA、OCR、定位。
- 效率：token、延迟、显存。
- 消融：逐项加改进。
- 统计：多 seed、置信区间。
- 误差分析：失败样本。

**追问**：如果提升只在某个数据集上呢？—— 要看该数据集是否代表目标场景，补跨域/长尾评测；避免过拟合单一 benchmark。

**深入**：[10 多模态专题](10_多模态大模型_面试专题.md)

## Q236 图像 token 冗余过多如何解决？模型应该如何表示音频、视频、数字人这类多模态元素？（腾讯 / 语核科技 · 多模态）

> [!NOTE]
> **速记卡**
> - **锚点**：图像冗余靠池化、重采样、token 合并 → 音频离散 token → 视频抽帧加时序 → 数字人参数化
> - **15 秒**：图像冗余用池化降采样、Q-Former 重采样、动态分辨率、token 合并与剪枝。音频用频谱图 patch、Whisper 类编码器特征或 EnCodec 离散 token；视频用抽帧加时序位置编码加分段摘要；数字人用表情姿态参数、blendshape 或动作 token。
> - **易错**：token 不是越少越好；过度压缩丢细节，OCR、小物体、表情会受损，要按任务找平衡。

**速答**：图像 token 冗余用：池化/降采样、Q-Former/Perceiver 重采样、动态分辨率/AnyRes、token 合并/剪枝、只保留关键 patch。音频用频谱图 patch、Whisper 类编码器特征、或离散 audio token（EnCodec/SoundStream）；视频用抽帧 + 时序位置编码 + 分段摘要；数字人用表情/姿态参数、mesh/blendshape、或动作 token。

**要点**：
- 图像：重采样、动态切图、token 合并。
- 音频：频谱/编码器/离散 token。
- 视频：抽帧、时序建模、分段。
- 数字人：参数化表示、动作 token。
- 权衡：压缩率 vs 细节。
- 评测：任务指标 + token 成本。

**追问**：token 越少越好吗？—— 不是；过度压缩会丢细节（OCR、小物体、表情），要按任务找平衡。

**深入**：[10 多模态专题](10_多模态大模型_面试专题.md)

## Q237 图片是如何向量化的？图搜、图文混合检索的链路怎么设计？（多模态 · 检索）

> [!NOTE]
> **速记卡**
> - **锚点**：视觉编码器出向量 → 归一化入 ANN → 同空间文本查询 → 元数据 OCR 过滤 → 跨模态 rerank
> - **15 秒**：图片经 CLIP、SigLIP 这类视觉编码器得到向量，归一化后进 HNSW 或 IVF 索引；文本 query 用同一空间的对齐编码器编码，算相似度召回。混合检索是把图像向量、文本向量组合，再加元数据、OCR、标签过滤和跨模态 rerank。文档可同时存 caption、OCR 和视觉向量。
> - **易错**：图搜不准先查编码器领域匹配、图片预处理和过滤是否过严，别急着换索引。

**速答**：图片经视觉编码器（CLIP/SigLIP/DINOv2）得到向量，归一化后入 ANN 索引；文本 query 用同一空间的对齐编码器编码，算相似度召回。混合检索：图像向量 + 文本向量（图搜文/文搜图）+ 元数据/OCR/标签过滤 + rerank；多模态文档可同时存 caption、OCR、视觉向量。

**要点**：
- 编码：视觉 encoder + 对齐。
- 索引：HNSW/IVF，归一化。
- 查询：文搜图、图搜图、混合。
- 过滤：类目、时间、权限。
- 重排：cross-modal reranker。
- 评估：Recall@K、人工相关性。

**追问**：图搜不准怎么排查？—— 看编码器领域匹配、图片预处理、是否该用多向量/局部特征、以及标注/过滤是否过严。

**深入**：[06 RAG](06_RAG检索增强生成_面试专题.md)、[10 多模态](10_多模态大模型_面试专题.md)

## Q238 如果要把纯文本 RAG 扩展到支持图片和视频，你会怎么处理和设计？（字节 · 多模态 RAG）

> [!NOTE]
> **速记卡**
> - **锚点**：图片走 OCR caption 视觉向量 → 视频走 ASR 关键帧分段摘要 → 建时间戳索引 → 混合召回加 rerank → 生成带引用
> - **15 秒**：图片做 OCR、caption、视觉 embedding 和版面元数据，检索后把图片引用和描述一起给模型。视频做 ASR、OCR、关键帧和分段摘要，建时间戳索引，命中片段再取对应帧和字幕。生成时带时间戳和图片引用，评测覆盖跨模态召回和时序定位。
> - **易错**：长视频不能整段塞；按场景或语音段落切，先定位段再抽帧细看。

**速答**：图片：OCR + caption + 视觉 embedding + 版面/元数据，检索后把图片引用和描述一起给模型；视频：ASR + OCR + 关键帧 + 分段摘要，建时间戳索引，检索命中片段再取对应帧/字幕。生成时带时间戳/图片引用，支持多模态上下文；评测要覆盖跨模态召回和时序定位。

**要点**：
- 图片：OCR/caption/视觉向量。
- 视频：ASR、关键帧、分段、时间戳。
- 索引：多向量 + 元数据。
- 召回：文本/视觉混合 + rerank。
- 生成：引用图片/时间戳。
- 评测：跨模态召回、时序准确。

**追问**：视频太长怎么切？—— 按场景/语音段落切，保留时间戳和摘要；检索先定位段，再抽帧细看，避免整段塞入。

**深入**：[06 RAG](06_RAG检索增强生成_面试专题.md)、[10 多模态](10_多模态大模型_面试专题.md)

## Q239 视频内容识别与拆解 Agent：模型、工具和执行架构怎么选？核心流程如何划分？（语核科技 · 系统设计）

> [!NOTE]
> **速记卡**
> - **锚点**：抽帧 ASR OCR → 分段 → VLM 结构化理解 → 时间戳索引 → Agent 做查询规划与工具编排
> - **15 秒**：流程是接入后抽帧、ASR、OCR、视觉识别，按场景事件分段，结构化理解人物、动作、地点和时间线，再支持检索问答。模型用视觉编码器、VLM、ASR、OCR；重计算用 pipeline，Agent 只做查询规划和工具编排。关键是时间戳对齐和分段粒度。
> - **易错**：实时视频要流式抽帧和增量索引，重理解异步补全，不能卡在实时回路上。

**速答**：流程：接入 → 解码/抽帧 → ASR/OCR/视觉识别 → 场景/事件分段 → 结构化理解（人物、动作、地点、时间线）→ 检索/问答/生成。模型：视觉编码器 + VLM + ASR + OCR；工具：抽帧、切片、检索、字幕；架构用 pipeline 做重计算，Agent 做查询规划和工具编排。关键是时间戳对齐和分段粒度。

**要点**：
- 预处理：抽帧、音频、字幕。
- 理解：VLM + ASR + OCR。
- 分段：场景/事件/语音。
- 索引：时间戳 + 多模态向量。
- Agent：查询规划、工具调用。
- 评测：事件召回、时序准确、问答。

**追问**：实时视频怎么做？—— 流式抽帧/ASR + 增量索引 + 低延迟窗口；重理解可以异步补全。

**深入**：[10 多模态](10_多模态大模型_面试专题.md)

## Q240 原始 VLA 模型不做数据收集和微调时表现如何？微调需要多少数据？（字节 · 具身）

> [!NOTE]
> **速记卡**
> - **锚点**：零样本 → 语义泛化但动作不准 → 新本体新视角不稳 → 必然微调 → 数据质量大于数量
> - **15 秒**：原始 VLA 零样本能做些语义泛化，但在新机器人、新视角、新任务上通常不稳，动作精度和成功率有限，落地几乎都要收集数据微调。简单抓放几十到几百条演示可起步，复杂长程要上千条，遥操作演示的质量和覆盖比数量重要。
> - **易错**：别只用仿真；有 sim-to-real gap，常见做法是仿真预训练加少量真机微调。

**速答**：原始 VLA（如 RT-2/OpenVLA）零样本能做一些泛化，但在新机器人、新视角、新任务上通常不稳，动作精度和成功率有限；真实落地几乎都要数据收集 + 微调。数据量取决于任务复杂度：简单抓取/放置几十到几百条演示可起步，复杂长程任务要上千条；遥操作演示质量、覆盖度和多样性比单纯数量更重要。

**要点**：
- 零样本：语义泛化有，动作精度弱。
- 微调：适配本体、相机、任务。
- 数据：遥操作演示、成功/失败、增强。
- 规模：几十–几百（简单）到上千（复杂）。
- 质量：一致性、覆盖、标注。
- 评测：成功率、泛化、恢复。

**追问**：仿真数据能替代真机吗？—— 能补一部分，但有 sim-to-real gap；常用仿真预训练 + 少量真机微调。

**深入**：[10 多模态](10_多模态大模型_面试专题.md)

## Q241 具身场景里，低频的模型推理和高频的实时控制怎么同步？推理放本地还是云端？在线跑视觉、语言和控制模块会不会卡顿？（字节 · 具身）

> [!NOTE]
> **速记卡**
> - **锚点**：慢环路规划 → 快环路控制 → 技能接口衔接 → 本地边缘推理云端异步 → 轻量化与优先级调度
> - **15 秒**：用分层控制，慢环路是 VLM 或规划，频率低，输出子目标，快环路是运动控制，负责实时执行，中间用技能接口和状态反馈衔接。推理通常放本地边缘，低延迟、可断网；三模块同时跑会抢资源，要轻量化、优先级调度。
> - **易错**：安全回路必须本地；云端只做非实时规划，别把急停依赖在网络延迟上。

**速答**：用**分层控制**：慢环路（VLM/规划，1–5Hz）输出子目标/技能，快环路（运动控制/MPC，100–1000Hz）负责实时执行；中间用技能接口和状态反馈衔接。推理通常本地边缘（低延迟、安全、断网可用），重理解可上云异步；视觉/语言/控制同时跑会争资源，要做模型轻量化、流水线并行、优先级调度和降级。

**要点**：
- 分层：规划慢、控制快。
- 接口：子目标、技能、状态。
- 部署：边缘实时，云端重计算。
- 资源：GPU/CPU 隔离、优先级。
- 安全：急停、看门狗、降级。
- 指标：端到端延迟、控制频率、成功率。

**追问**：云端推理延迟高怎么办？—— 异步/预测/缓存，关键安全回路必须本地；云端只做非实时规划。

**深入**：[10 多模态](10_多模态大模型_面试专题.md)

## Q242 层次化 VLA 范式和直接训练一个通用视觉运动模型，你倾向哪种？为什么？（具身 · 开放题）

> [!NOTE]
> **速记卡**
> - **锚点**：倾向层次化 → 高层规划低层控制 → 可解释可复用数据省 → 端到端上限高但数据饥渴 → 实际混合
> - **15 秒**：我更倾向层次化，高层 VLM 做任务理解和规划，低层策略做运动控制，接口清晰、可解释、数据效率高，便于加安全约束。端到端模型理论上更统一，但数据饥渴、可解释性差、调试困难；实际常用端到端预训练加层次化微调。
> - **易错**：层次化接口别用自然语言长句；用位置、物体、动作原语这类技能子目标，才可执行可验证。

**速答**：更倾向**层次化**：高层 VLM 做任务理解/规划，低层策略做运动控制，接口清晰、可解释、数据效率高、便于安全约束和模块替换；端到端通用视觉运动模型理论上更统一，但数据需求大、可解释性差、调试困难。实际常用混合：端到端预训练 + 层次化微调/技能库。

**要点**：
- 层次化：可解释、可复用、易安全。
- 端到端：统一、上限高、数据饥渴。
- 数据：层次化对数据更友好。
- 安全：低层可加硬约束。
- 工程：模块替换、调试。
- 趋势：混合架构。

**追问**：层次化的接口怎么定？—— 用技能/子目标（位置、物体、动作原语）而不是自然语言长句，保证低层可执行、可验证。

**深入**：[10 多模态](10_多模态大模型_面试专题.md)

## Q243 视觉模型的推理时延、端到端延迟和 Token 生成速度怎么测？指标是固定的吗？（多模态 · 评测）

> [!NOTE]
> **速记卡**
> - **锚点**：分段测 → 预处理编码 prefill decode → TTFT TPOT 端到端 → 固定硬件分辨率看 P50/P99 → 指标随条件变
> - **15 秒**：分层测预处理、视觉编码、prefill 即 TTFT、token 生成即 TPOT、动作解码，端到端从输入到执行。在固定硬件、固定分辨率、warmup 后测 P50 和 P99。指标不是固定的，随分辨率、token 数、batch、量化和硬件变化，要报告测试条件。
> - **易错**：具身实时场景要看 P99；尾部延迟会导致控制抖动或安全事故，平均值会掩盖问题。

**速答**：分层测：预处理（解码/缩放）、视觉编码、LLM prefill/TTFT、token 生成（TPOT）、动作解码/控制；端到端从输入到执行。用固定硬件、固定输入分辨率、warmup 后测 P50/P99；指标不是固定的，随分辨率、token 数、batch、量化、硬件变化，要报告测试条件。

**要点**：
- 分段：预处理/编码/prefill/decode。
- 指标：TTFT、TPOT、端到端、FPS。
- 条件：硬件、分辨率、batch。
- 统计：P50/P99、warmup。
- 优化：量化、剪枝、缓存。
- 报告：可复现配置。

**追问**：为什么 P99 很重要？—— 具身/实时场景尾部延迟会导致控制抖动或安全事故，平均值会掩盖问题。

**深入**：[10 多模态](10_多模态大模型_面试专题.md)

## Q244 是否关注过用多模态模型加代码直接编排机器人任务的做法？（字节 · 具身）

> [!NOTE]
> **速记卡**
> - **锚点**：LLM/VLM 生成可执行代码 → 技能库 API → 类型前置校验 → 仿真 dry-run → 安全兜底
> - **15 秒**：思路是让 LLM 或 VLM 生成可执行的代码或技能调用，把感知、技能 API、约束写成程序让机器人执行；好处是可解释、可复用、可校验，坏处是代码可能错、API 理解偏差。工程上要有技能库、类型和前置条件校验、仿真 dry-run、急停和人工确认。
> - **易错**：不是取代端到端；结构化可解释的任务用代码编排，精细运动和非常规场景用学习策略，常混合。

**速答**：关注过。思路是让 LLM/VLM 生成**可执行代码/技能调用**（Code as Policies、SayCan 类），把感知结果、技能 API、约束写成程序，机器人执行；好处是可解释、可复用、可校验，坏处是代码可能错、API 理解偏差、需要沙箱和失败恢复。工程上要有技能库、类型/前置条件校验、仿真/ dry-run、安全兜底。

**要点**：
- 代码生成：API/技能调用。
- 技能库：语义清晰、可组合。
- 校验：类型、前置条件、边界。
- 沙箱/仿真：先验证再执行。
- 安全：急停、权限、人工确认。
- 评测：任务成功率、代码错误率。

**追问**：代码编排和端到端策略怎么选？—— 结构化、可解释任务用代码编排；精细运动/非结构化场景用学习策略；常混合。

**深入**：[10 多模态](10_多模态大模型_面试专题.md)

## Q245 时序大模型目前业界主流有哪些、各自什么特点？这个领域的预训练现状如何？（字节 · 时序）

> [!NOTE]
> **速记卡**
> - **锚点**：Chronos token 化 → TimesFM patch decoder → Moirai 多变量多频率 → 大规模自监督零样本 → 仍受漂移与长周期限制
> - **15 秒**：主流有 Chronos，把时序离散成 token 走 T5 式；TimesFM，Google 的 patch 加 decoder；Moirai，多变量任意频率；还有 TimeGPT 和 Lag-Llama。预训练在大规模多域时序上做自监督 next-token，支持零样本预测，但仍受分布漂移、多变量依赖、长周期限制，很多场景仍需微调或统计模型兜底。
> - **易错**：时序大模型不能完全替代传统模型；简单强周期用统计模型，最终要看回测。

**速答**：主流有 Chronos（把时序离散成 token，T5 式）、TimesFM（Google，decoder-only patch）、Moirai（多变量、任意频率）、TimeGPT（API 化）、Lag-Llama（开源基线）。预训练现状：在大规模多域时序语料上做自监督/next-token，支持零样本预测；但仍受分布漂移、多变量依赖、长周期和非平稳性限制，很多场景仍需领域微调/统计模型兜底。

**要点**：
- Chronos：token 化 + 语言模型式。
- TimesFM：patch + decoder。
- Moirai：多变量/多频率。
- 零样本：有潜力，非万能。
- 挑战：漂移、长周期、协变量。
- 评测：MASE、CRPS、回测。

**追问**：时序 LLM 能替代传统模型吗？—— 目前更多是互补；简单/强周期用统计模型，跨域零样本/多模态融合用时序大模型，最终看回测。

**深入**：[10 多模态](10_多模态大模型_面试专题.md)

## Q246 面向图文、视频、语音、评论等多模态内容，如何设计标签体系和采集策略？（小红书 · 内容理解）

> [!NOTE]
> **速记卡**
> - **锚点**：模态、语义、业务、关系四层 → 多模态信号采集、主动学习挑难例 → 一致性抽检
> - **15 秒**：标签体系分层：模态层是图文音视频，语义层是实体、场景、主题、情感、意图，业务层是类目、质量、风险，关系层是人物地点事件关联，并定义互斥、多选、粒度。采集靠多模态信号、标注规范、主动学习挑难例、合成增强，用 kappa 和抽检保质量。
> - **易错**：标签会越积越多；要建层级和同义词，定期合并下线低价值标签。

**速答**：标签体系分层：模态层（图/文/音/视频）、语义层（实体、场景、主题、情感、意图）、业务层（类目、质量、风险）、关系层（人物/地点/事件关联）；定义互斥/多选、粒度、示例。采集：多模态信号（视觉/ASR/OCR/文本/互动）、人工标注规范、主动学习挑难例、合成/增强、隐私与合规；用一致性指标和质量抽检保证标注质量。

**要点**：
- 分层：模态、语义、业务、关系。
- 规范：定义、粒度、示例、边界。
- 采集：多模态、互动、人工、合成。
- 主动学习：低置信/高价值样本。
- 质量：双人、kappa、抽检。
- 合规：授权、脱敏、留存。

**追问**：标签太多怎么治理？—— 建层级和同义词，定期合并/下线低价值标签；用检索和共现分析发现冗余。

**深入**：[10 多模态](10_多模态大模型_面试专题.md)
---

# 八、高频手撕算法题

手撕分两类：**大模型岗特色**（MHA、MoE、ReAct、上下文压缩）和**通用算法**（链表、树、DP、Top-K）。特色题近一年权重明显上升，应用岗尤其爱考。下面只给最小可运行版本，面试时先讲思路和复杂度，再写代码。

## Q247 多头注意力 MHA（可扩展 cross-attention）、用 Python 实现 MoE（大模型岗 · 特色手撕）

> [!NOTE]
> **速记卡**
> - **锚点**：投影拆头 → 缩放点积 → mask 后 softmax → 合并投影 → MoE 改 token 级 top-k 路由加权专家加负载均衡
> - **15 秒**：MHA 四步：投影拆头，缩放点积注意力，mask 后 softmax，再合并投影，cross-attention 只是 Q 来自解码端、K/V 来自编码端。MoE 是 token 级 top-k 路由，加权专家输出，再加负载均衡辅助损失。时间 O(n²d)，空间 O(n²)，缩放因子是根号下 head 维。
> - **易错**：head 维度重排最容易错；view 和 transpose 顺序、mask 广播、softmax 维度写完后最好和官方实现用 allclose 对拍。

**速答**：MHA 的完整实现见 **Q3**，MoE 的完整实现见 **Q27**，两段代码都可直接运行。这里只强调面试要点：MHA 四步（投影拆头 → 缩放点积 → mask/softmax → 合并投影），cross-attention 只是 Q 来自解码端、K/V 来自编码端；MoE 是 token 级 top-k 路由 + 加权专家输出 + 负载均衡辅助损失，注意 gate 用 softmax、专家循环要处理空命中。

**要点**：
- MHA 复杂度： $O(n^2 d)$ 时间、 $O(n^2)$ 分数矩阵。
- 缩放因子 $\sqrt{d_{head}}$，不是 $\sqrt{d_{model}}$。
- mask 用 `-inf`，softmax 前加。
- MoE 激活维度是 token，不是 batch。
- 负载均衡： $E\cdot\sum f_i p_i$。
- 生产实现用 scatter/gather + capacity factor。

**追问**：手写时最容易错哪？—— head 维重排（view/transpose 顺序）、mask 形状广播、softmax 维度；写完用 `torch.allclose` 和官方 `nn.MultiheadAttention` 对拍。

**深入**：[Q3](#q3-多头注意力mha用-pytorch-手撕要能扩展成-cross-attention字节高频手撕)、[Q27](#q27-moe混合专家原理如何做负载均衡moe-是-batch--token--还是什么维度的激活用-python-手撕一个-moe美团)

## Q248 脱离任何框架，手写一个 ReAct 模式的最小 Agent：工具注册、循环控制、终止条件、异常处理分别怎么实现（2026 下半年高频手撕 · 应用岗）

> [!NOTE]
> **速记卡**
> - **锚点**：工具注册表 → 模型输出 JSON → 解析执行追加观察 → 终止判 final 步数重复 → 异常捕获成 Observation
> - **15 秒**：核心是一个循环：模型每步输出 JSON，带上 thought、tool、args 或 final，宿主解析，查注册表，执行，把观察追加回消息，再进入下一轮。终止条件有输出 final、达到最大步数、重复调用签名超阈值、异常兜底。工具异常要捕获成观察回传，不能让程序崩。
> - **易错**：解析失败和未知工具都要处理；前者回传错误继续，后者直接拒绝执行，否则循环会空转。

**速答**：核心是一个循环：模型输出 JSON（`thought`/`tool`/`args` 或 `final`），宿主解析、查工具、执行、把观察追加回消息；终止条件包括 `final`、最大步数、重复调用检测、异常兜底。工具注册表负责名称→函数和描述，异常要捕获成观察而不是让程序崩。

```python
import json
from typing import Any, Callable

SYSTEM = (
    "你是一个 ReAct Agent。每步只输出一个 JSON：\n"
    '{"thought": "...", "tool": "工具名", "args": {...}}\n'
    '或 {"thought": "...", "final": "最终答案"}。\n'
    "只能用已注册工具；没有合适工具时直接给 final。"
)

class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, dict[str, Any]] = {}

    def register(self, name: str, description: str, func: Callable[..., Any]):
        self._tools[name] = {"description": description, "func": func}

    def specs(self) -> str:
        return "\n".join(f"- {n}: {t['description']}" for n, t in self._tools.items())

    def call(self, name: str, args: dict) -> str:
        if name not in self._tools:
            raise KeyError(f"未知工具 {name}，可用：{list(self._tools)}")
        return str(self._tools[name]["func"](**args))[:2000]

class ReactAgent:
    def __init__(self, llm: Callable[[list[dict], str], str],
                 registry: ToolRegistry, max_steps: int = 8):
        self.llm, self.registry, self.max_steps = llm, registry, max_steps

    def run(self, question: str) -> str:
        messages = [
            {"role": "system", "content": SYSTEM + "\n工具：\n" + self.registry.specs()},
            {"role": "user", "content": question},
        ]
        seen: dict[str, int] = {}
        for _ in range(self.max_steps):
            raw = self.llm(messages, self.registry.specs())
            try:
                step = json.loads(raw)
            except json.JSONDecodeError as e:
                messages.append({"role": "assistant", "content": raw})
                messages.append({"role": "user", "content": f"格式错误：{e}，请只输出 JSON。"})
                continue

            if "final" in step:
                return str(step["final"])

            tool = step.get("tool")
            args = step.get("args", {}) or {}
            signature = json.dumps([tool, args], sort_keys=True, ensure_ascii=False)
            seen[signature] = seen.get(signature, 0) + 1
            if seen[signature] >= 3:
                return f"检测到重复调用 {tool}，提前终止。"

            try:
                observation = self.registry.call(tool, args)
            except Exception as e:  # 工具异常不能打崩循环
                observation = f"ERROR {type(e).__name__}: {e}"

            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": f"Observation: {observation}"})
        return "达到最大步数，任务未完成。"

if __name__ == "__main__":
    reg = ToolRegistry()
    reg.register("add", "两个整数相加，参数 a、b", lambda a, b: int(a) + int(b))

    def fake_llm(messages, specs):
        # 第一次调用工具，第二次给答案；仅用于演示循环
        if not any("Observation" in m["content"] for m in messages):
            return '{"thought": "用加法", "tool": "add", "args": {"a": 2, "b": 3}}'
        return '{"thought": "得到结果", "final": "5"}'

    print(ReactAgent(fake_llm, reg).run("2+3 等于几？"))  # 5
```

**要点**：
- 解析失败：把错误回传，不崩。
- 未知工具：注册表校验，拒绝执行。
- 重复调用：签名计数，阈值终止。
- 异常：捕获成 Observation。
- 预算：最大步数 + token/时间。
- 终止：final、预算、重复、人工。

**追问**：真实 LLM 怎么接？—— 把 `llm(messages, specs)` 换成模型调用，工具 schema 用 JSON Schema；返回 `tool_call` 时可直接映射到 `tool/args`。

**深入**：[Q110](#q110-react-是什么工作流程优缺点循环如何防止无限调用--提前退出如何用状态机实现腾讯--京东--美团)、[C Q133](C_AI_Agent面试题与八股文.md)

## Q249 手写一个简易上下文压缩 / 滑动窗口摘要逻辑（给定消息列表和 token 上限，决定保留、摘要还是卸载） （2026 下半年高频手撕 · 应用岗）

> [!NOTE]
> **速记卡**
> - **锚点**：pin 关键约束 → recent 保留最近原文 → 预算不够移入 older → 滚动摘要 → 卸载留句柄可回查
> - **15 秒**：三段式：pin 住用户约束和目标永不丢，recent 保留最近 N 条原文，older 做滚动摘要。预算不够就从 recent 头部往 older 移，直到放得下，输出摘要加 pinned 加 recent。真实系统把 older 原文落盘，需要时用工具回读。
> - **易错**：预算按 token 不是条数；先移 recent 是因为最近原文对连贯性最关键，旧消息先摘要更划算。

**速答**：三段式：**pin**（用户约束/目标永不丢）→ **recent**（最近 N 条保留原文）→ **older**（滚动摘要）；预算不够时从 recent 头部往 older 移，直到放得下；摘要只覆盖 older，输出“摘要 + pinned + recent”。真实系统还要把 older 原文落盘，需要时用工具回读。

```python
def fit_context(messages, budget, count_tokens, summarize,
                keep_recent=6, pinned_ids=frozenset()):
    pinned = [m for m in messages if m.get("id") in pinned_ids]
    body = [m for m in messages if m.get("id") not in pinned_ids]

    recent = body[-keep_recent:] if keep_recent > 0 else []
    older = body[:-keep_recent] if keep_recent > 0 else body[:]

    # 预算不够就把 recent 最老的挪进 older
    while recent and count_tokens(pinned + recent) > budget:
        older.append(recent.pop(0))

    summary = summarize(older) if older else ""
    out = []
    if summary:
        out.append({"role": "system", "content": f"[历史摘要]\n{summary}"})
    out.extend(pinned)
    out.extend(recent)

    # 极端情况：仍超预算，就把非 system、非 pinned 的消息替换成占位符
    for i, msg in enumerate(out):
        if count_tokens(out) <= budget:
            break
        if msg.get("role") == "system" or msg.get("id") in pinned_ids:
            continue
        out[i] = {
            "role": msg.get("role", "user"),
            "content": f"[已卸载 message#{msg.get('id')}，可用 read_history 回查]",
        }
    return out

if __name__ == "__main__":
    msgs = [{"id": i, "role": "user" if i % 2 == 0 else "assistant",
             "content": f"第{i}条消息" * 10} for i in range(20)]
    msgs[2]["content"] = "目标：必须保留这条约束"
    count = lambda xs: sum(len(m["content"]) for m in xs)
    out = fit_context(msgs, budget=200, count_tokens=count,
                      summarize=lambda old: f"摘要了 {len(old)} 条旧消息",
                      keep_recent=4, pinned_ids={2})
    print(out[0]["content"])          # [历史摘要]...
    print(any(m.get("id") == 2 for m in out))  # True
    print(count(out) <= 200)          # True
```

**要点**：
- 预算按 token 不是条数。
- pin 的最小集合：目标、约束、关键事实。
- 摘要只覆盖 older，别重写 recent。
- 卸载要留句柄可回查。
- 压缩后做关键问题校验。

**追问**：为什么先移 recent 而不是先摘要？—— 保留最近原文对连贯性最重要；older 信息密度低，先摘要/卸载更划算。

**深入**：[Q158](#q158-除了压缩还有哪些规避上下文窗口限制的方案落盘摘要外部记忆大结果卸载大结果卸载在工程上怎么实现字节--蔚来)、[C Q134](C_AI_Agent面试题与八股文.md)

## Q250 反转链表 / 链表相加（双指针）/ 排序链表（通用算法手撕）

> [!NOTE]
> **速记卡**
> - **锚点**：反转三指针迭代 → 相加虚拟头加进位 → 排序归并找中点再合并 → O(n log n)
> - **15 秒**：反转用三指针迭代，保存 next 再翻转指向，最后返回 prev。两数相加用虚拟头节点，逐位求和加进位，用 divmod 拆进位和当前位，循环条件要带上进位。排序链表用归并，快慢指针找中点断开，递归两边再合并，时间 O(n log n)。
> - **易错**：空链表和单节点返回自身；相加最后 carry 为 1 要补位，排序递归栈空间 O(log n)。

**速答**：反转用三指针迭代；两数相加用虚拟头 + 进位；排序链表用归并（快慢指针找中点 + 合并），时间 $O(n\log n)$、空间 $O(\log n)$。

```python
class ListNode:
    def __init__(self, val=0, nxt=None):
        self.val, self.next = val, nxt

def build(vals):
    dummy = tail = ListNode()
    for v in vals:
        tail.next = ListNode(v)
        tail = tail.next
    return dummy.next

def to_list(head):
    out = []
    while head:
        out.append(head.val)
        head = head.next
    return out

def reverse_list(head):
    prev = None
    while head:
        nxt = head.next
        head.next = prev
        prev, head = head, nxt
    return prev

def add_two_numbers(l1, l2):
    dummy = tail = ListNode()
    carry = 0
    while l1 or l2 or carry:
        a = l1.val if l1 else 0
        b = l2.val if l2 else 0
        carry, digit = divmod(a + b + carry, 10)
        tail.next = ListNode(digit)
        tail = tail.next
        l1 = l1.next if l1 else None
        l2 = l2.next if l2 else None
    return dummy.next

def merge(a, b):
    dummy = tail = ListNode()
    while a and b:
        if a.val <= b.val:
            tail.next, a = a, a.next
        else:
            tail.next, b = b, b.next
        tail = tail.next
    tail.next = a or b
    return dummy.next

def sort_list(head):
    if not head or not head.next:
        return head
    slow, fast = head, head.next
    while fast and fast.next:
        slow, fast = slow.next, fast.next.next
    mid = slow.next
    slow.next = None
    return merge(sort_list(head), sort_list(mid))

if __name__ == "__main__":
    print(to_list(reverse_list(build([1, 2, 3]))))                        # [3,2,1]
    print(to_list(add_two_numbers(build([2, 4, 3]), build([5, 6, 4]))))    # [7,0,8]
    print(to_list(sort_list(build([4, 2, 1, 3]))))                        # [1,2,3,4]
```

**追问**：怎么做到 $O(1)$ 空间？—— 自底向上归并，按步长 1、2、4… 两两合并，省掉递归栈。

**深入**：[A 附录 B](A_Transformer_CNN_RNN_192真题分类解答.md)

## Q251 二叉树层序遍历、接雨水、无重复字符的最长子串（通用算法手撕）

> [!NOTE]
> **速记卡**
> - **锚点**：队列按层计数 → 接雨水双指针 lmax/rmax → 每次收一边的水 → 滑动窗口哈希记上次位置
> - **15 秒**：层序用队列，每层先记长度再弹出这一层。接雨水用双指针维护左右最大高度，每次移动较矮的那边并累加差值，时间 O(n)、空间 O(1)。最长无重复子串用滑动窗口加哈希记录上次位置，重复且在上次位置之后就跳 left。
> - **易错**：接雨水双指针是先移动较矮边再更新最大高度和水；子串里哈希位置早于 left 时不能跳。

**速答**：层序用队列按层计数；接雨水用双指针 + 左右最大高度， $O(n)$ 时间、 $O(1)$ 空间；最长无重复子串用滑动窗口 + 哈希记录上次位置。

```python
from collections import deque

class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val, self.left, self.right = val, left, right

def level_order(root):
    if not root:
        return []
    out, q = [], deque([root])
    while q:
        level = []
        for _ in range(len(q)):
            node = q.popleft()
            level.append(node.val)
            if node.left:
                q.append(node.left)
            if node.right:
                q.append(node.right)
        out.append(level)
    return out

def trap(height):
    l, r = 0, len(height) - 1
    left_max = right_max = water = 0
    while l < r:
        if height[l] < height[r]:
            left_max = max(left_max, height[l])
            water += left_max - height[l]
            l += 1
        else:
            right_max = max(right_max, height[r])
            water += right_max - height[r]
            r -= 1
    return water

def longest_unique(s):
    last, left, best = {}, 0, 0
    for i, ch in enumerate(s):
        if ch in last and last[ch] >= left:
            left = last[ch] + 1
        last[ch] = i
        best = max(best, i - left + 1)
    return best

if __name__ == "__main__":
    root = TreeNode(1, TreeNode(2), TreeNode(3, TreeNode(4)))
    print(level_order(root))                              # [[1],[2,3],[4]]
    print(trap([0, 1, 0, 2, 1, 0, 1, 3, 2, 1, 2, 1]))     # 6
    print(longest_unique("abcabcbb"))                     # 3
```

**追问**：接雨水还有别的解法吗？—— 单调栈（按行）或前缀最大值数组（ $O(n)$ 空间）；双指针最省空间、最好写。

**深入**：[A 手撕章节](A_Transformer_CNN_RNN_192真题分类解答.md)

## Q252 最大正方形（01 矩阵）、路径总和 III、x 的平方根（整数） （通用算法手撕）

> [!NOTE]
> **速记卡**
> - **锚点**：最大正方形 DP 取 min 加 1 → 路径和前缀计数 → 整数平方根二分
> - **15 秒**：最大正方形用 DP，dp 等于上、左、左上三者的最小值加 1，滚动一维数组配 prev 暂存左上，最后面积是边长平方。路径总和 III 用前缀和加 DFS，cnt 记当前路径前缀和出现次数，看 cur 减 target 的计数，回溯时撤销。整数平方根用二分找下取整。
> - **易错**：路径和要初始化 cnt[0] 为 1；sqrt 中 x 小于 2 直接返回 x，mid 乘 mid 注意用整数，别用浮点比较。

**速答**：最大正方形用 DP：`dp[i][j]=min(左上,上,左)+1`；路径总和 III 用前缀和 + DFS（`cnt[cur-target]`）；整数平方根用二分，返回下取整。

```python
def maximal_square(matrix):
    if not matrix:
        return 0
    m, n = len(matrix), len(matrix[0])
    dp = [0] * (n + 1)
    best = 0
    for i in range(1, m + 1):
        prev = 0
        for j in range(1, n + 1):
            tmp = dp[j]
            if matrix[i - 1][j - 1] == "1":
                dp[j] = min(dp[j], dp[j - 1], prev) + 1
                best = max(best, dp[j])
            else:
                dp[j] = 0
            prev = tmp
    return best * best

def path_sum(root, target):
    from collections import defaultdict
    cnt = defaultdict(int)
    cnt[0] = 1

    def dfs(node, cur):
        if not node:
            return 0
        cur += node.val
        res = cnt[cur - target]
        cnt[cur] += 1
        res += dfs(node.left, cur) + dfs(node.right, cur)
        cnt[cur] -= 1
        return res

    return dfs(root, 0)

def my_sqrt(x):
    if x < 2:
        return x
    lo, hi = 1, x // 2
    while lo <= hi:
        mid = (lo + hi) // 2
        if mid * mid <= x:
            lo = mid + 1
        else:
            hi = mid - 1
    return hi

if __name__ == "__main__":
    grid = [["1", "0", "1", "0", "0"],
            ["1", "0", "1", "1", "1"],
            ["1", "1", "1", "1", "1"],
            ["1", "0", "0", "1", "0"]]
    print(maximal_square(grid))          # 4
    print(my_sqrt(8), my_sqrt(9))        # 2 3
```

**追问**：路径总和 III 为什么用前缀和？—— 暴力枚举起点是 $O(n^2)$；前缀和把“路径和=target”转成“两个前缀和之差=target”， $O(n)$。

**深入**：[A 手撕章节](A_Transformer_CNN_RNN_192真题分类解答.md)

## Q253 Top-K（快速选择 vs 堆，复杂度 / 并行化 / 无序数组能否二分）、字符串解码 k[encoded]（通用算法手撕）

> [!NOTE]
> **速记卡**
> - **锚点**：小顶堆 O(n log k) 适合流式 → 快速选择均摊 O(n) 最坏 O(n²) 且改数组 → 并行分片局部 Top-K 归并 → 解码双栈
> - **15 秒**：Top-K 有两种主流，小顶堆 O(n log k)，适合流式，分片各取局部 Top-K 再归并并行；快速选择平均 O(n)、最坏 O(n²)，会改数组。无序数组不能直接二分，只有有界值可用计数。字符串解码用双栈，数字栈存重复次数，字符串栈存外层前缀。
> - **易错**：解码时遇到中括号要把当前数和串压栈再清零，遇到右括号合并，别忘了多位数字累乘 10。

**速答**：Top-K 两种主流：小顶堆 $O(n\log k)$、适合流式；快速选择平均 $O(n)$、最坏 $O(n^2)$、会改数组。字符串解码用双栈：数字栈存重复次数，字符串栈存外层前缀。

```python
import heapq
import random

def topk_heap(nums, k):
    return heapq.nlargest(min(k, len(nums)), nums) if k > 0 else []

def topk_quickselect(nums, k):
    if k <= 0:
        return []
    k = min(k, len(nums))
    a = nums[:]

    def partition(lo, hi):
        pivot = a[random.randint(lo, hi)]
        i, j = lo, hi
        while i <= j:
            while a[i] > pivot:
                i += 1
            while a[j] < pivot:
                j -= 1
            if i <= j:
                a[i], a[j] = a[j], a[i]
                i += 1
                j -= 1
        return i

    lo, hi = 0, len(a) - 1
    while True:
        p = partition(lo, hi)
        if p == k:
            break
        if p < k:
            lo = p
        else:
            hi = p - 1
    return a[:k]

def decode_string(s):
    num_stack, str_stack = [], []
    cur_num, cur_str = 0, ""
    for ch in s:
        if ch.isdigit():
            cur_num = cur_num * 10 + int(ch)
        elif ch == "[":
            num_stack.append(cur_num)
            str_stack.append(cur_str)
            cur_num, cur_str = 0, ""
        elif ch == "]":
            cur_str = str_stack.pop() + num_stack.pop() * cur_str
        else:
            cur_str += ch
    return cur_str

if __name__ == "__main__":
    data = [3, 1, 4, 1, 5, 9, 2, 6]
    print(sorted(topk_heap(data, 3)))          # [5,6,9]
    print(sorted(topk_quickselect(data, 3)))   # [5,6,9]
    print(decode_string("3[a2[c]]"))           # accaccacc
    print(decode_string("2[abc]3[cd]ef"))      # abcabccdcdcdef
```

**追问**：Top-K 怎么并行？—— 分片各取局部 Top-K 再归并（map-reduce）；数值范围有界时用计数/直方图；快速选择难并行，堆可以按分片并行。

**深入**：[A 附录 B](A_Transformer_CNN_RNN_192真题分类解答.md)

## Q254 正则匹配连续 N 位数字（通用算法手撕）

> [!NOTE]
> **速记卡**
> - **锚点**：至少 N 位用 \d{n,} → 恰好用 \d{n} → lookbehind 和 lookahead 卡边界 → 用 findall 提取
> - **15 秒**：至少 N 位用花括号 n 逗号，恰好 N 位用花括号 n，要避免匹配到更长数字的一部分，就在两侧加负向后行断言和负向前瞻，要求前后都不是数字。Python 里用 findall 直接取出所有匹配，验证整串用 fullmatch。
> - **易错**：别用 \b 卡边界，它在中文或字母旁行为不同，会误判；大文本还要防灾难性回溯。

**速答**：用正则：至少 N 位用 `\d{N,}`，恰好 N 位用 `\d{N}`；要避免匹配到更长数字的一部分，加数字边界 `(?<!\d)` 和 `(?!\d)`。Python 里 `re.findall` 直接取出所有匹配。

```python
import re

def find_at_least(s, n):
    # 连续至少 n 位数字，且两侧不能再接数字
    return re.findall(rf"(?<!\d)\d{{{n},}}(?!\d)", s)

def find_exact(s, n):
    return re.findall(rf"(?<!\d)\d{{{n}}}(?!\d)", s)

if __name__ == "__main__":
    text = "订单 123456，验证码 8888，年份 2026，编号 12"
    print(find_at_least(text, 4))   # ['123456', '8888', '2026']
    print(find_exact(text, 4))      # ['8888', '2026']
```

**要点**：
- `{n,}` 至少，`{n}` 恰好，`{n,m}` 区间。
- 数字边界用 lookbehind/lookahead，不用 `\b`（`\b` 在中文/字母旁行为不同）。
- 提取用 `findall`，验证用 `fullmatch`。
- 大文本注意回溯，避免灾难性正则。

**追问**：怎么匹配带千分位/小数的数字？—— `\d{1,3}(,\d{3})*(\.\d+)?`，但要结合业务定义，别过度匹配版本号/日期。

**深入**：[A 手撕章节](A_Transformer_CNN_RNN_192真题分类解答.md)
---

# 附录 A：公司标签速查与刷题路线

同一道题在不同公司的追问角度不同。下面按公司给出“优先刷”的题号，便于定向准备；括号里是该公司的典型偏好。

| 公司 | 优先题号 | 偏好 |
|---|---|---|
| 字节 | Q11、Q13–Q14、Q32、Q37–Q38、Q52、Q59–Q65、Q84、Q91–Q94、Q100、Q107、Q121–Q122、Q128–Q129、Q132–Q133、Q136、Q150、Q152–Q160、Q162、Q173–Q177、Q180–Q181、Q186–Q188、Q190–Q191、Q194–Q195、Q197、Q201–Q202、Q205、Q208、Q219、Q228–Q230、Q238、Q240–Q241、Q244–Q245 | 工程深度 + Agent 全栈 + 推理细节，爱追“你们项目具体怎么做” |
| 腾讯 | Q6、Q10、Q32、Q47、Q53、Q108、Q110、Q114、Q132、Q152、Q182、Q188、Q207、Q213、Q217、Q220–Q221、Q224、Q236 | 架构 + 工程治理，喜欢问边界和失败场景 |
| 阿里 / 通义 / 千问 | Q10、Q28–Q30、Q50–Q51、Q54、Q56–Q61、Q68、Q84、Q108–Q109、Q115、Q130–Q132、Q138–Q139、Q151、Q161、Q164、Q166、Q170、Q179、Q189、Q199–Q200、Q204 | 原理推导 + 系统设计，RL 细节问得深 |
| 美团 | Q8–Q9、Q22–Q23、Q27、Q44、Q47、Q49、Q51、Q54、Q83、Q87、Q109–Q110、Q123、Q133、Q148、Q167–Q168、Q183、Q220–Q223、Q233 | 业务落地 + 成本/延迟，爱问“为什么不用另一个” |
| 快手 | Q32、Q49、Q78–Q79、Q82、Q88、Q108、Q125–Q126、Q130、Q134、Q136、Q140–Q142、Q145–Q146、Q148、Q167、Q181、Q208–Q212、Q219 | Agent 工具/记忆 + 内容理解，重视实操 |
| 京东 / 京东科技 | Q73、Q80–Q82、Q94、Q130、Q132–Q133、Q148–Q149、Q151、Q169、Q182、Q209–Q210、Q217–Q219 | RAG + 混合检索 + Java 生态 |
| 小红书 | Q22–Q24、Q69、Q72、Q98–Q100、Q102、Q119–Q120、Q124、Q163、Q165、Q246 | Agent 上下文 + 内容理解，喜欢开放设计 |
| 蚂蚁 | Q89、Q108、Q174、Q193 | 安全/隐私/金融合规 |
| 百度 | Q214、Q216、Q233 | 应用工程 + 评测 |
| 滴滴 | Q220 | 质量检测 |
| 携程 | Q83、Q86、Q148 | Query 理解 + 术语 |
| 蔚来 | Q126、Q146、Q158、Q163、Q171–Q172、Q192、Q227、Q233 | Agent 运行时 + 车端工程 |
| Shopee | Q202、Q228 | 知识库 + 工程化 |
| 钉钉 | Q80、Q85、Q184 | 检索 + 注入防护 |
| B站 | Q135、Q185、Q199、Q215 | 系统设计 + 沙箱 |
| 抖音 | Q11、Q20、Q67、Q203 | 搜推 + 内容理解 |
| 腾讯广告 | Q178 | 多 Agent 流程 |
| 唯品会 | Q193、Q205 | 运维安全 |
| 拼多多 | Q19、Q21、Q225 | MoE/MMoE + 商业化 |
| 富途 | Q55 | RL 算法演进 |
| 爱奇艺 | Q9、Q25、Q33–Q34、Q221 | 多模态 + 训练/压缩 |
| 网易 | Q12–Q13、Q31、Q34–Q35、Q48、Q52、Q134 | 推理加速 + 微调 |
| 腾讯混元 | Q188、Q207 | 平台 + 排错 |
| 语核科技 | Q236、Q239 | 视频理解 |
| 小鹏 | Q96 | RAG 兜底 |
| 亚信 | Q102 | Agentic Search |

# 附录 B：手撕代码索引

| 题号 | 题目 | 核心考点 | 复杂度 |
|---|---|---|---|
| Q3 / Q247 | 多头注意力 MHA（可扩展 cross-attention） | 拆头、缩放点积、mask、合并 | $O(n^2 d)$ |
| Q27 / Q247 | Python MoE | token 级 top-k、加权专家、负载均衡 | 路由 $O(E)$ + 专家计算 |
| Q248 | 最小 ReAct Agent | 工具注册、JSON 解析、循环、终止、异常 | 每步一次模型调用 |
| Q249 | 上下文压缩 / 滑动窗口摘要 | pin、预算、摘要、卸载 | $O(n)$ + 摘要成本 |
| Q250 | 反转链表 / 两数相加 / 排序链表 | 指针、进位、归并 | $O(n)$ / $O(n\log n)$ |
| Q251 | 层序遍历 / 接雨水 / 最长无重复子串 | 队列、双指针、滑窗 | $O(n)$ |
| Q252 | 最大正方形 / 路径总和 III / 整数平方根 | DP、前缀和、二分 | $O(mn)$ / $O(n)$ / $O(\log x)$ |
| Q253 | Top-K / 字符串解码 | 堆、快速选择、双栈 | $O(n\log k)$ / 平均 $O(n)$ |
| Q254 | 正则连续 N 位数字 | 量词、数字边界 | $O(n)$ |

# 附录 C：60 秒答题模板

**1. 什么是 Agent**
> Agent 是以大模型为决策核心、能调用工具、根据观察多步迭代完成目标的系统。四个要素是目标、工具、循环、状态；和聊天机器人的区别是它能行动，和 Workflow 的区别是下一步由模型决定。

**2. Agent vs Workflow**
> 先看路径能否枚举。稳定的高频流程用 Workflow，成本低、可测试；开放、长尾、需要临场判断的节点用 Agent。生产通常是 Workflow 做骨架，Agent 只处理例外。

**3. Function Calling / MCP / Skill**
> Function Calling 是模型“怎么表达调用”，MCP 是工具“从哪来、怎么发现和授权”，Skill 是“这类任务怎么做”。三者是表达、连接、知识的关系，Skill 可以调用 MCP 工具。

**4. RAG vs 微调**
> 知识会变、要溯源、要权限隔离用 RAG；要改变风格、格式、领域行为用微调。RAG 管“答什么”，微调管“怎么答”，生产常组合。

**5. GRPO vs SFT**
> SFT 是模仿标准答案，学格式和分布；GRPO 用可验证奖励和组内相对优势做策略优化，能提升推理正确率。实际是 SFT 冷启动，再 GRPO 精调。

**6. 幻觉率**
> 幻觉率 = 无依据或错误的声明数 / 总声明数，按句子或 claim 切分。用 NLI/LLM judge 自动评，再抽样人工校准；降幻觉要在同一评测集、同一协议下前后对比。

# 附录 D：复习优先级

**必须能脱口而出**：Q1–Q5、Q7、Q13、Q17、Q19、Q27、Q32、Q36、Q41、Q49、Q52、Q56、Q73、Q75、Q84、Q108–Q110、Q121、Q130、Q132、Q148、Q153、Q181、Q186、Q214、Q219、Q233。

**要能画架构图**：Q114（组装链）、Q120（Plan + ReAct）、Q139（A2A 通信）、Q175（多 Agent 调研）、Q199（自动 PR）、Q202（企业知识库）、Q205（运维 Agent）、Q207（AI 平台）。

**要能手写**：Q3、Q27、Q248、Q249、Q250、Q253。

**加分项**：Q14（MLA）、Q20（Qwen3 混合推理）、Q37（KV 下沉 SSD）、Q55（DAPO）、Q60（KL 放置）、Q65（Agentic RL）、Q101（图谱 + 向量）、Q122（Harness / Hermes 辨析）、Q240–Q245（具身/时序）。

**高频 Top 30（按出现频次与区分度，排序主观）**：
Q1、Q2、Q3、Q5、Q7、Q13、Q17、Q19、Q27、Q32、Q36、Q49、Q52、Q56、Q73、Q75、Q84、Q108、Q109、Q110、Q121、Q130、Q132、Q148、Q153、Q181、Q186、Q214、Q219、Q233。

> 最后提醒：这份题单的价值不在“背完”，而在“每题都能带一个你项目里的数字或失败案例”。Agent、RAG、推理这三块，面试官几乎一定会追问“你实际怎么做的、踩过什么坑”。
