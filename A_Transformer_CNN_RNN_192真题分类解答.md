# A Transformer · CNN · RNN：192 道高频真题分类解答

> 把散落在面经里的 192 道基础题，按十个类别收拢：**训练基础与归一化 → Transformer 架构 → 自注意力与多头 → 位置编码 → BERT 与 GPT → 注意力变体与推理优化 → CNN 与 CV → RNN 与 LSTM → 词向量与分词 → 生成模型与多模态**。
> 与 [01 八股上](01_大模型八股面试题_上_基础与架构.md)、[02 八股下](02_大模型八股面试题_下_训练与微调.md) 的分工：01/02 是主干教材，本篇是**按题型组织的速查与追问手册** —— 每题控制在面试可复述的长度，难题补推导，手撕题给可运行代码。
> 题后括号里的公司名保留原始面经出处，用于判断题型热度，不代表官方题库；同一知识点在不同公司反复出现，本身就是重点信号。
>
> 使用建议：第一遍先看题干的「速记卡」自测，再看「结论 + 要点」核对；能在 60 秒内讲清楚就过；第二遍补「追问/陷阱」；面试前只看速记卡、加粗句和附录速查表。

> **速记卡**：每题开头附「锚点 → 15 秒口述 → 易错」；先自己说，再看原文。

## 目录

- 一、训练基础与归一化（Q1–Q27）
- 二、Transformer 架构（Q28–Q52）
- 三、自注意力与多头注意力（Q53–Q77）
- 四、位置编码（Q78–Q91）
- 五、BERT 与 GPT（Q92–Q108）
- 六、注意力变体与推理优化（Q109–Q128）
- 七、CNN 与计算机视觉（Q129–Q153）
- 八、RNN 与 LSTM（Q154–Q169）
- 九、词向量与分词（Q170–Q178）
- 十、生成模型与多模态（Q179–Q192）
- 附录 A：公式速查
- 附录 B：手撕代码索引
- 附录 C：60 秒答题模板

---

# 一、训练基础与归一化

## Q1：反向传播的过程和原理是什么？（华为 / 腾讯 / 小鹏）

> [!NOTE]
> - **锚点**：前向建图 → 缓存激活 → 逆序乘局部雅可比 → 分叉梯度求和
> - **15 秒**：反向传播是链式法则在计算图上的反向模式自动微分。前向建图缓存中间结果，反向按逆序，每层用上游梯度乘局部导数得输入梯度，同时算参数梯度，分叉处要求和。工程上做向量-雅可比积不建雅可比，约前向两倍开销。

答：**反向传播 = 链式法则在计算图上的反向模式自动微分。**

前向过程构建计算图，缓存每层的输入与中间结果；反向按拓扑逆序，每一层收到上游梯度 $`\partial L/\partial y`$，乘以本层的局部雅可比，得到 $`\partial L/\partial x`$，同时算出参数梯度 $`\partial L/\partial W`$。

```math
\frac{\partial L}{\partial x} = \left(\frac{\partial y}{\partial x}\right)^{\top}\frac{\partial L}{\partial y},
\qquad
\frac{\partial L}{\partial W} = \left(\frac{\partial y}{\partial W}\right)^{\top}\frac{\partial L}{\partial y}
```

工程上不显式构造雅可比，而是做**向量-雅可比积（VJP）**，一次矩阵乘即可。反向的计算量约为前向的 2 倍，显存主要花在缓存中间激活上（这也是梯度检查点存在的理由）。

要点：

- 梯度是「上游梯度 × 局部导数」沿路径累加；分叉处要做**梯度求和**。
- 残差连接把局部导数变成 $`1 + f'`$，门控把连乘变成加法，都是为了让梯度路径变短。
- 自动微分有两种模式：前向模式（适合输入维度小）和反向模式（适合输出维度小，深度学习用它）。

**追问：为什么反向传播不是「误差反传」这么简单？** 它本质是反向模式 AD，不依赖损失函数的具体形式；只要计算图可微，就能求任意标量对任意参数的梯度。

---

## Q2：梯度消失和梯度爆炸为什么发生，如何缓解？（快手 / 字节跳动 / 华为）

> [!NOTE]
> - **锚点**：雅可比连乘 → 因子小于一衰减 → 大于一爆炸 → 四层缓解
> - **15 秒**：梯度消失爆炸都源于深层反向梯度是雅可比连乘，奇异值普遍小于 1 就指数衰减，大于 1 就指数增长。缓解分四层：换 ReLU/GELU 激活，用残差和门控改结构，加 BN/LN 归一化，再配 Xavier/He 初始化、梯度裁剪和 warmup。

答：**深层网络的反向梯度是雅可比矩阵的连乘**：

```math
\frac{\partial L}{\partial h_1} = \prod_{i=2}^{n} J_i \cdot \frac{\partial L}{\partial h_n}
```

- 若各层雅可比的奇异值普遍小于 1，连乘指数衰减 → **梯度消失**；
- 若普遍大于 1，连乘指数增长 → **梯度爆炸**。

具体诱因：

| 类型 | 诱因 |
|---|---|
| 消失 | Sigmoid/Tanh 饱和（导数 ≤ 0.25 / 1）、深链连乘、初始化过小 |
| 爆炸 | 初始化过大、学习率过大、RNN 循环权重谱半径 > 1、Loss 尺度异常 |

缓解手段分四层：

1. **激活函数**：ReLU/GELU 正区间导数为 1。
2. **结构**：残差连接、门控（LSTM/GRU）、DenseNet。
3. **归一化**：BN/LN/RMSNorm 稳定每层输入分布。
4. **训练技巧**：Xavier/He 初始化、梯度裁剪（爆炸）、warmup、梯度检查点。

**追问：梯度消失和爆炸能同时存在吗？** 能。同一网络不同层可能一边消失一边爆炸；诊断看每层梯度范数随深度的曲线。

---

## Q3：如何缓解深度神经网络中的梯度消失？（快手 / 百度 / 阿里巴巴）

> [!NOTE]
> - **锚点**：先改结构 → 换激活 → 改初始化 → 裁剪只治爆炸
> - **15 秒**：按改结构、改优化、改初始化来答。结构上残差让梯度走加法不连乘，LSTM 门控加 LN/BN 稳定分布；激活换成 ReLU/GELU，用 Xavier/He 初始化稳住方差。梯度裁剪只解决爆炸，消失还得靠结构加归一化，残差配 Pre-Norm 是大模型标准答案。

答：按「改结构 > 改优化 > 改初始化」的顺序答。

**结构层（最根本）：**

- **残差连接**：$`y = x + f(x)`$，梯度多了一条恒等通路，$`\partial y/\partial x = 1 + f'`$。
- **门控结构**：LSTM 的 cell state 走加法路径，遗忘门接近 1 时梯度近似恒等。
- **归一化**：LN/BN 把每层输入拉回稳定分布，避免激活进入饱和区。

**激活层：**

- 用 ReLU/GELU/SiLU 替代 Sigmoid/Tanh；ReLU 正区间导数恒为 1。
- 注意 ReLU 的 dying neuron，可换 LeakyReLU/ELU/GELU。

**优化层：**

- 合理初始化：Xavier（tanh/sigmoid）、He（ReLU），保持前向方差与反向方差稳定。
- 梯度裁剪只解决爆炸；消失要靠结构和归一化。
- 残差 + Pre-Norm 是目前大模型的标准答案。

**一句话：** 「让梯度走加法而不是连乘。」

---

## Q4：Sigmoid 导致梯度消失怎么处理？（快手 / 字节跳动 / 滴滴）

> [!NOTE]
> - **锚点**：导数上限小 → 连乘趋零 → 换激活 → 残差归一化兜底
> - **15 秒**：Sigmoid 导数最大只有 0.25 且两端饱和，多层连乘很快趋零，输出还非零中心。处理上隐藏层换 ReLU/GELU/SiLU，Sigmoid 只留给门控、二分类和 mask；再配残差、BN/LN 和 Xavier 初始化，必要时减低层数。

答：先定位问题：$`\sigma'(x) = \sigma(x)(1-\sigma(x)) \le 0.25`$，且两端饱和；多层连乘 $`0.25^n`$ 迅速趋零。另外 Sigmoid 输出非零中心，会让下一层梯度出现 zigzag。

处理手段：

1. **换激活**：隐藏层用 ReLU/GELU/SiLU；Sigmoid 只保留在门控、二分类输出、注意力 mask 等需要 (0,1) 的地方。
2. **加残差**：给梯度提供恒等通路。
3. **加归一化**：BN/LN 让输入落在非饱和区。
4. **合理初始化**：Xavier 保持方差；偏置初始化为 0 或小正数。
5. **控制深度/宽度**：必要时减小层数，或用稠密连接。

**陷阱：** 不要答「把 Sigmoid 换成 Tanh」—— Tanh 同样饱和，只是零中心、梯度上限为 1，治标不治本。

---

## Q5：ReLU 为什么能缓解梯度消失？（字节跳动 / 快手 / 滴滴）

> [!NOTE]
> - **锚点**：正区导数恒一 → 不饱和 → 负区零致稀疏 → 仍需初始化兜底
> - **15 秒**：ReLU 缓解消失靠三点：正区间导数恒为 1，连乘不再指数衰减；正半轴无上界不饱和；负半轴输出 0 带来稀疏激活，梯度路径更短。代价是 dying ReLU 和输出非零中心，可换 LeakyReLU 缓解，零点取次梯度。

答：三个原因：

1. **正区间导数恒为 1**：$`\text{ReLU}'(x)=1\ (x>0)`$，连乘不再指数衰减。
2. **不饱和**：正半轴没有上界，不会像 Sigmoid 那样两端压平。
3. **稀疏激活**：负半轴输出 0，只有部分神经元参与，梯度路径更短、计算更省。

**代价（必须主动说）：**

- **Dying ReLU**：输入长期为负 → 梯度恒 0 → 神经元永久死亡；可用 LeakyReLU/PReLU/ELU 缓解。
- 输出非零中心，但比 Sigmoid 轻。
- 不可导点 $`x=0`$ 工程上取次梯度 0 即可。

**追问：ReLU 能完全解决梯度消失吗？** 不能。它只保证单层不衰减；极深的网络仍会因权重尺度不当而衰减，所以还需要初始化、归一化和残差。

---

## Q6：常用的激活函数有哪些？各自的特点和选择？（快手 / 字节跳动 / 百度）

> [!NOTE]
> - **锚点**：饱和型 → 分段线型 → 平滑型 → 门控型
> - **15 秒**：常见激活分四类：Sigmoid、Tanh 会饱和但能做概率；ReLU 及 LeakyReLU 不饱和、便宜，是 CNN 默认；GELU、SiLU 平滑，用于 Transformer；GLU 门控表达强但参数多。选型 CNN 用 ReLU 起步，Transformer 用 GELU 或 SwiGLU，输出层按任务配线性、Sigmoid、Softmax。

答：

| 激活 | 公式/形状 | 优点 | 缺点 | 典型用途 |
|---|---|---|---|---|
| Sigmoid | $`1/(1+e^{-x})`$ | 输出 (0,1)，可解释为概率 | 饱和、非零中心、exp 贵 | 二分类输出、门控 |
| Tanh | $`(e^x-e^{-x})/(e^x+e^{-x})`$ | 零中心，输出 (-1,1) | 仍饱和 | RNN 隐藏层（历史） |
| ReLU | $`\max(0,x)`$ | 不饱和、便宜、稀疏 | dying ReLU、非零中心 | CNN/MLP 默认 |
| LeakyReLU | $`\max(\alpha x, x)`$ | 负半轴有梯度 | 多一个超参 | 防 dying |
| PReLU | $`\max(a x, x)`$，a 可学 | 自适应 | 增加参数、易过拟合小数据 | 视觉 |
| ELU | 负半轴 $`\alpha(e^x-1)`$ | 负值、近零中心、更平滑 | exp 计算 | 视觉 |
| GELU | $`x\Phi(x)`$ | 平滑、概率解释 | 计算稍贵 | BERT/GPT-2 |
| SiLU/Swish | $`x\sigma(\beta x)`$ | 平滑、非单调 | 计算稍贵 | Llama/现代 LLM |
| GLU 系 | $`(xW_1)\odot\sigma(xW_2)`$ | 门控、表达强 | 参数多 50% | SwiGLU/GeGLU |

**选择原则：**

- CNN/传统 MLP：ReLU 起步，死亡严重换 LeakyReLU/GELU。
- Transformer：GELU（BERT/GPT-2）或 SwiGLU（Llama 系）。
- RNN：Tanh（隐藏）+ Sigmoid（门控）。
- 输出层：回归用线性，二分类 Sigmoid，多分类 Softmax。

---

## Q7：Sigmoid 和 ReLU 的区别，各自适用什么场景？（字节跳动 / 快手 / 华为）

> [!NOTE]
> - **锚点**：前有界饱和 → 后无界不饱和 → 概率门控选前者 → 深层隐层选后者
> - **15 秒**：两者都是激活，最大差异在饱和和值域。Sigmoid 输出在零到一之间、两端饱和、梯度有上限；ReLU 取输入正部，正区间不饱和、稀疏又便宜，但都没零中心。所以 Sigmoid 用要概率和门控之处，ReLU 用深层网络的隐藏层。

答：

| 维度 | Sigmoid | ReLU |
|---|---|---|
| 值域 | (0,1) | [0,+∞) |
| 饱和 | 两端饱和，梯度 ≤0.25 | 正区间不饱和 |
| 零中心 | 否 | 否（负半轴截断） |
| 稀疏性 | 无 | 有 |
| 计算 | 含 exp | 一次比较 |
| 梯度消失 | 严重 | 正区间不消失 |

**适用场景：**

- Sigmoid：需要概率/门控的位置 —— 二分类输出、LSTM/GRU 的门、注意力 mask、多标签分类的每个头。
- ReLU：深层网络的隐藏层，尤其是 CNN 和 MLP。

**追问：为什么 Transformer 的 FFN 不用 Sigmoid？** 一是饱和导致梯度消失；二是 exp 计算贵；三是 FFN 需要强非线性与稀疏性，ReLU/GELU/SwiGLU 更合适（见 Q9）。

---

## Q8：ReLU 的定义和优缺点是什么？LeakyReLU 和它有什么区别？（快手 / 科大讯飞）

> [!NOTE]
> - **锚点**：取正部 → 梯度为一即稀疏又便宜 → 负区致神经元死亡 → 负区留小斜率
> - **15 秒**：ReLU 就是取 max(0,x)。优点是正区间梯度为 1、计算快、稀疏、收敛快；缺点是 dying ReLU、非零中心、无上界。LeakyReLU 改为负半轴保留一个小斜率，斜率常取 0.01，梯度不会断，缓解神经元死亡，代价是多一个超参。

答：$`\text{ReLU}(x)=\max(0,x)`$。

**优点：** 正区间梯度为 1，缓解消失；计算极快；稀疏激活；收敛快。

**缺点：** dying ReLU（负输入永久失活）；输出非零中心；不可导点；无上界可能导致激活爆炸（需归一化）。

**LeakyReLU：** $`\max(\alpha x, x)`$，$`\alpha`$ 通常 0.01。负半轴保留一个小斜率，梯度不会完全断掉，缓解神经元死亡；代价是多一个超参，且负半轴信息可能引入噪声。

**变体：** PReLU 让 $`\alpha`$ 可学习；ELU 用指数负半轴，更平滑、近零中心；GELU 用高斯 CDF 加权，平滑且非单调。

---

## Q9：Transformer 里用的是什么激活函数？为什么不用 Sigmoid？（字节跳动 / 京东 / 美团）

> [!NOTE]
> - **锚点**：初始用线性整流 → 演进到平滑门控 → 弃用饱和型 → 因饱和且算贵
> - **15 秒**：原始 Transformer 的 FFN 用 ReLU，后来演进到 BERT、GPT-2 的 GELU 和 Llama 的 SwiGLU，中间维通常 4d。不用 Sigmoid 是因为两端饱和易消失、非零中心、exp 计算贵，且 FFN 要强非线性和稀疏，所以要渐进加平滑加门控，最后弃用 Sigmoid。

答：**原始 Transformer 的 FFN 用 ReLU；BERT/GPT-2 用 GELU；Llama 系用 SwiGLU。**

FFN 结构：

```math
\text{FFN}(x) = W_2\,\sigma(W_1 x + b_1) + b_2
```

其中中间维度通常是 $`4d`$（SwiGLU 约 $`\frac{8}{3}d`$）。

不用 Sigmoid 的原因：

1. **饱和**：Sigmoid 两端梯度趋零，深层堆叠会消失。
2. **非零中心**：输出恒正，下一层梯度方向受限。
3. **计算贵**：exp 比 ReLU 贵，FFN 是参数与计算大头。
4. **表达需求**：FFN 需要强非线性 + 稀疏/门控，ReLU/GELU/SwiGLU 更合适。

**追问：为什么 BERT 用 GELU 而不是 ReLU？** GELU 平滑、在 0 附近有非单调性，实验上在 NLP 预训练中略优；代价是计算更贵。

---

## Q10：SwiGLU 的原理是什么，比 ReLU 好在哪？（京东）

> [!NOTE]
> - **锚点**：一路平滑激活 → 另一路做门 → 逐元素相乘 → 三矩阵对齐参数
> - **15 秒**：SwiGLU 属于 GLU 家族，一条支路做 Swish 激活，另一条支路当门，逐元素相乘控制信息流，再乘输出矩阵。它靠乘法交互动态选特征，比单支路 ReLU 表达强，还平滑、非单调。代价是三个权重矩阵，为对齐参数，隐藏维从 4d 降到 8/3 d。

答：

```math
\text{SwiGLU}(x) = \big(\text{Swish}(xW_1)\big) \odot (xW_3),\qquad
\text{Swish}(z)=z\,\sigma(z)
```

再乘输出矩阵 $`W_2`$。它属于 GLU（门控线性单元）家族：一条支路做激活，另一条支路做**门**，逐元素相乘控制信息流。

**比 ReLU 好的地方：**

1. **门控**：乘法交互让网络能动态选择特征，表达能力强于单支路 ReLU。
2. **平滑**：Swish 处处可导，梯度更稳。
3. **非单调**：负区间有小幅负值，保留更多信息。
4. **实证**：同等参数量下 PPL 更好，Llama/PaLM 等采用。

**代价：** 三个权重矩阵（$`W_1,W_2,W_3`$），比 ReLU FFN 多 50% 参数；为保持总参数不变，隐藏维从 $`4d`$ 降到 $`\frac{8}{3}d`$。

**追问：为什么是 8/3？** 原 FFN 参数量 $`2 \times 4d^2 = 8d^2`$；SwiGLU 三矩阵为 $`3 \times h d`$，令 $`3hd = 8d^2`$ 得 $`h = \frac{8}{3}d`$。

---

## Q11：softmax 为什么能做分类？公式是什么？（字节跳动 / 拼多多）

> [!NOTE]
> - **锚点**：指数映射 → 概率单纯形 → 保序且放大差异 → 减最大值防溢出
> - **15 秒**：softmax 对每个 logit 取指数再除以总和，把任意实数映射到非负、和为 1 的概率单纯形，正好给分类所需的各类别相对置信度。用指数是因为保序、放大差异，又保持可微，梯度还和交叉熵自然匹配。工程上先减最大值防溢出。

答：

```math
\text{softmax}(z_i) = \frac{e^{z_i}}{\sum_j e^{z_j}}
```

它把任意实数 logits 映射到**概率单纯形**：非负、和为 1、可微。分类需要的是「各类别相对置信度」，softmax 提供了这个归一化。

为什么是指数：

- 保序：$`z_i > z_j \Rightarrow p_i > p_j`$；
- 放大差异：指数让大 logit 更突出，接近 argmax 但保持可微；
- 与最大熵/指数族、交叉熵的梯度形式自然匹配（Q12）。

工程细节：计算时减去 $`\max z`$ 防溢出：

```math
\text{softmax}(z_i) = \frac{e^{z_i - m}}{\sum_j e^{z_j - m}},\quad m=\max_j z_j
```

**追问：softmax 和 sigmoid 的关系？** 二分类时 softmax 退化为 sigmoid；多标签（可同时为真）用每类独立 sigmoid，不用 softmax。

---

## Q12：softmax 和交叉熵具体怎么算？softmax 求导怎么推？（小红书 / 科大讯飞 / 平安）

> [!NOTE]
> - **锚点**：归一成概率 → 取负对数损失 → 对输入求导 → 梯度即预测减标签
> - **15 秒**：softmax 把 logit 归一成概率，交叉熵就是负的标签对应 log 概率，one-hot 时等于负 log p。对 logit 求导就得到 p 减 y，即预测减标签。推导是先对 log softmax 求导得指示函数减 p，再代入，形式极简、数值稳，没有饱和因子。

答：

**前向：** $`p_i = e^{z_i}/\sum_j e^{z_j}`$，交叉熵损失（one-hot 标签 $`y`$）：

```math
L = -\sum_i y_i \log p_i = -\log p_{y^\ast}
```

**求导（关键结论）：**

```math
\frac{\partial L}{\partial z_i} = p_i - y_i
```

推导：先对 $`\log p_k`$ 求导，

```math
\frac{\partial \log p_k}{\partial z_i}
= \frac{\partial}{\partial z_i}\left(z_k - \log\sum_j e^{z_j}\right)
= \mathbb{1}[i=k] - p_i
```

再代入 $`L=-\log p_{y^\ast}`$：

```math
\frac{\partial L}{\partial z_i} = -\left(\mathbb{1}[i=y^\ast] - p_i\right) = p_i - y_i
```

**为什么这个结论重要：** 梯度就是「预测减标签」，形式极简、数值稳定，不会出现 $`p(1-p)`$ 的饱和因子；这也是 softmax + CE 成为分类标配的原因。

**追问：数值不稳定怎么处理？** log-sum-exp 技巧：$`\log\sum e^{z_j} = m + \log\sum e^{z_j-m}`$；框架的 `cross_entropy` 已内置。

---

## Q13：Dropout 的原理和作用是什么？（快手 / 滴滴 / 腾讯）

> [!NOTE]
> - **锚点**：训练随机置零 → 保留项缩放保期望 → 打散共适应 → 隐式集成正则
> - **15 秒**：Dropout 训练时按概率 p 随机把神经元输出置零，保留的按 1/q 缩放保持期望不变，这就是 inverted dropout。作用有三：防神经元互相依赖的共适应，等于隐式集成指数多个子网络，还给激活加了乘性噪声提鲁棒。代价是降速、增方差。

答：训练时以概率 $`p`$ 随机把神经元输出置零，保留概率 $`q=1-p`$；被保留的单元按 $`1/q`$ 缩放（inverted dropout），使期望不变。

作用：

1. **正则化**：防止神经元之间相互依赖（co-adaptation），迫使网络学习冗余表示。
2. **集成解释**：每次前向相当于采样一个子网络，推理近似对指数多个子网络做平均。
3. **噪声注入**：给激活加乘性噪声，提升鲁棒性。

**注意：** Dropout 降低训练速度、增加方差；大模型预训练常把 dropout 设为 0（数据量足够大时正则化收益小），微调时再开小值。

---

## Q14：Dropout 在训练和测试阶段有什么区别，预测时要做什么处理？（字节跳动 / 拼多多 / 美团）

> [!NOTE]
> - **锚点**：训练置零并缩放 → 测试恒等直通 → 靠训练期缩放对齐
> - **15 秒**：训练时按概率 p 置零、保留项乘 1/(1-p)，测试时直接前向、不丢弃不缩放。因为 inverted dropout 已在训练时做了缩放，测试的期望和训练一致，等于恒等映射。老写法是训练不缩放、测试整体乘保留率，现在框架默认前者。

答：

| 阶段 | 行为 |
|---|---|
| 训练 | 按概率 $`p`$ 置零，保留的乘 $`1/(1-p)`$（inverted） |
| 测试 | 不丢弃、不缩放，直接前向 |

**为什么测试不缩放：** inverted dropout 在训练时已经做了缩放，保证 $`\mathbb{E}[\text{output}]`$ 与测试一致，所以测试阶段是恒等映射。

**历史写法：** 原始 dropout 训练不缩放，测试时整体乘 $`(1-p)`$；现在框架默认 inverted，测试无需处理。

**常见错误：** 测试时仍随机置零 → 输出随机、指标崩；或忘记 `model.eval()` 导致 BN 的 running stats 也被更新。

---

## Q15：Dropout 为什么能防止过拟合？

> [!NOTE]
> - **锚点**：打破共适应 → 隐式集成 → 乘性噪声正则 → 大数据收益递减
> - **15 秒**：Dropout 防过拟合有三种互补解释：神经元不能依赖固定伙伴，打破共适应、减少组合记忆；每次前向是随机子网络，等于训练并平均指数多个共享权重模型；乘性噪声等于数据增强，降低对特定输入敏感。数据量大时收益会递减。

答：三种互补解释：

1. **打破共适应**：神经元不能依赖某个固定伙伴，必须学独立有用的特征，减少「组合记忆」。
2. **隐式集成**：每次前向是一个随机子网络，训练了指数多个共享权重的子模型；推理是它们的几何平均近似。
3. **噪声正则**：乘性伯努利噪声等价于对激活做数据增强，降低对特定输入的敏感度。

**边界：** 数据量很大时收益递减；与 BN 同用时要注意方差偏移（dropout 改变方差，BN 统计会漂移），常见做法是把 dropout 放在 BN 之后或降低比例。

---

## Q16：MHA 里的 dropout 和 MLP 里的 dropout 有什么区别？（科大讯飞 / 腾讯）

> [!NOTE]
> - **锚点**：注意力打权重 → 结构稀疏断路由 → 前馈打激活 → 特征稀疏关通道
> - **15 秒**：两者典型值都是 0.1，但作用对象不同。注意力 dropout 加在不归一化的权重上，随机切断词间信息流，是结构稀疏，影响路由；MLP 的 dropout 加在中间激活上，关闭某些特征通道，是特征稀疏，影响表示。另有残差和嵌入 dropout。

答：位置和作用对象不同：

| 位置 | 作用对象 | 典型值 | 影响 |
|---|---|---|---|
| Attention dropout | softmax 后的注意力权重 | 0.1 | 随机切断 token 间的信息流 |
| Residual dropout | 子层输出（attn/FFN 输出投影后） | 0.1 | 正则化残差分支 |
| MLP/FFN dropout | 中间激活（激活函数后） | 0.1 | 正则化特征变换 |
| Embedding dropout | token/position embedding | 0.1 | 输入扰动 |

区别的本质：**attention dropout 是「结构稀疏」**（某些 token 对不被关注），**MLP dropout 是「特征稀疏」**（某些通道被关闭）。前者影响路由，后者影响表示。

**追问：为什么大模型常把 attention dropout 关掉？** 预训练数据足够大时正则收益小，且 dropout 会拖慢收敛；很多 LLM（Llama 等）默认 dropout=0。

---

## Q17：Batch Normalization 的原理和实现是什么？训练和推理有什么差异？（美团 / 字节跳动 / 阿里巴巴）

> [!NOTE]
> - **锚点**：按批求均值方差 → 归一化后加仿射 → 训练更新滑动统计 → 推理用固定统计
> - **15 秒**：BN 对 mini-batch 按通道算均值和方差归一化，再用可学的伽马、贝塔仿射回原分布。训练用当前批统计、同时滑动平均更新统计；推理直接用保存的统计，输出确定、不依赖批，这是最大差异。

答：对一个 mini-batch，按通道（或特征维）计算均值方差并归一化，再学习仿射变换：

```math
\mu_B = \frac{1}{m}\sum_{i=1}^{m} x_i,\quad
\sigma_B^2 = \frac{1}{m}\sum_{i=1}^{m}(x_i-\mu_B)^2
```

```math
\hat{x}_i = \frac{x_i-\mu_B}{\sqrt{\sigma_B^2+\epsilon}},\qquad
y_i = \gamma \hat{x}_i + \beta
```

**训练：** 用当前 batch 统计量归一化，同时用滑动平均更新 `running_mean/running_var`：

```math
\text{running} \leftarrow (1-\alpha)\,\text{running} + \alpha\,\text{batch}
```

**推理：** 不再看当前 batch，直接用保存的 running 统计量，保证输出确定。

**差异总结：**

| 项 | 训练 | 推理 |
|---|---|---|
| 均值方差 | 当前 batch | running stats |
| 是否更新统计 | 是 | 否 |
| batch size 依赖 | 强 | 无 |
| 结果确定性 | 受 batch 组成影响 | 确定 |

**踩坑：** 忘记 `model.eval()` 会让推理结果随 batch 波动；小 batch 时 BN 统计噪声大。

---

## Q18：BatchNorm 在训练和预测时的参数有什么不同？

> [!NOTE]
> - **锚点**：仿射参数可学 → 训练更新推理冻结 → 滑动统计是缓冲 → 训练更新推理只读
> - **15 秒**：BN 有四种状态。伽马和贝塔是可学习参数，训练靠梯度更新、推理冻结；滑动均值和方差是缓冲，训练滑动平均更新、推理只读。推理只用滑动统计归一化，不碰当前批，保证单样本可复现。

答：BN 有四组状态，性质不同：

| 名称 | 类型 | 训练 | 推理 |
|---|---|---|---|
| $`\gamma`$ | 可学习参数 | 梯度更新 | 固定 |
| $`\beta`$ | 可学习参数 | 梯度更新 | 固定 |
| `running_mean` | buffer | 滑动更新 | 只读 |
| `running_var` | buffer | 滑动更新 | 只读 |

**细节：** PyTorch 用**无偏方差**（除以 $`m-1`$）更新 running_var，而当前 batch 归一化用**有偏方差**（除以 $`m`$）；这是实现细节，面试可加分。

**追问：为什么推理不能继续用 batch 统计？** 推理 batch 可能为 1、组成不稳定，且输出必须与 batch 无关；用 running stats 才满足「单样本可复现」。

---

## Q19：Layer Normalization 的作用是什么？它和 BatchNorm 有什么区别？（字节跳动 / 美团 / 快手）

> [!NOTE]
> - **锚点**：单样本跨特征归一 → 不依赖批 → 变长照样用 → 训练推理一致
> - **15 秒**：LN 对单个样本的所有特征维求均值方差做归一化，再加仿射。和 BN 的核心差异是统计范围：BN 跨样本同通道，强依赖批、长度变化难处理、训练推理统计不同；LN 只用单样本特征维，不依赖批，训练推理完全一致，所以是 Transformer 和 RNN 的默认。

答：LN 对**单个样本的所有特征维**归一化：

```math
\mu = \frac{1}{d}\sum_{j=1}^{d} x_j,\quad
\sigma^2 = \frac{1}{d}\sum_{j=1}^{d}(x_j-\mu)^2,\quad
y_j = \gamma_j\frac{x_j-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta_j
```

**与 BN 的区别：**

| 维度 | BatchNorm | LayerNorm |
|---|---|---|
| 统计范围 | 跨样本、同通道 | 单样本、跨特征 |
| batch 依赖 | 强 | 无 |
| 序列长度变化 | 难处理 | 天然支持 |
| 训练/推理 | 统计量不同 | 完全一致 |
| 适用 | CNN、大 batch | Transformer、RNN、小 batch |

**作用：** 稳定激活分布、加速收敛、允许更大学习率；LN 还消除了 batch 组成带来的波动，是 Transformer 的默认选择。

---

## Q20：什么场景用 BatchNorm，什么场景用 LayerNorm？（字节跳动 / 高德）

> [!NOTE]
> - **锚点**：大批图像用批归一 → 变长小批用层归一 → 视觉大模型也转层归一
> - **15 秒**：都做激活归一化、稳分布，差别在 BN 要跨样本统计而 LN 只统计单样本。BN 适合大批的 CNN 图像任务，批通常大于等于 16；LN 适合 Transformer、RNN、序列长度可变、批可能为 1 或分布式小批。选型看能否稳定拿到大批。

答：

**用 BN：**

- CNN 图像任务，batch 较大（≥16），空间维度共享统计；
- 推理吞吐高、batch 稳定；
- 需要 BN 的正则效果。

**用 LN：**

- Transformer / NLP，序列长度可变、batch 可能为 1；
- RNN 逐步计算，无法跨时间做 batch 统计；
- 小 batch、分布式训练中每卡 batch 很小；
- 需要训练/推理行为完全一致。

**经验：** 视觉大模型也在转向 LN/GroupNorm（如 ViT 用 LN）；检测/分割中 batch 小时常用 GroupNorm 替代 BN。

---

## Q21：为什么 Transformer 通常使用 LayerNorm 而不是 BatchNorm？（美团 / 网易 / 小红书）

> [!NOTE]
> - **锚点**：变长致统计失效 → 推理批为一 → 训练推理需一致 → 沿特征维统计更合理
> - **15 秒**：Transformer 用 LN 有四个硬理由：序列长度可变，填充和跨样本统计没意义；自回归解码批可能为 1，BN 统计退化；LN 训练推理一致、不会漂移；每个词是向量，沿特征维归一化语义更自然。BN 在 CV 有效是因为空间统计可跨样本共享，词没这对应关系。

答：四个硬理由：

1. **序列长度可变 + padding**：BN 会把 padding 的 0 算进统计量，且不同样本长度不同，跨样本统计没有意义。
2. **自回归推理 batch=1**：解码时逐 token 生成，batch 可能为 1，BN 的 batch 统计退化、running stats 与训练分布不一致。
3. **训练/推理一致性**：LN 不依赖 batch，行为完全一致；BN 在长尾分布或 batch 变化时会漂移。
4. **特征维统计更合理**：Transformer 的每个 token 是一个向量，沿特征维归一化对应「这个 token 的表示尺度」，语义上更自然。

**补充：** BN 在 CV 有效是因为同一通道的空间统计在样本间可共享；Transformer 的 token 没有这种「跨样本同位置」的对应关系。

---

## Q22：LayerNorm 和 BatchNorm 在训练时的梯度计算有什么本质区别？（阿里巴巴）

> [!NOTE]
> - **锚点**：批统计跨样本 → 梯度含批平均项 → 层统计样本独立 → 可小批无同步
> - **15 秒**：本质区别是 BN 梯度跨样本耦合，LN 梯度样本独立。BN 用了整个批的均值和方差，单个样本梯度里含来自所有样本的两项批平均，会被同批影响；LN 每样本独立归一化，梯度只在本样本传播。工程上 BN 分布式要同步统计。

答：**BN 的梯度跨样本耦合，LN 的梯度样本独立。**

BN 的归一化用到了整个 batch 的均值方差，因此 $`\partial L/\partial x_i`$ 里包含来自**所有样本**的项：

```math
\frac{\partial L}{\partial x_i}
= \frac{\gamma}{\sqrt{\sigma_B^2+\epsilon}}
\left(
\frac{\partial L}{\partial \hat{x}_i}
- \frac{1}{m}\sum_j \frac{\partial L}{\partial \hat{x}_j}
- \frac{\hat{x}_i}{m}\sum_j \frac{\partial L}{\partial \hat{x}_j}\hat{x}_j
\right)
```

后两项是 batch 平均项 —— 一个样本的梯度会被同 batch 其他样本影响。

LN 对每个样本独立归一化，梯度只在本样本的特征维内传播，没有跨样本项；因此可以用更小的 batch、分布式切分不影响结果。

**工程含义：** BN 对 batch 组成敏感、分布式需同步统计（SyncBN）；LN 无同步开销，天然适合模型并行/流水并行。

---

## Q23：数据预处理阶段的归一化能不能替代 BatchNorm？为什么？

> [!NOTE]
> - **锚点**：预处理固定输入 → 批归一逐层动态 → 对抗层间偏移 → 附带来正则
> - **15 秒**：不能替代。两者层级不同：预处理在输入前用全数据集固定统计量，是让输入尺度一致；BN 在每个激活层后用当前批动态统计，还有可学的伽马、贝塔。BN 解决的是层间内部协变量偏移，预处理管不到，还带来正则效果。

答：**不能。** 两者作用层级不同：

| | 预处理归一化 | BatchNorm |
|---|---|---|
| 位置 | 网络输入前 | 每层激活后 |
| 统计量 | 全数据集固定 | 每 batch 动态 |
| 参数 | 无 | 可学习 γ/β |
| 作用 | 让输入尺度一致 | 稳定每层分布、允许大学习率 |

BN 解决的是**内部协变量偏移**（internal covariate shift）：前面层参数更新会改变后面层输入的分布，预处理管不到。BN 还在 batch 统计中引入噪声，有正则效果。

**追问：那 BN 是不是因为解决 ICS 才有效？** 后续研究（如 Santurkar et al. 2018）认为 BN 的主要收益来自**平滑损失 landscape**，而非严格消除 ICS；面试时两种说法都可以，但要知道这个争议。

---

## Q24：RMSNorm 和 LayerNorm 有什么不同？它如何做算子融合？（商汤 / 百度）

> [!NOTE]
> - **锚点**：去掉减均值 → 只算均方根 → 去偏置只乘缩放 → 单次规约易融合
> - **15 秒**：RMSNorm 比 LN 少了减均值，只用均方根归一化再乘缩放，无偏置。好处是只依赖平方和、计算更少，效果与 LN 相当，Llama 系在用。算子融合上一次读取输入、在寄存器完成平方和到归一乘缩放，还能和残差、后续矩阵乘合并，比 LN 少一次全局规约。

答：RMSNorm 去掉均值中心化，只用均方根归一化：

```math
\text{RMS}(x) = \sqrt{\frac{1}{d}\sum_{j=1}^{d} x_j^2 + \epsilon},\qquad
y_j = \gamma_j \frac{x_j}{\text{RMS}(x)}
```

与 LN 的区别：

- 不减均值、不加偏置 $`\beta`$；
- 只依赖平方和，计算更少；
- 实践中效果与 LN 相当，Llama 系采用。

**算子融合：**

1. **单 kernel**：一次读取 x，算平方和 → 归一化 → 乘 γ，全部在 SRAM/寄存器完成，避免中间张量落 HBM。
2. **与残差/线性融合**：Pre-Norm 下 `x + Attn(RMSNorm(x))`，可把 RMSNorm 的读取与后续 GEMM 的输入加载合并；Triton/FlashAttention 生态里常见。
3. **减少同步**：LN 需要先算均值再算方差（两遍），RMSNorm 只需平方和（一遍），融合后省一次全局规约。

**追问：为什么去掉均值也行？** 后续线性层的偏置可以吸收整体平移；实验表明中心化对 Transformer 收益很小，省下的计算更值。

---

## Q25：Pre-Norm 和 Post-Norm 的设计差异是什么？对训练稳定性有什么影响？（腾讯）

> [!NOTE]
> - **锚点**：归一位置 → 残差主干 → 梯度通路 → 深层稳定性
> - **15 秒**：Pre-Norm 把 Norm 放子层入口，残差是恒等主干，梯度能直通底层，所以深层好训；Post-Norm 放在相加之后，精度上限高但容易不稳，要 warmup。现在大模型基本都用前置 Norm。

答：

```text
Post-Norm（原始 Transformer）:
    x = LN(x + Sublayer(x))

Pre-Norm（GPT-2 之后主流）:
    x = x + Sublayer(LN(x))
```

| 维度 | Post-Norm | Pre-Norm |
|---|---|---|
| 归一化位置 | 残差相加之后 | 子层输入之前 |
| 残差路径 | 被 LN 打断 | 纯恒等，梯度直通 |
| 训练稳定性 | 差，需 warmup | 好，对学习率不敏感 |
| 最终性能 | 调好后可能略优 | 稳定但深层表达略弱 |
| 使用 | 原始 Transformer、BERT | GPT-2/3、Llama、多数 LLM |

**原因：** Pre-Norm 的残差是恒等路径，梯度可以从输出直接流到输入；Post-Norm 每层都过 LN，深层的梯度要穿过多个归一化，容易不稳。

**折中方案：** DeepNorm（Post-Norm + 残差缩放）、Sandwich-Norm（子层前后都加 LN）、LayerScale。

---

## Q26：残差连接的目的是什么？为什么要有残差连接？（字节跳动 / 京东 / 小红书）

> [!NOTE]
> - **锚点**：解决退化 → 新增层学增量 → 恒等路保梯度 → 可看成浅路集成
> - **15 秒**：残差核心是解决退化：普通网络加深训练误差反升，残差让新增层只学增量，最差学成恒等。它给出梯度高速公路，求导是 1 加分支导数，恒等项保证不连乘消失；还可看成指数多浅路径集成，拟合靠近零的残差也更好优化。

答：

1. **解决退化问题**：深层网络不是「越深越好」，plain 网络加深后训练误差反而上升；残差让新增层学习「增量」$`f(x)`$，最差也能学成恒等。
2. **提供梯度高速公路**：

```math
\frac{\partial (x+f(x))}{\partial x} = 1 + f'(x)
```

恒等项保证梯度至少为 1，不会因连乘消失。

3. **集成解释**：残差网络可看作指数多个浅路径的集成，浅路径梯度强、深路径表达强。
4. **优化更容易**：目标函数从「拟合 H(x)」变成「拟合 H(x)−x」，后者通常更接近零、更好优化。

**注意：** 残差主要解决**退化**与梯度路径问题；它不能单独解决所有消失（极深时 $`f'`$ 仍可能很小），需配合归一化。

---

## Q27：传统的残差机制有什么问题？业界有哪些新的改进方案？（蚂蚁集团）

> [!NOTE]
> - **锚点**：残差流方差累积 → 深层表示坍塌 → 权重恒为一 → 可学缩放与新连接
> - **15 秒**：传统残差有三个问题：残差流每层累加导致方差随深度增长；深层分支贡献变小、表示趋向坍塌；恒等权重固定为一不一定最优。改进有 ReZero 学自适应缩放、LayerScale 给分支乘小初始缩放、DeepNorm 配合后置归一化稳千层。

答：传统 $`y=x+f(x)`$ 的问题：

1. **方差累积**：Pre-Norm 下残差流每层都在加新分量，深层激活方差随深度增长，需 LN/RMSNorm 控制。
2. **表示坍塌**：深层残差分支贡献相对变小，有效深度不足；也有研究观察到 token 表示趋同（over-smoothing）。
3. **恒等权重固定为 1**：不一定最优，不同层应有权重。

改进方案：

| 方案 | 做法 | 目的 |
|---|---|---|
| ReZero | $`y=x+\alpha f(x)`$，$`\alpha`$ 初始 0 可学 | 让网络自适应残差强度 |
| LayerScale | 残差分支乘可学习对角缩放，初始很小 | 稳定深层训练（ViT 常用） |
| DeepNorm | Post-Norm + 残差按 $`\alpha`$ 缩放 + 初始化调整 | 千层 Transformer 稳定 |
| Stochastic Depth | 训练时随机跳过整层 | 正则 + 缩短梯度路径 |
| Hyper-Connections | 学习多条残差流的混合权重 | 动态路由不同深度的表示 |
| 残差流归一化 | 对残差流本身做归一化 | 控制方差增长 |

**答题策略：** 先说问题（方差/坍塌/固定权重），再说 2–3 个代表方案，最后点出「没有银弹，主流仍是 Pre-Norm + RMSNorm」。

---


# 二、Transformer 架构

## Q28：Transformer 的结构是什么？（百度 / 字节跳动 / 拼多多）

> [!NOTE]
> - **锚点**：编码层注意力加前馈 → 解码层补因果与交叉注意力 → 残差归一化 → 位置编码
> - **15 秒**：Transformer 是编码解码堆叠，各由 N 个相同层组成。编码层是自注意力加残差归一化、再前馈加残差归一化；解码层多一个带因果掩码的自注意力，再加一个用解码器作查询、编码器作键值的交叉注意力。还有位置编码和输出 Softmax。

答：Transformer 是 **Encoder-Decoder** 堆叠结构，每部分由 $`N`$ 个相同层组成。

```text
Encoder Layer:
  x → Multi-Head Self-Attention → Add & Norm
    → Feed-Forward Network     → Add & Norm

Decoder Layer:
  y → Masked Multi-Head Self-Attention → Add & Norm
    → Cross-Attention(Q from decoder, K/V from encoder) → Add & Norm
    → Feed-Forward Network → Add & Norm
```

核心组件：

1. **Multi-Head Self-Attention**：建模任意两个位置的关系。
2. **Position-wise FFN**：逐位置的两层 MLP（$`d \to 4d \to d`$）。
3. **残差 + LayerNorm**：稳定深层训练。
4. **Positional Encoding**：注入顺序信息。
5. **Embedding + Softmax 输出层**：词表映射。

**一句话：** 「Attention 负责混信息，FFN 负责加工每个 token，残差和 LN 保证能堆深。」

---

## Q29：讲一下 Transformer 的整体流程。（美团 / 阿里巴巴 / 华为）

> [!NOTE]
> - **锚点**：源句编码出上下文 → 右移解码防偷看 → 交叉对齐源句 → 训练并行推理串行
> - **15 秒**：以翻译为例，源句先嵌入加位置编码，过编码器自注意力聚全句得上下文；解码用右移序列，先掩码自注意力防偷看，再交叉注意力到上下文，过前馈预测下一词。关键是训练靠教师强制并行、推理逐词串行靠缓存。

答：以机器翻译为例，源句「我爱 NLP」，目标「I love NLP」：

**编码阶段：**

1. 源 token → embedding + 位置编码；
2. 过 $`N`$ 层 Encoder：自注意力让每个 token 聚合全句信息，FFN 逐位置变换；
3. 输出每个源位置的上下文表示 $`H`$。

**解码阶段（训练时并行）：**

1. 目标 token（右移一位）+ 位置编码；
2. Masked Self-Attention：每个位置只能看自己和左边（防偷看答案）；
3. Cross-Attention：用解码器当前位置作 Query，去 $`H`$ 里取 K/V，对齐源句；
4. FFN → 线性层 → Softmax，预测下一个 token；
5. 所有位置一次并行算出，和标签算交叉熵。

**推理阶段（自回归）：**

1. 从 `<bos>` 开始，每步只输入已生成序列；
2. 用 KV Cache 缓存历史 K/V，避免重复计算；
3. 取最后一个位置的输出 → softmax → 采样/贪心 → 拼回输入；
4. 直到 `<eos>` 或长度上限。

**关键区别：** 训练用 teacher forcing 并行；推理必须逐 token 串行。

---

## Q30：Transformer 由哪些核心模块组成？（京东 / 小红书）

> [!NOTE]
> - **锚点**：嵌入加位置 → 多头注意力 → 前馈网络 → 残差归一化 → 输出层与掩码
> - **15 秒**：Transformer 核心模块有：嵌入把词变向量、位置编码注顺序、多头注意力建全局依赖、FFN 做逐位置非线性、残差加 LayerNorm 稳训练，外围是输出线性加 Softmax 和各类掩码。灵魂是自注意力，但 FFN 承载约三分之二的参数。

答：五个模块 + 两个外围：

| 模块 | 作用 | 关键点 |
|---|---|---|
| Embedding | token → 向量 | 与输出层常共享权重 |
| Positional Encoding | 注入位置 | 正弦/可学习/RoPE |
| Multi-Head Attention | 全局依赖建模 | Q/K/V、缩放点积、多头 |
| Feed-Forward Network | 逐位置非线性变换 | 4d 中间维、ReLU/GELU/SwiGLU |
| Residual + LayerNorm | 稳定训练 | Pre/Post-Norm |
| Linear + Softmax | 输出词表分布 | 参数 $`d \times V`$ |
| Mask | 控制可见性 | padding mask、causal mask |

**追问：哪个模块是「Transformer 的灵魂」？** 自注意力 —— 它把序列建模从「逐步递归」变成「两两交互」，是并行化和长依赖的根源；但 FFN 承载了大部分参数（约 2/3）。

---

## Q31：Transformer 的核心机制是什么？能不能用一个具体例子把所有概念串一遍？（华为 / 字节跳动 / 蚂蚁集团）

> [!NOTE]
> - **锚点**：嵌入加位置 → 投影出查询键值 → 点积缩放后归一 → 加权求和得新表示
> - **15 秒**：用「她」举例：先嵌入加位置，投影出查询、键、值，查询和每个键点积再除根号维度打分，softmax 变权重，比如对「小红」权重最高，加权求和后「她」就混入小红语义，实现指代消解。多头、前馈、残差和堆叠层层抽象。

答：用「小明 把 苹果 给 了 小红，因为 她 饿 了」这句，看「她」的表示怎么算出来。

1. **Embedding**：每个 token 变成 $`d`$ 维向量。
2. **位置编码**：加上位置信息，让「她」知道自己排第 8。
3. **Q/K/V**：对「她」的向量乘 $`W_Q`$ 得 query，对每个 token 乘 $`W_K/W_V`$ 得 key/value。
4. **打分**：$`q_{\text{她}} \cdot k_j / \sqrt{d_k}`$，与「小红」「苹果」「小明」分别算相似度。
5. **Softmax**：把分数变成权重，比如「小红」0.7、「苹果」0.1、其余 0.2。
6. **加权求和**：$`\sum_j \alpha_j v_j`$，「她」的表示因此混入了「小红」的语义 —— **指代消解**。
7. **多头**：另一组头可能关注「饿」与「她」的因果关系，多组结果拼接。
8. **FFN**：对「她」的新表示做非线性加工。
9. **残差 + LN**：保留原始信息、稳定数值。
10. **堆叠 N 层**：低层学局部/语法，高层学语义/指代。
11. **输出**：分类头或下一个 token 分布。

**这个例子能串起：** embedding、位置编码、QKV、缩放、softmax、多头、FFN、残差、LN、层级抽象。

---

## Q32：Transformer 的 Encoder 详细结构是怎样的？（字节跳动 / 小红书 / 阿里巴巴）

> [!NOTE]
> - **锚点**：双向自注意力 → 残差加归一化 → 前馈升维激活降维 → 再残差归一化
> - **15 秒**：单个编码层输入序列，先过多头自注意力，每个位置能看到全部位置只加填充掩码，然后 dropout、残差相加、层归一化；再进前馈，先线性升到四倍维、激活、再降回，又 dropout、残差、归一化。堆 N 层，原始六层、BERT-base 十二层。

答：单个 Encoder 层：

```text
输入 x (n × d)
  ├─ Multi-Head Self-Attention(x, x, x)
  ├─ Dropout
  ├─ Add: x + attn_out
  ├─ LayerNorm
  ├─ FFN: Linear(d→4d) → ReLU/GELU → Linear(4d→d)
  ├─ Dropout
  ├─ Add: + ffn_out
  └─ LayerNorm
```

**要点：**

- **双向注意力**：每个位置可以看到所有位置（只加 padding mask）。
- **每个子层后都有残差 + LN**（原始为 Post-Norm）。
- **FFN 逐位置独立**，不跨 token 交互。
- 堆 $`N=6`$ 层（原始论文），BERT-base 为 12 层。

**追问：Encoder 的输出是什么？** 每个源位置的上下文向量 $`H \in \mathbb{R}^{n \times d}`$，供 Decoder 做 cross-attention。

---

## Q33：Transformer 的 Decoder 结构是怎样的，详细过程是什么？（美团 / 小米 / 快手）

> [!NOTE]
> - **锚点**：掩码自注意力看前文 → 交叉注意力取编码器 → 前馈变换 → 每层残差归一化
> - **15 秒**：解码单层三子层：先带因果掩码的自注意力，每位置只看自己和左边；再交叉注意力，查询来自解码器、键值来自编码器输出；最后前馈，每层都残差归一化。训练整句并行、推理逐步生成，交叉注意力的键值只算一次可缓存。

答：单个 Decoder 层有三个子层：

1. **Masked Self-Attention**：Q/K/V 都来自解码器自身；加因果 mask，位置 $`t`$ 只能看 $`\le t`$，防止训练时偷看未来 token。
2. **Cross-Attention**：Q 来自上一步输出，K/V 来自 Encoder 输出 $`H`$；让解码器在生成每个词时「对齐」源句。
3. **FFN**：逐位置变换。

每个子层都是 `Add & Norm`。

**训练：** 目标序列右移一位输入，整句并行，mask 保证因果性，输出与标签算 CE。

**推理：** 从 `<bos>` 开始，每步输入已生成前缀；Masked Self-Attention 可用 KV Cache；Cross-Attention 的 K/V 只需算一次（编码器输出不变），可缓存。

**常见追问：** 「Decoder 的 self-attention 和 cross-attention 谁先？」—— 先 masked self-attn，再 cross-attn，最后 FFN。

---

## Q34：Encoder 和 Decoder 在结构上有哪些不同？（百度 / 腾讯 / 科大讯飞）

> [!NOTE]
> - **锚点**：双向对因果 → 两子层对三子层 → 多交叉注意力查源 → 训练并行推理串行
> - **15 秒**：两者都是注意力加前馈加残差归一化的堆叠，参数量同量级。差异在注意力：编码器双向两子层；解码器多交叉注意力变三子层，自注意力带因果掩码只看左边。解码器训练并行推理串行，交叉注意力约多四份隐藏维平方。

答：

| 维度 | Encoder | Decoder |
|---|---|---|
| 自注意力 | 双向（无因果 mask） | 单向（因果 mask） |
| 子层数 | 2（self-attn + FFN） | 3（masked self-attn + cross-attn + FFN） |
| 额外输入 | 无 | Encoder 输出（K/V） |
| 并行性 | 全序列并行 | 训练并行、推理串行 |
| 输出用途 | 上下文表示 | 下一个 token 分布 |

**共同点：** 都是「注意力 + FFN + 残差 + LN」的堆叠，参数量同量级（Decoder 多一个 cross-attn，约多 $`4d^2`$）。

**追问：为什么 Decoder 要多一层 cross-attention？** 因为生成时需要动态查询源句的不同部分；self-attention 只能看已生成的目标侧，无法直接访问源侧信息。

---

## Q35：Encoder 和 Decoder 之间是怎么交互的，两边的多头注意力有什么区别？（字节跳动 / 小红书）

> [!NOTE]
> - **锚点**：仅靠交叉注意力交互 → 查询来自解码器 → 键值来自编码器 → 矩阵为目标乘源
> - **15 秒**：编解码器交互只发生在交叉注意力，公式同自注意力，差别在来源：查询来自解码器，键值来自编码器输出，所以注意力矩阵是目标长度乘源长度。工程上编码器只跑一次，交叉注意力的键值可缓存，这是解码效率关键。

答：交互只发生在 **Cross-Attention**：

```math
\text{CrossAttn}(Q,K,V) = \text{softmax}\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V
```

- $`Q = Y W_Q`$：来自 Decoder 当前层；
- $`K = H W_K,\ V = H W_V`$：来自 Encoder 最终输出；
- 因此注意力矩阵形状是 $`n_{\text{tgt}} \times n_{\text{src}}`$，每一行是「目标位置对源位置的关注分布」。

**与 self-attention 的区别：**

| | Self-Attention | Cross-Attention |
|---|---|---|
| Q 来源 | 同一序列 | 解码器 |
| K/V 来源 | 同一序列 | 编码器输出 |
| 形状 | n×n | n_tgt×n_src |
| Mask | padding（+因果） | padding（源侧） |
| 作用 | 序列内建模 | 跨序列对齐 |

**工程点：** 推理时 Encoder 只跑一次，cross-attn 的 K/V 可缓存；这是 Encoder-Decoder 模型解码效率的关键。

---

## Q36：Encoder-only、Decoder-only、Encoder-Decoder 三种架构有什么区别？（科大讯飞 / 百度 / 淘天）

> [!NOTE]
> - **锚点**：仅编码器双向做理解 → 仅解码器因果做生成 → 编码解码做序列到序列 → 大模型选仅解码
> - **15 秒**：三者差别在注意力和预训练目标。仅编码器如 BERT 双向加掩码建模，擅长理解；仅解码器如 GPT、Llama 因果做下一词预测，擅长生成；编码解码如 T5 适合翻译摘要。现在大模型几乎都用仅解码器，因为目标统一、支持流式和键值缓存。

答：

| 架构 | 代表 | 注意力 | 预训练目标 | 擅长 |
|---|---|---|---|---|
| Encoder-only | BERT、RoBERTa | 双向 | MLM | 理解、分类、抽取、检索 |
| Decoder-only | GPT、Llama、Qwen | 因果 | 下一 token 预测 | 生成、对话、通用 LLM |
| Encoder-Decoder | T5、BART、原始 Transformer | 编码双向 + 解码因果 | span corruption / 去噪 | 翻译、摘要、序列到序列 |

**为什么现在 LLM 几乎都是 Decoder-only：**

1. 训练目标统一（next-token），任何文本都能当监督信号；
2. 推理时天然支持流式生成与 KV Cache；
3. Scaling 规律更简单，工程栈成熟；
4. 通过 prompting 就能做理解任务，不必单独训 encoder。

**Encoder-Decoder 仍占优的场景：** 输入输出都很长且结构不同（翻译、语音识别、摘要），编码一次、解码多次更经济。

---

## Q37：Transformer 中 mask 的作用是什么？因果 Mask 加在什么位置？（百度 / 美团）

> [!NOTE]
> - **锚点**：控制可见性 → 填充掩码屏蔽补齐 → 因果掩码屏蔽未来 → 都加在归一化之前
> - **15 秒**：掩码用来控制注意力可见性。填充掩码把补齐位置打负无穷；因果掩码防止看未来，加在点积缩放之后、softmax 之前，给上三角加负无穷，softmax 后未来权重就是零。另有任务掩码只在损失层用。

答：Mask 用来**控制注意力可见性**，分两类：

| 类型 | 目的 | 位置 |
|---|---|---|
| Padding mask | 忽略补齐的 `<pad>` | softmax 前，把 pad 位置的 logits 置 $`-\infty`$ |
| Causal mask | 防止看到未来 token | Decoder self-attention 的 softmax 前 |
| 任务 mask | 如 MLM 只算被遮位置的 loss | 损失函数层 |

**因果 mask 的位置：** 在 $`QK^\top/\sqrt{d_k}`$ 之后、softmax 之前，加上上三角为 $`-\infty`$ 的矩阵：

```math
\text{mask}_{ij} = \begin{cases} 0 & j \le i \\ -\infty & j > i \end{cases}
```

softmax 后未来位置权重为 0。

**实现细节：** 用 `-1e9` 或 `torch.finfo(dtype).min` 而非 `-inf`，避免 NaN；布尔 mask 中 `True` 常表示「屏蔽」。

**追问：mask 加在 softmax 后行不行？** 不行或很别扭 —— softmax 后再置零会破坏归一化（行和不为 1），必须重归一化；标准做法是 softmax 前加性 mask。

---

## Q38：因果注意力和双向注意力有什么区别？（字节跳动 / 百度）

> [!NOTE]
> - **锚点**：只看前文对看全部 → 生成对理解 → 下一词预测对掩码建模 → 理解用编码生成用解码
> - **15 秒**：两者结构相同，差别在可见范围。因果注意力每个位置只看自己和前文，注意力矩阵是下三角，配下一词预测做自回归生成；双向能看整句，配掩码语言建模做理解。生成必须因果，理解任务双向在同等参数下通常更强。

答：

| | 因果（causal） | 双向（bidirectional） |
|---|---|---|
| 可见范围 | 位置 $`i`$ 只能看 $`\le i`$ | 可看全序列 |
| 典型模型 | GPT、Llama、Decoder | BERT、Encoder |
| 训练目标 | 下一 token 预测 | MLM/完形填空 |
| 推理 | 自回归、可流式 | 一次前向 |
| 信息利用 | 不能看未来 | 左右上下文都可用 |

**本质：** 因果 mask 把注意力矩阵变成下三角，保证「预测第 $`t`$ 个词时只能用前 $`t-1`$ 个词」，与自回归生成一致；双向注意力适合理解任务，但不满足生成的语言模型分解。

**追问：因果注意力会影响效果吗？** 对生成任务必须因果；对理解任务双向更强（同样参数下 BERT 在分类上优于 GPT）。这也是「理解用 encoder、生成用 decoder」的原因之一。

---

## Q39：Transformer 为什么能在训练时并行计算？并行能力体现在哪？（百度 / 腾讯 / 理想）

> [!NOTE]
> - **锚点**：无时间步递归 → 序列维整体矩阵乘 → 头维与批维并行 → 代价平方复杂度
> - **15 秒**：Transformer 训练能并行，是因为没有循环网络每步依赖上一步的时间递归。并行体现在三处：整句一次算完的序列维、多头拆批的头维、样本独立的批并行；配合教师强制和因果掩码，一次前向得全部预测且不泄露，代价是平方复杂度。

答：因为**没有时间步递归依赖**：RNN 的 $`h_t`$ 依赖 $`h_{t-1}`$，只能串行；Transformer 的每个位置在同一层内互不依赖（除注意力聚合），可以整体矩阵乘。

并行体现在三处：

1. **序列维并行**：整句 $`n`$ 个 token 一次算完，注意力是 $`n \times n`$ 矩阵乘。
2. **头维并行**：多头可拆成 batch 维，GPU 并行。
3. **batch 并行**：不同样本独立。

训练时配合 **teacher forcing + causal mask**：输入整段目标序列，一次前向得到所有位置的预测，mask 保证每个位置只用前缀，不泄露答案。

**代价：** 训练并行换来 $`O(n^2)`$ 的注意力复杂度与显存；推理仍是自回归串行（除非用并行解码/投机采样）。

---

## Q40：Transformer 和 RNN、CNN 相比有哪些优势？（百度 / 字节跳动 / 腾讯）

> [!NOTE]
> - **锚点**：任意位置路径为一 → 全序列并行 → 注意力数据相关 → 扩展性稳定
> - **15 秒**：三者都做序列建模，差异在依赖路径和并行。循环网络逐步传递路径长、串行；卷积网络空间并行但要堆叠扩感受野；Transformer 任意两位置直接交互路径为一、全序列并行、扩展性好。代价是平方复杂度，小数据缺局部归纳偏置。

答：

| 维度 | RNN | CNN | Transformer |
|---|---|---|---|
| 长依赖 | 逐步传递，路径长 | 需堆叠扩大感受野 | 任意两位置 O(1) 路径 |
| 并行 | 时间步串行 | 空间并行 | 全序列并行 |
| 复杂度 | O(n·d²) | O(k·n·d²) | O(n²·d) |
| 位置 | 隐式 | 局部 | 显式编码 |
| 可扩展 | 难堆深 | 中等 | 易堆叠、Scaling 好 |

**核心优势：**

1. **长依赖建模**：任意 token 直接交互，路径长度为 1，梯度不走长链。
2. **训练并行**：充分利用 GPU。
3. **表达灵活**：注意力权重动态、数据相关，CNN 的卷积核静态。
4. **Scaling**：参数量、数据量、计算量同步放大时收益稳定。

**代价：** $`O(n^2)`$ 复杂度、显存大、缺乏局部归纳偏置（小数据不如 CNN）。

---

## Q41：Transformer 为什么比 RNN 更适合大模型？（阿里巴巴 / 字节跳动）

> [!NOTE]
> - **锚点**：序列维可并行 → 梯度路径为一 → 残差归一化可堆深 → 扩展平滑
> - **15 秒**：从可扩展性答四点：循环网络每步依赖上一步无法并行，Transformer 一次矩阵乘处理全序列；循环网络梯度穿多步易消失爆炸，Transformer 任意位置路径为一；残差加归一化让它能堆几十上百层；损失随规模呈平滑幂律。

答：从「可扩展性」角度答，四点：

1. **并行度**：RNN 每步依赖上一步，序列维无法并行，GPU 利用率低；Transformer 一次矩阵乘处理全序列，吞吐高一个量级。
2. **梯度路径**：RNN 的梯度要穿过 $`n`$ 个时间步，长序列必然消失/爆炸；Transformer 任意两位置路径为 1，梯度稳定。
3. **可堆叠**：残差 + LN 让 Transformer 能堆到几十上百层；RNN 堆深极易不稳。
4. **Scaling 规律**：Transformer 的 loss 随参数量/数据/计算呈平滑幂律，工程上可预测；RNN 难以获得同样收益。

**补充：** RNN 的 $`O(n)`$ 复杂度在超长序列上仍有优势，所以有 RWKV、Mamba 等「线性复杂度」工作试图兼得；但目前主流 LLM 仍是 Transformer。

---

## Q42：Transformer 的训练和推理有什么区别？（科大讯飞）

> [!NOTE]
> - **锚点**：训练全序列并行 → 推理逐词生成 → 缓存只在推理用 → 瓶颈由算力转带宽
> - **15 秒**：两者都是同一网络。训练输入完整目标序列、全序列并行、开 dropout，一次前向得所有位置预测算平均损失，瓶颈在算力；推理逐词自回归、关 dropout、必须用键值缓存复用历史，每步只取末位分布，瓶颈转到显存带宽。

答：

| 维度 | 训练 | 推理 |
|---|---|---|
| 输入 | 完整目标序列（右移） | 已生成前缀 |
| 并行性 | 全序列并行 | 逐 token 自回归 |
| Mask | 因果 mask | 因果 mask（单步可省） |
| Dropout | 开启 | 关闭 |
| KV Cache | 不需要 | 必需 |
| 计算瓶颈 | 算力（GEMM） | 显存带宽（decode） |
| 输出 | 所有位置 loss | 最后一个位置分布 |

**细节：** 训练时一次前向得到 $`n`$ 个位置的预测，loss 是平均交叉熵；推理时每步只关心最后一个 token 的 logits，前面位置的 K/V 缓存复用。

**追问：为什么训练不能用 KV Cache？** 训练已经并行算了全序列，缓存没有收益，反而占显存。

---

## Q43：Transformer 里有梯度消失和梯度爆炸的情况吗？（腾讯）

> [!NOTE]
> - **锚点**：确实有但比循环网络轻 → 残差防消失 → 裁剪热启防爆炸 → 注意熵坍缩
> - **15 秒**：有，但比循环网络轻且被结构缓解。消失来自深层堆叠、后置归一化、softmax 饱和，靠残差和前置归一化保护；爆炸来自学习率过大、初始化不当、注意力分数过大，靠热启、梯度裁剪控制。还特有注意熵坍缩，所以点积要除根号维度。

答：**有，但比 RNN 轻，且被结构缓解。**

- **消失**：深层堆叠、Post-Norm、softmax 饱和、Sigmoid 激活都会导致；残差提供恒等路径，Pre-Norm 进一步保护。
- **爆炸**：学习率过大、初始化不当、注意力 logits 过大；需要 warmup、梯度裁剪、QK-Norm。

**Transformer 特有的不稳定：**

1. **注意力熵坍缩**：logits 过大 → softmax 近 one-hot → 梯度趋零（故除以 $`\sqrt{d_k}`$）。
2. **残差流方差增长**：深层激活尺度漂移，需 LN/RMSNorm。
3. **Post-Norm 深层难训**：需 warmup，否则早期梯度爆炸。

**结论：** Transformer 不是「没有梯度问题」，而是「结构上把梯度路径缩短 + 归一化控制尺度」，使其能稳定堆深。

---

## Q44：Transformer 的归一化层、线性层、激活函数的先后顺序是怎样的？（钉钉）

> [!NOTE]
> - **锚点**：归一化在子层入口 → 线性升维 → 激活 → 线性降维再残差
> - **15 秒**：以前置归一化的前馈为例，顺序是输入先层归一化，再线性升到四倍维、激活、线性降回、丢弃后加回输入。要点是归一化在子层入口，前馈内部先升维、再激活、再降维，中间不放归一化。

答：以 Pre-Norm 的 FFN 为例：

```text
x → LayerNorm → Linear(d→4d) → GELU/SwiGLU → Linear(4d→d) → Dropout → + x
```

完整子层顺序（Pre-Norm）：

```text
h = x + Attention(LayerNorm(x))
y = h + FFN(LayerNorm(h))
```

FFN 内部：**先线性升维，再激活，再线性降维**；归一化在子层入口，不在中间。

Post-Norm 则是：

```text
x = LayerNorm(x + Attention(x))
y = LayerNorm(x + FFN(x))
```

**易错点：** 不要把 LN 放在激活之后；也不要在 FFN 中间加 LN（会破坏逐位置变换的语义）。GLU 变体是「两条线性 + 激活 + 逐元素乘 + 线性」，见 Q10。

---

## Q45：LayerNorm 放在 Attention 前面还是后面，有什么区别？（滴滴 / 高德）

> [!NOTE]
> - **锚点**：放前面梯度直通 → 放后面精度高但难训 → 热启不可少 → 主流用前置
> - **15 秒**：这就是前置归一化和后置归一化的区别。前置残差是纯恒等、梯度直通，稳定可用大学习率，但深层表达略弱，常需末尾补归一化；后置是原始 Transformer 和 BERT 用法，调好可能略优但深层不稳、必须热启。GPT-2 后几乎都用前置。

答：这就是 Pre-Norm 与 Post-Norm 的区别（Q25）。

- **放前面（Pre-Norm）**：$`x + \text{Attn}(\text{LN}(x))`$。残差是纯恒等，梯度直通，训练稳定，可用大学习率、少 warmup；但深层有效表达略弱，常需最终再补一个 LN。
- **放后面（Post-Norm）**：$`\text{LN}(x + \text{Attn}(x))`$。原始 Transformer/BERT 用法，调好后性能可能略好；但深层不稳，必须 warmup，且对初始化敏感。

**工业现状：** GPT-2 之后几乎全部 Pre-Norm；Llama 用 Pre-RMSNorm；部分模型用 Sandwich-Norm（前后都归一化）兼顾稳定与表达。

**追问：Pre-Norm 为什么最后要加 LN？** 残差流未归一化，输出前做一次 LN 让表示尺度一致，便于接输出头。

---

## Q46：Transformer 的参数量怎么估算？（百度 / 腾讯）

> [!NOTE]
> - **锚点**：注意力四投影占四份 → 前馈两矩阵占八份 → 每层合计约十二份 → 再加嵌入输出
> - **15 秒**：结论公式是总参数约等于层数乘十二倍隐藏维平方，再加词表乘隐藏维两倍。十二份里注意力四个投影占四、前馈两矩阵占八，还有归一化；嵌入加输出是两倍，共享权重只算一次。BERT-base 算出约一亿一千万。

答：以标准层、隐藏维 $`d`$、FFN 中间维 $`4d`$、层数 $`L`$、词表 $`V`$ 计：

**每层：**

| 模块 | 参数量 |
|---|---|
| Attention：$`W_Q,W_K,W_V,W_O`$ | $`4d^2`$ |
| FFN：$`d \times 4d + 4d \times d`$ | $`8d^2`$ |
| 两个 LN（γ,β） | $`4d`$ |
| 合计 | $`\approx 12d^2`$ |

**总参数：**

```math
N \approx L \cdot 12d^2 + 2Vd
```

（嵌入与输出共享权重时只算一次；不共享则 $`2Vd`$。）

**例子：** $`d=768, L=12, V=30522`$：

```math
12 \times 12 \times 768^2 + 30522 \times 768 \approx 8.5\text{M} + 23.4\text{M} \approx 110\text{M}
```

与 BERT-base 的 110M 吻合。

**变体：** SwiGLU 的 FFN 为 $`3 \times d \times \frac{8}{3}d = 8d^2`$，总参数仍约 $`12d^2`$；GQA 的 K/V 投影变小，注意力参数少于 $`4d^2`$。

---

## Q47：Transformer 自注意力的时间和空间复杂度是多少，各模块的复杂度怎么推？（字节跳动 / 京东 / 腾讯）

> [!NOTE]
> - **锚点**：投影是长乘方维 → 点积是长方乘维 → 两者相加 → 长超维则注意力主导
> - **15 秒**：设序列长、隐藏维、层数。单层里键值投影、输出投影、前馈都是长乘方维，点积和加权求和是长方乘维，softmax 是长方。所以单层时间是两者相加，空间不存注意力矩阵也要记长方项。分界点是序列超过维则注意力主导，否则前馈主导。

答：设序列长 $`n`$、隐藏维 $`d`$、层数 $`L`$。

**单层：**

| 模块 | 时间 | 空间 |
|---|---|---|
| QKV 投影 | $`O(nd^2)`$ | $`O(nd)`$ |
| $`QK^\top`$ | $`O(n^2d)`$ | $`O(n^2)`$ |
| softmax | $`O(n^2)`$ | $`O(n^2)`$ |
| 加权求和 | $`O(n^2d)`$ | $`O(nd)`$ |
| 输出投影 | $`O(nd^2)`$ | — |
| FFN | $`O(nd^2)`$ | $`O(nd)`$ |

**合计：** $`O(n^2d + nd^2)`$；总 $`O(L(n^2d + nd^2))`$。

**空间：** 不存注意力矩阵时 $`O(nd + n^2)`$；朴素实现要存 $`n \times n`$ 矩阵（每头），长序列显存爆炸。

**分界点：** 当 $`n > d`$ 时 $`n^2d`$ 主导；$`n < d`$ 时 $`nd^2`$ 主导。这就是「短序列瓶颈在 FFN，长序列瓶颈在注意力」的由来。

---

## Q48：Transformer 中哪个模块计算量最大，怎么优化？（高德）

> [!NOTE]
> - **锚点**：短序前馈占大头 → 长序注意力主导 → 注意力稀疏与融合 → 前馈量化与稀疏专家
> - **15 秒**：没有绝对答案，看序列长度。短序列远小于隐藏维，前馈占大头约三分之二参数和计算；长序列注意力主导。优化上注意力用 FlashAttention、稀疏滑窗、分组查询和键值缓存；前馈用量化、低秩、混合专家；通用还有算子融合和混合精度。

答：**取决于序列长度。**

- 短序列（$`n \ll d`$）：FFN 的 $`O(nd^2)`$ 占大头（约 2/3 参数与 FLOPs）。
- 长序列（$`n \gg d`$）：注意力 $`O(n^2d)`$ 主导。

**优化手段：**

| 目标 | 方法 |
|---|---|
| 注意力 | FlashAttention（IO 优化）、稀疏/滑窗、线性注意力、GQA/MQA/MLA、KV Cache |
| FFN | 量化、低秩分解、MoE（稀疏激活）、SwiGLU 参数对齐 |
| 通用 | 算子融合、CUDA Graph、混合精度、张量并行、投机解码 |

**回答策略：** 先给「分界点」判断，再按长短序列分别给方案；不要笼统说「注意力最慢」。

---

## Q49：Llama 相比原始 Transformer 做了哪些结构优化？（百度 / 小红书 / 阿里巴巴）

> [!NOTE]
> - **锚点**：Decoder-only 架构 → Pre-RMSNorm 更稳 → SwiGLU 提质量 → RoPE 相对位置 → GQA 压 KV Cache
> - **15 秒**：Llama 本质是 Decoder-only 加现代组件。归一化换成前置 RMSNorm，更快更稳；激活用 SwiGLU 提升质量；位置编码换 RoPE，支持相对位置和外推；注意力从 MHA 换 GQA，大幅降 KV Cache；线性层去 bias 减参数。代价是组件多，但都是为更便宜地训大模型。

答：Llama 是「Decoder-only + 现代组件」的组合：

| 组件 | 原始 Transformer | Llama |
|---|---|---|
| 架构 | Encoder-Decoder | Decoder-only |
| 归一化 | Post-LN | Pre-RMSNorm |
| 激活 | ReLU | SwiGLU |
| 位置编码 | 正弦绝对 | RoPE |
| 注意力 | MHA | GQA（Llama 2 70B/3 起） |
| 偏置 | 有 | 线性层无 bias |
| Dropout | 0.1 | 0（大模型预训练） |
| 词表 | 32k/37k | 32k → 128k（Llama 3） |
| 上下文 | 512/1024 | 4k → 8k/128k（版本迭代） |

**收益：** RMSNorm 更快更稳；SwiGLU 提升质量；RoPE 支持相对位置与外推；GQA 大幅降 KV Cache；无 bias 减参数、提升稳定性。

---

## Q50：从 Transformer 到 Llama 系列经历了哪些改变？（科大讯飞 / 字节跳动）

> [!NOTE]
> - **锚点**：2017 原始编解码 → GPT 砍编码器 → Llama 1 四项组件 → Llama 2 GQA → Llama 3 大词表
> - **15 秒**：主线是更稳、更强、更长、更省。2017 原始 Transformer 是编解码加 Post-LN；GPT 砍掉编码器，做 Decoder-only 并换 Pre-LN；Llama 1 把 RMSNorm、SwiGLU、RoPE、无 bias 一起用上；Llama 2 加 GQA 和长上下文；Llama 3 词表扩到 128k。再往后是 MoE、MLA 这类省算力路线。

答：按时间线讲：

1. **原始 Transformer（2017）**：Encoder-Decoder、Post-LN、正弦位置、ReLU、MHA。
2. **GPT 系列**：砍掉 Encoder，Decoder-only，learned 位置，Pre-LN（GPT-2）。
3. **BERT**：Encoder-only，双向 MLM，Post-LN。
4. **T5/PaLM**：Encoder-Decoder 或 Decoder-only，相对位置 bias，RMSNorm 尝试。
5. **Llama 1（2023）**：Pre-RMSNorm、SwiGLU、RoPE、无 bias、SentencePiece。
6. **Llama 2**：GQA（70B）、更长上下文、更大数据。
7. **Llama 3**：128k 词表、GQA 全系、RoPE θ 调大、15T+ tokens。
8. **现代变体**：MoE（Mixtral/DeepSeek）、MLA（DeepSeek）、滑动窗口（Mistral）、YaRN 长上下文。

**主线：** 更稳（Pre-RMSNorm）→ 更强（SwiGLU/GQA）→ 更长（RoPE 缩放）→ 更省（MoE/MLA）。

---

## Q51：Transformer 如何应用到序列推荐里？（美团 / 高德）

> [!NOTE]
> - **锚点**：行为当句子 → SASRec 因果 → BERT4Rec 双向 → 内积打分 → 长序列召回
> - **15 秒**：把用户行为序列当句子，物品当 token。SASRec 走因果方向，用前 t 个行为预测第 t+1 个；BERT4Rec 随机 mask 物品，用双向注意力做完形预测。输出时用户表示和物品 embedding 做内积，softmax 训练。序列太长就用滑窗、稀疏注意力或先召回粗排。

答：把「用户行为序列」当句子，物品当 token：

**两种范式：**

1. **SASRec（因果）**：用因果 self-attention 建模「前 $`t`$ 个行为 → 预测第 $`t+1`$ 个物品」；训练用 next-item 预测，推理取最后一个位置。
2. **BERT4Rec（双向）**：随机 mask 序列中的物品，用双向注意力做 cloze 预测；可捕捉双向上下文，但推理需多次预测。

**关键设计：**

- **Item Embedding**：物品 ID → 向量（可融合类别、价格、多模态特征）。
- **位置编码**：可学习绝对位置或相对位置；行为间隔时间可作为额外特征。
- **Mask**：SASRec 必须因果；BERT4Rec 用 mask token。
- **输出**：用户表示与物品 embedding 做内积，softmax/ sampled softmax 训练。
- **长序列**：滑窗、稀疏注意力、检索召回粗排。

**难点：** 序列噪声、冷启动、位置偏差、训练/推理目标不一致（曝光偏差）。

---

## Q52：手撕 Transformer。（阿里巴巴 / 华为 / 腾讯）

> [!NOTE]
> - **锚点**：QKV 投影 → 多头 reshape → 缩放点积 → mask 在 softmax 前 → 残差加 Pre-Norm
> - **15 秒**：一般要求写 Decoder Block。先线性投出 QKV，reshape 成 batch、head、seq、d_k 四维；打分后除以根号 d_k；mask 在 softmax 之前填负无穷；注意力和 FFN 都套残差加 Pre-Norm。注意力复杂度是 n 方乘 d。

答：面试通常要求写一个 Decoder Block 或完整 Encoder Layer。核心是「MHA + FFN + 残差 + LN」，注意 Pre-Norm 与 mask。

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model, self.h = d_model, n_heads
        self.d_k = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, kv=None, mask=None):
        # x: (B, T, D); kv: (B, S, D) for cross-attn
        B, T, _ = x.shape
        kv = x if kv is None else kv
        S = kv.shape[1]
        q = self.qkv(x)[..., :self.d_model]
        k = self.qkv(kv)[..., self.d_model:2*self.d_model]
        v = self.qkv(kv)[..., 2*self.d_model:]
        # (B, h, T, d_k)
        q = q.view(B, T, self.h, self.d_k).transpose(1, 2)
        k = k.view(B, S, self.h, self.d_k).transpose(1, 2)
        v = v.view(B, S, self.h, self.d_k).transpose(1, 2)
        scores = q @ k.transpose(-2, -1) / (self.d_k ** 0.5)
        if mask is not None:                      # bool: True = 屏蔽
            scores = scores.masked_fill(mask, float("-inf"))
        attn = self.dropout(F.softmax(scores, dim=-1))
        out = (attn @ v).transpose(1, 2).contiguous().view(B, T, self.d_model)
        return self.out(out)

class TransformerBlock(nn.Module):
    """Pre-Norm Decoder Block"""
    def __init__(self, d_model, n_heads, d_ff=None, dropout=0.0):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(),
            nn.Linear(d_ff, d_model), nn.Dropout(dropout),
        )

    def forward(self, x, kv=None, mask=None):
        x = x + self.attn(self.ln1(x), kv=self.ln1(kv) if kv is not None else None, mask=mask)
        x = x + self.ffn(self.ln2(x))
        return x

def causal_mask(T, S=None):
    S = T if S is None else S
    # (T, S): 允许 j <= i（编码器时 S=T）
    m = torch.triu(torch.ones(T, S, dtype=torch.bool), diagonal=1)
    return m[None, None]  # broadcast to (B, h, T, S)

if __name__ == "__main__":
    x = torch.randn(2, 6, 64)
    block = TransformerBlock(64, 4)
    y = block(x, mask=causal_mask(6))
    assert y.shape == x.shape
    print("ok", y.shape)
```

**手撕检查点：**

1. 缩放因子 $`\sqrt{d_k}`$ 是否写；
2. 多头 reshape 后 `transpose(1,2)` 是否正确；
3. mask 在 softmax **之前**；
4. 残差 + Pre-Norm 顺序；
5. 是否 `.contiguous().view()` 恢复形状；
6. 不用 `nn.MultiheadAttention`。

---


# 三、自注意力与多头注意力

## Q53：什么是 attention 机制？它的本质是什么，能从数学角度解释吗？（快手 / 百度 / 阿里巴巴）

> [!NOTE]
> - **锚点**：Q 和 K 算相似度 → softmax 得权重 → 对 V 加权求和 → 本质是核平滑软检索
> - **15 秒**：注意力就是按相关度加权的软检索。用 query 和每个 key 算相似度，softmax 成概率权重，再对 value 加权求和。数学上它是核平滑或非参数回归，权重是核，value 是样本；也是软对齐和动态卷积，卷积核由输入内容决定，所以可微、能端到端训练。

答：**Attention 是「按相关度加权的软检索」。** 给定一个 query 和一组 key-value 对，用 query 与每个 key 的相似度算出权重，再对 value 加权求和：

```math
\text{Attn}(q, \{(k_j,v_j)\}) = \sum_j \alpha_j v_j,\qquad
\alpha_j = \frac{\exp(s(q,k_j))}{\sum_{j'} \exp(s(q,k_{j'}))}
```

数学本质：

- 是一个**核平滑/非参数回归**：$`\alpha_j`$ 是核权重，$`v_j`$ 是样本；
- 是**软对齐**：不是硬选一个位置，而是按概率分布混合，可微、可端到端训练；
- 是**动态卷积**：卷积核由输入内容决定（content-based），而非固定权重。

**直觉：** 「我在找什么（Q）→ 和每个位置有多匹配（K）→ 取出对应内容（V）→ 按匹配度混合」。

---

## Q54：Attention 的公式是什么？计算过程怎么走？（美团 / 腾讯 / 京东）

> [!NOTE]
> - **锚点**：输入投影出 QKV → QK 转置打分 → 除根号 d_k → mask 后 softmax → 乘 V 再输出投影
> - **15 秒**：公式是 softmax 括号里 QK 转置除以根号 d_k，再乘 V。步骤依次是：X 分别乘 W_Q、W_K、W_V 得到三个矩阵；Q 乘 K 转置得 n 乘 n 打分；缩放并可选 mask；按行 softmax；乘 V 得输出；最后过输出投影。时间和空间都是 O(n²d)。

答：缩放点积注意力：

```math
\text{Attention}(Q,K,V) = \text{softmax}\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V
```

计算步骤（以 self-attention 为例，输入 $`X \in \mathbb{R}^{n \times d}`$）：

1. **投影**：$`Q=XW_Q,\ K=XW_K,\ V=XW_V`$；
2. **打分**：$`S = QK^\top`$，形状 $`n \times n`$；
3. **缩放**：$`S/\sqrt{d_k}`$；
4. **mask**（可选）：padding/因果；
5. **softmax**：按行归一化；
6. **加权求和**：$`O = AV`$，形状 $`n \times d_v`$；
7. **输出投影**：$`O W_O`$。

**复杂度：** $`O(n^2 d)`$ 时间，$`O(n^2)`$ 注意力矩阵空间。

**追问：为什么先投影再算，而不是直接用输入？** 投影给模型可学习的「查询/键/值」子空间，让匹配与内容解耦（Q56）。

---

## Q55：Q、K、V 分别是什么，是怎么生成的？（字节跳动 / 小红书 / 百度）

> [!NOTE]
> - **锚点**：输入线性投影 → Q 想找什么 → K 能被谁匹配 → V 提供内容 → 加权取 V
> - **15 秒**：Q、K、V 都是输入 X 乘各自可学习矩阵得到。Q 是当前位置想找什么，K 是每个位置能被什么查询匹配，V 是实际提供的内容。就像图书馆检索：Q 是检索词，K 是书的索引标签，V 是书的内容。自注意力里三者同源但权重不同；交叉注意力里 Q 来自解码器，K、V 来自编码器。

答：三者都是输入经过**可学习线性投影**得到：

```math
Q = XW_Q,\qquad K = XW_K,\qquad V = XW_V
```

- **Query（查询）**：当前位置「想找什么」；
- **Key（键）**：每个位置「能被什么查询匹配」；
- **Value（值）**：每个位置「实际提供的内容」。

语义类比：图书馆检索 —— Q 是你的检索词，K 是每本书的索引标签，V 是书的内容；先算 Q·K 找匹配，再按权重取 V。

**在 self-attention 中**：Q/K/V 都来自同一个 $`X`$，但用不同的 $`W`$，因此同一 token 在「查询」和「被查询」时扮演不同角色。

**在 cross-attention 中**：Q 来自解码器，K/V 来自编码器。

**追问：为什么 V 不直接用 X？** 可以（某些变体），但独立投影让「内容」与「匹配」解耦，表达更灵活；LayerNorm 后 Xavier/He 初始化也能保持尺度。

---

## Q56：self-attention 为什么要拆成 Q、K、V 三个矩阵？（百度）

> [!NOTE]
> - **锚点**：角色解耦 → 避免对称矩阵 → 增强表达 → 跨序列灵活
> - **15 秒**：核心是角色解耦。同一个 token 既要发起查询、又要被查询、还要提供内容，三套投影让这三种角色落在不同子空间。如果共用一套权重，QK 转置就退化成 XX 转置，对称，注意力矩阵受限。独立投影还增加表达力；在交叉注意力里 Q 和 K、V 能来自不同序列，也才能复用同一算子。

答：三个理由：

1. **角色解耦**：同一个 token 既要「发起查询」，又要「被查询」，还要「提供内容」；三套投影让这三种角色有不同的表示子空间。若共用一套权重，$`QK^\top = XX^\top`$ 会变成对称的，注意力矩阵对称，表达受限。
2. **表达能力**：独立 $`W_Q/W_K/W_V`$ 增加了可学习参数与非线性组合能力。
3. **灵活性**：cross-attention 里 Q 与 K/V 可以来自不同序列；拆开后才能复用同一套注意力算子。

**追问：可以只拆 Q、K，V 共享吗？** 可以，已有工作这么做（如某些高效变体），但标准做法是三个都独立；V 独立投影也能让「取出的内容」与「原始表示」不同，提升表达。

---

## Q57：点积注意力为什么要除以根号 d_k？（快手 / 字节跳动 / 科大讯飞）

> [!NOTE]
> - **锚点**：q、k 均值 0 方差 1 → 点积方差等于 d_k → 标准差根号 d_k → softmax 饱和梯度消失
> - **15 秒**：为了控制点积方差，防止 softmax 饱和。设 q、k 各维独立、均值 0、方差 1，点积的方差就是 d_k，标准差是根号 d_k。d_k 越大 logits 越大，softmax 越接近 one-hot，梯度趋零，训练困难。除以根号 d_k 后方差回到 1，分布稳定。

答：**为了控制点积的方差，防止 softmax 进入饱和区。**

设 $`q_i, k_i`$ 独立、均值 0、方差 1，则：

```math
q \cdot k = \sum_{i=1}^{d_k} q_i k_i
\quad\Rightarrow\quad
\text{Var}(q\cdot k) = \sum_{i=1}^{d_k} \text{Var}(q_i k_i) = d_k
```

所以点积的标准差是 $`\sqrt{d_k}`$。$`d_k`$ 越大，logits 越大，softmax 越接近 one-hot：最大项接近 1，其余接近 0，梯度 $`\partial \text{softmax}`$ 趋零，训练困难。

除以 $`\sqrt{d_k}`$ 后方差回到 1：

```math
\text{Var}\left(\frac{q\cdot k}{\sqrt{d_k}}\right) = 1
```

**追问：为什么恰好是平方根，而不是 $`d_k`$？** 因为方差与 $`d_k`$ 成正比，标准差与 $`\sqrt{d_k}`$ 成正比；要归一到单位方差，就除以标准差。

---

## Q58：不除以根号 d_k 会发生什么，除以别的数行不行？

> [!NOTE]
> - **锚点**：不除 → softmax 近 one-hot → 梯度饱和且易溢出 → 除 d_k 过平滑 → 根号 d_k 自适应维度
> - **15 秒**：不除的话 logits 方差随 d_k 线性涨，softmax 接近 one-hot，注意力几乎只选一个位置，梯度极小还容易数值溢出。除以 d_k 又过度缩放，注意力接近均匀；除以常数不适配维度变化；除以可学习温度可行但敏感。根号 d_k 能让方差与维度无关，是最自然的选择。

答：**不除：** logits 方差随 $`d_k`$ 线性增长；softmax 输出接近 one-hot，注意力几乎只选一个位置，梯度极小（饱和），训练不稳定；同时数值上容易溢出。

**除以别的数：**

- 除以 $`d_k`$：过度缩放，logits 太小，softmax 接近均匀分布，注意力失去选择性。
- 除以常数（如 8）：当 $`d_k`$ 固定 64 时等价，但换维度就不适配；不是尺度不变的。
- 除以可学习温度 $`\tau`$：可行，等价于学习缩放；但增加参数、初始化敏感。
- QK-Norm（对 q/k 做 LayerNorm）：另一种稳定手段，现代模型（如 ViT-22B、部分 LLM）采用。

**结论：** $`\sqrt{d_k}`$ 是「使方差与维度无关」的自然选择；其他做法要么不适配维度，要么需要额外学习。

---

## Q59：为什么注意力要用 softmax？能去掉吗？（美团 / 商汤 / 腾讯）

> [!NOTE]
> - **锚点**：非负且和为 1 → 凸组合 → 可微软选择 → 位置间竞争 → 去掉要付归一化代价
> - **15 秒**：softmax 保证权重非负、和为 1，输出是 value 的凸组合，数值稳定；它接近 argmax 又保留梯度，还能让所有位置竞争权重。可以去掉，比如 sigmoid 注意力、线性注意力、ReLU 注意力、稀疏 softmax 都行。但去掉后通常丢失凸组合和竞争性，要额外归一化或温度控制，标准 Transformer 仍然用 softmax。

答：softmax 的作用：

1. **归一化**：权重非负、和为 1，输出是 value 的凸组合，数值稳定。
2. **可微的软选择**：接近 argmax 但保留梯度。
3. **竞争性**：所有位置竞争权重，突出最相关的。

**能去掉吗？** 能，已有多种替代：

| 替代 | 特点 |
|---|---|
| Sigmoid attention | 各位置独立，不做竞争；适合某些长序列 |
| Linear attention | 用核函数 $`\phi(q)^\top\phi(k)`$ 替代 exp，$`O(n)`$ 复杂度 |
| ReLU/ELU attention | 非负权重，无归一化；需注意尺度 |
| 稀疏 softmax / entmax | 产生稀疏权重 |
| Hard attention | 采样，不可微，需 REINFORCE |

**代价：** 去掉 softmax 通常损失「凸组合 + 竞争」性质，需要额外归一化或温度控制；标准 Transformer 仍用 softmax。

---

## Q60：为什么用点积而不是余弦相似度？（商汤 / 腾讯）

> [!NOTE]
> - **锚点**：点积含模长 → 模长是置信度 → GEMM 高效 → 权重可学尺度 → 余弦丢模长
> - **15 秒**：点积等于模长相乘再乘余弦，保留模长，而模长携带重要性或置信度；余弦归一化后丢掉了这部分。点积就是一次 GEMM，GPU 优化好；W_Q、W_K 还能学到放大缩小模长，相当于学温度。检索或对比学习里才常用余弦，因为要消除模长影响。

答：

1. **点积保留模长信息**：$`q\cdot k = \|q\|\|k\|\cos\theta`$；模长本身携带「置信度/重要性」，余弦会丢掉。
2. **计算效率**：点积是一次 GEMM，GPU 高度优化；余弦需要额外算范数并除法，增加开销。
3. **可学习尺度**：$`W_Q/W_K`$ 可以学习放大/缩小模长，相当于学习温度；余弦把尺度固定了。
4. **与缩放配合**：除以 $`\sqrt{d_k}`$ 已控制方差，无需再归一化。

**追问：什么场景用余弦？** 检索/对比学习里常用余弦（归一化后内积），因为要消除向量模长的影响；注意力里模长是有用信号，故用点积。

---

## Q61：self-attention 和 cross-attention 有什么区别？（滴滴 / 小米 / 京东）

> [!NOTE]
> - **锚点**：公式相同 → Q 来源不同 → K、V 来源不同 → 序列内建模对跨序列对齐 → KV 缓存方式不同
> - **15 秒**：两者公式完全一样，都是缩放点积加 softmax，区别只在输入来源。自注意力 Q、K、V 都来自同一序列，建模序列内部关系；交叉注意力 Q 来自解码器，K、V 来自编码器，做跨序列对齐。矩阵形状前者是 n 乘 n，后者是目标长乘源长；推理时交叉注意力的 K、V 只算一次可缓存。

答：

| | Self-Attention | Cross-Attention |
|---|---|---|
| Q | 当前序列 | 解码器/查询序列 |
| K、V | 同一序列 | 另一序列（编码器输出） |
| 矩阵形状 | $`n \times n`$ | $`n_{\text{tgt}} \times n_{\text{src}}`$ |
| 作用 | 序列内建模 | 跨序列对齐/条件生成 |
| 典型 | Encoder、Decoder 自注意力 | 翻译、多模态融合 |

**共同点：** 公式完全一样，都是缩放点积 + softmax；区别只在输入来源。

**工程差异：** cross-attention 的 K/V 在推理时可缓存（编码器只跑一次），self-attention 的 K/V 随生成增长（KV Cache）。

---

## Q62：self-attention 和 target-attention 的优缺点是什么？（美团）

> [!NOTE]
> - **锚点**：Q 来源不同 → 自注意力建序列内关系 → target 建模目标与历史 → 推荐省算力 → DIN 是代表
> - **15 秒**：两者公式一样，差别在 Q 来源：自注意力 Q、K、V 都来自序列，建序列内关系、通用可堆叠，但计算 n 方且与目标无关；target-attention 的 Q 来自候选物品，K、V 来自用户历史，直接算用户对物品的兴趣，便宜但只建模一阶关系，代表如 DIN。

答：target-attention（也叫 target-aware attention）指 **Q 来自目标物品/查询，K/V 来自用户行为序列**，典型是推荐里的 DIN。

| | Self-Attention | Target-Attention |
|---|---|---|
| Q 来源 | 序列自身 | 目标物品/候选 |
| 建模对象 | 序列内部关系 | 目标与历史的相关性 |
| 优点 | 通用、可堆叠、表达强 | 直接建模「这个用户对这个物品的兴趣」，计算省 |
| 缺点 | 计算 $`O(n^2)`$、与目标无关 | 只建模一阶关系、依赖目标表示 |
| 场景 | NLP/CV 通用 | CTR/CVR、召回重排 |

**DIN 的做法：** 用候选广告作 query，对用户历史行为做 attention 加权求和，权重由「候选 × 行为」的外积/MLP 算出；再配注意力分数软化，提升表达。

**追问：为什么推荐不用全 self-attention？** 行为序列长、目标明确，target-attention 更聚焦且便宜；SASRec 等则用 self-attention 建模序列演化，两者可结合。

---

## Q63：多头注意力的原理是什么？（美团 / 腾讯 / 字节跳动）

> [!NOTE]
> - **锚点**：d 维拆成 h 个子空间 → 各头独立缩放点积 → 拼接 → W_O 投影 → 总计算量不变
> - **15 秒**：把 d 维拆成 h 个子空间，每个头用独立投影做一次缩放点积注意力，得到 h 个输出再拼接，最后乘 W_O 投影回 d 维。每个头的维度是 d 除以 h，所以总计算量和单头 d 维相近。因为各头权重不同，能在不同子空间学不同关系，比如语法、指代、相邻位置。

答：把 $`d`$ 维空间拆成 $`h`$ 个子空间，每个头独立做一次缩放点积注意力，再拼接投影：

```math
\text{head}_i = \text{Attention}(QW_Q^i, KW_K^i, VW_V^i)
```

```math
\text{MHA}(Q,K,V) = \text{Concat}(\text{head}_1,\dots,\text{head}_h)W_O
```

其中每个头的维度 $`d_k = d/h`$，保证总计算量与单头 $`d`$ 维相近。

**关键：** 每个头有自己的 $`W_Q^i,W_K^i,W_V^i`$，因此可以在不同子空间学习不同的关系模式（语法、指代、位置等）。

---

## Q64：为什么要用多头，比单头好在哪？（小红书 / 美团 / 阿里巴巴）

> [!NOTE]
> - **锚点**：多子空间看不同关系 → 多头平均降方差 → 总维度不变表达更丰富 → 头太多每头维度过低
> - **15 秒**：多头好处有三个：一是不同头关注不同关系，单头只能学一种混合模式；二是多头平均降低方差，训练更稳；三是总维度不变但表达更丰富，参数量几乎不减。代价是头数太多时每头维度 d/h 太小，表达受限，头之间还可能冗余。经验上头数 8 到 32，每头维度 64 到 128。

答：

1. **多子空间**：不同头关注不同关系（如一个头看相邻词、一个头看指代、一个头看句法），单头只能学一种混合模式。
2. **稳定性**：多个头的平均降低方差，训练更稳。
3. **表达效率**：同样总维度下，多头相当于并行多个低维注意力，参数量不变但表达更丰富。
4. **可解释性**：可可视化不同头的注意力模式。

**代价：** 头数过多时每头维度过低（$`d/h`$ 太小），表达受限；且头间可能冗余（有剪枝研究）。经验值 $`h=8\sim32`$，$`d_k=64\sim128`$。

---

## Q65：单头能不能达到多头的效果？（淘天 / 字节跳动 / 快手）

> [!NOTE]
> - **锚点**：理论上单头维度够大 → 实践要同时表达多关系更难 → 多头是归纳偏置 → 同参数量多头更好
> - **15 秒**：理论上可以近似，单头维度足够大时表示上界不低于多头；但实践上很难，单头要在一个注意力分布里同时表达多种关系，优化更困难。多头本质是分而治之的归纳偏置，更容易学到多样化模式。等参数下多头通常更好，降到单头会掉点但不会崩。

答：**理论上可以近似，实践上很难。**

- 单头若维度足够大，其表示能力上界不低于多头（多头是它的低秩分解/并行特化）。
- 但单头需要在一个注意力分布里同时表达多种关系，优化上更难；多头提供了**归纳偏置**（分而治之），更容易学到多样化模式。
- 实验上，同等参数下多头通常优于单头；把头数降到 1 往往掉点，但不会崩。

**更准确的说法：** 多头不是「容量更大」，而是「结构更适合学习多种关系」；这也是为什么 MQA/GQA 减少的是 **KV 头数**而不是 Q 头数 —— 保留查询侧的多样性，压缩 KV 以省显存。

---

## Q66：多头注意力怎么保证每个 head 学到不同的东西？（百度 / 阿里巴巴）

> [!NOTE]
> - **锚点**：无显式约束 → 独立初始化不同 → 梯度不同 → 自发分化 → 冗余也提供鲁棒性
> - **15 秒**：没有显式保证，靠初始化与梯度自然分化。每个头有独立的 W_Q、W_K、W_V，随机初始化就不同，收到的梯度也不同，逐渐 specialization，少数模型才加多样性正则。现实中头之间常有冗余，剪掉一部分性能下降很小，也有头坍缩。但冗余提供了鲁棒性，功能分工是涌现出来的。

答：**没有显式保证，靠初始化与梯度自然分化。**

- 每个头有独立的 $`W_Q^i/W_K^i/W_V^i`$，随机初始化不同；
- 不同头收到的梯度不同，逐渐 specialization；
- 有的模型加辅助损失/多样性正则（较少见）。

**现实：** 头之间常有冗余 —— 剪掉一部分头性能下降很小（Michel et al. 2019 发现很多头可剪）；也有「头坍缩」现象，部分头学到相似模式。

**追问：那多头还有意义吗？** 有。冗余提供了鲁棒性；且不同层/不同头的功能分工是涌现的，不能简单按「是否冗余」判断。

---

## Q67：Multi-head attention 的参数量怎么算？（小红书 / 阿里巴巴）

> [!NOTE]
> - **锚点**：W_Q、W_K、W_V、W_O 各 d² → 合计 4d² → 多头不增参数 → GQA、MQA 减少 KV
> - **15 秒**：四个矩阵 W_Q、W_K、W_V、W_O 各是 d 乘 d，合计 4 倍 d 方。关键是多头不增加参数，每个头 d 乘 d_k，h 个头加起来还是 d 方。GQA、MQA 只压缩 K、V 的投影，所以能降参；带 bias 每个矩阵再加 d。d 取 768 时每层约 2.36M。

答：设模型维度 $`d`$、头数 $`h`$、每头维度 $`d_k=d/h`$：

| 矩阵 | 形状 | 参数量 |
|---|---|---|
| $`W_Q`$ | $`d \times d`$ | $`d^2`$ |
| $`W_K`$ | $`d \times d`$ | $`d^2`$ |
| $`W_V`$ | $`d \times d`$ | $`d^2`$ |
| $`W_O`$ | $`d \times d`$ | $`d^2`$ |
| 合计 | | $`4d^2`$ |

**注意：** 多头不增加参数量 —— 每个头 $`d \times d_k`$，$`h`$ 个头合起来仍是 $`d^2`$。

**变体：**

- GQA：$`W_K/W_V`$ 形状 $`d \times (g d_k)`$，参数量降为 $`2d^2(1 + g/h)`$ 左右；
- MQA：K/V 各只有一个头，$`W_K/W_V`$ 为 $`d \times d_k`$；
- 带 bias 时每矩阵加 $`d`$。

**例子：** $`d=768`$，$`4 \times 768^2 \approx 2.36\text{M}`$ 每层。

---

## Q68：知道哪些注意力机制？（美团 / 百度）

> [!NOTE]
> - **锚点**：多头共享压缩 → 稀疏滑窗 → 线性低秩 → 实现优化 → 先分类再展开
> - **15 秒**：按改什么来分：多头变体 MHA、MQA、GQA、MLA 改 KV 头共享；稀疏和滑窗类用局部窗口加全局 token 降复杂度；线性类如 Performer、RWKV 做到 O(n)；FlashAttention 只是实现优化不改数学；还有相对位置类如 RoPE、ALiBi 和目标感知的 DIN。回答时先分类，再挑两三个展开。

答：按「改什么」分类：

| 类别 | 代表 | 核心改动 |
|---|---|---|
| 多头变体 | MHA、MQA、GQA、MLA | 共享/压缩 KV 头 |
| 稀疏 | Longformer、BigBird、Sparse Transformer | 只算部分位置对 |
| 滑窗 | Mistral、 sliding window | 局部窗口 + 堆叠扩大感受野 |
| 线性 | Linear Transformer、Performer、RWKV | 核近似/状态化，$`O(n)`$ |
| 低秩 | Linformer | 用低秩投影压缩 K/V |
| 实现优化 | FlashAttention v1/v2/v3 | IO 感知，不改变数学 |
| 相对位置 | T5 bias、ALiBi、RoPE | 在 logits 或 q/k 上注入位置 |
| 跨序列 | Cross-Attention | Q/K/V 来源不同 |
| 目标感知 | DIN、target-attention | Q 来自候选 |
| 图/结构 | GAT | 在邻居上做注意力 |

**回答技巧：** 先分类，再挑 2–3 个展开（MQA/GQA、FlashAttention、稀疏），不要报菜名。

---

## Q69：稀疏注意力的原理是什么？（百度 / 美团 / 阿里巴巴）

> [!NOTE]
> - **锚点**：只算部分位置对 → 滑窗加全局 → 随机、块稀疏 → 复杂度降到近线性 → 实现不一定快
> - **15 秒**：本质是只计算部分位置对，把 n 方复杂度降到接近 n 乘根号 n 甚至 O(n)。常见模式有滑窗只看前后 w 个、空洞看隔几个、少量全局 token 连所有位置、随机或块稀疏，Longformer、BigBird 是组合。代价是破坏全连接，长距离要多次跳转；稀疏矩阵在 GPU 上访存不规则不一定快。

答：**只计算部分 (i,j) 位置对**，把 $`O(n^2)`$ 降到接近 $`O(n\sqrt{n})`$ 或 $`O(n)`$。

常见模式：

- **滑窗（local）**：每个 token 只看前后 $`w`$ 个；
- **空洞/膨胀**：隔几个看一个，扩大感受野；
- **全局 token**：少数 token（如 [CLS]）与所有位置相连；
- **随机/块稀疏**：Longformer 的 window + global，BigBird 的 window + global + random。

数学上就是给注意力矩阵加一个稀疏 mask，只对保留的位置做 softmax。

**代价：** 破坏全连接，长距离信息需多跳传递；实现上稀疏矩阵在 GPU 上不一定快（不规则访存），所以工业界更常用滑窗 + 少量全局 token，或直接用 FlashAttention。

---

## Q70：注意力矩阵可以怎么解释？（腾讯）

> [!NOTE]
> - **锚点**：n 乘 n 行和为 1 → 看对齐、句法、熵 → 头间模式不同 → 权重不等于因果 → 可视化有用但不做因果
> - **15 秒**：注意力矩阵是 n 乘 n，第 i 行第 j 列是位置 i 对 j 的关注权重，每行和为 1。能看对齐、句法指代、集中程度和各头模式。但权重等于解释有争议，它只是一种信息路由，权重高不代表因果重要，面试时说可视化有帮助、别当因果最稳。

答：注意力矩阵 $`A \in \mathbb{R}^{n \times n}`$，$`A_{ij}`$ 表示位置 $`i`$ 对 $`j`$ 的关注权重，每行和为 1。

可以看：

1. **对齐关系**：翻译中源-目标词对齐（cross-attention）；
2. **句法/指代**：某些头关注相邻词、动词-宾语、代词指代；
3. **全局 vs 局部**：行分布的熵反映关注集中程度；
4. **头间差异**：不同头模式不同。

**重要提醒：** 「注意力权重 = 解释」是有争议的（Jain & Wallace 2019 等）。注意力只是信息路由的一种实现，权重高不等于因果重要；梯度/消融才是更可靠的重要性度量。面试时说「可视化有帮助，但不能当因果解释」最稳。

---

## Q71：Attention 里数据的 shape 是 batch first 还是 seq_len first？（快手 / 百度）

> [!NOTE]
> - **锚点**：没有统一标准 → PyTorch 默认 seq 在前 → HF 和 Flash 各不同 → 显式写明 → 单测断言
> - **15 秒**：没有统一标准，必须显式说明。PyTorch 的 nn.MultiheadAttention 传统默认 seq_len 在前，即 seq、batch、dim，1.9 起才有 batch_first 选项；HuggingFace 输入是 batch 在前；FlashAttention 常用 batch、seq、heads、dim 或 batch、heads、seq、dim。我会在函数签名和注释写清楚，用显式 view 加 transpose 避免歧义，并在单测里断言形状。

答：**没有统一标准，必须显式说明。**

- PyTorch `nn.MultiheadAttention` / `nn.Transformer` 传统默认 `batch_first=False`，即 `(seq_len, batch, dim)`；1.9 起提供 `batch_first=True`。
- HuggingFace 模型输入是 `(batch, seq_len)`，内部注意力常转成 `(batch, heads, seq, d_k)`。
- FlashAttention 常用 `(batch, seq, heads, dim)`（BSHD）或 `(batch, heads, seq, dim)`（BHSD），看实现版本。
- 自定义代码里 `(B, T, D)` 最直观。

**面试回答：** 「我会在函数签名和注释里写清楚；用 `einsum`/显式 `view+transpose` 避免歧义，并在单测里断言形状。」

---

## Q72：masked attention 怎么实现？（科大讯飞 / 美团）

> [!NOTE]
> - **锚点**：softmax 前把不可见位置置负无穷 → 因果用 triu → 用 finfo 最小值别用 -inf → 混合精度注意 dtype
> - **15 秒**：核心是 softmax 之前把不可见位置的 logits 置为负无穷。因果 mask 用 triu 生成上三角布尔矩阵，屏蔽未来位置；padding mask 屏蔽补零。要点是 mask 必须在 softmax 之前，用 finfo 最小值而不是真正的负无穷，避免混合精度出 NaN。不能用 0 填充，0 是合法 logit，softmax 后仍有非零权重。

答：核心是「在 softmax 前把不可见位置的 logits 置为负无穷」：

```python
def masked_softmax(scores, mask):
    # scores: (B, h, T, S); mask: bool, True = 屏蔽
    scores = scores.masked_fill(mask, torch.finfo(scores.dtype).min)
    return torch.softmax(scores, dim=-1)
```

因果 mask：

```python
def causal_mask(T, S=None):
    S = T if S is None else S
    return torch.triu(torch.ones(T, S, dtype=torch.bool), diagonal=1)
```

**要点：**

1. mask 必须在 softmax **之前**；
2. 用 `-1e9` / `finfo.min`，不要用 `-inf`（可能产生 NaN，尤其混合精度）；
3. padding mask 要把 pad 位置屏蔽，且 query 是 pad 的行也可在 loss 里忽略；
4. 混合精度下注意 dtype（fp16 的 min 是 -65504）。

**追问：为什么不能用 0 填充？** 0 是合法的 logit，softmax 后仍有非零权重，等于没屏蔽。

---

## Q73：自注意力和位置编码直接相加，换成 concat 会有什么影响？（快手 / 饿了么）

> [!NOTE]
> - **锚点**：相加共享子空间 → concat 独立子空间 → 维度翻倍 → 参数和计算增加 → 更常见是 RoPE
> - **15 秒**：相加是标准做法，维度不变、参数不增，位置和内容混在同一空间，模型自己学会分离。换成 concat 后维度翻倍，内容和位置显式分开，表达更强；但参数和计算量增加，还要额外投影降维，两向量尺度不同也可能要再归一化。所以实践少用，更常见的是 RoPE 在 q、k 上旋转，不增维度。

答：

**相加（标准做法）：** $`x_i = \text{token}_i + \text{pos}_i`$，维度不变，参数不增；位置信息与内容在同一个向量空间里混合，模型需要自己学会分离。

**concat：** $`x_i = [\text{token}_i; \text{pos}_i]`$，维度变为 $`2d`$：

- 优点：内容与位置显式分离，后续线性层可分别处理；
- 缺点：维度翻倍 → 参数量与计算量增加；需要额外的投影降维；位置向量与 token 向量的尺度/语义不同，concat 后可能需要归一化；
- 实践：较少用；更常见的是 RoPE（在 q/k 上旋转，不增加维度）或相对位置 bias（加在 logits 上）。

**本质：** 相加是「共享子空间」，concat 是「独立子空间」；后者表达更强但更贵，前者在足够容量下够用。

---

## Q74：手撕多头自注意力。（腾讯 / 字节跳动 / 快手）

> [!NOTE]
> - **锚点**：QKV 分别投影 → reshape 成多头 → 打分缩放 mask → softmax 乘 V → 拼接过 W_O
> - **15 秒**：分别用四个无 bias 线性层投出 Q、K、V 和输出。把投影结果 reshape 成 batch、seq、head、d_k，再 transpose 把 head 提到第二维。打分除以根号 d_k，mask 在 softmax 前填最小值，softmax 后乘 V，再转回并 reshape 拼起来，最后过 W_O。复杂度 O(n²d)。

答：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class MHA(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.h = n_heads
        self.d_k = d_model // n_heads
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None):
        B, T, D = q.shape
        S = k.shape[1]
        # (B, T, h, d_k) -> (B, h, T, d_k)
        q = self.wq(q).view(B, T, self.h, self.d_k).transpose(1, 2)
        k = self.wk(k).view(B, S, self.h, self.d_k).transpose(1, 2)
        v = self.wv(v).view(B, S, self.h, self.d_k).transpose(1, 2)

        scores = q @ k.transpose(-2, -1) / self.d_k ** 0.5   # (B,h,T,S)
        if mask is not None:
            scores = scores.masked_fill(mask, torch.finfo(scores.dtype).min)
        attn = self.drop(F.softmax(scores, dim=-1))
        out = (attn @ v).transpose(1, 2).contiguous().view(B, T, D)
        return self.wo(out)
```

**测试：** 随机输入 `(2, 5, 64)`，`h=4`，断言输出形状一致、每行注意力和为 1。

---

## Q75：手写 Multi-Head Attention，不能用 torch.nn.MultiheadAttention。（字节跳动 / 百度 / 腾讯）

> [!NOTE]
> - **锚点**：合并 QKV 投影 → split 三份 → 拼接 KV Cache → mask 按历史偏移 → Q 不缓存
> - **15 秒**：基本同上，但要合并 QKV 投影并支持 KV Cache。用一个大线性层投出三倍维度，再 split 成 Q、K、V；如果有缓存就把新的 K、V 拼在历史后面；mask 的对角线要按历史和当前长度偏移；返回新的缓存。加分点是讲清为什么只缓存 K、V，因为 Q 只用当前这一步。

答：与 Q74 相同，但面试常要求**合并 QKV 投影 + 支持 KV Cache**，更能体现工程能力：

```python
class CachedMHA(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.h, self.d_k = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, cache=None):
        # x: (B, T, D); cache: (k, v) each (B, h, S, d_k) or None
        B, T, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=-1)
        q = q.view(B, T, self.h, self.d_k).transpose(1, 2)
        k = k.view(B, T, self.h, self.d_k).transpose(1, 2)
        v = v.view(B, T, self.h, self.d_k).transpose(1, 2)
        if cache is not None:
            k = torch.cat([cache[0], k], dim=2)     # 拼历史
            v = torch.cat([cache[1], v], dim=2)
        new_cache = (k, v)
        # 因果 mask：当前 query 可看全部历史 + 自己
        Tq, Tk = q.shape[2], k.shape[2]
        mask = torch.triu(torch.ones(Tq, Tk, dtype=torch.bool,
                                     device=x.device), diagonal=Tk - Tq + 1)
        s = q @ k.transpose(-2, -1) / self.d_k ** 0.5
        s = s.masked_fill(mask, torch.finfo(s.dtype).min)
        out = (s.softmax(-1) @ v).transpose(1, 2).reshape(B, T, D)
        return self.proj(out), new_cache
```

**加分点：** 说明 KV Cache 的 KV 拼接、mask 的偏移（历史长度）、以及为什么 Q 不缓存。

---

## Q76：用 PyTorch 写一个 self-attention。（字节跳动 / 阿里巴巴 / 理想）

> [!NOTE]
> - **锚点**：三个线性层投 QKV → 点积除根号 d → 可选 mask → softmax → 乘 V
> - **15 秒**：最小单头版本，定义三个无 bias 线性层分别得到 Q、K、V。Q 乘 K 转置除以维度的平方根打分，可选 mask 后 softmax，再乘 V 输出。要改成因果就加 triu 上三角 mask；改多头就加 reshape；加残差和 LayerNorm 就是 x 加注意力输出再过 LN。复杂度 n 方 d。

答：最小自注意力（单头）：

```python
import torch
import torch.nn as nn

class SelfAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)

    def forward(self, x, mask=None):
        # x: (B, T, D)
        q, k, v = self.q(x), self.k(x), self.v(x)
        scores = q @ k.transpose(-2, -1) / (x.size(-1) ** 0.5)
        if mask is not None:
            scores = scores.masked_fill(mask, float("-inf"))
        attn = scores.softmax(dim=-1)
        return attn @ v
```

**追问：如何改成因果？** 加 `torch.triu(ones, 1)` 的 mask；如何改成多头？加 reshape；如何加残差/LN？`x + attn(x)` 后 LN。

---

## Q77：实现 Grouped Query Attention。（腾讯）

> [!NOTE]
> - **锚点**：h 个 Q 头共享 g 组 KV → repeat_interleave 复制 → KV Cache 降为 g/h → g=h 是 MHA，g=1 是 MQA
> - **15 秒**：GQA 让 h 个 query 头共享 g 组 KV 头。Q 投影保持全维度，K、V 只投出 g 组，然后用 repeat_interleave 把每组 KV 复制给连续的几个 Q 头，其余不变。参数量里 W_K、W_V 降到 d 乘 g 乘 d_k，KV Cache 从 h 份降到 g 份，显存和带宽同步降。g 等于 h 退化为 MHA，g 等于 1 是 MQA。

答：GQA 让 $`h`$ 个 query 头共享 $`g`$ 组 KV（$`1 < g < h`$），KV Cache 降为 $`g/h`$：

```python
class GQA(nn.Module):
    def __init__(self, d_model, n_q_heads, n_kv_heads):
        super().__init__()
        assert n_q_heads % n_kv_heads == 0
        self.hq, self.hkv = n_q_heads, n_kv_heads
        self.d_k = d_model // n_q_heads
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, n_kv_heads * self.d_k, bias=False)
        self.wv = nn.Linear(d_model, n_kv_heads * self.d_k, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        B, T, D = x.shape
        q = self.wq(x).view(B, T, self.hq, self.d_k).transpose(1, 2)
        k = self.wk(x).view(B, T, self.hkv, self.d_k).transpose(1, 2)
        v = self.wv(x).view(B, T, self.hkv, self.d_k).transpose(1, 2)
        # 每个 kv 头复制给 hq/hkv 个 q 头
        rep = self.hq // self.hkv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        s = (q @ k.transpose(-2, -1)) / self.d_k ** 0.5
        out = (s.softmax(-1) @ v).transpose(1, 2).reshape(B, T, D)
        return self.wo(out)
```

**要点：**

- `repeat_interleave` 让第 $`i`$ 组 KV 服务连续的 $`h_q/h_{kv}`$ 个 Q 头；
- 参数量：$`W_Q`$ 为 $`d^2`$，$`W_K/W_V`$ 各 $`d \cdot g d_k = d^2 g/h`$；
- 推理收益：KV Cache 从 $`h`$ 份降到 $`g`$ 份，显存和带宽同步下降；
- 质量：$`g=h`$ 退化为 MHA，$`g=1`$ 为 MQA；Llama 2 70B 用 $`g=8, h=64`$。

---


# 四、位置编码

## Q78：位置编码的作用是什么，为什么需要它？（腾讯 / 商汤 / 滴滴）

> [!NOTE]
> - **锚点**：自注意力置换等变 → 分不清词序 → 注入位置信号 → 能感知顺序和距离 → 否则退化成词袋
> - **15 秒**：自注意力是置换等变的，打乱输入输出只是跟着打乱，模型分不清我打你和你的差别，所以它本身没有顺序概念。位置编码给每个位置一个可区分的信号，让注意力感知顺序和距离。没有它模型退化成词袋加注意力池化，语序、句法全丢，对生成任务几乎致命。

答：自注意力是**置换等变**的：打乱输入顺序，输出只是跟着打乱，模型无法区分「我 打 你」和「你 打 我」。

位置编码给每个位置一个可区分的信号，使注意力能够感知顺序与距离。形式上是给 token 表示加上（或旋转）位置向量：

```math
x_i' = x_i + p_i
```

**没有位置编码会怎样：** 模型退化成词袋 + 注意力池化，语序、句法、指代全部丢失；对生成任务几乎是致命的。

**追问：位置编码放在哪一层？** 标准做法是加在输入 embedding 上（每层共享）；RoPE 则作用在每层的 q/k 上，相当于每层都注入相对位置。

---

## Q79：有哪些位置编码？各自的异同是什么？（字节跳动 / 百度 / 美团）

> [!NOTE]
> - **锚点**：绝对答我在第几位 → 相对答相距多远 → 加性、旋转、bias 三种注入 → 外推 ALiBi 最强
> - **15 秒**：常见有正弦绝对、可学习绝对、相对 bias 如 T5、RoPE 旋转、ALiBi 线性惩罚、NoPE 不加。核心差异是绝对回答我在第几位、相对回答我们相距多远；注入方式上，绝对编码是加性改变表示，RoPE 只改 q 乘 k 的相对相位，bias 只改 logits。外推能力大致是 ALiBi 最好，其次是配合缩放的 RoPE。

答：

| 类型 | 代表 | 方式 | 特点 |
|---|---|---|---|
| 正弦绝对 | 原始 Transformer | 固定 sin/cos 加到 embedding | 无参数、可外推一点 |
| 可学习绝对 | BERT、GPT-2 | 位置 embedding 表 | 简单、受最大长度限制 |
| 相对 bias | T5、DeBERTa | 注意力 logits 加相对距离 bias | 泛化好、参数少 |
| RoPE | Llama、Qwen、GPT-NeoX | 旋转 q/k | 相对、无参数、长上下文友好 |
| ALiBi | BLOOM、Mosaic | logits 减线性距离惩罚 | 无需训练即可外推 |
| NoPE | 部分研究 | 不加位置 | 依赖因果 mask 隐式编码 |

**异同核心：**

- 绝对编码回答「我在第几位」；相对编码回答「我们相距多远」。
- 加性（add）改变表示；乘性/旋转（RoPE）只改变 q·k 的相对相位；bias 只改 logits。
- 外推能力：ALiBi > RoPE（配合缩放）> 正弦 > 可学习绝对。

---

## Q80：Transformer 里怎么处理位置信息？（快手 / 拼多多 / 理想）

> [!NOTE]
> - **锚点**：原始用正弦 sin/cos → 加在 embedding → 偶维 sin 奇维 cos → 频率从高到低 → 后续演化 RoPE
> - **15 秒**：原始 Transformer 用正弦位置编码，直接加到 token embedding 上，偶数维用 sin、奇数维用 cos，频率从高到低，每个位置得到一个 d 维向量。后续 BERT、GPT-2 改成可学习，T5 用相对 bias 加在 logits，Llama、Qwen 用 RoPE 旋转 q、k，长上下文再加位置插值或 YaRN。相加会有混叠，但模型能学会分离。

答：原始 Transformer 用**正弦位置编码**，直接加到 token embedding 上：

```math
PE_{(pos,2i)} = \sin\left(\frac{pos}{10000^{2i/d}}\right),\qquad
PE_{(pos,2i+1)} = \cos\left(\frac{pos}{10000^{2i/d}}\right)
```

每个位置得到一个 $`d`$ 维向量，偶数维 sin、奇数维 cos，频率从高到低。

后续演化：

- BERT/GPT-2：改为**可学习**的位置 embedding；
- T5：相对位置 bias 加到注意力 logits；
- Llama/Qwen：**RoPE** 旋转 q/k；
- 长上下文：RoPE + 位置插值/YaRN/NTK 缩放。

**追问：位置编码和 token embedding 相加会不会冲突？** 会有混叠，但模型能学会分离；也有 concat、gate 等替代，主流仍是相加。

---

## Q81：为什么 Transformer 的位置编码用正弦余弦？（字节跳动 / 阿里巴巴 / 快手）

> [!NOTE]
> - **锚点**：偏移可线性变换 → 相对位置易学 → 无参数可外推 → 多频率覆盖长短距离 → 现被 RoPE 取代
> - **15 秒**：原始论文给了三个理由：一是相对位置可线性表示，任意偏移 k 都能由固定线性变换得到，模型容易学相对距离；二是无参数，不受训练长度限制，理论上能外推；三是多频率覆盖，短波长区分近邻、长波长区分远距离。但它实际外推有限，现在被 RoPE 取代。

答：原始论文给出三个理由：

1. **相对位置可线性表示**：对任意偏移 $`k`$，$`PE_{pos+k}`$ 可由 $`PE_{pos}`$ 经固定线性变换得到，模型容易学「相对距离」。
2. **无参数、可外推到更长序列**：频率固定，不受训练长度限制（虽然实际外推有限）。
3. **多频率覆盖**：不同维度对应不同波长，短波长区分邻近位置，长波长区分远距离。

**追问：那为什么现在不用了？** 正弦编码的外推能力有限，且与内容表示混在一起；RoPE 把相对位置直接编码进注意力内积，效果更好、更适合长上下文，因此成为主流。

---

## Q82：绝对位置编码和相对位置编码有什么区别？（腾讯 / 小红书 / 字节跳动）

> [!NOTE]
> - **锚点**：绝对编位置索引 → 相对编距离 → 绝对平移不变性差 → 相对外推好 → RoPE 实现绝对、效果相对
> - **15 秒**：绝对编码编的是位置索引，比如正弦和可学习 embedding；相对编码编的是距离 i 减 j，比如 T5 bias、RoPE、ALiBi。绝对编码训练只见过 0 到 L 的位置，超长就没对应向量，平移不变性差；相对编码天然匹配语言里的相对距离，外推更好。RoPE 算介于两者之间，编码时用绝对位置，但注意力内积只依赖距离。

答：

| | 绝对位置编码 | 相对位置编码 |
|---|---|---|
| 编码对象 | 位置索引 $`i`$ | 距离 $`i-j`$ |
| 代表 | 正弦、可学习 embedding | T5 bias、RoPE、ALiBi |
| 平移不变性 | 无 | 有（关注相对关系） |
| 外推 | 差（未见位置） | 较好 |
| 参数 | 无/有 | 无/少量 |

**绝对编码的问题：** 训练时只见过 $`[0, L)`$ 的位置，推理超出长度就没有对应向量；且「第 5 位」的绝对信息对语义未必有用。

**相对编码的优势：** 语言规律更多是相对距离（相邻、隔几个词），相对编码天然匹配；RoPE 还保持了绝对位置的相位，兼顾两者。

**追问：RoPE 算绝对还是相对？** 编码时用绝对位置 $`m,n`$ 旋转，但注意力内积只依赖 $`m-n`$，所以「实现是绝对、效果是相对」。

---

## Q83：为什么用 RoPE 而不用绝对位置编码？RoPE 能表示绝对位置信息吗？（商汤 / 腾讯 / 百度）

> [!NOTE]
> - **锚点**：内积只依赖相对位移 → 无参数、调 θ 和插值扩上下文 → 旋转保范数，相位间接携带绝对位置
> - **15 秒**：用 RoPE 是因为旋转后内积只依赖相对位移 n 减 m，注意力天然感知距离；无参数、调 θ 或插值可扩长上下文；旋转保范数数值稳定。它也能表示绝对位置但很间接：旋转后的 q 携带位置相位，可打分对绝对位置不敏感，需要时得额外加 bias。

答：

**为什么用 RoPE：**

1. **相对性**：$`\langle R_m q, R_n k\rangle`$ 只依赖 $`m-n`$，注意力天然感知距离；
2. **无参数**：不增加 embedding 表；
3. **长度友好**：可通过调整 $`\theta`$ 或插值扩展到更长上下文；
4. **数值稳定**：旋转保范数，$`\|R_m q\|=\|q\|`$；
5. **兼容线性注意力**：旋转矩阵可结合。

**能表示绝对位置吗？** 能，但方式是间接的：$`q_m`$ 的相位携带 $`m`$ 的信息，单项 $`R_m q`$ 依赖绝对位置；只是注意力打分对绝对位置不敏感。若任务需要绝对位置（如某些结构化任务），可通过额外 bias 或可学习编码补充。

---

## Q84：RoPE 的核心原理和结构是什么？（腾讯 / 字节跳动 / 美团）

> [!NOTE]
> - **锚点**：d 维两两分组 → 每对按位置旋转 mθ → θ 随维度指数衰减 → 内积只剩 n-m → 旋转保范数
> - **15 秒**：把 d 维向量两两分组，每组当二维向量，按位置 m 旋转角度 m 乘 θ_i，θ_i 是 10000 的负二 i 除以 d 次方。对 q 用 m 旋转、对 k 用 n 旋转，旋转矩阵的转置相乘后等于按 n 减 m 旋转一次，所以注意力内积只依赖相对位置。旋转保范数，实现上预计算 cos、sin 表。

答：把 $`d`$ 维向量两两分组，每组看作一个二维向量，按位置 $`m`$ 旋转角度 $`m\theta_i`$：

```math
R_{m,i} = \begin{pmatrix}
\cos m\theta_i & -\sin m\theta_i\\
\sin m\theta_i & \cos m\theta_i
\end{pmatrix},
\qquad \theta_i = 10000^{-2i/d}
```

对 q/k 做旋转：

```math
q_m' = R_m q_m,\qquad k_n' = R_n k_n
```

注意力打分：

```math
(q_m')^{\top} k_n' = q_m^{\top} R_m^{\top} R_n k_n = q_m^{\top} R_{n-m} k_n
```

**关键性质：** 内积只依赖相对位置 $`n-m`$，且旋转保范数、不改变向量长度。

**实现：** 预计算 cos/sin 表；对相邻两维做 $`(x_{2i}, x_{2i+1})`$ 的旋转；或用复数乘法。LLaMA 采用「相邻维」布局，GPT-NeoX 采用「前后半维」布局，两者等价但需与权重排列一致。

---

## Q85：RoPE 相比正弦位置编码有哪些优势？（腾讯）

> [!NOTE]
> - **锚点**：相对位置内建 → 无参数 → 旋转保范数 → θ 和插值可扩展 → 不动残差流兼容 FlashAttention
> - **15 秒**：优势有几个：内积直接就是相对位移的函数，不用模型自己从绝对编码推断；无参数不占位置表；旋转保范数，不会因位置变大而尺度漂移；可以通过调 θ、插值、YaRN 扩展长上下文；作用于 q、k，不改 value 和残差流，兼容 FlashAttention；相对位移越大高频分量越去相关，注意力自然衰减。

答：

1. **相对位置内建**：内积直接是相对位移的函数，不需要模型自己从绝对编码里推断。
2. **无参数、无额外 embedding**：不占词表/位置表空间。
3. **保范数**：旋转不改变 q/k 的模长，数值稳定，不会因位置增大而尺度漂移。
4. **长上下文可扩展**：改 $`\theta`$、插值、NTK/YaRN 都能延长有效窗口；正弦编码缺少这种可控旋钮。
5. **与注意力结构解耦**：作用在 q/k 上，不动 value 和残差流，兼容 FlashAttention。
6. **衰减性**：相对位移越大，内积的高频分量去相关，注意力自然衰减（类似先验）。

---

## Q86：RoPE 在长上下文场景下会遇到什么问题，怎么解决？（百度 / 腾讯）

> [!NOTE]
> - **锚点**：高频外推 OOD、注意力稀释 → PI 压缩、NTK 改 θ → YaRN 分段
> - **15 秒**：长上下文有两问题：高频维度超出训练范围后旋转过快，q 乘 k 分布偏移成 OOD；序列变长 softmax 分母变大，远距离信息被稀释。解法：位置插值 PI 把位置压回训练范围；NTK 按频率调 θ；YaRN 在 NTK 上加温度缩放和分段频率。外推不免费，通常要长文本校准。

答：**问题：**

1. **频率外推**：训练只见过 $`[0,L)`$，超出后高频维度旋转过快，q·k 分布偏移（OOD）。
2. **注意力稀释**：序列变长，softmax 分母变大，远距离信息被平均掉。
3. **位置插值失真**：直接拉伸位置会让相邻 token 的角度差变小，模型分不清近邻。

**解决方案：**

| 方法 | 做法 | 特点 |
|---|---|---|
| Position Interpolation (PI) | 把位置 $`m`$ 线性压缩到训练范围内 | 简单，需少量微调 |
| NTK-aware | 按频率调整 $`\theta`$，低频少缩、高频多缩 | 无需训练即可外推 |
| YaRN | NTK + 温度缩放 + 分段频率 | 长上下文效果好，Qwen 采用 |
| Dynamic NTK | 推理时按实际长度动态调 $`\theta`$ | 自适应 |
| LongRoPE | 非均匀位置插值 + 渐进扩展 | 超长上下文 |
| 继续预训练 | 长文本数据上继续训 | 最稳但贵 |

**答题顺序：** 先说「高频 OOD + 注意力稀释」，再说 PI → NTK → YaRN 的演进，最后点出「外推不是免费的，通常需要少量长文本校准」。

---

## Q87：为什么说 RoPE 理论上可以外推？（腾讯）

> [!NOTE]
> - **锚点**：内积等于距离函数、与绝对位置无关 → 平移不变、理论上可泛化 → 实践高频 OOD
> - **15 秒**：因为打分只依赖相对位移，旋转后内积是只含 n 减 m 的函数，与绝对位置无关，平移不改变结果，所以理论上见过相应距离模式就能外推。但训练见过的距离有限，超长相位组合是 OOD，高频维周期短会混叠，实际还要 PI、NTK、YaRN 或继续训练。

答：因为注意力打分只依赖相对位移：

```math
\langle R_m q, R_n k\rangle = f(n-m)
```

函数形式与绝对位置 $`m`$ 无关，所以「把序列整体平移」不改变结果；理论上，只要相对距离的模式在训练中出现过，就能泛化到更长序列。

**但「理论上」不等于「实践上」：**

- 训练时相对距离范围有限，超长距离的相位组合是 OOD；
- 高频维度的周期短，长距离会混叠；
- softmax 的归一化随长度变化。

所以实际外推需要 PI/NTK/YaRN 等缩放，或继续训练。面试时把「理论相对性」和「实践频率 OOD」分开说，最稳。

---

## Q88：RoPE 和 ALiBi 两种相对位置编码的原理分别是什么？（京东）

> [!NOTE]
> - **锚点**：RoPE 旋转 q、k → ALiBi 在 logits 加线性负偏置 → 每头斜率不同 → 相同点是相对 → ALiBi 外推更自然
> - **15 秒**：相同点是两者都在编码相对位置。差异是 RoPE 通过旋转 q、k，把位置乘性注入表示，内积只依赖相对位移，无参数，但外推要靠缩放；ALiBi 不改 q、k，直接在注意力 logits 上减距离乘斜率，每头斜率不同，距离越远惩罚越大。ALiBi 外推天然更好但长距离衰减太强，RoPE 被 Llama、Qwen 广泛使用。

答：

**RoPE：** 旋转 q/k，使内积依赖相对位移（Q84）；位置信息进入表示，属于「乘性相对编码」。

**ALiBi（Attention with Linear Biases）：** 不修改 q/k，直接在注意力 logits 上加一个与距离成正比的负偏置：

```math
\text{score}_{ij} = q_i^{\top}k_j - m\,(i-j)
```

其中 $`m`$ 是每个头固定的斜率（不同头不同，几何级数分布）。距离越远惩罚越大，鼓励局部注意力。

**对比：**

| | RoPE | ALiBi |
|---|---|---|
| 注入位置 | q/k 旋转 | logits 加 bias |
| 参数 | 无 | 每头一个斜率（固定） |
| 外推 | 需缩放/微调 | 天然较好 |
| 长距离 | 相对衰减 | 线性惩罚，衰减更强 |
| 使用 | Llama/Qwen | BLOOM、MosaicML |

**追问：ALiBi 为什么能外推？** 偏置是距离的线性函数，训练时见过的斜率在更长序列上仍然成立，不会出现「未见位置」问题；但过强惩罚可能损害长距离依赖。

---

## Q89：M-RoPE 比原来的 RoPE 有什么改进？（京东）

> [!NOTE]
> - **锚点**：拆成时间、高、宽三份 → 文本共用位置 id、图像二维坐标 → 视频加帧号，支持任意分辨率
> - **15 秒**：M-RoPE 把位置拆成时间、高、宽分别旋转。文本 token 三分量共用同一位置 id，退化为普通 RoPE；图像按 patch 二维坐标编高宽、时间固定；视频再加帧索引。这样图像、视频结构被显式编码，支持任意分辨率，代价是构造更复杂。

答：M-RoPE（Multimodal RoPE，Qwen2-VL 使用）把位置维度拆成 **时间、高度、宽度** 三个分量，分别旋转：

- 文本 token：三个分量共用同一个位置 id（退化为普通 RoPE）；
- 图像 token：高度/宽度分量按 patch 的二维坐标编码，时间分量固定；
- 视频 token：再加时间帧索引。

这样多模态输入的位置结构（2D 图像、3D 视频）被显式编码，模型能理解「同一帧的上下左右」和「不同帧的先后」。

**相比普通 RoPE：**

1. 支持任意分辨率的图像/视频，不依赖固定 patch 数；
2. 文本与视觉共享位置空间，便于统一建模；
3. 长视频的时间外推更自然。

**代价：** 位置 id 的构造更复杂，需要按模态分别生成；实现上要维护三组 cos/sin。

---

## Q90：BERT 和 Transformer 的位置编码有什么区别？（字节跳动 / 百度）

> [!NOTE]
> - **锚点**：正弦固定 → 可学习 embedding → 无参数对 768×512 参数 → 固定 512 限制 → 预训练长度固定
> - **15 秒**：原始 Transformer 用正弦固定编码，无参数，理论上无长度上限，还有一点外推；BERT 改成可学习的位置 embedding，加 512 乘 768 个参数，并且和 token、segment embedding 相加。因为位置表固定 512，BERT 最长只能 512，超出没有定义。改可学习是因为预训练长度固定，更灵活，效果相当或略好。

答：

| | 原始 Transformer | BERT |
|---|---|---|
| 类型 | 正弦固定编码 | 可学习位置 embedding |
| 参数 | 无 | $`512 \times 768`$ |
| 最大长度 | 理论无上限 | 固定 512 |
| 注入方式 | 加到 embedding | 加到 token + segment embedding |
| 外推 | 有一定外推 | 超出 512 无定义 |

**为什么 BERT 改可学习：** 预训练数据固定、长度固定（512），可学习编码更灵活；实验上效果相当或略好。

**追问：BERT 为什么限制 512？** 位置 embedding 表固定 512；且预训练成本随长度平方增长。后续 Longformer/BigBird 用稀疏注意力扩展。

---

## Q91：Qwen、Llama 这些模型用的是什么位置编码，有什么优势？（商汤 / 美团 / 阿里巴巴）

> [!NOTE]
> - **锚点**：主流 RoPE → Llama 1、2 是 1e4 → Llama 3 提到 5e5 → Qwen 配 YaRN → 多模态演进 M-RoPE
> - **15 秒**：主流用 RoPE，长上下文版本配 YaRN 或动态 NTK。Llama 1、2 的 θ 是 1e4，上下文 4k；Llama 3 把 θ 提到 5e5，支持 8k 到 128k；Qwen2 是 RoPE 加 YaRN；DeepSeek 在 MLA 里用解耦 RoPE。优势是相对位置、无参数、保范数，θ 可调好扩展长上下文，兼容 FlashAttention 和 KV Cache，还能扩展成 M-RoPE。

答：**主流用 RoPE，长上下文版本配合 YaRN/动态 NTK。**

- **Llama 1/2**：RoPE，$`\theta=10000`$，上下文 4k；
- **Llama 3**：RoPE，$`\theta`$ 提高到 500000，支持 8k/128k；
- **Qwen2**：RoPE + YaRN，支持 32k/128k；
- **Qwen2-VL**：M-RoPE，支持图像/视频；
- **DeepSeek**：RoPE（MLA 中 decoupled RoPE，单独保留位置维度）。

**优势：**

1. 相对位置、无参数、保范数；
2. $`\theta`$ 可调，长上下文扩展方便；
3. 与 FlashAttention、KV Cache 兼容；
4. 多模态可扩展为 M-RoPE。

**面试加分：** 能说出「Llama 3 把 θ 从 1e4 提到 5e5」和「Qwen 用 YaRN」，说明关注过真实配置。

---

# 五、BERT 与 GPT

## Q92：BERT 的基本原理是什么？（滴滴 / 腾讯 / 美团）

> [!NOTE]
> - **锚点**：Encoder-only → 双向注意力 → MLM 加 NSP 预训练 → 下游加分类头微调 → CLS 聚句表示
> - **15 秒**：BERT 是 Encoder-only 的预训练模型。结构是多层 Transformer Encoder，双向注意力；预训练用 MLM 掩码语言模型加 NSP 下一句预测；下游任务加分类头全参微调；每个 token 输出上下文向量，CLS 位聚合句级表示。核心思想是用大规模无标注语料学双向上下文表示再迁移下游，打破了单向语言模型限制。

答：BERT 是 **Encoder-only** 的预训练语言模型：

1. **结构**：多层 Transformer Encoder，双向注意力；
2. **预训练**：MLM（掩码语言模型）+ NSP（下一句预测）；
3. **微调**：在下游任务上加分类头，全参数微调；
4. **表示**：每个 token 输出上下文向量，`[CLS]` 聚合句级表示。

**核心思想：** 用大规模无标注语料学「双向上下文表示」，再迁移到下游；打破了此前单向语言模型的限制。

**一句话：** 「完形填空 + 句子关系判断，预训练一个双向编码器。」

---

## Q93：BERT 和 Transformer 分别是什么，有什么区别？（美团 / 字节跳动 / 快手）

> [!NOTE]
> - **锚点**：Transformer 是编解码架构 → BERT 只取编码器 → 相同点是 Attention 和残差结构 → 关键差异注意力方向 → 选型看生成还是理解
> - **15 秒**：Transformer 是 2017 年提出的 Encoder-Decoder 架构，用于机器翻译；BERT 是 2018 年基于 Transformer Encoder 的预训练模型，只取编码器、双向、用 MLM 预训练。相同点都是堆叠自注意力加前馈；关键差异是 Transformer 解码器因果、BERT 全双向，目标是 seq2seq 对掩码重建加 NSP，位置编码一个是正弦一个是可学习。做理解选 BERT，做生成选 Transformer 解码器。

答：

- **Transformer** 是 2017 年提出的 Encoder-Decoder 架构（机器翻译）。
- **BERT** 是基于 Transformer **Encoder** 的预训练模型（2018），只取编码器，双向，MLM 预训练。

| 维度 | Transformer | BERT |
|---|---|---|
| 架构 | Encoder-Decoder | Encoder-only |
| 注意力 | 编码双向、解码因果 | 全双向 |
| 目标 | 序列到序列 | 掩码重建 + NSP |
| 位置编码 | 正弦 | 可学习 |
| 用途 | 翻译等 seq2seq | 理解类任务 |
| 层数 | 6+6 | 12/24 |

**关系：** BERT 是 Transformer Encoder 的「预训练 + 微调」范式应用，不是新架构。

---

## Q94：请介绍 BERT 的模型架构、输入 Embedding 的组成。（京东 / 快手 / 字节跳动）

> [!NOTE]
> - **锚点**：多层 Encoder → base 12 层 768 维、large 24 层 1024 维 → Token 加 Segment 加 Position → CLS 和 SEP 分隔 → 过 LN 进编码器
> - **15 秒**：架构是多层 Transformer Encoder。base 是 12 层、768 维、12 头、110M 参数；large 24 层、1024 维、16 头、340M。输入以 CLS 开头、句子间用 SEP 分隔，三段 embedding 相加：WordPiece 的 token embedding 词表约 30522，segment 区分 A、B 两句，可学习 position 最大 512。相加后过 LayerNorm 和 Dropout 进编码器，CLS 输出做句级任务。

答：**架构：** $`L`$ 层 Transformer Encoder；BERT-base：12 层、768 维、12 头、110M；BERT-large：24 层、1024 维、16 头、340M。

**输入：**

```text
[CLS] 我 爱 学 习 [SEP] 我 喜 欢 编 程 [SEP]
```

三段 embedding 相加：

```math
E = E_{\text{token}} + E_{\text{segment}} + E_{\text{position}}
```

| 组成 | 说明 |
|---|---|
| Token embedding | 词表 30522，WordPiece |
| Segment embedding | 区分句子 A/B，2 种 |
| Position embedding | 可学习，最大 512 |

之后过 LayerNorm + Dropout，再进 Encoder。

**输出：** 每个位置一个向量；`[CLS]` 用于句级任务，其他位置用于 token 级任务。

---

## Q95：BERT 的预训练任务有哪些，细节是什么？（科大讯飞 / 字节跳动 / 腾讯）

> [!NOTE]
> - **锚点**：MLM 选 15% → 80/10/10 替换 → NSP 预测下一句 → 损失算在被遮位置 → RoBERTa 弃 NSP
> - **15 秒**：两个任务。MLM 随机选 15% 的 token 作预测目标，其中 80% 换 MASK、10% 换随机词、10% 保持不变，损失只在这些位置算；NSP 输入句对，一半真实连续一半随机，用 CLS 输出做二分类。为什么 80/10/10，是因为全用 MASK 会让预训练和微调输入分布不一致，随机替换和不变防止模型只依赖 MASK 走捷径。后续 RoBERTa 发现 NSP 无益去掉了。

答：两个任务：

**1. MLM（Masked Language Model）：**

- 随机选 15% 的 token 作为预测目标；
- 其中 80% 替换为 `[MASK]`，10% 替换为随机 token，10% 保持不变；
- 模型预测原 token，损失只在这些位置计算。

**2. NSP（Next Sentence Prediction）：**

- 输入句对 (A, B)，50% 是真实连续句，50% 是随机句；
- 用 `[CLS]` 输出做二分类。

**为什么 80/10/10：** 若全用 `[MASK]`，预训练与微调输入分布不一致（微调没有 `[MASK]`）；随机替换和保持不变让模型不能只依赖 `[MASK]` 这个捷径。

**后续：** RoBERTa 发现 NSP 无益并移除；ALBERT 用 SOP 替代；ELECTRA 用替换检测（RTD）更高效。

---

## Q96：BERT 的掩码语言模型机制是怎么工作的？（快手）

> [!NOTE]
> - **锚点**：随机选 15% → 80/10/10 破坏 → 双向编码器还原、被选位置算交叉熵 → 对比 GPT 单向
> - **15 秒**：随机选 15% 位置，按 80/10/10 换成 MASK、随机词或不变；整句过双向编码器，被遮位置仍参与注意力但看不到自己；只在被选位置算交叉熵。和 GPT 用左侧预测下一词不同，MLM 用左右两侧还原被遮词，所以双向、适合理解。

答：对输入序列随机选 15% 的位置做破坏，让模型根据**双向上下文**还原：

1. 选中位置按 80/10/10 处理（`[MASK]`/随机词/原词）；
2. 整句过 Encoder（被 mask 的位置也参与注意力，但看不到自己）；
3. 在被选位置的输出上接词表分类头，算交叉熵；
4. 反向传播只更新这些位置的预测损失。

**与自回归的区别：** GPT 用左侧上下文预测下一个词；MLM 用左右两侧预测被遮词，因此是双向的，适合理解但不直接支持生成。

**追问：为什么只 mask 15%？** 太高则上下文不足、训练信号噪声大；太低则训练效率低。15% 是经验折中。

---

## Q97：BERT 中的注意力机制、公式、参数矩阵分别是怎样的？（知乎）

> [!NOTE]
> - **锚点**：全双向注意力 → QKᵀ/√d_k → softmax → 乘 V → 多头拼接
> - **15 秒**：BERT 跟标准 Transformer 公式一样，只是全双向，只有 padding mask 没有 causal mask。每头 QKᵀ 除根号 d_k，softmax 乘 V，多头拼接再乘 W_O。base 是 12 头每头 64 维，四个投影矩阵各 768 方。

答：与标准 Transformer 相同，只是全双向：

```math
\text{head}_i = \text{softmax}\left(\frac{QW_Q^i (KW_K^i)^{\top}}{\sqrt{d_k}}\right)VW_V^i
```

```math
\text{MHA} = \text{Concat}(\text{head}_1,\dots,\text{head}_{12})W_O
```

BERT-base 每层：

| 矩阵 | 形状 | 参数量 |
|---|---|---|
| $`W_Q,W_K,W_V,W_O`$ | $`768\times768`$ | 各 589,824 |
| 合计 | | 2,359,296 |

**注意：** BERT 的注意力没有 causal mask，只有 padding mask；`[CLS]` 和 `[SEP]` 也参与注意力。

**追问：BERT 的注意力是几头？** base 12 头，每头 64 维；large 16 头，每头 64 维。

---

## Q98：BERT 的参数量怎么计算？（商汤 / 美团）

> [!NOTE]
> - **锚点**：每层约 12d² → 乘层数 L → 加 embedding Vd → 再算输出层
> - **15 秒**：BERT-base 约 1.1 亿。每层 attention 四个 768 方、FFN 两个 768 乘 3072，约 7M，乘 12 层约 85M。token embedding 约 23M，加位置句段约 109M。输出层和 embedding 共享就不另算。它成立靠两条：一是每层约 12d²，二是 embedding 与输出共享权重只算一次，漏任一项都会偏差很大。

答：以 BERT-base 为例（$`V=30522, d=768, L=12, d_{ff}=3072`$）：

| 部分 | 计算 | 参数量 |
|---|---|---|
| Token embedding | $`30522\times768`$ | 23.44M |
| Position embedding | $`512\times768`$ | 0.39M |
| Segment embedding | $`2\times768`$ | 0.0015M |
| 每层 attention | $`4\times768^2`$ | 2.36M |
| 每层 FFN | $`2\times768\times3072`$ | 4.72M |
| 每层 LN（2 个） | $`2\times2\times768`$ | 0.003M |
| 12 层合计 | $`12\times7.08M`$ | 84.9M |
| Embedding LN | — | ~0.001M |
| **总计** | | **≈109M** |

**口诀：** 每层约 $`12d^2`$，embedding 约 $`Vd`$；$`12\times12\times768^2 \approx 85M`$，加 embedding 得 110M。

**追问：输出层参数？** 若与 token embedding 共享（weight tying），不额外计；不共享则再加 $`Vd`$。

---

## Q99：BERT 相比原始 Transformer 做了哪些优化？（美团）

> [!NOTE]
> - **锚点**：只留 Encoder → 去 causal mask → 可学习位置 → GELU → MLM+NSP
> - **15 秒**：BERT 只取 Encoder，去掉解码器。注意力全双向无 causal mask；位置编码改可学习、最长 512。加 CLS、SEP 和 segment embedding 区分句对，激活换 GELU，预训练用 MLM 加 NSP。没有 decoder，不能直接生成。

答：

1. **只取 Encoder**：去掉解码器，专注理解。
2. **双向注意力**：无 causal mask，每个位置可看全句。
3. **可学习位置编码**：替代正弦编码，最大 512。
4. **GELU 激活**：替代 ReLU。
5. **`[CLS]`/`[SEP]` 特殊 token**：句级表示与句子分隔。
6. **Segment embedding**：区分句对。
7. **预训练目标**：MLM + NSP，替代 seq2seq 的交叉熵。
8. **Post-LN + 残差**：沿用原始结构。

**追问：BERT 有 decoder 吗？** 没有；所以不能直接做生成，需接 decoder 或用于理解/检索。

---

## Q100：BERT 和 RoBERTa 的区别是什么，RoBERTa 做了哪些改进？（商汤 / 字节跳动 / 美团）

> [!NOTE]
> - **锚点**：结构不变 → 动态 mask → 去 NSP → 更多数据更大 batch
> - **15 秒**：RoBERTa 结构几乎不动，只换训练配方。mask 改成每个 epoch 动态；去掉 NSP 只留 MLM；数据从 160G 扩到更多；batch 更大训更久，换 byte-level BPE 词表 50k。同样架构靠配方就能明显提升。

答：RoBERTa 是 BERT 的「训练配方优化版」，结构几乎不变：

| 改进 | 说明 |
|---|---|
| 动态 mask | 每个 epoch 重新随机 mask，而非预先生成固定 mask |
| 去掉 NSP | 实验发现 NSP 无益，改为纯 MLM + 连续句子 |
| 更多数据 | 160GB → 更大语料（CC-News、OpenWebText 等） |
| 更大 batch | 8k，训练更久 |
| Byte-level BPE | 更大词表（50k），跨语言/符号更鲁棒 |
| 更长训练 | 步数显著增加 |
| 超参 | Adam β2、学习率等调整 |

**结论：** 同样的架构，数据 + 训练策略就能显著提升；说明 BERT 的预训练配方不是最优。

**追问：RoBERTa 还有 NSP 吗？** 没有；输入是单句或跨文档拼接，不再做句对分类。

---

## Q101：BERT 有什么缺点，有哪些改进模型？（荣耀）

> [!NOTE]
> - **锚点**：定长 512 → MLM 不一致 → 静态 mask → 不能生成 → 各改进派系
> - **15 秒**：BERT 缺点：定长 512 长文要切；预训练见 MASK 下游见不到；NSP 弱；静态 mask 利用率低；Encoder-only 不能生成。改进上 RoBERTa 调配方，ALBERT 参数共享，ELECTRA 换 RTD，DeBERTa 解耦注意力，Longformer 支持长文。

答：**缺点：**

1. **固定 512 长度**：长文档需截断/滑窗。
2. **MLM 与微调不一致**：预训练见 `[MASK]`，下游见不到。
3. **NSP 效果弱**：RoBERTa 证明可去掉。
4. **静态 mask**：同一句每 epoch 掩码相同，利用率低。
5. **不能生成**：Encoder-only 不适合开放生成。
6. **计算重**：双向注意力 $`O(n^2)`$。

**改进：**

| 模型 | 改进 |
|---|---|
| RoBERTa | 动态 mask、去 NSP、更多数据 |
| ALBERT | 参数共享、矩阵分解 embedding、SOP |
| ELECTRA | 替换检测（RTD），训练更高效 |
| DeBERTa | 解耦注意力、相对位置增强 |
| SpanBERT | span 级掩码，适合抽取 |
| Longformer/BigBird | 稀疏注意力支持长文本 |
| DistilBERT | 蒸馏压缩 |

---

## Q102：BERT 处理超长文本怎么办？（京东）

> [!NOTE]
> - **锚点**：512 卡死 → 滑窗切块聚合 → 层次化或稀疏注意力 → 检索只喂相关片段
> - **15 秒**：四条路。最简单是滑窗，每 512 切块编码再 pooling，代价丢跨块依赖，重叠一般 64 到 128。要跨段推理就层次化或 Longformer、BigBird。问答检索用检索增强，只喂相关片段。按任务选。

答：四条路线：

1. **截断/滑窗**：按 512 切块，分别编码后聚合（max/mean/attention pooling）；简单但丢失跨块依赖。
2. **层次化**：先编码句子/段落，再对段落表示做上层 Transformer（如 hierarchical Transformer）。
3. **稀疏/高效注意力**：Longformer（滑窗 + 全局 token）、BigBird（滑窗 + 全局 + 随机）、Linformer（低秩）。
4. **检索增强**：先检索相关片段再输入（RAG 思路），避免全文进模型。

**选择：** 分类/抽取用滑窗 + 聚合即可；需要跨段推理用层次化或 Longformer；问答/检索用检索增强。

**追问：滑窗重叠多少？** 通常 64–128 token 重叠，保证边界语义连续，代价是重复计算。

---

## Q103：BERT 与 GPT 有什么区别？（科大讯飞 / 腾讯 / 百度）

> [!NOTE]
> - **锚点**：Encoder 双向完形 vs Decoder 自回归 → 理解 vs 生成 → 目标决定能力
> - **15 秒**：相同点都用 Transformer 大规模预训练。差异在方向：BERT 双向做 MLM，擅长理解检索；GPT 单向做下一 token，擅长生成和 few-shot。现在基座多用 GPT 式，通用于生成和扩展，但 BERT 在检索分类仍常用。

答：

| 维度 | BERT | GPT |
|---|---|---|
| 架构 | Encoder-only | Decoder-only |
| 注意力 | 双向 | 因果（单向） |
| 预训练 | MLM + NSP | 自回归下一 token |
| 擅长 | 理解、分类、检索 | 生成、对话、few-shot |
| 输入 | 可看全句 | 只看左侧 |
| 微调 | 分类头 | prompt / 指令微调 |
| 代表 | BERT、RoBERTa | GPT-3/4、Llama |

**本质：** 目标函数决定能力 —— 双向完形适合理解，自回归适合生成；GPT 的 scaling + prompting 让它成为通用基座。

**追问：为什么现在都用 GPT 式？** 统一目标、可生成、可 zero/few-shot、工程栈成熟；BERT 仍在检索/分类/嵌入场景大量使用。

---

## Q104：GPT 的原理是什么，结构上有什么特点？（美团 / 平安）

> [!NOTE]
> - **锚点**：Decoder-only → 因果 mask → next-token 预测 → 训练并行推理逐 token
> - **15 秒**：GPT 是 Decoder-only 自回归模型，全句概率拆成条件概率连乘。因果 mask 只看左边，GPT-2 起用前置 Norm，没有 cross-attention。训练整句并行，推理逐 token 靠 KV Cache。能力来自规模、指令微调和 RLHF。

答：GPT = **Decoder-only Transformer + 自回归语言模型**：

```math
p(x_1,\dots,x_n) = \prod_{t=1}^{n} p(x_t \mid x_{<t})
```

结构特点：

1. **因果 mask**：每个位置只能看左侧；
2. **Pre-LN**（GPT-2 起）：训练稳定；
3. **可学习位置编码**（GPT-1/2），GPT-3 后仍用可学习，现代开源多用 RoPE；
4. **无 cross-attention**：纯自注意力 + FFN；
5. **输出层与 embedding 共享**（部分版本）。

**训练：** 下一 token 预测，整句并行（teacher forcing）。
**推理：** 逐 token 自回归，KV Cache。

**关键能力来源：** 规模 + 指令微调 + RLHF；GPT-3 展示了 in-context learning。

---

## Q105：ELMo 和 GPT 的区别是什么？（小红书）

> [!NOTE]
> - **锚点**：LSTM vs Transformer → 双向拼接 vs 单向因果 → 冻结特征 vs 微调
> - **15 秒**：相同点都是 2018 年预训练范式开端。ELMo 用双向 LSTM 前后向分开训再拼接，当冻结特征用更好的词向量；GPT 用单向 Transformer，预训练后微调还能生成。一句话是 feature-based 对 fine-tuning 基座。

答：

| | ELMo（2018） | GPT（2018） |
|---|---|---|
| 结构 | 双向 LSTM | Transformer Decoder |
| 方向 | 前向/后向 LSTM 分别训练，拼接 | 单向因果 |
| 使用方式 | 特征提取（frozen） | 微调（fine-tune） |
| 表示 | 多层 LSTM 状态加权和 | 顶层/各层 |
| 时代 | 上下文词向量 | 预训练 + 微调范式 |

**核心区别：** ELMo 是「更好的词向量」，GPT 是「可微调的生成式预训练模型」；前者 feature-based，后者 fine-tuning-based。

**历史意义：** ELMo 证明上下文表示有效；GPT/BERT 用 Transformer 取代 LSTM，开启预训练时代。

---

## Q106：Word2Vec 和 BERT 的区别是什么？（高德）

> [!NOTE]
> - **锚点**：静态查表 → 一词一向量 → 上下文动态 → 多层 Transformer 混合
> - **15 秒**：相同点都给词学 embedding。关键是 Word2Vec 静态，一个词就一个向量，两种苹果分不开；BERT 上下文相关，多层 Transformer 按句子出不同表示能消歧。本质是静态和动态的区别。

答：

| | Word2Vec | BERT |
|---|---|---|
| 表示 | 静态词向量 | 上下文相关 |
| 结构 | 浅层（CBOW/Skip-gram） | 深层 Transformer |
| 同词多义 | 无法区分（「苹果」一个向量） | 按上下文区分 |
| 训练 | 局部窗口预测 | MLM/NSP 大规模预训练 |
| 使用 | 查表 | 微调/特征 |

**例子：** 「苹果手机」和「吃苹果」在 Word2Vec 里是同一个向量；BERT 输出不同表示。

**联系：** Word2Vec 是 embedding 层的起源；BERT 的 token embedding 仍可看作可学习的静态输入，但经过多层上下文混合后动态化。

---

## Q107：NLP 的发展路径是怎样的？（科大讯飞 / 理想）

> [!NOTE]
> - **锚点**：规则统计 → 词向量 RNN → Transformer → 预训练 → 大模型
> - **15 秒**：一条主线几个大跳。规则统计起步，词向量解决稀疏，RNN 建模序列，Transformer 解决长依赖和并行。之后预训练带来通用表示，Scaling 出现涌现，再靠 RLHF 对齐成可用大模型，现在走向多模态和 Agent。

答：一条主线：

```text
规则/专家系统
  → 统计学习（HMM/CRF、n-gram）
  → 词向量（Word2Vec/GloVe，2013）
  → 深度序列模型（RNN/LSTM/GRU，2014-2016）
  → Attention + Transformer（2017）
  → 预训练模型（ELMo 2018、GPT/BERT 2018）
  → 大模型（GPT-3 2020、ChatGPT 2022、开源 Llama 2023+）
  → 多模态/Agent/推理模型（2024-）
```

**每次跃迁的驱动力：**

- 词向量：分布式表示，解决稀疏；
- RNN：序列建模；
- Attention：长依赖 + 并行；
- 预训练：通用表示 + 迁移；
- Scaling：涌现能力；
- 对齐（RLHF/DPO）：可用性。

---

## Q108：LLM 架构和原始 Transformer 架构有哪些不同？（小鹏）

> [!NOTE]
> - **锚点**：Enc-Dec → Dec-only → Pre-RMSNorm → SwiGLU → RoPE+GQA
> - **15 秒**：骨架没变，还是注意力加 FFN 加残差，变的是四件事。结构从 Encoder-Decoder 变 Decoder-only；Post-LN 换前置 RMSNorm，ReLU 换 SwiGLU，正弦位置换 RoPE，MHA 换 GQA，去 bias、去 dropout，上下文更长。

答：

| 组件 | 原始 Transformer | 现代 LLM（Llama 系） |
|---|---|---|
| 架构 | Encoder-Decoder | Decoder-only |
| 归一化 | Post-LN | Pre-RMSNorm |
| 激活 | ReLU | SwiGLU |
| 位置 | 正弦绝对 | RoPE |
| 注意力 | MHA | GQA/MQA/MLA |
| 偏置 | 有 | 无 bias |
| Dropout | 0.1 | 0（预训练） |
| 词表 | 37k | 32k–128k |
| 上下文 | 512–1024 | 4k–1M |
| 并行 | 数据并行 | 张量/流水/序列/专家并行 |
| 训练目标 | seq2seq CE | next-token CE |

**结论：** 骨架没变（Attention + FFN + 残差），变的是「稳定性、效率、长度、规模」四件事。

---


# 六、注意力变体与推理优化

## Q109：FlashAttention 解决什么问题，如何实现？（百度 / 快手 / 小米）

> [!NOTE]
> - **锚点**：访存瓶颈 → 分块进 SRAM → 在线 softmax → 重计算 → 融合 kernel
> - **15 秒**：它解决注意力访存瓶颈，不改数学结果。标准做法把 n×n 矩阵反复写回 HBM，长序列卡带宽。它把 QKV 切块进 SRAM，用在线 softmax 维护 running max 和 sum，反向重计算不存矩阵，整段融合成一个 kernel。显存平方降线性。

答：解决**注意力计算的访存瓶颈**，不改变数学结果。

标准注意力要显式构造 $`n\times n`$ 的分数矩阵并写回 HBM：

```text
QK^T → 写 n×n → 读 → softmax → 写 n×n → 读 → 乘 V
```

长序列时 $`n^2`$ 的读写成为瓶颈（HBM 带宽远低于 SRAM）。

FlashAttention 的做法：

1. **分块（tiling）**：把 Q/K/V 切成能放进 SRAM 的小块，块内完成 QK、softmax、PV；
2. **在线 softmax**：维护 running max 和 running sum，分块累加，不需要全局矩阵；
3. **重计算（recomputation）**：反向时重新算注意力，不保存 $`n^2`$ 矩阵，省显存；
4. **融合 kernel**：整个注意力在一个 CUDA kernel 内完成，减少 HBM 往返。

**结果：** 显存从 $`O(n^2)`$ 降到 $`O(n)`$，速度提升 2–4 倍（取决于序列长度）。

---

## Q110：FlashAttention 为什么快，优化的是算力还是访存？（百度 / 腾讯）

> [!NOTE]
> - **锚点**：FLOPs 不变 → 卡在 HBM 带宽 → 搬进 SRAM → I/O 从 n² 降到 nd
> - **15 秒**：优化的是访存不是算力。FLOPs 没变仍随 n 平方，但标准实现反复读写 n×n 矩阵，耗时由带宽决定。它在 SRAM 里算完，HBM 只读写 QKV 和输出。短序列收益小，超长还得靠稀疏或线性注意力。

答：**优化的是访存（memory-bound），不是减少 FLOPs。**

- 注意力的 FLOPs 没变，仍是 $`O(n^2d)`$；
- 但标准实现把 $`n\times n`$ 矩阵反复写入/读出 HBM，实际耗时由带宽决定；
- GPU 的 SRAM（~20MB/卡）带宽比 HBM 高一个数量级，FlashAttention 让计算在 SRAM 内完成，HBM 只读写 $`O(nd)`$ 的 Q/K/V 和输出。

**类比：** 不是把菜做得更少，而是减少「从仓库到灶台」的搬运次数。

**边界：** 序列较短时收益小（$`n^2`$ 矩阵放得下、访存占比低）；它不解决 $`O(n^2)`$ 的计算复杂度，超长序列仍需稀疏/线性注意力。

---

## Q111：FlashAttention v1 和 v2 的主要改进点分别是什么？（腾讯 / 百度）

> [!NOTE]
> - **锚点**：v1 按 bh 串行 → v2 加序列并行 → 少非矩阵乘 → Tensor Core 利用率高
> - **15 秒**：v1 按 batch 乘 head 分块，序列块只能串行，还有 softmax 这类非矩阵乘开销。v2 加序列维并行减少串行，压低非矩阵乘 FLOPs，让更多时间花在 Tensor Core，统一工作划分，再提速约两倍。v3 针对 Hopper 用异步流水和 FP8。

答：

| | v1（2022） | v2（2023） |
|---|---|---|
| 并行策略 | 按 batch×head 分块，序列块串行 | 增加序列维并行，减少串行 |
| 非矩阵乘 FLOPs | 较多（softmax、缩放） | 减少，更多时间花在 Tensor Core |
| 工作划分 | 前向/反向分开优化 | 统一，减少中间写回 |
| 性能 | 2–4× | 再提升约 2×，接近理论峰值 |
| 反向 | 重计算 | 优化重计算与 atomic 操作 |

**核心：** v2 让 GPU 的矩阵乘单元（Tensor Core）利用率更高，减少 softmax 等非矩阵运算的比例，并改善 warp 间的工作划分。

**v3（Hopper）：** 利用 TMA、异步流水、FP8，进一步提速；与硬件强相关。

---

## Q112：FlashAttention 的数学推导怎么写？（百度）

> [!NOTE]
> - **锚点**：在线 softmax → 维护 running max m → 缩放修正 ℓ 和 O → 分块累加等价全局
> - **15 秒**：核心是 streaming softmax。对一行按块处理，每来一块先更新 running max，分母和输出都用 e 的 m 减 m' 缩放修正再累加。这个因子保证数值稳定又不改归一化，结果等于全行一次 softmax，反向用保存的 m 和 ℓ 重算。

答：核心是**在线 softmax（streaming softmax）**。对一行，分块计算：

设已处理块的 running 最大值 $`m`$、running 分母 $`\ell`$、running 输出 $`O`$；新块分数 $`x`$：

```math
m' = \max(m,\ \max(x))
```

```math
\ell' = e^{m-m'}\ell + \sum_j e^{x_j-m'}
```

```math
O' = \frac{e^{m-m'}O + \sum_j e^{x_j-m'}v_j}{\ell'}
```

**正确性：** 最终 $`O`$ 等于对全行做一次 softmax 后加权求和；缩放因子 $`e^{m-m'}`$ 保证数值稳定，且不改变归一化结果。

反向时用保存的 $`m,\ell`$ 重算注意力块，避免存储 $`n\times n`$。

**复杂度：** 时间仍 $`O(n^2d)`$，HBM 访问从 $`O(n^2)`$ 降到 $`O(nd)`$。

---

## Q113：MHA、MQA、GQA、MLA 的结构有什么区别？（阿里巴巴 / 小红书 / 百度）

> [!NOTE]
> - **锚点**：都不动 Q 多头 → 压 KV 侧 → MQA 共 1 组 → GQA 共 g 组 → MLA 低秩加解耦 RoPE
> - **15 秒**：四者 Q 侧都保持多头，压的是 KV。MHA 每头独立 KV；MQA 共一组，缓存降到 1/h 但掉点；GQA 略降，质量接近 MHA；MLA 把 KV 压成低维潜向量，RoPE 解耦单独存，能到 MHA 的十分之一。但 MLA 更省。

答：

| 变体 | Q 头数 | KV 头数 | KV Cache | 代表 |
|---|---|---|---|---|
| MHA | $`h`$ | $`h`$ | 最大 | 原始 Transformer |
| MQA | $`h`$ | 1 | 最小（$`1/h`$） | PaLM、Falcon |
| GQA | $`h`$ | $`g`$（1<g<h） | $`g/h`$ | Llama 2/3、Mistral |
| MLA | $`h`$ | 低秩压缩 + 解耦 RoPE | 远小于 MHA | DeepSeek-V2/V3 |

**MQA：** 所有 Q 头共享一组 K/V，KV Cache 降为 $`1/h`$，但质量可能下降。

**GQA：** 折中，$`g`$ 组 KV，每组服务 $`h/g`$ 个 Q 头；质量接近 MHA，显存大幅下降。

**MLA：** 不直接存 K/V，而是把 KV 压缩成低维潜向量 $`c_t`$ 缓存，用时再上投影还原；同时把 RoPE 维度解耦单独保留（decoupled RoPE），兼顾位置与外推。KV Cache 可降到 MHA 的 1/10 量级。

**面试要点：** 四者的 Q 侧都保持多头（表达力），压缩的是 **KV 侧**（推理显存/带宽）。

---

## Q114：GQA 和 MQA 相比标准 MHA 的差异是什么，对推理系统意味着什么？（腾讯）

> [!NOTE]
> - **锚点**：KV 头数减少 → KV Cache 降 → decode 带宽降 → 吞吐升质量略降
> - **15 秒**：差异全在 KV 头数。MHA 每头独立，MQA 共一组，GQA 每几个 Q 头共享一组。推理上 KV Cache 降到 g/h 或 1/h，decode 卡带宽，读 KV 少吞吐就上去。MQA 掉点明显，GQA 接近 MHA，g 越大越稳越贵，是默认折中。

答：差异在 KV 头数：

- MHA：每个 Q 头有独立 K/V；
- MQA：全部 Q 头共享 1 组 K/V；
- GQA：每 $`h/g`$ 个 Q 头共享 1 组 K/V。

**对推理的影响：**

1. **KV Cache 显存**：降为 $`g/h`$（GQA）或 $`1/h`$（MQA），长上下文/大 batch 下决定能并发多少请求。
2. **显存带宽**：decode 阶段是 memory-bound，读 KV 的时间同比例下降 → 吞吐提升。
3. **质量**：MQA 掉点较明显，GQA 通常接近 MHA；$`g`$ 越大越稳、越贵。
4. **训练**：GQA 可从 MHA 模型「uptrain」得到（均值池化 KV 头再继续训）。
5. **并行**：KV 头少，张量并行的切分粒度变粗，通信量略降。

**一句话：** GQA 用少量质量换大量显存和带宽，是当前 LLM 的默认折中。

---

## Q115：KV Cache 在增量推理中起什么作用？（小米 / 阿里巴巴 / 高德）

> [!NOTE]
> - **锚点**：每步需全前缀 KV → 不缓存重算 O(n³) → 缓存复用 → 降到 O(n²)
> - **15 秒**：自回归第 t 步要历史的 K 和 V。不缓存每步重算全前缀，总算力三次方；缓存后只算新 token 的 QKV，历史直接读，总计算降到平方。代价是显存随长度线性涨，decode 从算力瓶颈变带宽瓶颈。

答：自回归生成时，第 $`t`$ 步的注意力需要历史所有 token 的 K/V。若不缓存，每步都要重算全前缀，总计算量 $`O(n^3)`$；缓存后每步只算新 token 的 Q/K/V，历史 K/V 直接读取：

```text
无缓存：每步重算 1..t → O(n^3)
有缓存：每步只算第 t 个 → O(n^2)
```

**收益：** 生成 $`n`$ 个 token 的总计算从 $`O(n^3)`$ 降到 $`O(n^2)`$，延迟大幅下降。

**代价：** 显存随序列长度线性增长；decode 阶段从 compute-bound 变为 memory-bound。

---

## Q116：为什么推理时只缓存 K 和 V，不缓存 Q？（百度）

> [!NOTE]
> - **锚点**：Q 只用一次 → K、V 反复用 → 缓存 K、V 才有复用
> - **15 秒**：因为 Q 只用一次，K、V 反复用。第 t 步的 q 只用当前一步，下一步就换新的，存它没意义；历史每个 k、v 会被之后每步反复取用，所以必须缓存。训练一次并行算全序列，没有复用需求。

答：因为**Q 只用一次，K/V 反复用**。

- 第 $`t`$ 步的注意力：$`q_t`$ 与历史所有 $`k_{\le t}`$ 打分，再加权所有 $`v_{\le t}`$；
- $`q_t`$ 只参与当前步，下一步用新的 $`q_{t+1}`$，缓存它没有意义；
- $`k_j, v_j`$ 会被之后每一步复用，必须缓存。

**追问：那训练时为什么不缓存？** 训练一次并行算全序列，所有 Q/K/V 同时产生，没有「历史复用」的需求；缓存反而浪费显存。

---

## Q117：KV Cache 的代价是什么，长序列推理时显存怎么估算？（阿里巴巴）

> [!NOTE]
> - **锚点**：2 倍 K 和 V → 乘层×KV头×头维 → 乘序列×batch×字节 → GQA 减半
> - **15 秒**：先给公式，KV 显存等于 2 乘层数乘 KV 头数乘头维乘序列乘 batch 乘字节，2 指 K、V 各一份。Llama2-7B FP16 每 token 约 512K，32k 单请求就 16G，比权重还大；换 GQA 八头只要 128K。靠 GQA、量化、分页优化。

答：显存：

```math
\text{KV bytes} = 2 \times L \times H_{kv} \times d_{\text{head}} \times S \times B \times \text{bytes}
```

（2 表示 K 和 V；$`L`$ 层数，$`H_{kv}`$ KV 头数，$`S`$ 序列长，$`B`$ batch。）

**例子 1：Llama-2-7B（MHA，$`L=32, H=32, d=128`$，FP16）**

每 token：

```math
2\times32\times32\times128\times2 = 524{,}288\ \text{B} = 512\ \text{KiB}
```

32k 上下文单请求：$`512\text{KiB}\times32768 = 16\ \text{GiB}`$ —— 已经超过模型权重（14GB）。

**例子 2：GQA（$`H_{kv}=8`$）**：每 token 128 KiB，32k 只需 4 GiB。

**优化：**

- GQA/MQA/MLA 减少 $`H_{kv}`$；
- KV 量化（INT8/FP8）；
- PagedAttention 减少碎片；
- 滑窗/稀疏注意力限制 $`S`$；
- 前缀共享（系统提示复用）。

---

## Q118：KV Cache 和 Prompt Caching 的区别是什么？（百度）

> [!NOTE]
> - **锚点**：都在存 K、V → KV Cache 单次请求内 → Prompt Caching 跨请求复用 → 前缀一致才命中
> - **15 秒**：相同点本质都在存 K、V 省重复算。关键差异在范围，KV Cache 是单次请求内的历史 K、V，请求结束就释放；Prompt Caching 把公共前缀的 K、V 持久化，跨请求复用，要求前缀完全一致才命中。公共前缀多才划算。

答：

| | KV Cache | Prompt Caching |
|---|---|---|
| 范围 | 单次生成内部 | 跨请求复用 |
| 生命周期 | 请求结束即释放（除非持久化） | 按前缀哈希缓存，可跨用户/会话 |
| 内容 | 已生成 token 的 K/V | 相同前缀（系统提示、文档）的 K/V |
| 目的 | 避免重复计算前缀 | 避免重复计算公共前缀 |
| 命中条件 | 自回归天然命中 | 前缀完全一致才命中 |
| 工程 | 每请求私有 | 需要前缀树/哈希、淘汰策略 |

**关系：** Prompt Caching 是「把公共前缀的 KV Cache 持久化并共享」；vLLM 的 prefix caching、Anthropic/OpenAI 的 prompt caching 都是这个思路。

**收益：** 长系统提示/少样本示例场景，首 token 延迟大幅下降；成本按缓存命中折扣计费。

---

## Q119：PagedAttention 如何管理 KV Cache、减少内存碎片？（百度 / 小红书 / 美团）

> [!NOTE]
> - **锚点**：借鉴虚拟内存 → KV 切固定 block → 逻辑映射物理 → 按需分配共享回收
> - **15 秒**：借鉴操作系统分页。KV Cache 切成固定 block，每条序列维护逻辑到物理块的映射，生成到哪分配到哪，不预留最大长度。相同前缀共享块用写时复制，序列结束立即回收，浪费只在一个 block 内。代价是查表开销。

答：借鉴操作系统虚拟内存分页：

1. **分块**：KV Cache 切成固定大小的 block（如 16 token）；
2. **块表**：每个序列维护逻辑块 → 物理块的映射；
3. **按需分配**：生成到哪分配到哪，不预留最大长度；
4. **共享**：相同前缀的序列共享物理块（copy-on-write），如 beam search、并行采样；
5. **回收**：序列结束立即释放块，碎片率接近 0（内部碎片 < 一个 block）。

**解决的传统问题：** 预分配 `max_len` 导致巨大浪费（内部碎片），不同长度请求造成外部碎片；PagedAttention 把浪费从 60–80% 降到 <4%。

**代价：** 块表查表开销、kernel 实现复杂；但对吞吐的收益远大于成本。

---

## Q120：vLLM 用了哪些关键技术来优化推理？（蚂蚁集团 / 阿里巴巴）

> [!NOTE]
> - **锚点**：PagedAttention 降碎片 → Continuous Batching 提吞吐 → 前缀复用 → 量化投机
> - **15 秒**：核心两招是 PagedAttention 和连续批处理。前者把 KV 分页降碎片还能共享前缀，后者让请求动态进出、不等整批结束。再叠前缀缓存、分块预填、张量并行、量化、投机解码，合起来成了开源推理标准。

答：

| 技术 | 作用 |
|---|---|
| PagedAttention | KV Cache 分页管理，降碎片、支持共享 |
| Continuous Batching | 请求级动态批处理，不等整批结束 |
| Prefix Caching | 公共前缀 KV 复用 |
| Chunked Prefill | 长 prompt 分块预填，与 decode 混批 |
| Tensor Parallel | 多卡切分权重 |
| CUDA Graph | 减少 kernel 启动开销 |
| 量化 | FP8/INT8/AWQ/GPTQ |
| 投机解码 | 小模型草稿 + 大模型验证 |
| 调度 | 优先级、抢占、公平性 |

**核心贡献：** PagedAttention + continuous batching 把吞吐提升数倍，成为开源推理的事实标准；后续 SGLang 用 RadixAttention 做前缀树复用，TensorRT-LLM 用编译优化。

---

## Q121：上下文特别长的时候，attention 的复杂度怎么优化？（百度）

> [!NOTE]
> - **锚点**：总复杂度 n² → I/O 优化降显存 → 稀疏降复杂度 → 线性或状态化
> - **15 秒**：四条路但不都降复杂度。FlashAttention 只优化 I/O，显存降了计算还是平方；稀疏和滑窗把复杂度降到更低；线性注意力和 Mamba 真正降到线性，但质量还在追；再加 KV 压缩和检索增强。工程上常组合。

答：四条路线：

1. **IO 优化（不降复杂度）**：FlashAttention 把显存从 $`O(n^2)`$ 降到 $`O(n)`$，速度提升；仍是 $`O(n^2)`$ 计算。
2. **稀疏/局部**：滑窗（Mistral）、Longformer/BigBird（window+global+random）、块稀疏；复杂度降到 $`O(n\sqrt{n})`$ 或 $`O(n)`$。
3. **线性/状态化**：Linear Attention、Performer、RWKV、Mamba（SSM），用核近似或状态递推，$`O(n)`$；但长程记忆与质量仍在追赶。
4. **压缩/检索**：KV 压缩（MLA、GQA）、KV 量化、检索增强（只把相关片段送入）、层次化摘要。

**工程组合：** 训练用 FlashAttention + 滑窗/全局 token；推理用 PagedAttention + 前缀缓存 + KV 量化。

**追问：为什么不能直接把 $`n`$ 截断？** 会丢信息；正确做法是检索/摘要/稀疏注意力，在质量和成本间取舍。

---

## Q122：针对 Transformer 推理过程，你会采用哪些优化手段？（腾讯）

> [!NOTE]
> - **锚点**：先判瓶颈 → Prefill 算力 → Decode 带宽 → 对齐 TTFT、TPOT、吞吐
> - **15 秒**：按阶段拆。Prefill 卡算力，用 FlashAttention、前缀缓存、张量并行。Decode 卡带宽，必须 KV Cache，再用 GQA 降 KV、连续批处理、投机解码、CUDA Graph。系统层做 PD 分离、调度、多卡并行。先判瓶颈再下手。

答：按阶段分：

**Prefill（预填）：**

- FlashAttention、chunked prefill；
- 前缀缓存；
- 张量并行；
- 量化权重/激活。

**Decode（解码）：**

- KV Cache（必须）；
- GQA/MLA 降低 KV；
- continuous batching 提高并发；
- 投机解码（小模型草稿）；
- CUDA Graph 降启动开销；
- 量化 + 融合 kernel（Marlin）。

**系统层：**

- PD 分离（prefill/decode 不同并行策略）；
- 调度（优先级、抢占、SLO）；
- 多卡并行（TP/PP/EP）；
- 缓存与路由（前缀亲和）。

**回答策略：** 先判断瓶颈（prefill 算力 / decode 带宽），再给对应手段，最后说度量（TTFT、TPOT、吞吐）。

---

## Q123：Llama 是怎么优化注意力计算的？（网易 / 美团）

> [!NOTE]
> - **锚点**：GQA 降 KV → RoPE 兼容 Flash → 无 bias 省访存 → 调大 θ 扩长上下文
> - **15 秒**：几点。注意力从 MHA 换 GQA，Llama2 70B 和 Llama3 全系 KV 头远少于 Q 头，缓存大降；Position 用 RoPE，作用 q、k 上兼容 FlashAttention；去 bias 和 dropout 省访存；长上下文靠调大 RoPE 的 θ 继续训练。

答：

1. **GQA**：Llama 2 70B 起、Llama 3 全系，KV 头数远少于 Q 头，KV Cache 大幅下降。
2. **RoPE**：位置编码作用在 q/k 上，不增加维度，兼容 FlashAttention。
3. **无 bias**：线性层去 bias，减少访存与参数。
4. **FlashAttention**：官方实现支持，减少 HBM 往返。
5. **KV Cache**：推理时缓存历史 K/V。
6. **无 dropout**：推理无随机性，训练也更省。
7. **长上下文**：Llama 3 调大 RoPE $`\theta`$，配合继续训练扩展窗口。
8. **量化友好**：结构规整，便于 INT4/FP8 与 Marlin kernel。

**追问：Llama 的注意力是 MHA 吗？** 不是，Llama 1 是 MHA，Llama 2 70B/3 用 GQA。

---

## Q124：MoE（混合专家模型）的工作原理是什么？（字节跳动 / 阿里巴巴 / 快手）

> [!NOTE]
> - **锚点**：FFN 拆成多个专家 → router 打分 top-k → 只激活 k 个 → 参数多算力少
> - **15 秒**：MoE 把 FFN 换成多个专家 FFN。每 token 过 router 算分，只选 top-k 个加权求和，k 远小于专家总数，比如 8/256。所以参数按专家数放大，但计算量接近稠密小模型，相同 FLOPs 下扩大容量。代价是显存大、路由不均、通信复杂。

答：把 Transformer 的 FFN 换成多个「专家」FFN，每个 token 只激活其中 top-k 个：

```math
y = \sum_{i \in \text{TopK}(g(x))} g_i(x)\, E_i(x)
```

其中 $`g(x)`$ 是 router（通常是线性层 + softmax/sigmoid），$`E_i`$ 是第 $`i`$ 个专家。

**关键：**

- **参数多、计算少**：总参数 = 专家数 × 单专家参数，但每 token 只算 k 个 → 计算量接近稠密小模型。
- **稀疏激活**：k 远小于专家数（如 8/256）。
- **路由**：token 级路由，不同 token 走不同专家。

**收益：** 在相同 FLOPs 下扩大参数量，提升容量；**代价：** 显存大、路由不均、通信复杂。

---

## Q125：MoE 和传统 Transformer 的核心区别是什么，用在 Transformer 的哪个部分？（快手 / 阿里巴巴）

> [!NOTE]
> - **锚点**：FFN 单 → 多专家 → top-k 稀疏激活 → 通信 all-to-all → 注意力不变
> - **15 秒**：相同点注意力层不变。差异在 FFN，稠密是一个，MoE 多个，每 token 只算 top-k，参数能大十倍但计算只跟激活专家走，还要 all-to-all 通信。位置就是替换 FFN 子层，因为 FFN 占参数大头，注意力要全局交互不能路由。

答：

**区别：**

| | 稠密 Transformer | MoE Transformer |
|---|---|---|
| FFN | 单个 | 多个专家 |
| 每 token 计算 | 全部参数 | top-k 专家 |
| 参数量 | 小 | 大（可 10×） |
| 计算量 | 与参数成正比 | 与激活专家成正比 |
| 通信 | 无 | all-to-all（EP） |

**位置：** 替换 **FFN 子层**，注意力层不变。原因是 FFN 占参数 2/3，最适合扩展；注意力有 KV Cache 与序列结构，替换成本高。

**变体：** DeepSeekMoE 细粒度专家 + 共享专家；Mixtral 8 专家 top-2；Switch Transformer top-1。

**追问：MoE 为什么不放在注意力？** 注意力需要所有 token 交互，路由会破坏全局性；FFN 是逐位置的，天然适合稀疏化。

---

## Q126：DeepSeek MoE 的路由机制细节是什么？（腾讯）

> [!NOTE]
> - **锚点**：细粒度专家 → 共享专家 → sigmoid 打分 → top-k → 偏置无 aux loss 均衡
> - **15 秒**：DeepSeekMoE 两点设计。专家切细切多组合更灵活，再加几个所有 token 都过的共享专家抓通用知识。路由用 sigmoid 独立打分选 top-k，V3 是 256 选 8 加 1 共享。均衡靠给每个专家维护偏置按负载动态调，不用辅助损失。

答：DeepSeekMoE 的两个核心设计：

**1. 细粒度专家 + 共享专家：**

- 把每个专家切小，增加专家数（更细粒度），让组合更灵活；
- 保留若干**共享专家**（所有 token 都过），捕获通用知识，减少路由专家的冗余。

**2. 路由：**

```math
g_i(x) = \text{sigmoid}(u_i^{\top}x)
```

- 每个 token 选 top-k 个路由专家（DeepSeek-V3：256 选 8）+ 1 个共享专家；
- 用 sigmoid 而非 softmax，便于多标签式选择；
- **aux-loss-free 负载均衡**：给每个专家维护一个偏置 $`b_i`$，按负载动态调整（过载降 bias、闲置升 bias），而不是加辅助损失，避免损害主任务。

**工程：** 专家并行 + all-to-all，token 重排后做 group GEMM。

**追问：为什么用 sigmoid + bias 而不是 softmax？** softmax 让专家竞争，易坍缩；sigmoid 独立打分 + 偏置调节更稳。

---

## Q127：MoE 的 expert parallel 是怎么做的？（美团）

> [!NOTE]
> - **锚点**：专家分到各卡 → router 定 top-k → all-to-all 分发 → 本地 GEMM → 回收加权
> - **15 秒**：把专家放到不同 GPU。router 先定每 token 的 top-k 专家，按专家分组 all-to-all 把 token 发到对应卡，各卡 group GEMM 做专家计算，再 all-to-all 送回原卡加权。主要开销是通信和负载不均，靠容量因子加 dropping 控制。

答：把不同专家放到不同 GPU 上，token 需要「送过去算，再拿回来」：

```text
1. Router 计算每个 token 的 top-k 专家
2. Dispatch：按专家分组，all-to-all 把 token 发到对应 GPU
3. Expert GEMM：每个 GPU 对本地 token 做专家计算
4. Combine：all-to-all 把结果送回原 GPU
5. 加权求和
```

**关键点：**

- **通信量**：与 token 数 × 隐藏维 × top-k 成正比，是 MoE 的主要开销；
- **负载不均**：某些专家过载 → 需要 capacity factor（每专家容量上限）+ token dropping，或冗余专家；
- **Group GEMM**：同一专家收到多个 token，拼成 batch 一次矩阵乘；
- **并行组合**：EP 常与 TP/DP 混合，DeepSeek 用 EP + 节点内 NVLink、节点间 InfiniBand。

**追问：为什么 MoE 训练难？** 路由不可微（top-k）、负载波动、通信与计算重叠复杂、专家坍缩。

---

## Q128：MoE 里专家负载不均、坍缩的原因是什么，怎么解决？（哔哩哔哩 / 美团）

> [!NOTE]
> - **锚点**：富者愈富正反馈 → 少数专家垄断 → 辅助损失容量因子偏置 → 看使用率熵丢弃率
> - **15 秒**：根源是正反馈。router 偏爱表现好的专家，它梯度更多更强更常被选，最后少数专家垄断。解法有均衡损失、容量因子加丢弃、路由加噪声、DeepSeek 偏置调节、专家选 token。监控看使用率最大最小比和丢弃率。

答：**原因：**

1. **富者愈富**：router 倾向选当前表现好的专家 → 获得更多梯度 → 更强 → 更常被选；
2. **初始化/数据偏差**：某些专家初始略优，迅速垄断；
3. **坍缩**：少数专家承担大部分 token，其余几乎不训练，等效于小模型；
4. **容量因子**：过载专家丢 token，进一步加剧偏差。

**解决方案：**

| 方法 | 做法 |
|---|---|
| 辅助负载均衡损失 | 惩罚专家使用率方差（Switch Transformer） |
| Capacity factor | 每专家容量上限 + token dropping |
| z-loss | 约束 router logits 尺度，稳定训练 |
| 噪声/jitter | 路由加高斯噪声，鼓励探索 |
| Bias 调节（aux-loss-free） | 按负载动态调专家偏置（DeepSeek-V3） |
| Expert Choice | 让专家选 token，天然均衡 |
| 共享专家 | 捕获通用知识，减少路由专家压力 |
| 冗余专家 | 热点专家复制到多卡 |

**衡量指标：** 专家使用率的最大/最小比、熵、token 丢弃率。

**回答策略：** 先说机制（正反馈 + 容量丢弃），再说 3 个代表方案，最后给出监控指标。

---


# 七、CNN 与计算机视觉

## Q129：什么是卷积神经网络，CNN 的原理是什么？（京东 / 华为 / 快手）

> [!NOTE]
> - **锚点**：卷积核滑动 → 局部连接 → 权重共享 → 层次堆叠扩感受野
> - **15 秒**：CNN 用卷积核滑动提局部特征，靠三个归纳偏置。局部连接只看感受野，符合图像局部相关；权重共享让同一核全图复用，参数大降还平移等变；堆叠卷积扩大感受野，低层学边缘高层学物体。再配池化，得到平移不变性。

答：CNN 用**卷积核在空间上滑动**提取局部特征，核心是三个归纳偏置：

1. **局部连接**：每个神经元只看局部感受野，符合图像的局部相关性；
2. **权重共享**：同一卷积核在整张图上复用，参数量大降、平移等变；
3. **层次化**：堆叠卷积扩大感受野，低层学边缘/纹理，高层学部件/物体。

典型结构：

```text
输入 → [Conv → 激活 → Pool] × N → 全局池化 → 全连接 → 输出
```

**为什么有效：** 自然图像具有局部平稳性，卷积核学到的局部模式可以在不同位置复用；池化带来一定平移不变性。

---

## Q130：卷积的计算过程是怎样的？多通道输入时，输出也是多通道吗？

> [!NOTE]
> - **锚点**：逐元素乘加偏移 → 核也要 Cin 通道 → 通道维全求和 → 输出数=核个数
> - **15 秒**：单通道是核滑动、逐元素相乘求和加偏置。多通道时每个核本身也是 Cin 个通道，在通道维全部相乘求和，所以一个核只出一张特征图。输出通道数等于核个数 Cout，与输入通道无关。3 通道配 64 个核，输出就是 64 通道。

答：单通道：卷积核在输入上滑动，逐元素相乘再求和，加偏置，得到输出特征图。

多通道输入 $`C_{in}`$：**每个卷积核也是 $`C_{in}`$ 通道**，在通道维上全部相乘求和：

```math
y_{o}(i,j) = \sum_{c=1}^{C_{in}}\sum_{u,v} x_c(i+u,j+v)\,w_{o,c}(u,v) + b_o
```

**输出通道数 = 卷积核个数 $`C_{out}`$**，与输入通道数无关。每个输出通道对应一个独立的 $`C_{in}\times k\times k`$ 卷积核。

**例子：** 输入 $`3\times224\times224`$，64 个 $`3\times3`$ 卷积核 → 输出 $`64\times224\times224`$。

**追问：1×1 卷积在多通道时做什么？** 在每个空间位置上做跨通道线性组合（Q132）。

---

## Q131：CNN 的参数量怎么计算？（微软 / 快手 / 百度）

> [!NOTE]
> - **锚点**：每核 kh·kw·Cin + 1 → 乘 Cout → 全连接另一套 → FLOPs 再乘输出尺寸
> - **15 秒**：卷积参数等于核高乘核宽乘输入通道，加 1 个偏置，再乘输出通道数。比如 3 乘 3、64 进 128 出就约 7 万。全连接是输入加 1 乘输出。算 FLOPs 再乘 H 乘 W 和系数 2。卷积参数与空间尺寸无关，比全连接省。

答：单个卷积层：

```math
\text{params} = (k_h \times k_w \times C_{in} + 1) \times C_{out}
```

**例子：** $`3\times3`$ 卷积，$`C_{in}=64, C_{out}=128`$：

```math
(3\times3\times64 + 1)\times128 = 73{,}856
```

**全连接层：** $`(\text{in} + 1)\times\text{out}`$。

**计算量（FLOPs）：**

```math
\text{FLOPs} \approx 2 \times H_{out}W_{out} \times C_{out} \times k^2 \times C_{in}
```

**对比：** 卷积参数与空间尺寸无关，只与核大小和通道数有关；全连接参数与输入尺寸强相关，这是 CNN 参数效率高的原因。

---

## Q132：1×1 卷积的作用是什么？（美团 / 携程）

> [!NOTE]
> - **锚点**：逐像素跨通道线性组合 → 升降维 → 加非线性 → 省计算
> - **15 秒**：一点一乘一卷积在每个空间位置做跨通道线性组合，相当于逐像素全连接。一是升降维，ResNet 瓶颈先降维、3 乘 3 后升维省计算；二是接激活加非线性；三是替全连接做分类头；MobileNet 也用它做 pointwise。

答：

1. **跨通道信息融合**：在每个空间位置对所有通道做线性组合，相当于逐像素的全连接。
2. **升降维**：$`C_{in}\to C_{out}`$，用于瓶颈结构（ResNet bottleneck 先用 1×1 降维，3×3 卷积后再 1×1 升维），大幅减少计算。
3. **增加非线性**：1×1 卷积后接激活，等于在通道维加一层 MLP。
4. **替代全连接**：全局平均池化前的 1×1 可做分类头，减少参数。
5. **深度可分离卷积**：MobileNet 用 depthwise + pointwise（1×1）分解标准卷积。

**例子：** $`256\to64`$ 的 1×1 卷积，参数仅 $`256\times64`$，比 $`3\times3\times256\times64`$ 少 9 倍。

---

## Q133：池化层的作用是什么，最大池化和平均池化怎么选？

> [!NOTE]
> - **锚点**：下采样 → 扩大感受野 → 平移不变 → Max 保显著 → Avg 保整体
> - **15 秒**：池化四个作用：下采样降计算、扩大感受野、带来平移不变、减参数防过拟合。最大池化取窗口最大值保留最强响应，适合分类主干；平均池化更平滑，适合背景或全局池化。现代网络常用 stride 卷积替代，ViT 干脆不用。

答：

**作用：**

1. **下采样**：减小特征图尺寸，降低计算与显存；
2. **扩大感受野**：同样层数下看到更大区域；
3. **平移不变性**：小范围位移不影响输出；
4. **防过拟合**：减少参数与位置敏感性。

**Max Pooling：** 取窗口最大值，保留最强响应/纹理/边缘，适合突出显著特征（分类主干常用）。

**Average Pooling：** 取平均，保留整体统计，更平滑，适合背景信息或最终全局池化（GAP）。

**选择：**

- 分类主干：Max 常见（VGG/ResNet 早期）；
- 检测/分割：需要保留位置，常用 stride 卷积替代池化；
- 全局池化：GAP 替代全连接，减少参数、防过拟合。

**追问：池化可学习吗？** 可以用 stride 卷积/注意力池化替代，让下采样参与训练；现代网络（如 ViT）干脆不用池化。

---

## Q134：CNN 有哪些典型的模型结构？（科大讯飞）

> [!NOTE]
> - **锚点**：AlexNet 破局 → VGG 深 → ResNet 残差 → 轻量高效 → 融合 Transformer
> - **15 秒**：按主线记。LeNet 最早，AlexNet 用 ReLU、Dropout、GPU 破局。VGG 小核堆深，ResNet 残差突破深度，DenseNet 密连接。效率线上 MobileNet 可分离卷积、EfficientNet 复合缩放，ConvNeXt 把 Transformer 设计搬回 CNN。

答：

| 模型 | 年份 | 关键贡献 |
|---|---|---|
| LeNet-5 | 1998 | 首个成功的 CNN（手写数字） |
| AlexNet | 2012 | ReLU、Dropout、GPU 训练，ImageNet 突破 |
| VGG | 2014 | 小卷积核堆叠（3×3），深度 |
| GoogLeNet/Inception | 2014 | Inception 多尺度、1×1 降维 |
| ResNet | 2015 | 残差连接，突破深度 |
| DenseNet | 2017 | 密集连接，特征复用 |
| MobileNet | 2017 | 深度可分离卷积，移动端 |
| EfficientNet | 2019 | 复合缩放（深度/宽度/分辨率） |
| ConvNeXt | 2022 | 借鉴 Transformer 设计的现代 CNN |

**主线：** 更深（VGG/ResNet）→ 更高效（MobileNet/ShuffleNet）→ 更自动（NAS/EfficientNet）→ 与 Transformer 融合（ConvNeXt/Swin）。

---

## Q135：CNN 和 RNN 的区别是什么？（百度 / 字节跳动）

> [!NOTE]
> - **锚点**：网格 vs 序列 → 空间共享 vs 时间共享 → 空间并行 vs 串行 → 长依赖都不理想
> - **15 秒**：相同点都是权重共享网络。CNN 面向网格、核空间共享、可空间并行；RNN 面向序列、循环权重时间共享，只能按时间步串行，靠隐状态传长依赖。选型上图像用 CNN、序列用 RNN，长文本两者都不行，用 Transformer。

答：

| 维度 | CNN | RNN |
|---|---|---|
| 数据结构 | 网格（图像/序列局部） | 序列（时间步） |
| 参数共享 | 空间共享卷积核 | 时间共享循环权重 |
| 并行 | 空间并行 | 时间串行 |
| 长依赖 | 靠堆叠扩大感受野 | 隐状态传递 |
| 位置 | 局部、平移等变 | 顺序敏感 |
| 典型 | 图像分类/检测 | 语音、文本、时序 |

**联系：** 都可看作「权重共享 + 局部/递归」；文本上 CNN 可做 n-gram 特征提取，RNN 做序列建模。

**追问：谁更适合长文本？** 都不理想：CNN 需很深，RNN 会梯度消失；Transformer 的直接全局注意力更合适。

---

## Q136：CNN 和 GCN 的区别是什么？（字节跳动 / 美团）

> [!NOTE]
> - **锚点**：规则网格 vs 不规则图 → 固定邻域 vs 可变邻居 → 邻接矩阵聚合 → 图无顺序
> - **15 秒**：相同点都是局部聚合加权重共享，CNN 是 GCN 在规则网格上的特例。关键是图无固定邻域顺序，节点无序，不能直接拿卷积核滑动，所以 GCN 改用邻接矩阵乘特征做消息传递再归一化。图像用 CNN，图数据用 GCN。

答：

| 维度 | CNN | GCN |
|---|---|---|
| 数据结构 | 规则网格（图像） | 不规则图（节点+边） |
| 邻域 | 固定卷积核 | 邻居集合（度可变） |
| 权重 | 空间共享 | 按邻接关系聚合，权重共享 |
| 排列 | 网格有序 | 节点无序（置换等变） |
| 聚合 | 卷积 | 邻接矩阵 × 特征（+归一化） |
| 典型 | 图像 | 社交网络、分子、推荐 |

**GCN 本质：** 图上的「消息传递」——每个节点聚合邻居特征：

```math
H^{(l+1)} = \sigma\left(\tilde{D}^{-1/2}\tilde{A}\tilde{D}^{-1/2}H^{(l)}W^{(l)}\right)
```

**联系：** 都是局部聚合 + 权重共享；CNN 是 GCN 在规则网格上的特例。**区别根源：** 图没有固定邻域顺序，所以不能直接用卷积核滑动。

---

## Q137：ResNet 的原理是什么，残差结构为什么能缓解梯度消失？（美团 / 字节跳动 / 百度）

> [!NOTE]
> - **锚点**：学残差 F(x)+x → 拟合 H 减 x 更好优化 → 导数 1 加 F' → 梯度直通
> - **15 秒**：ResNet 让每层只学残差，输出是 F 加 x，不是直接学 H，残差接近零更好优化。对 x 求导是 1 加 F'，那个 1 保证梯度至少为一，反向连乘不衰减。还治了退化，多加的层至少能学成恒等。极深网络仍要归一化。

答：ResNet 让每层学习**残差**：

```math
y = \mathcal{F}(x) + x
```

而不是直接学 $`H(x)`$。$`\mathcal{F}`$ 只需拟合 $`H(x)-x`$，通常更接近零、更好优化。

**为什么缓解梯度消失：**

```math
\frac{\partial y}{\partial x} = 1 + \frac{\partial \mathcal{F}}{\partial x}
```

恒等项保证梯度至少为 1，反向传播时不会因连乘衰减；即使 $`\mathcal{F}`$ 的梯度很小，梯度仍能通过 shortcut 直达浅层。

**其他解释：**

- **退化问题**：plain 网络加深后训练误差上升，不是过拟合；残差让「多加的层」至少能学成恒等。
- **集成视角**：$`2^n`$ 条路径的隐式集成，浅路径梯度强。

**注意：** 残差主要解决退化与梯度路径；极深网络仍需 BN/归一化。

---

## Q138：ResNet 里的网络连接方式是怎样的？（美团）

> [!NOTE]
> - **锚点**：Basic 两个 3×3 → Bottleneck 1 降 3 升 1 升 → shortcut 相加 → 维度变用投影
> - **15 秒**：两种 block。Basic 两个 3 乘 3 相加，用在 18/34；Bottleneck 是 1 乘 1 降维、3 乘 3、1 乘 1 升维，用在更深版本，3 乘 3 在低维做省算。shortcut 维度一致就恒等相加，变通道用 1 乘 1 投影，下采样两边都加 stride。

答：两种 block：

**Basic Block（ResNet-18/34）：**

```text
x → Conv3×3 → BN → ReLU → Conv3×3 → BN → + x → ReLU
```

**Bottleneck（ResNet-50/101/152）：**

```text
x → Conv1×1(降维) → BN → ReLU
  → Conv3×3 → BN → ReLU
  → Conv1×1(升维) → BN
  → + x → ReLU
```

**Shortcut 类型：**

- **恒等映射**：输入输出通道/尺寸一致时直接相加；
- **投影 shortcut**：通道或尺寸变化时用 1×1 卷积调整（$`W_s x`$），保证可相加；
- **stride**：下采样时主路径 stride=2，shortcut 也用 stride=2 或 1×1 卷积。

**追问：为什么 bottleneck 先降维再升维？** 3×3 卷积在低维上做，计算量大幅下降；1×1 负责通道变换。

---

## Q139：Channel attention（SENet）的原理是什么？（科大讯飞）

> [!NOTE]
> - **锚点**：Squeeze 全局池化 → Excitation 降升维加 Sigmoid → Scale 逐通道乘回
> - **15 秒**：SENet 分三步。Squeeze 对每通道做全局平均池化压成 C 维；Excitation 用两层全连接先降维再升维加 Sigmoid 学通道权重；Scale 把权重逐通道乘回特征图。放大重要通道、抑制无关通道，参数少能插任意 CNN。

答：SENet 的 Squeeze-and-Excitation：

1. **Squeeze**：对每个通道做全局平均池化，得到 $`C`$ 维向量（通道描述符）；
2. **Excitation**：两层全连接（降维 → 升维）+ Sigmoid，学每个通道的权重；
3. **Scale**：把权重逐通道乘回特征图。

```math
s = \sigma(W_2\,\delta(W_1\,\text{GAP}(X))),\qquad
Y = s \odot X
```

**作用：** 显式建模通道间的依赖，放大重要通道、抑制无关通道；轻量（只增加少量参数），可插入任意 CNN。

**变体：** CBAM（通道 + 空间）、ECA-Net（1D 卷积替代 FC，更轻）、SKNet（多尺度选择）。

**追问：为什么用 Sigmoid 而不是 Softmax？** 通道之间可以多选（不互斥），Sigmoid 独立打分更合适。

---

## Q140：CNN 和 Transformer 有什么区别？（华为 / 商汤）

> [!NOTE]
> - **锚点**：局部先验 vs 全局 → 小数据 vs 大数据 → 线性 vs 平方 → 数据量决定选型
> - **15 秒**：相同点都能做视觉骨干。关键差异在归纳偏置：CNN 有局部性和平移等变、小数据能训、计算随像素线性；Transformer 全局注意力但先验弱、计算随 token 平方、要大数据。选型看数据量和延迟，小数据边缘场景 CNN 仍占优。

答：

| 维度 | CNN | Transformer |
|---|---|---|
| 感受野 | 局部，靠堆叠扩大 | 全局，一层看全图 |
| 归纳偏置 | 局部性、平移等变 | 弱，需数据学习 |
| 数据效率 | 小数据也能训 | 需要大量数据/预训练 |
| 计算 | 线性于像素数 | 二次于 token 数 |
| 位置 | 隐式（卷积结构） | 显式位置编码 |
| 可扩展 | 中等 | 好（Scaling） |
| 典型 | ResNet、ConvNeXt | ViT、Swin |

**趋势：** ViT 在大数据下超过 CNN；ConvNeXt 把 Transformer 的设计（大 kernel、LayerNorm、GELU）搬回 CNN，证明架构差距可缩小。实际部署常看数据量、延迟、硬件。

**追问：为什么 ViT 需要更多数据？** 缺少局部性/平移等变先验，必须从数据中学；小数据下 CNN 更强，ViT 需强增强/蒸馏/MAE 预训练。

---

## Q141：ViT 和 CNN 有什么区别？（字节跳动 / 美团）

> [!NOTE]
> - **锚点**：像素网格 vs 切 patch 成 token → 局部卷积 vs 全局自注意力 → 显式位置编码
> - **15 秒**：相同点都做图像分类。差异在输入建模：CNN 吃像素网格、局部卷积、位置隐式；ViT 把图像切 patch 当 token、全局自注意力、要显式位置编码。CNN 先验强、ViT 弱所以更吃数据。大数据 ViT 强，小数据边缘 CNN 占优。

答：

| | CNN | ViT |
|---|---|---|
| 输入 | 像素网格 | 图像切 patch → token |
| 建模 | 局部卷积 | 全局自注意力 |
| 位置 | 卷积隐式 | 可学习位置编码 |
| 归纳偏置 | 强 | 弱 |
| 数据需求 | 较小 | 大（或强预训练） |
| 可解释 | 特征图 | 注意力图 |

**ViT 流程：**

```text
图像 → 切 P×P patch → flatten → 线性投影 → +[CLS] + 位置编码
     → Transformer Encoder × L → [CLS] → 分类头
```

**结论：** ViT 在足够数据下更强、更易扩展；CNN 在小数据、边缘设备、低延迟场景仍有优势；Swin 用窗口注意力兼顾两者。

---

## Q142：ViT 的 patch embedding 是怎么做的，一般怎么预训练？（科大讯飞 / 阿里巴巴）

> [!NOTE]
> - **锚点**：切 P×P patch → flatten → 线性投影 → 加位置编码和 CLS → 监督或自监督
> - **15 秒**：ViT 把图像切 P 乘 P 的 patch，每个拉平成 3P 方维再线性投到 d 维，等价于 kernel 和 stride 都等于 P 的卷积，最后加位置编码和 CLS。预训练有监督用大分类集，自监督用 MAE 重建或 BEiT，多模态用 CLIP 对比。

答：**Patch embedding：**

1. 图像 $`H\times W\times3`$ 切成 $`P\times P`$ 的 patch，共 $`N=(H/P)(W/P)`$ 个；
2. 每个 patch flatten 成 $`3P^2`$ 维向量；
3. 线性投影到 $`d`$ 维（等价于 kernel=P、stride=P 的卷积）；
4. 加可学习位置编码和 `[CLS]` token。

```python
patch_embed = nn.Conv2d(3, d, kernel_size=P, stride=P)  # 等价实现
```

**预训练方式：**

- **监督预训练**：ImageNet-21k / JFT-300M 分类；
- **自监督**：MAE（mask 掉 patch 重建像素）、BEiT（预测离散视觉 token）、DINO（自蒸馏）；
- **多模态**：CLIP 对比学习。

**追问：为什么 ViT 需要位置编码？** patch 序列本身无序，位置编码告诉模型每个 patch 在原图的位置。

---

## Q143：Transformer 和计算机视觉是怎么结合的？（理想）

> [!NOTE]
> - **锚点**：三个结合方向 → 纯 ViT 替代 → CNN 混合 → 特定模块如 DETR
> - **15 秒**：三条路线。一是纯 Transformer 替代 CNN，如 ViT、Swin 做分类检测分割；二是 CNN 加 Transformer 混合，CNN 提局部、Transformer 建全局；三是做特定模块，DETR 做检测去 NMS，DiT 做扩散，CLIP、LLaVA 用 ViT 做视觉编码。

答：三条路线：

1. **纯 Transformer 替代 CNN**：ViT、DeiT、Swin（窗口 + 层次）、PVT；用于分类/检测/分割。
2. **CNN + Transformer 混合**：CNN 提局部特征，Transformer 建模全局（如 BoTNet、CoAtNet、DETR 的 backbone + transformer）。
3. **Transformer 做特定模块**：
   - DETR：用 Transformer 做目标检测的集合预测，去掉 NMS；
   - 分割：SETR、Mask2Former；
   - 生成：DiT（扩散 Transformer）、Stable Diffusion 的 UNet 中引入 attention；
   - 多模态：CLIP、BLIP、LLaVA 用 ViT 做视觉编码器。

**趋势：** 视觉 backbone 从 CNN → ViT/Swin → 多模态统一（ViT + LLM）；但边缘部署仍大量用 CNN/轻量 ViT。

---

## Q144：one-stage 和 two-stage 目标检测有什么区别？（华为 / 字节跳动 / 百度）

> [!NOTE]
> - **锚点**：两阶段先候选再分类 vs 一阶段直接密集预测 → 精度 vs 速度 → 实时选一阶段
> - **15 秒**：相同点都输出框加类别。两阶段先生成候选再分类回归，如 Faster R-CNN，精度高尤其小目标但慢；一阶段直接密集预测，如 YOLO、RetinaNet，速度快。高精度离线用两阶段，实时用一阶段。一阶段靠 Focal Loss 解样本不均衡。

答：

| | Two-stage | One-stage |
|---|---|---|
| 流程 | 先生成候选框，再分类回归 | 直接密集预测 |
| 代表 | R-CNN、Fast/Faster R-CNN | YOLO、SSD、RetinaNet |
| 精度 | 通常更高（尤其小目标） | 略低但进步快 |
| 速度 | 慢 | 快 |
| 复杂度 | RPN + RoI 头 | 单头 |
| 典型场景 | 高精度离线 | 实时检测 |

**Faster R-CNN 的 RPN** 用 anchor 生成候选，RoI Pooling 对齐特征，再分类回归。

**One-stage 的难点：** 正负样本极不均衡，RetinaNet 用 Focal Loss 解决；后续 FCOS/CenterNet 走向 anchor-free。

**现状：** YOLO 系列在速度-精度上追平甚至超过两阶段，工业实时检测基本 one-stage。

---

## Q145：2D 目标检测大体经历了哪几个发展阶段？（滴滴 / 百度）

> [!NOTE]
> - **锚点**：手工特征 → 候选框两阶段 → 端到端回归一阶段 → Anchor-free → Transformer 集合预测
> - **15 秒**：检测的主线是从手工走向端到端。最早 HOG+SVM、DPM 靠手工特征加滑动窗口，R-CNN 到 Faster R-CNN 用选择性搜索或 RPN 找候选再分类，YOLO、SSD 直接把检测当成回归一次出框，后面 FCOS、CenterNet 去掉 anchor，现在 DETR 用集合预测加匈牙利匹配。越往后越端到端，代价是对数据和算力要求更高。

答：

1. **传统方法**：HOG + SVM、DPM（可变形部件模型），手工特征 + 滑动窗口。
2. **深度学习两阶段**：R-CNN（2014，选择性搜索 + CNN）→ Fast R-CNN（RoI Pooling）→ Faster R-CNN（RPN 端到端）。
3. **一阶段**：YOLO（2016，回归）、SSD（多尺度 anchor）、RetinaNet（Focal Loss）。
4. **Anchor-free**：FCOS（逐点回归）、CenterNet（关键点）、CornerNet。
5. **Transformer 检测**：DETR（集合预测 + 匈牙利匹配）、Deformable DETR、DINO。
6. **现代 YOLO**：YOLOv5/v8/v10，anchor-free、解耦头、DFL、NMS-free。

**主线：** 手工 → 候选框 → 端到端回归 → anchor-free → Transformer 集合预测。

---

## Q146：目标检测是怎么做的？（腾讯 / 钉钉）

> [!NOTE]
> - **锚点**：Backbone 提特征 → Neck 多尺度融合 → Head 分类回归 → NMS 后处理
> - **15 秒**：检测就是提特征、出框、去重。Backbone 抽特征，Neck 像 FPN 做多尺度融合让小目标也有高分辨率，Head 同时出类别和框偏移，最后 NMS 去掉重叠框。两阶段先出候选再精修，一阶段做密集预测。真正的核心其实是正负样本分配。

答：通用流程：

```text
图像 → Backbone（ResNet/ViT）提特征
     → Neck（FPN/PAN）多尺度融合
     → Head（分类 + 框回归）
     → 后处理（NMS/阈值）
```

**关键概念：**

- **Anchor**：预定义不同尺度/长宽比的框，网络预测偏移与置信度；
- **正负样本分配**：IoU 阈值或自适应（ATSS/SimOTA）；
- **损失**：分类（CE/Focal）、框回归（Smooth L1/IoU 系列）、目标性；
- **NMS**：去除重叠框；
- **多尺度**：FPN 让小目标也有高分辨率特征。

**两类范式：**

- 两阶段：候选 + 精修（Faster R-CNN）；
- 一阶段：密集预测（YOLO/FCOS）。

**面试可加分：** 提 DETR 的集合预测与匈牙利匹配，以及「检测的核心是正负样本分配」。

---

## Q147：讲一下 YOLO 的原理。（京东 / 转转）

> [!NOTE]
> - **锚点**：图像划网格 → 每格预测框和类别 → 置信度含 IoU → 一次前向 + NMS
> - **15 秒**：YOLO 把检测当成一次回归。图像划成 S×S 网格，每格预测 B 个框的偏移、宽高、置信度和 C 个类别，输出张量是 S×S×(B×5+C)，置信度等于有物体概率乘 IoU，一次前向就能出所有框再 NMS。好处是快、有全局上下文，初代小目标和定位差，后面靠 anchor、多尺度、解耦头补齐。

答：YOLO = **You Only Look Once**，把检测变成单次回归：

1. 输入图像划成 $`S\times S`$ 网格；
2. 每个格子预测 $`B`$ 个框（中心偏移、宽高、置信度）和 $`C`$ 个类别概率；
3. 置信度 = 有物体的概率 × 预测框与真实框的 IoU；
4. 一次前向输出所有框，阈值过滤 + NMS 得到结果。

**输出张量：** $`S\times S\times(B\times5+C)`$。

**优点：** 端到端、速度快、全局上下文。

**缺点（初代）：** 小目标差、定位精度低、格子内多物体难处理；后续 v2/v3 用 anchor、多尺度、FPN、更好 backbone 改进。

**演进：** v1 网格回归 → v2 anchor + BN → v3 多尺度 + Darknet-53 → v4/v5 工程优化 → v8 anchor-free + 解耦头。

---

## Q148：YOLO 和 R-CNN 的区别是什么？（科大讯飞）

> [!NOTE]
> - **锚点**：两阶段拆解 vs 一阶段回归 → 候选生成 → 速度精度 → 全局信息
> - **15 秒**：相同点是都在做框加分类。关键差异在范式：R-CNN 系拆成先找候选再分类，YOLO 当成回归一次输出全图所有框，所以快、吃全局信息，早期精度和小目标稍弱，现在已经很接近。要实时选 YOLO，要高精度小目标可看两阶段。

答：

| | R-CNN 系 | YOLO |
|---|---|---|
| 范式 | 两阶段：候选 + 分类 | 一阶段：密集回归 |
| 候选框 | 选择性搜索/RPN | 网格/anchor 直接预测 |
| 速度 | 慢（尤其 R-CNN） | 快（实时） |
| 精度 | 高（小目标好） | 早期略低，现已接近 |
| 全局信息 | 局部 RoI | 全图一次前向 |
| 训练 | 多阶段（早期） | 端到端 |

**本质区别：** R-CNN 把检测拆成「找候选 → 分类」，YOLO 把检测当成「回归问题」一次输出。

**追问：YOLO 为什么快？** 单次前向、无候选生成、全图共享特征；代价是早期定位/小目标弱。

---

## Q149：YOLOv3 和 YOLOv8 有什么区别？（得物 / 百度 / 高德）

> [!NOTE]
> - **锚点**：anchor-based 耦合头 → anchor-free 解耦头 → DFL 分布回归 → 动态样本分配
> - **15 秒**：两者都是 YOLO 的连续迭代。相同点都是单阶段、多尺度。v3 用 anchor 加耦合头，v8 改成 anchor-free 直接预测中心到边框距离，分类回归用解耦头减少冲突，框回归改用 DFL 分布建模，正样本用 TaskAlignedAssigner 动态分配。v8 更强更快，但两者都还要 NMS，v10 才 NMS-free。

答：

| 维度 | YOLOv3 | YOLOv8 |
|---|---|---|
| Backbone | Darknet-53 | CSPDarknet + C2f |
| Neck | FPN | PAN-FPN |
| Head | anchor-based，耦合头 | anchor-free，解耦头 |
| 正负样本 | IoU 阈值 | TaskAlignedAssigner（动态分配） |
| 损失 | MSE + BCE | CIoU + DFL + BCE |
| 增强 | 常规 | Mosaic、MixUp、Copy-Paste |
| NMS | 需要 | 需要（v10 才 NMS-free） |
| 多尺度 | 3 尺度 | 3 尺度 + 更强特征融合 |

**核心变化：**

1. **Anchor-free**：直接预测中心点到边框距离，减少超参；
2. **解耦头**：分类与回归分支分开，减少任务冲突；
3. **DFL**：把框回归建模为分布，提升边界精度；
4. **动态标签分配**：按分类与定位质量联合分配正样本，训练更稳。

---

## Q150：YOLOv3 怎么选择 Anchor？（阿里巴巴）

> [!NOTE]
> - **锚点**：k-means 聚类真值框 → 1-IoU 距离 → 9 个按面积分三尺度 → 大图小 anchor
> - **15 秒**：YOLOv3 在训练集真实框上做 k-means 聚出 9 个 anchor，按面积分到三个尺度。距离用 1 减 IoU 而不是欧氏，因为框尺度差太大。大特征图配小 anchor 管小物体，小特征图配大 anchor。每个尺度 3 个是经验值，现代 anchor-free 已经省掉这步。

答：YOLOv3 用 **k-means 聚类**在训练集真实框上得到 9 个 anchor，按面积分到 3 个尺度（大/中/小特征图）：

```text
小特征图（13×13）→ 大 anchor（检测大物体）
中特征图（26×26）→ 中 anchor
大特征图（52×52）→ 小 anchor
```

**距离度量：** 用 $`1-\text{IoU}`$ 而不是欧氏距离，因为框的尺度差异大：

```math
d(\text{box}, \text{centroid}) = 1 - \text{IoU}(\text{box}, \text{centroid})
```

**COCO 上的 9 个 anchor（示例）：**

```text
(10,13), (16,30), (33,23), (30,61), (62,45), (59,119),
(116,90), (156,198), (373,326)
```

**追问：anchor 数量怎么定？** 每个尺度 3 个是经验值；太多增加计算，太少覆盖不足。现代 anchor-free 方法直接去掉这一步。

---

## Q151：YOLO 的损失函数是怎样的，GIoU loss 怎么算？（科大讯飞 / 阿里巴巴 / 荣耀）

> [!NOTE]
> - **锚点**：框回归 + 目标性 + 分类 → IoU 不相交梯度为零 → 加最小闭包惩罚 → GIoU Loss
> - **15 秒**：YOLOv3 损失分三块：框回归、目标性 BCE、分类 BCE。GIoU 等于 IoU 减去闭包框里不属于并集那部分的比例，Loss 就是 1 减 GIoU。加闭包惩罚是为了解决 IoU 在不相交时恒为零、没梯度的问题，后面 DIoU 加中心距、CIoU 再加长宽比。

答：YOLOv3 的损失分三部分：

```math
L = L_{\text{box}} + L_{\text{obj}} + L_{\text{cls}}
```

- **框回归**：早期用 MSE，后改用 GIoU/CIoU；
- **目标性**：BCE（有无物体）；
- **分类**：BCE（多标签，因一个框可能多类）。

**GIoU：**

```math
\text{GIoU} = \text{IoU} - \frac{|C \setminus (A\cup B)|}{|C|}
```

其中 $`C`$ 是能包住 A、B 的最小闭包框。GIoU 在不相交时仍有梯度（IoU 为 0 时梯度消失），惩罚「离得远」。

**GIoU Loss：** $`L_{\text{GIoU}} = 1 - \text{GIoU}`$。

**后续：**

- DIoU：加入中心点距离惩罚；
- CIoU：再加长宽比一致性，收敛更快；
- DFL（YOLOv8）：把框回归变成离散分布，学习更细。

---

## Q152：IoU 怎么计算，目标检测里一般有哪些损失优化？（百度）

> [!NOTE]
> - **锚点**：交集比并集 → IoU 不相交无梯度 → GIoU 闭包 → DIoU 中心距 → CIoU 长宽比
> - **15 秒**：IoU 等于交集面积除并集面积，范围 0 到 1，NMS 也用它。框损失演进是：Smooth L1 独立优化四坐标，IoU Loss 尺度不变但不相交时无梯度，GIoU 加闭包，DIoU 加中心距离，CIoU 再加长宽比，现在 YOLOv8 用 DFL 分布化。分类用 Focal 解决正负不均衡。

答：

```math
\text{IoU} = \frac{|A\cap B|}{|A\cup B|}
```

范围 [0,1]，衡量两个框的重叠程度；NMS 也用它。

**损失演进：**

| 损失 | 改进 |
|---|---|
| Smooth L1 | 对离群点鲁棒，但独立优化四个坐标 |
| IoU Loss | 直接优化重叠，尺度不变；不相交时梯度为 0 |
| GIoU | 加最小闭包惩罚，解决不相交无梯度 |
| DIoU | 加中心点距离，收敛更快 |
| CIoU | 加长宽比，综合最好 |
| EIoU | 解耦长宽，更细 |
| DFL | 分布化回归，YOLOv8 用 |

**分类损失：** CE → Focal Loss（解决正负样本不均衡，$`-(1-p_t)^\gamma\log p_t`$）。

**NMS：** 按置信度排序，抑制 IoU 超阈值的框；soft-NMS 用衰减替代硬删。

---

## Q153：CV 和 NLP 的区别与联系是什么？Transformer 之下能否大一统？（百度）

> [!NOTE]
> - **锚点**：CV 连续稠密像素 → NLP 离散稀疏 token → 局部局部性 vs 全局语法 → 多模态统一
> - **15 秒**：相同点都是表示学习加建模。差异是 CV 输入连续像素、有局部平移等变先验，NLP 是离散 token、依赖语法。架构上 ViT 把图像当 token 能统一，但归纳偏置不同，Swin、ConvNeXt 仍受益于局部性。真正的统一是多模态模型视觉编码器加投影加 LLM。

答：

**区别：**

| 维度 | CV | NLP |
|---|---|---|
| 输入 | 连续像素，高维稠密 | 离散 token，稀疏 |
| 结构先验 | 局部性、平移等变 | 序列性、语法 |
| 变长 | 分辨率可变 | 序列长度可变 |
| 标注 | 像素/框 | 文本/标签 |
| 典型模型 | CNN | RNN/Transformer |

**联系：**

- 都是「表示学习 + 序列/空间建模」；
- 卷积可看作局部注意力，注意力可看作全图卷积；
- 多模态需要统一表示空间。

**能否大一统：** 架构上可以（ViT 把图像当 token，Transformer 统一），但**归纳偏置不同**：CV 仍受益于局部性/层次结构（Swin、ConvNeXt），NLP 更依赖全局注意力。真正的统一是多模态模型（CLIP、LLaVA、GPT-4V）：视觉编码器 + 投影 + LLM，而不是「一个架构打天下」。

**追问：ViT 完全取代 CNN 了吗？** 没有；边缘设备、小数据、低延迟场景 CNN 仍占优；Swin/ConvNeXt 是折中。

---


# 八、RNN 与 LSTM

## Q154：RNN 的缺点是什么？（百度 / 美团）

> [!NOTE]
> - **锚点**：串行依赖 hₜ₋₁ → 无法并行 → 长序列连乘梯度消失 → 隐状态记忆瓶颈
> - **15 秒**：RNN 的硬伤是串行和记忆瓶颈。每一步隐状态依赖上一步，沿时间不能并行，GPU 利用率低；反向连乘权重矩阵导致梯度消失，学不到长依赖；所有历史压在固定维度隐状态里，信息有损。这正是 Transformer 用并行加全局注意力替代它的动机。

答：

1. **串行计算**：$`h_t`$ 依赖 $`h_{t-1}`$，无法沿时间维并行，GPU 利用率低。
2. **梯度消失/爆炸**：长序列连乘，难以学习长依赖。
3. **记忆瓶颈**：所有历史压进一个固定维度的隐状态，信息有损。
4. **长程对齐差**：距离远的信息需要多步传递。
5. **训练慢、难堆深**：层数增加后稳定性差。
6. **对变长/并行数据不友好**：padding 与批处理效率低。

**这些缺点正是 Transformer 的动机：** 并行 + 直接全局交互 + 残差稳定。

---

## Q155：RNN 为什么会梯度消失，梯度消失和梯度爆炸的原因及解决方法？（京东 / 百度 / 字节跳动）

> [!NOTE]
> - **锚点**：沿时间连乘权重和激活导数 → 模长小于 1 消失 → 大于 1 爆炸 → 裁剪与门控
> - **15 秒**：根因是反向沿时间 BPTT，梯度是 W 乘激活导数连乘。谱半径小于 1 且 Sigmoid 导数最大才 0.25，指数衰减就消失，大于 1 就爆炸。方法上爆炸用梯度裁剪、谱归一化，消失用 LSTM 门控、残差、ReLU、好初始化，长依赖直接上注意力。

答：反向传播沿时间展开：

```math
\frac{\partial L}{\partial h_1} = \prod_{t=2}^{T} \frac{\partial h_t}{\partial h_{t-1}}
= \prod_{t=2}^{T} W_{hh}^{\top}\,\text{diag}(\sigma'(z_t))
```

- 若 $`\|W_{hh}\|`$ 的谱半径 < 1，且激活导数 < 1（Sigmoid ≤ 0.25），连乘指数衰减 → 消失；
- 若 > 1 → 爆炸。

**解决方法：**

| 问题 | 方法 |
|---|---|
| 消失 | LSTM/GRU 门控、残差、ReLU、合理初始化、梯度裁剪（对爆炸）、正交初始化 |
| 爆炸 | 梯度裁剪、谱归一化、小学习率、teacher forcing 稳定 |
| 长依赖 | 注意力/Transformer、层次 RNN、记忆网络 |

**追问：为什么 LSTM 能缓解？** 见 Q160：cell state 走加法路径，遗忘门接近 1 时梯度近似恒等。

---

## Q156：介绍一下 LSTM。（京东 / 华为 / 美团）

> [!NOTE]
> - **锚点**：cell state 传送带 → 遗忘门 → 输入门 → 输出门
> - **15 秒**：LSTM 是为解决 RNN 长依赖设计的门控网络。核心是一条 cell state 传送带，遗忘门决定留多少旧记忆，输入门决定写多少新信息，输出门决定露出多少到隐状态。更新是 c 等于遗忘门乘旧 c 加输入门乘候选，所以记忆能沿加法路径稳定传递。

答：LSTM（Long Short-Term Memory）是为解决 RNN 长依赖问题设计的门控循环网络。

核心是 **cell state $`c_t`$**（长期记忆）和三个门：

- **遗忘门**：决定保留多少旧记忆；
- **输入门**：决定写入多少新信息；
- **输出门**：决定暴露多少到隐状态。

```math
f_t = \sigma(W_f[h_{t-1},x_t]+b_f)
```

```math
i_t = \sigma(W_i[h_{t-1},x_t]+b_i),\quad
\tilde{c}_t = \tanh(W_c[h_{t-1},x_t]+b_c)
```

```math
c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t
```

```math
o_t = \sigma(W_o[h_{t-1},x_t]+b_o),\quad
h_t = o_t \odot \tanh(c_t)
```

**直觉：** 一条「传送带」$`c_t`$，门控决定何时写、何时忘、何时读。

---

## Q157：LSTM 的内部结构是什么，有几个门，分别做什么？（快手 / 科大讯飞 / 腾讯）

> [!NOTE]
> - **锚点**：遗忘门保留旧 c → 输入门写候选 → 输出门暴露 h → 门用 Sigmoid 候选用 Tanh
> - **15 秒**：LSTM 有三个门加一个候选记忆。遗忘门决定保留多少旧 cell state，输入门决定写入多少候选，输出门决定暴露多少到 hidden。门都用 Sigmoid 当软开关，候选用 Tanh 带正负号。参数量每个门是输入加隐维乘隐维，四个门合计约四倍。

答：三个门 + 一个候选记忆：

| 门 | 作用 | 激活 |
|---|---|---|
| 遗忘门 $`f_t`$ | 保留多少旧 cell state | Sigmoid |
| 输入门 $`i_t`$ | 写入多少候选记忆 | Sigmoid |
| 输出门 $`o_t`$ | 输出多少 cell state 到 hidden | Sigmoid |
| 候选 $`\tilde{c}_t`$ | 新信息 | Tanh |

**数据流：**

```text
c_{t-1} ──×f_t──┐
                ├──► c_t ──tanh──×o_t──► h_t
候选 c~ ──×i_t──┘
```

**为什么门用 Sigmoid：** 需要 (0,1) 的软开关；候选用 Tanh：需要 (-1,1) 的有符号信息。

**参数量：** 每个门 $`(d_h+d_x)\times d_h + d_h`$，四个门合计约 $`4(d_h+d_x)d_h`$。

---

## Q158：LSTM 中每个 Cell 的输入有哪些？（科大讯飞）

> [!NOTE]
> - **锚点**：当前输入 xₜ → 上步隐状态 → 上步 cell state 只走加法 → 门只拼 h 和 x
> - **15 秒**：一个 cell 有三样东西进来：当前输入 xₜ、上一步隐状态 h、上一步 cell state。但要注意，门的线性层只拼 h 和 x，cₜ₋₁ 不进门的计算，它是乘遗忘门后直接加到新 cell 上，这是 LSTM 和 GRU 的结构差异之一。初始状态通常 h、c 都设为零。

答：第 $`t`$ 步的输入：

1. **当前输入 $`x_t`$**；
2. **上一步隐状态 $`h_{t-1}`$**；
3. **上一步 cell state $`c_{t-1}`$**（只参与 cell 更新，不直接进门的线性层）。

门的计算只拼接 $`[h_{t-1}, x_t]`$：

```math
[\,h_{t-1}; x_t\,] \in \mathbb{R}^{d_h+d_x}
```

**注意：** $`c_{t-1}`$ 不是门的输入，而是通过 $`f_t \odot c_{t-1}`$ 进入 cell；这是 LSTM 与 GRU 的结构差异之一。

**追问：初始状态怎么定？** 通常 $`h_0=c_0=0`$；也可用可学习参数或编码器输出初始化。

---

## Q159：LSTM 的原理、优点和缺点是什么？（美团 / 腾讯 / 百度）

> [!NOTE]
> - **锚点**：门控 cell 读写 → 缓解梯度消失 → 参数四倍仍串行 → 时序低资源场景
> - **15 秒**：原理是用门控制 cell state 读写，留一条受保护的长期记忆通道。优点是缓解梯度消失能学较长依赖、门控表达强、参数比 Transformer 少，适合小数据和流式。缺点是仍串行、几百步后仍衰减、参数约是 RNN 四倍、难堆深，大多数 NLP 任务已被 Transformer 超过。

答：

**原理：** 用门控控制 cell state 的读写，形成一条受保护的长期记忆通道（Q156）。

**优点：**

1. 缓解梯度消失，能学较长依赖；
2. 门控选择性记忆/遗忘，表达能力强；
3. 对序列长度变化鲁棒；
4. 小数据/短序列上仍有效，参数少。

**缺点：**

1. 仍串行，无法并行；
2. 长依赖仍有限（几百步后衰减）；
3. 参数量是 RNN 的 4 倍；
4. 难堆深、训练慢；
5. 被 Transformer 在大多数 NLP 任务上超越。

**适用：** 时序预测、语音、嵌入式/低资源、流式场景（低延迟、状态化）。

---

## Q160：LSTM 为什么可以缓解梯度消失？（快手 / 百度）

> [!NOTE]
> - **锚点**：cell 加法更新 → 对 c 求导约等于遗忘门 → 遗忘门接近 1 恒等 → 捷径而非消除
> - **15 秒**：关键在于 cell state 是加法更新。对旧 c 求导主要是遗忘门 f，当 f 接近 1，梯度沿 cell 近似恒等传播，不像 RNN 那样被权重矩阵连乘衰减。要说明是提供近似线性的捷径，不是完全消除；f 长期小于 1 照样衰减，隐状态容量也有限。

答：关键在 cell state 的**加法更新**：

```math
c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t
```

对 $`c_{t-1}`$ 求导：

```math
\frac{\partial c_t}{\partial c_{t-1}} = f_t + \text{(通过 } h_{t-1} \text{ 的项)}
```

当遗忘门 $`f_t \approx 1`$ 时，梯度沿 cell state 近似恒等传播，不会像 RNN 那样被权重矩阵连乘衰减。

**更准确的说法：**

- 不是「消除」消失，而是提供一条**近似线性的捷径**；
- 梯度仍会经过门和 tanh，但主路径是加法；
- 这就是「constant error carousel」的思想。

**追问：LSTM 能无限长吗？** 不能；$`f_t`$ 长期 < 1 仍会衰减，且隐状态容量有限。

---

## Q161：RNN 和 GRU 的区别是什么，网络结构有何不同？（京东）

> [!NOTE]
> - **锚点**：无门 vs 两门 → 更新门控保留写新 → 重置门管候选 → 参数量减少无独立 cell
> - **15 秒**：相同点都是循环结构。GRU 相对 RNN 加了更新门和重置门，更新门用一个权重同时控制保留旧和写入新，重置门控制候选用到多少旧隐状态，所以 GRU 只有 h 没有独立 cell。参数约是 RNN 三倍、LSTM 的四分之三，训练更快效果常接近 LSTM。

答：

| | RNN | GRU |
|---|---|---|
| 门 | 无 | 更新门 $`z`$、重置门 $`r`$ |
| 状态 | 只有 $`h`$ | 只有 $`h`$（无独立 cell） |
| 参数量 | 少 | 约 RNN 的 3 倍（LSTM 的 3/4） |
| 长依赖 | 差 | 较好 |

**GRU 公式：**

```math
z_t = \sigma(W_z[h_{t-1},x_t]),\quad
r_t = \sigma(W_r[h_{t-1},x_t])
```

```math
\tilde{h}_t = \tanh(W_h[r_t\odot h_{t-1}, x_t])
```

```math
h_t = (1-z_t)\odot h_{t-1} + z_t\odot \tilde{h}_t
```

**与 LSTM 的区别：**

- 两个门 vs 三个门；
- 无独立 cell state，$`h`$ 兼作记忆；
- 更新门同时控制「保留旧」与「写入新」（$`1-z`$ 与 $`z`$）；
- 参数更少、训练更快，效果常接近 LSTM。

---

## Q162：RNN、LSTM、Transformer 都讲一讲。（拼多多 / 百度 / 科大讯飞）

> [!NOTE]
> - **锚点**：RNN 递归 → LSTM 门控加法 → Transformer 去递归用注意力 → 并行与长依赖递进
> - **15 秒**：三者是一条演进线。RNN 靠循环隐状态建模序列，但串行加梯度问题；LSTM 用门控加 cell 加法路径缓解长依赖，但还是串行；Transformer 去掉递归，用自注意力直接全局检索，换来可并行和可扩展，代价是 O(n²) 复杂度和显式位置编码。

答：

| | RNN | LSTM | Transformer |
|---|---|---|---|
| 结构 | 循环隐状态 | 门控 + cell state | 自注意力 + FFN |
| 并行 | 否 | 否 | 是 |
| 长依赖 | 差 | 中 | 强 |
| 复杂度 | $`O(n d^2)`$ | $`O(n d^2)`$ | $`O(n^2 d)`$ |
| 位置 | 隐式 | 隐式 | 显式编码 |
| 参数量 | 小 | 中 | 大 |
| 典型 | 早期序列 | 语音/时序 | LLM |

**演进逻辑：**

- RNN 解决「序列建模」，但串行 + 梯度问题；
- LSTM 用门控 + 加法路径缓解长依赖；
- Transformer 用注意力直接建模全局，换取并行与可扩展性。

**一句话：** 「RNN 是递归，LSTM 是带闸门的递归，Transformer 是去掉递归、用注意力做全局检索。」

---

## Q163：RNN 和 Transformer 的优缺点各是什么？（理想 / 拼多多）

> [!NOTE]
> - **锚点**：RNN 线性但串行 → Transformer 并行但二次 → 各有适用边界 → 混合方案
> - **15 秒**：相同点都能建模序列。RNN 是 O(n) 复杂度、状态化、流式友好但串行长依赖弱；Transformer 并行、全局依赖、可扩展好，但 O(n²) 复杂度、显存大、无状态要 KV Cache、小数据易过拟合。通用大模型选 Transformer，超长流式低资源可以选 RNN、Mamba 或混合。

答：

**RNN：**

- 优点：$`O(n)`$ 复杂度、状态化、流式友好、参数少、适合短序列/边缘。
- 缺点：串行、长依赖差、难并行、难堆深。

**Transformer：**

- 优点：并行、全局依赖、可扩展、易堆叠、Scaling 好。
- 缺点：$`O(n^2)`$ 复杂度、显存大、无状态（需 KV Cache）、小数据易过拟合。

**选择：**

- 超长序列/流式/低资源：RNN、SSM（Mamba）、RWKV；
- 通用 NLP/多模态/大模型：Transformer；
- 混合：Transformer + 局部/线性模块（如 Jamba）。

---

## Q164：LSTM、CNN、Transformer 各自的优缺点是什么，什么情况用哪个？（科大讯飞 / 腾讯）

> [!NOTE]
> - **锚点**：LSTM 序列状态化 → CNN 局部并行 → Transformer 全局可扩展 → 按数据延迟选型
> - **15 秒**：三者优化方向不同。LSTM 擅长序列、状态化、参数少、适合流式；CNN 局部特征、权重共享、数据效率高、适合图像和短文本；Transformer 全局依赖、可扩展、适合大模型。选型看数据和延迟：小数据低延迟边缘用 CNN、LSTM，长依赖大规模用 Transformer，超长序列用稀疏或 Mamba。

答：

| 模型 | 优点 | 缺点 | 适用 |
|---|---|---|---|
| LSTM | 序列建模、状态化、参数少、流式 | 串行、长依赖弱、难并行 | 时序预测、语音、嵌入式、在线流式 |
| CNN | 局部特征、并行、参数共享、数据效率高 | 长依赖需堆叠、全局建模弱 | 图像、短文本分类、边缘部署 |
| Transformer | 全局依赖、并行、可扩展 | 二次复杂度、数据/算力需求大 | LLM、多模态、长文本、通用 |

**选择原则：**

1. 数据量小、延迟低、边缘：CNN/LSTM；
2. 需要长依赖 + 大规模：Transformer；
3. 超长序列：稀疏/线性 Transformer、Mamba；
4. 流式且要低延迟：LSTM/状态空间模型。

**加分：** 不要绝对化；工业界常混合（CNN backbone + Transformer head）。

---

## Q165：Transformer 相较于 RNN，性能为什么会提升？（小米 / 饿了么）

> [!NOTE]
> - **锚点**：任意两点路径为 1 → 全序列并行 → 动态注意力路由 → 残差可深堆叠
> - **15 秒**：提升有四个层面。长依赖上任意两位置路径长度是一，梯度不衰减；全序列矩阵乘能充分并行，GPU 吞吐高；注意力权重随数据动态路由，比 RNN 静态权重表达强；残差加 LN 能深堆叠，Scaling 平滑。但前提是数据算力充足，小数据下 RNN、CNN 未必更差。

答：四个层面：

1. **长依赖**：任意两位置路径长度 1，梯度不衰减；RNN 要传 $`n`$ 步。
2. **并行**：全序列矩阵乘，GPU 吞吐高，同样算力能训更多数据。
3. **表达**：注意力权重是数据相关的动态路由，RNN 的循环权重共享且静态。
4. **可扩展**：残差 + LN 支持深堆叠，Scaling law 平滑。

**注意：** 提升不是「注意力一定比循环强」，而是「在数据/算力充足时，Transformer 的并行性和可扩展性带来更高上限」；小数据下 RNN/CNN 仍可能更好。

---

## Q166：Transformer 是怎么刻画时序信息的？（滴滴）

> [!NOTE]
> - **锚点**：去递归对排列不敏感 → 加位置编码 → 因果 mask 保时序 → 相对位置感知距离
> - **15 秒**：Transformer 没有递归，顺序全靠显式信号。一是位置编码，正弦、可学习或 RoPE，把位置注入表示或注意力；二是因果 mask 限制只看左侧保证自回归；三是相对位置如 ALiBi、RoPE 感知距离。去掉位置编码模型就对排列不敏感，这和 RNN 用隐状态隐式编码完全不同。

答：三种方式：

1. **位置编码**：正弦/可学习/RoPE，把位置注入表示或注意力；
2. **因果 mask**：限制只能看左侧，保证自回归的时序性；
3. **相对位置**：T5 bias/ALiBi/RoPE 让注意力感知距离。

**与 RNN 的区别：** RNN 用隐状态递推隐式编码顺序；Transformer 没有递归，顺序完全依赖显式位置信号；去掉位置编码后，模型对排列不敏感。

**追问：因果 mask 能替代位置编码吗？** 部分可以（NoPE 研究表明因果结构本身携带顺序信息），但显式位置编码更直接、更可控。

---

## Q167：TextRNN 的网络结构是怎样的？（字节跳动）

> [!NOTE]
> - **锚点**：Embedding → BiLSTM 正反拼接 → 池化或末隐态 → Dropout 全连接分类
> - **15 秒**：TextRNN 是经典文本分类结构。先 Embedding 把 token 映射成向量，过 BiLSTM 前向加后向，取两个方向最后隐状态拼接或对时间维池化，再 Dropout 加全连接 Softmax。用双向是为了吃左右上下文，但推理要整条序列、不能流式。参数少、快，但表示能力不如 BERT。

答：经典文本分类结构：

```text
token ids → Embedding → BiLSTM → 取最后隐状态/池化 → Dropout → FC → Softmax
```

**细节：**

- **Embedding**：预训练词向量或随机初始化；
- **BiLSTM**：前向 + 后向，拼接两个方向的最后隐状态（或对时间维做 max/mean pooling）；
- **分类头**：全连接 + Dropout；
- **变体**：TextCNN（多尺寸卷积 + max pooling）、TextRCNN、HAN（层次注意力）。

**为什么 BiLSTM：** 双向捕捉左右上下文；但推理需完整序列，不能流式。

**追问：和 BERT 比？** TextRNN 参数少、快，但表示能力弱；BERT 预训练 + 微调通常更强，成本更高。

---

## Q168：为什么基于 GRU 的行为序列召回，效果可能比 ItemCF 更差？（携程）

> [!NOTE]
> - **锚点**：序列太短稀疏 → 共现信号强 ItemCF 直接吃 → 目标不一致流行度偏差 → 双路融合
> - **15 秒**：这很常见。一是序列短 GRU 学不到转移模式；二是电商“买了 A 又买 B”共现统计很稳，ItemCF 直接利用，样本效率高；三是 GRU4Rec 优化下一件而召回要全局相关性，还倾向热门；四是新物品没 embedding，ItemCF 一次共现就能召回。改进是序列加共现双路召回、冷启动走 ItemCF。

答：这在推荐里很常见，原因有五：

1. **序列太短/太稀疏**：GRU 需要足够长的行为序列学转移模式；短序列退化为噪声。
2. **ItemCF 的共现信号极强**：电商中「买了 A 又买 B」的共现统计非常稳，ItemCF 直接利用，GRU 要从数据中学，样本效率低。
3. **目标不一致**：GRU4Rec 优化 next-item，召回阶段却要全局相关性；且负采样偏差会扭曲分布。
4. **流行度偏差**：GRU 倾向推热门，ItemCF 有归一化（余弦/热度惩罚）更均衡。
5. **冷启动/新物品**：GRU 依赖物品 embedding，新物品学不到；ItemCF 只要有一次共现就能召回。

**改进：**

- 序列 + 共现融合（双路召回）；
- 时间衰减、流行度校正；
- 更长序列/更强负采样；
- 用 SASRec/BERT4Rec 替代 GRU；
- 冷启动走 ItemCF/内容召回。

**面试话术：** 「不是 GRU 一定差，而是它依赖数据量和序列长度；在短序列、强共现的电商场景，ItemCF 是极强 baseline。」

---

## Q169：了解 CNN、RNN 这些神经网络吗？（腾讯 / 科大讯飞）

> [!NOTE]
> - **锚点**：CNN 局部共享 → RNN 循环序列 → LSTM 门控救梯度 → Transformer 全局并行
> - **15 秒**：按“解决什么问题”串起来讲。CNN 局部连接加权重共享，擅长图像、并行好；RNN 用循环隐状态做序列，状态化能流式但串行；LSTM、GRU 是门控改进缓解梯度消失；Transformer 用自注意力全局建模、可并行可扩展，是现在主流。选型看数据结构、规模和延迟。

答：一句话定位 + 一个对比：

- **CNN**：局部连接 + 权重共享，擅长网格数据（图像），并行好、参数效率高。
- **RNN**：循环隐状态，擅长序列，状态化、流式，但串行、长依赖弱。
- **LSTM/GRU**：RNN 的门控改进，缓解梯度消失。
- **Transformer**：自注意力全局建模，并行、可扩展，当前主流。

**回答结构：** 先给「各自解决什么问题」，再给「优缺点」，最后说「如何选型」；如果面试官深入，就展开 Q129/Q154/Q163。

---

# 九、词向量与分词

## Q170：什么是 Embedding，词嵌入和句嵌入有什么不同？（阿里巴巴 / 字节跳动）

> [!NOTE]
> - **锚点**：离散对象映射稠密向量 → 词嵌入查表 → 句嵌入编码池化 → 粒度与用途不同
> - **15 秒**：Embedding 把离散对象映射到低维稠密向量，语义近的也近。相同点都是向量表示，差异在粒度和来源：词嵌入查表得到，粒度是 token；句嵌入是模型编码加池化或对比学习得到，粒度是句子。维度要权衡语义精度和存储计算。

答：Embedding 是把离散对象（词、物品、用户）映射到低维稠密向量的表示，使语义相近的对象在向量空间接近。

| | 词嵌入 | 句嵌入 |
|---|---|---|
| 粒度 | token/词 | 句子/段落/文档 |
| 来源 | 查表（Word2Vec/BERT 输入层） | 池化/编码器输出 |
| 用途 | 输入表示、相似度 | 检索、聚类、分类 |
| 例子 | Word2Vec、GloVe | Sentence-BERT、BGE |

**关键：** 词嵌入是「查表得到」，句嵌入是「模型编码得到」；句嵌入需要池化（CLS/mean/last）或对比学习训练。

**追问：Embedding 维度怎么选？** 词表大、语义细选大（768/1024）；简单任务 128/256 够；维度越大存储与计算越贵。

---

## Q171：Embedding 是如何工作的？（字节跳动 / 拼多多）

> [!NOTE]
> - **锚点**：可学习矩阵查表 → 等价 one-hot 乘矩阵 → 只更新被查行 → 分布式假设
> - **15 秒**：本质是可学习矩阵 E 的查表。前向取第 i 行，等价于 one-hot 乘 E；反向只有被查到的行收到梯度，是稀疏更新，常用 AdaGrad 这类优化器。训练可以端到端，也可先用 Word2Vec 预训练再微调。它能表达语义靠分布式假设：上下文相似的词语义相近。

答：本质是**查表 + 可学习矩阵**：

```math
e_i = E[i],\qquad E \in \mathbb{R}^{V\times d}
```

前向时等价于 one-hot 向量乘矩阵：

```math
e_i = \text{onehot}(i)^{\top} E
```

反向时只有被查到的行收到梯度（稀疏更新），所以优化器常用 sparse gradient/AdaGrad。

**训练方式：**

1. **端到端**：作为网络第一层，随任务训练；
2. **预训练**：Word2Vec/GloVe 初始化，再微调或冻结；
3. **上下文相关**：BERT 的输入 embedding 是静态的，但经过多层后变成上下文表示。

**追问：为什么 embedding 能表达语义？** 分布式假设：上下文相似的词语义相似；训练目标（预测上下文/共现）把这种相似性编码进向量。

---

## Q172：Word2Vec 是如何训练的？（美团 / 科大讯飞）

> [!NOTE]
> - **锚点**：滑动窗口建样本 → CBOW 或 Skip-gram → 原始 softmax 太贵 → 负采样或层次 softmax
> - **15 秒**：Word2Vec 用局部窗口做预测学词向量。CBOW 用上下文预测中心词，Skip-gram 反过来。原始 softmax 分母要遍历整个词表太贵，所以用两种加速：负采样把多分类变成正样本加 k 个随机负样本的二分类，层次 softmax 用 Huffman 树把 O(V) 降到 O(log V)。

答：两种模式 + 两种加速：

**目标：** 用局部上下文预测词，学词向量。

- **CBOW**：用上下文词预测中心词；
- **Skip-gram**：用中心词预测上下文词。

**原始 softmax 太贵**（词表 $`V`$ 大），用：

1. **负采样（Negative Sampling）**：把多分类变成二分类，正样本是真实上下文词，负样本随机采 $`k`$ 个；损失：

```math
\log\sigma(u_o^{\top}v_c) + \sum_{i=1}^{k}\mathbb{E}_{w_i\sim P_n}\log\sigma(-u_{w_i}^{\top}v_c)
```

2. **层次 Softmax**：用 Huffman 树把 $`O(V)`$ 降到 $`O(\log V)`$。

**训练细节：** 滑动窗口、下采样高频词、动态窗口；每个词得到两个向量（中心/上下文），通常取中心向量或平均。

---

## Q173：Word2Vec 的两种训练方式 CBOW 和 Skip-gram 有什么区别？

> [!NOTE]
> - **锚点**：上下文预测中心 vs 中心预测上下文 → 训练信号多少 → 速度与低频词 → 按语料选型
> - **15 秒**：相同点都是用局部窗口学词向量。差异在方向：CBOW 用上下文预测中心，多个上下文被平均，快但低频词被稀释；Skip-gram 用中心预测每个上下文词，每对都产生梯度，慢但低频词和语义细节学得好。大语料求质量用 Skip-gram 加负采样，求速度用 CBOW。

答：

| | CBOW | Skip-gram |
|---|---|---|
| 输入→输出 | 上下文 → 中心词 | 中心词 → 上下文 |
| 训练信号 | 多个上下文词平均 | 每个上下文词单独预测 |
| 速度 | 快 | 慢 |
| 低频词 | 较差（被平均稀释） | 较好 |
| 大语料 | 常用 | 常用（更精细） |
| 向量质量 | 高频词好 | 低频词/语义细节好 |

**直觉：** CBOW 像「完形填空」，Skip-gram 像「一个词能出现在哪些上下文」，后者对每个词对都产生梯度，低频词学得更充分。

**实践：** 大语料、追求质量用 Skip-gram + 负采样；追求速度用 CBOW。

---

## Q174：tokenizer 是怎么把文本切成 token 并做 embedding 的？（商汤 / 科大讯飞）

> [!NOTE]
> - **锚点**：归一化预分词 → BPE 子词切分 → 映射 token id → 查表得向量加位置编码
> - **15 秒**：完整链路是四步。先归一化和预分词按空格标点拆，再用 BPE、WordPiece 或 Unigram 做子词切分，常见词整词、罕见词拆子词平衡词表和 OOV，然后映射成 id，未登录用 unk 或字节回退，最后查 embedding 表得向量再加位置编码。中文现代 LLM 多用 byte-level BPE 直接吃字节。

答：流程：

```text
原始文本 → 归一化（Unicode/大小写）→ 预分词（按空格/标点）
        → 子词切分（BPE/WordPiece/Unigram）→ token id
        → embedding 查表 → 向量序列
```

**关键：**

1. **子词切分**：平衡词表大小与 OOV，常见词整词、罕见词拆子词；
2. **特殊 token**：`[CLS]`、`[SEP]`、`<bos>`、`<eos>`、`<pad>`；
3. **词表映射**：token → id，OOV 用 `<unk>` 或字节回退；
4. **embedding**：id 查表得到向量，再加位置编码。

**追问：中文怎么切？** 按字/子词（BPE 在字节或字级别），避免分词错误；现代 LLM 多用 byte-level BPE，直接处理 UTF-8 字节。

---

## Q175：BPE 分词的原理是什么？（小红书 / 滴滴）

> [!NOTE]
> - **锚点**：初始字符词表 → 统计相邻对频率 → 合并最高频 → 编码按规则贪心切
> - **15 秒**：BPE 是自底向上合并。词表初始是所有字符或字节，反复统计相邻 token 对频率，把最高频的一对合并，重复到目标词表大小，编码按规则贪心切分。好处是数据驱动、能回退到字符处理 OOV，缺点是贪心合并不保证全局最优。WordPiece 是按似然合并不是按频率。

答：Byte Pair Encoding，自底向上合并：

1. 初始词表 = 所有字符（或字节）；
2. 统计语料中相邻 token 对的频率；
3. 合并频率最高的 pair，加入词表；
4. 重复直到达到目标词表大小；
5. 编码时按合并规则贪心切分。

**例子：**

```text
low, lower, lowest
初始: l o w, l o w e r, l o w e s t
合并 l+o → lo, 再 lo+w → low ...
```

**优点：** 数据驱动、可处理 OOV（回退到字符/字节）、词表可控。
**缺点：** 贪心合并不保证全局最优；对形态丰富的语言可能切得碎。

**变体：** WordPiece（按似然而非频率合并）、Unigram（从大词表删减）、SentencePiece（把空格也当符号，语言无关）。

---

## Q176：Transformer 的词表是如何构建的？（钉钉）

> [!NOTE]
> - **锚点**：语料统计 → 预分词 + 子词算法 → 定词表大小 → 加特殊 token 存合并规则
> - **15 秒**：流程是先统计目标领域语料，预分词后用 BPE、WordPiece 或 Unigram 学合并规则，然后权衡覆盖率和参数、序列长度定词表大小，补上 pad、bos、eos、unk 以及保存词表和 merges。规模上 BERT 是 30k，GPT-2 是 50k，Llama 3 到 128k 提升多语言和压缩率。

答：步骤：

1. **语料统计**：目标语言/领域的大规模文本；
2. **预分词**：空格/标点/字节；
3. **子词算法**：BPE/WordPiece/Unigram，训练合并规则；
4. **确定词表大小**：权衡覆盖率、embedding 参数量、序列长度；
5. **加入特殊 token**：pad/bos/eos/unk/系统标记；
6. **映射与保存**：vocab 文件 + merges 规则。

**规模：**

- BERT：30k WordPiece；
- GPT-2：50k BPE；
- Llama 1/2：32k SentencePiece；
- Llama 3：128k，提升多语言与压缩率。

**权衡：** 词表大 → 单 token 信息多、序列短，但 embedding/输出层参数大、长尾 token 训练不足；词表小 → 参数少，但序列长、计算贵。

---

## Q177：为什么 BGE 这类向量模型通常比直接用 BERT 做相似度更好？（阿里巴巴 / 高德）

> [!NOTE]
> - **锚点**：BERT 目标是 MLM 非相似度 → 句向量坍缩 → 对比学习难负样本 → 池化归一化加指令
> - **15 秒**：BERT 预训练目标 MLM 不是句相似度，直接取 CLS 或 mean 向量有各向异性、空间坍缩，排序能力有限。BGE 等做了三件事：对比学习用 InfoNCE 拉正推难负，明确池化加 L2 归一化让余弦稳定，再用大规模检索问答数据训练，查询侧加指令区分 query 和文档。

答：BERT 的预训练目标是 MLM，不是「句向量相似度」；直接取 `[CLS]` 或 mean pooling 得到的向量，语义相似度排序能力有限（各向异性、坍缩）。

BGE 等做了三件事：

1. **对比学习训练**：正样本（相关句对）+ 难负样本，用 InfoNCE 拉近正对、推远负对；
2. **池化与归一化**：明确用 CLS/mean pooling + L2 归一化，余弦相似度稳定；
3. **大规模高质量数据**：检索/问答/复述数据，覆盖领域；
4. **指令前缀**：查询侧加指令（"为这个句子生成表示用于检索"），区分查询/文档。

**效果：** 向量空间更各向同性、相似度更校准，检索召回显著提升。

**追问：为什么 BERT 的 CLS 不好用？** 预训练没有显式约束 CLS 表示句义，且 MLM 只优化 token 级；句向量需要专门的对比学习目标。

---

## Q178：NLP 里有哪些常见的数据增强方法？（字节跳动 / 百度 / 腾讯）

> [!NOTE]
> - **锚点**：词级 EDA → 句级回译 → 表示级 Mixup 对抗 → 原则是不改标签
> - **15 秒**：增强分几类。词级有同义词替换、随机插入删除交换即 EDA；句级有回译、复述；字符级有拼写和 OCR 噪声做鲁棒性；表示级有 Dropout、Mixup、FGM 对抗，不改文本；还有 LLM 改写和跨语言。原则是增强不能改标签、要和任务匹配，NER 要保住实体边界，小数据收益大。

答：

| 类型 | 方法 | 注意 |
|---|---|---|
| 词级 | 同义词替换、随机插入/删除/交换（EDA） | 可能改变语义 |
| 句级 | 回译（中→英→中）、复述、句式转换 | 质量高但慢 |
| 字符级 | 拼写错误、OCR 噪声、键盘扰动 | 适合鲁棒性 |
| 表示级 | Dropout、Mixup、对抗扰动（FGM/PGD） | 不改文本 |
| 生成式 | LLM 改写/扩写、自助采样 | 成本高、需过滤 |
| 跨语言 | 翻译对齐 | 多语言场景 |

**原则：**

1. 增强不能改变标签；
2. 与任务匹配（分类可用回译，NER 要保留实体边界）；
3. 小数据收益大，大数据收益递减；
4. 增强后要验证分布偏移。

**追问：为什么回译有效？** 它保留语义、改变表面形式，迫使模型学不变特征；但可能引入翻译腔，需过滤。

---


# 十、生成模型与多模态

## Q179：了解 GAN 吗？GAN 的训练过程是怎样的？（vivo / 钉钉）

> [!NOTE]
> - **锚点**：生成器造样本 → 判别器辨真假 → 交替博弈 → D=1/2 时收敛
> - **15 秒**：GAN 是生成器加判别器博弈。先固定生成器训判别器分真假，再固定判别器训生成器骗过它，交替直到分不清、最优 D 为二分之一。实践常把生成器目标从最小化 log(1-D) 改成最大化 log D 防梯度消失。问题是训练不稳、模式坍塌。

答：GAN 由生成器 $`G`$ 和判别器 $`D`$ 组成，二者博弈：

```math
\min_G \max_D\ \mathbb{E}_{x\sim p_{\text{data}}}[\log D(x)]
+ \mathbb{E}_{z\sim p_z}[\log(1-D(G(z)))]
```

**训练流程：**

1. 采样真实样本 $`x`$ 和噪声 $`z`$；
2. $`G(z)`$ 生成假样本；
3. 固定 $`G`$，训练 $`D`$ 区分真假（最大化上式）；
4. 固定 $`D`$，训练 $`G`$ 骗过 $`D`$（最小化 $`\log(1-D(G(z)))`$，实践中常改为最大化 $`\log D(G(z))`$ 以防梯度消失）；
5. 交替进行至收敛（理论最优 $`D=1/2`$，$`p_g=p_{\text{data}}`$）。

**问题：** 训练不稳定、模式坍塌（mode collapse）、难以评估。

---

## Q180：GAN 和扩散模型的区别是什么？（京东）

> [!NOTE]
> - **锚点**：一步映射 vs 多步去噪 → 对抗博弈 vs 噪声回归 → GAN 快不稳 → 扩散稳但慢
> - **15 秒**：相同点都是生成模型。关键差异：GAN 一步映射靠对抗博弈，快但训练不稳、易模式坍塌；扩散多步去噪回归噪声，训练稳覆盖好但采样慢，要蒸馏少步提速。质量都高，GAN 多样性差。现在图像视频主流是扩散 DiT，实时和人脸超分仍有 GAN。

答：

| 维度 | GAN | 扩散模型 |
|---|---|---|
| 生成方式 | 一步（或少步）映射 | 多步去噪（几十到上千步） |
| 训练目标 | 对抗博弈 | 去噪/变分下界 |
| 训练稳定性 | 难，易崩 | 稳定 |
| 模式覆盖 | 易模式坍塌 | 覆盖好 |
| 采样速度 | 快 | 慢（需蒸馏/少步采样） |
| 质量 | 高但多样性差 | 高且多样 |
| 代表 | StyleGAN、BigGAN | DDPM、Stable Diffusion、DiT |

**本质：** GAN 学「如何一步骗过判别器」，扩散学「如何逐步还原数据分布」；前者快但不稳，后者稳但慢。

**趋势：** 图像/视频生成主流是扩散（DiT）；GAN 在实时/超分/人脸等仍有应用；蒸馏（LCM、SDXL-Turbo）在弥补速度。

---

## Q181：了解扩散模型吗？（腾讯 / 百度 / 知乎）

> [!NOTE]
> - **锚点**：前向固定加噪 → 反向学预测噪声 → 噪声回归损失 → 少步与潜空间加速
> - **15 秒**：扩散分前向和反向。前向固定逐步加高斯噪声，可闭式跳到任意步；反向训练网络预测噪声，损失是预测噪声和真实噪声的均方误差，采样从纯噪声逐步去噪。加速有三招：DDIM 少步确定性采样、Latent Diffusion 在 VAE 潜空间扩散省算力、classifier-free guidance 做条件控制。

答：扩散模型分前向加噪和反向去噪：

**前向（固定）：**

```math
q(x_t\mid x_{t-1}) = \mathcal{N}\left(\sqrt{1-\beta_t}\,x_{t-1},\ \beta_t I\right)
```

可闭式采样任意步：

```math
x_t = \sqrt{\bar{\alpha}_t}\,x_0 + \sqrt{1-\bar{\alpha}_t}\,\epsilon
```

**反向（学习）：** 训练网络 $`\epsilon_\theta(x_t,t)`$ 预测噪声，损失：

```math
L = \mathbb{E}_{x_0,t,\epsilon}\left\|\epsilon - \epsilon_\theta(x_t,t)\right\|^2
```

采样时从纯噪声逐步去噪。

**关键改进：**

- DDIM：确定性、少步采样；
- Latent Diffusion：在 VAE 潜空间扩散，省算力（Stable Diffusion）；
- Classifier-free guidance：条件控制；
- DiT：用 Transformer 替代 UNet。

**追问：为什么扩散比 GAN 稳？** 训练目标是回归噪声（监督式），不涉及对抗博弈；但采样慢是代价。

---

## Q182：VAE 和普通自编码器有什么区别？

> [!NOTE]
> - **锚点**：确定性隐向量 vs 均值方差分布 → 加 KL 约束先验 → 重参数化可微 → 能生成
> - **15 秒**：相同点都是编码压缩到潜空间再解码重构。差异是自编码器输出确定向量只优化重构，潜空间不连续没法生成；VAE 输出均值和方差，损失是重构加 KL 贴近标准高斯，再用重参数化 z 等于 μ 加 σ 乘 ε 让采样可微，所以能生成新样本。

答：

| | 自编码器 AE | VAE |
|---|---|---|
| 潜变量 | 确定性向量 | 分布（均值+方差） |
| 编码器输出 | $`z`$ | $`\mu,\sigma`$ |
| 损失 | 重构 | 重构 + KL |
| 生成能力 | 差（潜空间不连续） | 好（可采样） |
| 训练 | 直接 | 重参数化技巧 |

**VAE 损失（ELBO）：**

```math
L = \mathbb{E}_{q(z\mid x)}[\log p(x\mid z)]
- D_{KL}\big(q(z\mid x)\,\|\,p(z)\big)
```

第一项重构，第二项让潜分布接近先验 $`\mathcal{N}(0,I)`$。

**重参数化：** $`z=\mu+\sigma\odot\epsilon,\ \epsilon\sim\mathcal{N}(0,I)`$，让采样可微。

**直觉：** AE 只压缩，VAE 还要求潜空间「连续、可采样」，所以能生成新样本。

---

## Q183：VQ-VAE 使用什么损失函数，训练过程是怎样的？（淘天）

> [!NOTE]
> - **锚点**：编码器输出 → 最近邻码本量化 → 重构加码本加承诺损失 → 直通估计器传梯度
> - **15 秒**：VQ-VAE 用离散码本量化。编码器输出 z，在码本里找最近邻 e，解码器用它重构。损失三部分：重构误差、码本向编码器输出靠拢的 codebook loss、编码器向码本靠拢的 commitment loss，β 通常 0.25，sg 是停止梯度。量化不可导，用直通估计器把 e 的梯度直接传给 z，码本也可用 EMA 更新。

答：VQ-VAE 用离散码本量化潜变量：

1. 编码器输出 $`z_e(x)`$；
2. 在码本 $`\{e_k\}`$ 中找最近邻 $`e_{z}`$，得到离散索引；
3. 解码器用 $`e_z`$ 重构。

**损失：**

```math
L = \|x-\hat{x}\|^2
+ \| \text{sg}[z_e(x)] - e_z \|^2
+ \beta\| z_e(x) - \text{sg}[e_z]\|^2
```

- 第一项：重构；
- 第二项：码本向编码器输出靠拢（codebook loss）；
- 第三项：编码器向码本靠拢（commitment loss），$`\beta`$ 通常 0.25；
- $`\text{sg}`$ 是 stop-gradient。

**梯度：** 量化不可导，用 straight-through estimator：反向时把 $`e_z`$ 的梯度直接传给 $`z_e`$。

**码本更新：** 可用 EMA（指数移动平均）替代 codebook loss，更稳。

---

## Q184：RQ-VAE 和 VQ-VAE 有什么区别？（字节跳动）

> [!NOTE]
> - **锚点**：单码本一次量化 → 多码本逐层量化残差 → 组合空间 K 的 L 次 → 语义 ID
> - **15 秒**：相同点都用离散码本量化。差别是 VQ-VAE 单码本量化一次；RQ-VAE 多码本逐层量化残差，码本一量化后再量化误差 r1 到第 L 层，表示是 L 个离散码的组合。少量码本就有 K 的 L 次方组合空间，由粗到细分层，适合生成语义 ID。

答：VQ-VAE 用**一个**码本做一次量化；RQ-VAE（Residual Quantization VAE）用**多个码本逐层量化残差**：

```text
z → 码本1 量化 → 残差 r1 = z - e1
  → 码本2 量化 r1 → 残差 r2
  → ... → 码本 L 量化 r_{L-1}
```

最终表示是 $`L`$ 个离散码的组合 $`(c_1,\dots,c_L)`$。

**区别：**

| | VQ-VAE | RQ-VAE |
|---|---|---|
| 码本数 | 1 | L（多个） |
| 表示 | 单个码 | 码序列（层次化） |
| 表达能力 | 受码本大小限制 | 组合爆炸，$`K^L`$ 种 |
| 用途 | 图像压缩/生成 | 语义 ID、生成式推荐 |

**优势：** 用少量码本获得巨大组合空间；由粗到细的层次结构，适合「语义 ID」—— 先粗粒度类别，再细粒度属性。

---

## Q185：为什么要在推荐系统里引入 RQ-VAE？（字节跳动 / 美团）

> [!NOTE]
> - **锚点**：物品压成语义 ID → 生成式检索 → 语义相近共享前缀 → 泛化与冷启动
> - **15 秒**：核心是给物品生成语义 ID 来支撑生成式检索。RQ-VAE 把内容压成三段码序列像“词”，用 seq2seq 直接生成目标 ID，不从百万候选中打分。语义相近的共享前缀能泛化，新物品有内容就能编码解冷启动，短 ID 方便 beam search。相比随机 ID 不只死记。挑战是码本坍塌和 ID 冲突。

答：核心是给物品生成**语义 ID（semantic ID）**，支持生成式检索：

1. **离散 token 化**：把物品的多模态/内容特征压缩成 $`(c_1,c_2,c_3)`$ 的码序列，像「词」一样；
2. **生成式推荐**：用 seq2seq/LLM 直接生成目标物品的语义 ID，而不是从百万候选中打分；
3. **泛化与冷启动**：语义相近的物品共享前缀，新物品只要有内容特征就能编码；
4. **层次化**：粗码表示类别，细码表示属性，可解释、可约束；
5. **存储/效率**：ID 短、可枚举，便于 beam search。

**相比随机 ID：** 随机 ID 没有语义，模型只能死记；语义 ID 让相似物品在码空间接近，提升泛化。

**挑战：** 码本坍塌、ID 冲突（不同物品同码）、解码回物品的歧义、生成合法性约束。

---

## Q186：RQ-VAE 的训练中会不会出现码本坍塌，怎么处理？（美团）

> [!NOTE]
> - **锚点**：码本坍塌少数码被用 → 路由正反馈渐变冷 → EMA 与死码重置 → 监控 perplexity
> - **15 秒**：会，坍塌就是只有少数码被用、大部分死掉。原因是编码器输出集中总选同几个码，梯度又只更新被选中的，冷门码更冷。处理有：EMA 更新码本、死码重置为当前 batch 编码、commitment loss 约束、k-means 初始化、加噪声探索，RQ 分层也分担压力。监控码本 perplexity 和死码比例。

答：会。码本坍塌指只有少数码被使用，大部分码「死掉」，表达能力退化。

**原因：**

- 编码器输出集中 → 最近邻总是同几个码；
- 码本初始化不佳；
- 梯度只更新被选中的码，冷门码更冷。

**处理：**

1. **EMA 更新码本**：用移动平均替代梯度，稳定且不易死；
2. **commitment loss**：约束编码器输出靠近码本；
3. **死码重置**：统计使用率，把长期不用的码重置为随机样本/当前 batch 的编码；
4. **多样性正则**：惩罚码使用分布的熵过低；
5. **k-means 初始化**：用聚类中心初始化码本；
6. **分层/残差量化**：RQ 本身通过多码本缓解单码本压力；
7. **温度/噪声**：训练时给 logits 加噪声，鼓励探索。

**监控：** 码本 perplexity、使用率直方图、死码比例。

---

## Q187：CLIP 是怎么训练的，正负样本怎么选？（字节跳动 / 百度 / 快手）

> [!NOTE]
> - **锚点**：双塔编码图文 → L2 归一算相似矩阵 → 对角线为正 → in-batch 负样本 + 可学习温度
> - **15 秒**：CLIP 是双塔对比学习。图文编码器各出向量，L2 归一后算相似度矩阵，对角线是配对正样本，同 batch 其他图文天然是负样本即 in-batch negatives，图到文、文到图对称 InfoNCE 各算一次。大 batch 提供更多负样本很关键，温度可学习。局限是细粒度计数和空间关系弱。

答：CLIP 用双塔对比学习：

- **图像编码器**（ViT/ResNet）→ 图像向量；
- **文本编码器**（Transformer）→ 文本向量；
- 分别 L2 归一化，算相似度矩阵；
- 对角线是正样本（配对的图文），其余是负样本；
- 对称 InfoNCE 损失（图→文、文→图各一次）。

```math
L = -\frac{1}{N}\sum_i \log\frac{\exp(\text{sim}(I_i,T_i)/\tau)}{\sum_j \exp(\text{sim}(I_i,T_j)/\tau)}
```

**正负样本：**

- 正样本：数据集里成对的（图像, 描述）；
- 负样本：**in-batch negatives** —— 同 batch 内其他图文对天然构成负样本，无需额外构造；
- 大 batch（如 32k）提供更多负样本，是关键。

**温度 $`\tau`$**：可学习，控制分布的锐度。

**追问：CLIP 的局限？** 细粒度计数/空间关系弱、检索式偏见、对长文本理解有限。

---

## Q188：BLIP 和 CLIP 的区别与联系是什么？（字节跳动 / 淘天）

> [!NOTE]
> - **锚点**：都用图文对比 → CLIP 只 ITC 双塔 → BLIP 加匹配和生成 → 自举高质量数据
> - **15 秒**：相同点都是多模态预训练、用对比学习对齐图文。差异是 CLIP 只做图文对比、双塔无交互，主打检索和零样本分类；BLIP 在 ITC 之外加图文匹配 ITM 和语言模型生成，有跨模态编码器和解码器，检索、匹配、生成一起做。BLIP 还用 captioner 加 filter 自举高质量数据。

答：

**联系：** 都是图文双塔/多模态预训练，都用对比学习对齐图文。

**区别：**

| | CLIP | BLIP |
|---|---|---|
| 目标 | 仅 ITC（图文对比） | ITC + ITM（匹配）+ LM（生成描述） |
| 结构 | 双塔，无交互 | 双塔 + 跨模态编码器 + 解码器 |
| 能力 | 检索/零样本分类 | 检索 + 生成 + 匹配 |
| 数据 | 图文对 | 图文对 + 合成描述（bootstrapping） |
| 负样本 | in-batch | 难负样本挖掘（ITM） |

**BLIP 的关键：** 用 captioner 生成描述、filter 过滤噪声，自举高质量数据；多任务联合训练让表示既能检索又能生成。

**BLIP-2：** 冻结图像编码器和 LLM，只训 Q-Former 做桥接（Q190），大幅降低训练成本。

---

## Q189：多模态模型的大致结构是什么（图像编码器 + 连接层 + LLM），最容易踩坑的点在哪？（拼多多）

> [!NOTE]
> - **锚点**：视觉编码器出 token → 投影层对齐 LLM → LLM 输出 → 坑在 token 预算和遗忘
> - **15 秒**：结构是三段式：ViT 或 CLIP 出视觉 token，投影层如 MLP、Q-Former 对齐到 LLM 空间，再进 LLM 出文本。最容易踩坑的是分辨率导致 token 爆炸装不下上下文、对齐不足读不懂、全参微调致语言遗忘、过度压缩丢细节、幻觉、2D 空间关系被展平。工程上分阶段训练、冻结骨干、控 token 预算。

答：三段式：

```text
图像 → Vision Encoder（ViT/CLIP）→ 视觉 token
     → Projector/Adapter（MLP/Q-Former/Perceiver）→ 对齐到 LLM 空间
     → LLM（冻结或微调）→ 文本输出
```

**最容易踩的坑：**

1. **对齐不足**：视觉 token 与文本 embedding 分布不匹配，LLM 读不懂 → 需要投影层预训练/阶段训练。
2. **分辨率与 token 数**：高分辨率图像 token 爆炸，上下文装不下 → AnyRes、动态切图、池化。
3. **灾难性遗忘**：全参微调 LLM 导致语言能力下降 → 冻结 LLM、LoRA、混合文本数据。
4. **视觉信息丢失**：过度池化/压缩，细节（小字、计数）丢失。
5. **幻觉**：模型编造图中没有的内容 → 数据质量、对比训练、RLHF。
6. **位置/空间关系**：2D 结构被展平，模型分不清左右上下 → 位置编码（M-RoPE）。
7. **训练数据噪声**：caption 不准，学到错误关联。

**工程建议：** 分阶段训练（对齐 → 指令微调）、冻结骨干、控制 token 预算、做视觉消融评估。

---

## Q190：BLIP-2 中的 Q-Former 起什么作用，为什么要加一个 Query Transformer？（科大讯飞 / 字节跳动）

> [!NOTE]
> - **锚点**：可学习 query → cross-attention 查图像 → 固定数量视觉 token → 压缩对齐解耦
> - **15 秒**：Q-Former 是冻结图像编码器和冻结 LLM 间的轻量桥接。它维护一组可学习 query，用 cross-attention 从图像提信息、self-attention 让 query 交互，输出固定 32 个视觉 token。作用有三：压缩成固定长度控成本、用图文对比匹配生成任务对齐 LLM、两端冻结只训它成本低。比 MLP 多了主动筛选。

答：Q-Former 是冻结图像编码器与冻结 LLM 之间的**轻量桥接**：

1. 维护一组**可学习 query**（如 32 个）；
2. 通过 cross-attention 从图像特征中提取信息；
3. 通过 self-attention 让 query 之间交互；
4. 输出固定数量的视觉 token，送进 LLM。

**作用：**

- **压缩**：把任意数量的图像 patch 压成固定 32 个 token，控制上下文成本；
- **对齐**：用图文对比/匹配/生成任务训练，让视觉表示适配 LLM；
- **解耦**：图像编码器和 LLM 都可冻结，只训 Q-Former，成本低。

**为什么需要 Query Transformer：** 直接 MLP 投影保留全部 patch，token 太多且未筛选；Q-Former 用 query 主动「查询」图像，提取与文本相关的信息，相当于可学习的视觉摘要器。

**两阶段训练：**

1. 视觉-语言表示学习（ITC/ITG/ITM）；
2. 生成式训练（接 LLM，训投影）。

---

## Q191：多模态 Embedding 里怎么平衡文本语义和图像视觉特征的权重？（淘天 / 阿里巴巴）

> [!NOTE]
> - **锚点**：投影对齐让二者可比 → L2 归一防模长主导 → 可学习门控条件化 → 消融评估
> - **15 秒**：没有万能权重，靠对齐加可控融合。最根本是投影把视觉映射到文本空间让二者可比，再 L2 归一防止模长主导，再用可学习门控按样本决定信任哪个模态，训练时随机丢一个模态。评估做纯文本、图像、多模态消融。权重别固定，条件化更好。

答：没有万能权重，靠「对齐训练 + 可控融合」：

1. **投影对齐**：把视觉特征投影到文本空间（MLP/Q-Former），让二者可比；这是最根本的「平衡」。
2. **归一化**：各模态 L2 归一化后再融合，避免某一模态模长大而主导。
3. **可学习权重/门控**：$`e = \alpha e_t + (1-\alpha)e_v`$，$`\alpha`$ 可学习或按任务条件化；门控网络按样本决定信任哪个模态。
4. **对比学习温度**：调节相似度分布的锐度，间接控制模态贡献。
5. **模态 dropout**：训练时随机丢一个模态，防止模型只依赖单模态。
6. **任务加权损失**：多任务（检索/分类/生成）按任务重要性加权。
7. **后期融合 vs 早期融合**：早期拼接让模型自己学；后期加权更可控。

**评估：** 分别做「纯文本」「纯图像」「多模态」消融，看各模态贡献；用检索/分类指标校准权重。

**追问：权重固定好吗？** 不好；不同样本、不同 query 需要不同信任度，条件化权重更优。

---

## Q192：在推荐场景里，MMoE 和 PLE 各自解决什么问题，为什么会出现专家坍缩？（字节跳动 / 哔哩哔哩 / 滴滴）

> [!NOTE]
> - **锚点**：MMoE 多门控软共享 → PLE 分离私有共享治跷跷板 → 坍缩是路由马太效应 → 均衡损失
> - **15 秒**：相同点都是多任务学习缓解负迁移。MMoE 多专家加每任务一 gate 自适应选信息；PLE 分离私有和共享专家、多层渐进提取，解决 MMoE 跷跷板。坍缩本质是路由马太效应，门越选强专家它越强。对策是负载均衡损失、门控熵正则、梯度手术。

答：多任务学习里，任务之间既相关又冲突，硬共享（一个底层）会负迁移，完全分离又浪费数据。

**MMoE（Multi-gate Mixture-of-Experts）：**

- 多个专家网络 + 每个任务一个 gate；
- 每个任务对专家做 softmax 加权，自适应选择共享/私有信息；
- 解决「任务相关性不同」的问题。

**PLE（Progressive Layered Extraction）：**

- 显式分离「任务私有专家」和「共享专家」；
- 多层渐进提取，避免私有信息被共享专家污染；
- 解决 MMoE 中「跷跷板现象」（一个任务涨、另一个跌）。

**专家坍缩的原因：**

1. **路由正反馈**：gate 倾向选当前强的专家 → 更强 → 更常选；
2. **任务不平衡**：样本多/简单的任务主导共享专家；
3. **梯度冲突**：任务梯度方向相反，共享专家学成折中，私有专家退化；
4. **初始化/数据偏差**：少数专家初始占优。

**解决：**

- 负载均衡损失（专家使用率方差）；
- 门控熵正则/温度；
- 任务特定专家（PLE 的 CGC 结构）；
- 梯度手术（PCGrad）、不确定性加权；
- 监控各专家使用率与任务增益。

**一句话：** 「MMoE 让任务选专家，PLE 让任务既有共享又有私有；坍缩本质是路由的马太效应，要靠结构 + 正则 + 监控。」

---

# 附录 A：公式速查

| 主题 | 公式 |
|---|---|
| 缩放点积注意力 | $`\text{softmax}(QK^\top/\sqrt{d_k})V`$ |
| 多头 | $`\text{Concat}(\text{head}_i)W_O`$ |
| 位置编码 | $`PE_{pos,2i}=\sin(pos/10000^{2i/d})`$ |
| RoPE 内积 | $`(R_m q)^\top(R_n k)=q^\top R_{n-m}k`$ |
| LayerNorm | $`\gamma(x-\mu)/\sqrt{\sigma^2+\epsilon}+\beta`$ |
| RMSNorm | $`\gamma x/\sqrt{\text{mean}(x^2)+\epsilon}`$ |
| BN 训练 | batch 统计 + running 更新 |
| BN 推理 | running stats |
| 残差梯度 | $`\partial(x+f)/\partial x = 1+f'`$ |
| LSTM cell | $`c_t=f_t\odot c_{t-1}+i_t\odot\tilde{c}_t`$ |
| GRU | $`h_t=(1-z)\odot h_{t-1}+z\odot\tilde{h}`$ |
| KV Cache | $`2LH_{kv}d_hSB\cdot\text{bytes}`$ |
| 卷积参数 | $`(k^2C_{in}+1)C_{out}`$ |
| GIoU | $`\text{IoU}-|C\setminus(A\cup B)|/|C|`$ |
| VQ 损失 | 重构 + codebook + commitment |
| CLIP | 对称 InfoNCE |
| MoE | $`\sum_{i\in\text{TopK}}g_i(x)E_i(x)`$ |

---

# 附录 B：手撕代码索引

| 题目 | 位置 | 关键点 |
|---|---|---|
| 手撕 Transformer | Q52 | Pre-Norm、因果 mask、多头 reshape |
| 手撕 MHA | Q74 | QKV 投影、缩放、mask |
| 带 KV Cache 的 MHA | Q75 | 历史拼接、mask 偏移 |
| 最小 self-attention | Q76 | 单头、可加 mask |
| GQA | Q77 | `repeat_interleave`、KV 头共享 |

**通用检查清单：**

1. `d_model % n_heads == 0`；
2. `view(B,T,h,d_k).transpose(1,2)`；
3. 缩放 $`\sqrt{d_k}`$；
4. mask 在 softmax 前；
5. `.contiguous().view(B,T,D)`；
6. 输出形状断言。

---

# 附录 C：60 秒答题模板

**注意力类：**

> 「注意力是按相关度加权的软检索：Q 是查询、K 是索引、V 是内容；用 QK 点积算相似度，除以 √d_k 控制方差，softmax 归一化后加权求和。多头是把它拆到多个子空间并行，捕捉不同关系。复杂度 O(n²d)，长序列用 FlashAttention/稀疏/线性注意力优化。」

**Transformer 类：**

> 「Transformer 是 Encoder-Decoder 堆叠：每层自注意力 + FFN + 残差 + LN。自注意力做全局信息混合，FFN 做逐位置变换。训练时因果 mask + teacher forcing 并行，推理时自回归 + KV Cache。现代 LLM 把它改成 Decoder-only，用 Pre-RMSNorm、SwiGLU、RoPE、GQA 提升稳定性和效率。」

**归一化类：**

> 「BN 跨样本、按通道归一化，训练用 batch 统计、推理用 running stats；LN 对单样本跨特征归一化，训练推理一致。Transformer 用 LN 是因为序列变长、batch 可能为 1、padding 干扰 batch 统计。RMSNorm 去掉均值中心化，更快，Llama 用。」

**检测类：**

> 「检测 = backbone 提特征 + neck 多尺度融合 + head 分类回归 + NMS。两阶段先用 RPN 出候选再精修，一阶段直接密集预测。YOLO 把检测当回归，一次前向出所有框；现代 YOLO 用 anchor-free、解耦头、CIoU/DFL 提升精度。」

---

# 附录 D：复习优先级

按面经出现频率与区分度排：

1. **必背**：Q54、Q57、Q63、Q64、Q67、Q84、Q103、Q137、Q156、Q157、Q160、Q175
2. **高频追问**：Q25、Q44、Q45、Q47、Q49、Q59、Q60、Q86、Q113、Q115、Q117、Q119、Q128、Q147、Q149、Q183、Q186、Q190
3. **手撕**：Q52、Q74–Q77（必须能在 15 分钟内写对）
4. **加分项**：Q27、Q58、Q87、Q112、Q118、Q126、Q144、Q153、Q168、Q192

**复习方法：** 每个问题先合上答案，用 30 秒讲「结论 + 为什么 + 代价」；讲不出来的标记，第二轮只看标记。

---

> 本模块与以下文档配合使用：
> [01 八股上 · 基础与架构](01_大模型八股面试题_上_基础与架构.md)、[02 八股下 · 训练与微调](02_大模型八股面试题_下_训练与微调.md)、[03 推理优化](03_大模型推理优化与部署_面试专题.md)、[11 世界模型](11_世界模型_面试专题.md)、[10 多模态](10_多模态大模型_面试专题.md)。
