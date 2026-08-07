# 文献综述：推理风格的一般性原理

检索日期 2026-08-01。**说明：以下多数条目只读了摘要与检索摘要，未通读全文。**
标注「需精读」的是会直接决定选题成败的，必须在动笔前读全文。

---

## 一、已经确立的：CoT 的计算复杂度解释

这正是「用计算量换复杂度」这个直觉的严格版本，已经相当成熟。

- **Merrill & Sabharwal**, *The Expressive Power of Transformers with Chain of Thought*
  (arXiv:2310.07923) — 无 CoT 的常深度 transformer 受限于 TC0；线性步数严格更强；
  多项式步数可解 P-complete 问题。
- **Li et al.**, *Chain of Thought Empowers Transformers to Solve Inherently Serial
  Problems* (arXiv:2402.12875, ICLR'24) — 核心定理：无 CoT 时串行计算量被深度（常数）
  限死；有 T 步中间步骤时串行计算量提升到 T。常深度、常精度、O(log n) 嵌入 + T 步 CoT
  可解任何规模 T 的布尔电路问题。
- **Feng et al.**, *Towards Revealing the Mystery behind Chain of Thought*
  (arXiv:2305.15408)

**结论：CoT 为什么有用，理论上已经解决。串行计算深度。这条不能作为新意。**

## 二、已经确立的：长度轴上的最优点与容量依赖

这条是我原本想提的「深度 × 容量」，**已经被做了**。

- **Wu et al.**, *When More is Less: Understanding Chain-of-Thought Length in LLMs*
  (arXiv:2502.07266) — **需精读**。准确率随 CoT 长度呈倒 U 型；给出最优长度的
  scaling law；关键结论：**最优 CoT 长度随模型能力下降**，更强的模型偏好更短的推理。
- **Rethinking External Slow-Thinking: From Snowball Errors to Probability of
  Correct Reasoning** (arXiv:2501.15602) — 平均互信息随推理长度指数下降；
  snowball error 指数累积。
- 检索还提到 test-time CoT 的相变结构（指数改进 / 多项式改进 / 饱和 / overthinking
  四个区间）。

**结论：误差累积 + 最优长度 + 容量依赖，在长度这一个轴上已经做完了。**

## 三、已经确立的：压缩/密度轴

我提的 rate–distortion 和信息瓶颈框架，**基本被覆盖**。

- **Lee et al.**, *How Well do LLMs Compress Their Own Chain-of-Thought? A Token
  Complexity Approach* (arXiv:2503.01141) — **需精读**。提出 token complexity：
  每个问题有内在的最小 token 数阈值；发现长度—准确率的普遍权衡；计算了压缩的
  信息论下界，并指出 prompt-based 压缩离下界很远。
  → 这直接覆盖了我提的 rate–distortion「码率匹配」想法。
- **Reasoning as Compression: Unifying Budget Forcing via the Conditional
  Information Bottleneck** (arXiv:2603.08462) — **需精读**。把高效推理直接建模为
  条件信息瓶颈下的有损压缩；用 surprisal 而非 token 计数度量代价。
  → 这直接覆盖了我提的信息瓶颈框架。
  **但其范围仅限 budget forcing / 长度控制，不涉及不同推理风格，也不涉及容量依赖。**
- *Stop Overthinking: A Survey on Efficient Reasoning for LLMs* (arXiv:2503.16419)

## 四、已经确立的：编码/解码分解（但在别的问题上）

我提的 𝒱-information「信息在不在」vs「模型取不取得出」的分解，**已有人做，但是在
CoT 可监控性这个问题上，不是自解码**。

- **Information-Theoretic Conditions for Chain-of-Thought Monitorability**
  (NeurIPS 2025) — 两个必要条件：(i) CoT 须编码足够的目标信息，(ii) 监控器须有能力
  提取该信息。区分了 information gap 与 elicitation error。

**差异点（可能仍是空间）**：他们研究的是**第三方监控器**读 CoT。而推理场景里
**是模型读自己写的轨迹**——编码器与解码器是同一个模型。这个自指结构是否带来
不同结论，尚未见人处理。但这个差异是否足以支撑一篇论文，存疑。

## 五、已经确立的：风格选择 / 路由

**这条印证了砍掉 GRPO selector 是对的——赛道非常拥挤。**

- **Route to Reason: Adaptive Routing for LLM and Reasoning Strategy Selection**
  (arXiv:2505.19435) — 按查询复杂度与预算联合选择模型与推理策略。
- **Select-then-Solve: Routing in LLM Agents** (arXiv:2604.06753) — **需精读**。
  评测六种推理范式，结论是「没有单一范式占优，按任务选择范式有显著增益」。
  → **这与 StyleBench 的核心发现高度重叠。必须正面处理。**
- Think When Needed (arXiv:2601.18146)、SeqRoute (arXiv:2605.25424) 等多篇。

## 六、已经确立的：容量阈值（但只是经验观察）

- CoT 在 <10B 模型上普遍有害，>10B 出现性能突变（Wei et al. 原文即有此观察）。
- **Small Models Struggle to Learn from Strong Reasoners** (arXiv:2502.12143) —
  「Small Model Learnability Gap」：≤3B 模型无法从长 CoT 获益，短 CoT 反而更好。
- 检索提到 ~3B 与 ~7B 附近的多个阈值观察。

**这些全是阈值现象的观察，没有统一机制解释。这是一个真实的缺口。**

## 七、已经确立的：搜索/分支轴

- **Tree of Thoughts as a Classical Heuristic Search Problem** (arXiv:2605.28566) —
  把 ToT 映射到经典启发式搜索的四个部件：状态表示、后继生成、代价评估、启发式引导。
- **Besta et al.**, *Demystifying Chains, Trees, and Graphs of Thoughts* — 拓扑学分类。
- **Snell et al.**, *Scaling LLM Test-Time Compute Optimally* (arXiv:2408.03314) —
  串行 vs 并行的最优配比依赖问题难度与预算；简单题偏纯串行，难题需要串并混合。

**注意：分支轴只有分类学与经验配比，没有像长度轴那样的误差/容量理论。**

## 八、表达力 vs 可学习性的缺口

- 多项工作指出表达力理论「largely detached from learnability」——能表达不等于
  梯度下降能学到。敏感函数（如 PARITY）虽可表达但占据参数空间中极小的区域。
- *A Little Depth Goes a Long Way* (arXiv:2503.03961)、
  *From Expressivity to Sample Complexity* (arXiv:2607.11760)

**这个缺口很重要：表达力理论说 T 步 CoT 给你 T 步串行计算——前提是每步都算对。
真实模型每步有错误率。这就是为什么小模型用 CoT 反而更差。**

---

## 缺口分析

| 轴 | 形式理论 | 误差/可靠性理论 | 容量依赖 | 与其他轴的统一 |
|---|---|---|---|---|
| **串行深度**（长度） | ✅ 成熟 | ✅ 已做 | ✅ 已做 (2502.07266) | ❌ |
| **状态密度**（压缩） | ✅ 已做 | ⚠️ 部分 | ❌ **空** | ❌ |
| **分支**（搜索） | ⚠️ 仅分类学 | ❌ **空** | ❌ **空** | ❌ |

**真正的缺口，一句话：**

> 三个轴各自被单独理论化，而且只有长度轴接上了模型容量。**没有任何工作把深度、
> 密度、分支当作同一份推理预算的可互相替代的支出，也没有关于最优配比如何随
> 模型容量迁移的理论。**

## 由此得到的候选一般性原理

三个轴其实都在买同一样东西——**串行计算**——区别在于各自要付出多少
**每步可靠性**的代价：

| 轴 | 买到什么 | 代价 |
|---|---|---|
| **深度**（CoT 加长） | 更多计算步 | token 多；但每步简单，可靠性高 |
| **密度**（SoT/CoD 压缩） | 同样的计算装进更少步 | token 少；但每步更难，可靠性低 |
| **分支**（ToT/AoT） | 纠错能力 | token 最多；但验证步骤可**提升**有效可靠性 |

于是统一变量是一个函数：

$$\rho_M(d) = \text{模型 } M \text{ 在状态密度 } d \text{ 下的每步可靠性}$$

而任务由所需串行计算量 $T^*$ 刻画。最终准确率大致由 $\rho_M(d)^{T^*(d)}$ 主导——
密度越高，所需步数 $T^*$ 越少但 $\rho$ 越低，二者张力给出最优密度。

**这个框架的性质：**

1. **把 2502.07266 作为特例包含**（固定密度、只变长度）
2. **解释密度轴的容量依赖**——$\rho_M(d)$ 对小模型衰减更陡，所以 SoT 在小模型上崩
3. **解释分支的容量门槛**——搜索靠验证步骤纠错，而验证本身也受 $\rho_M$ 限制；
   $\rho_M$ 不够高时，验证引入的错误超过它纠正的错误
4. **可测量**：$\rho_M(d)$ 是逐步正确率，能直接测
5. **可预测**：给定 $(T^*, \rho_M(\cdot))$ 预测最优风格

而且它正是你「计算量换复杂度」直觉的推广——从只有深度一个轴，推广到三个轴。

## 待验证的风险

1. **$\rho_M(d)$ 是否真的可分离测量**——「每步正确率」在压缩风格下如何定义步？
   SoT 的一个符号算一步吗？这个操作化定义如果站不住，整套垮掉。
2. **是否已有人做过**——需要针对性再检索「per-step reliability × density」
   与「step-level accuracy compressed reasoning」。
3. **Select-then-Solve (2604.06753) 与 StyleBench 的重叠程度**——必须读全文。
4. 三个轴是否真的可互换，还是各自独立——这本身就是一个可做的实证问题。

---

# 精读结果（2026-08-01）

## A. When More is Less (2502.07266) —— 全文精读

### 形式模型

- **任务**：深度 $T$ 的二叉算术树，$T$ = 总算子数（任务难度）
- **解法**：$N$ 步 CoT，每步处理若干算子
- **模型能力**：$M(\theta) = \max\{t \mid P(a_i = a^*\mid t_i,\theta) > 0,\ |t_i| = t\}$
  ——**单步内模型能正确计算的最大算子数**
- **子任务生成准确率**：$P(t_i = t_i^*\mid \cdot) = (1-\sigma(T))^{2t+1}$，$\sigma(T) = T/C$
- **子任务求解错误率**：$E(N,M,T) = (T/N)/M$
- **最终准确率**：$A(N) = \alpha\big((1-E(N,M,T))(1-\sigma(T))\big)^N$
- **线性情形**：$A(N) = \alpha\big((1-T/C)(1-\tfrac{T}{NM})\big)^N$
- **最优长度（定理 4.2）**：$N(M,T) = \dfrac{TZ}{M(Z+1)}$，$Z = W_{-1}\!\big(-(1-T/C)/e\big)$

### 对我们至关重要的一点

**$T/N$ 就是密度**——每步算子数。于是他们的错误率是

$$E = \frac{T/N}{M} = \frac{\text{密度}}{\text{容量}}$$

**我上一轮提的 $\rho_M(d)$「统一函数」，就是他们的 Eq. 6。这个新意不成立，必须放弃。**

### 但他们模型的边界（这才是机会）

1. **严格线性，完全没有分支/搜索**（Def. 3.2）
2. **附录 B.2 论证「所有子任务难度应相同」**——即密度必须均匀。这排除了
   ToT/AoT 这类步骤异质的风格。
3. **$\sigma(T) = T/C$ 只依赖总算子数 $T$，与表示形式无关**——即他们假设
   「怎么写」不影响抽取噪声。SoT 的符号表示与 CoT 的自然语言表示在此模型中
   无差别。
4. **$M$ 是一个标量**——没有「模型对不同表示形式（符号 vs 自然语言）有不同容量」
   的余地。

## B. Token Complexity (2503.01141) —— 全文精读

### 核心主张

**假设 1**：对问题 $i$ 与模型 $\pi$，存在阈值 $\tau_i^\pi$（token complexity），
使得**对任意 prompt $P_k$**，模型答对当且仅当 $t(X_{i,k}) > \tau_i^\pi$。

**实证结论**（原文）：

> "Almost all the prompts we consider lie on a **universal** trade-off curve
> between response length and accuracy."

即：**只有长度重要，结构不重要。**

最优准确率仅由 token complexity 的经验 CDF 决定：
$\alpha^*_\pi(T) = \frac{1}{n}\sum_i \mathbb{1}\{\tau_i^\pi \le t_T\}$

### 这个主张直接威胁 StyleBench 的整个前提

如果所有 prompting 策略都落在同一条曲线上，那么「不同风格有不同的任务亲和性」
就只是长度差异的伪装。**这可能就是被拒的深层原因之一。**

### 但他们的验证范围有两个硬缺口

1. **只变长度，不变结构**。原文明确说明测的是 compression instructions：
   "be concise"、字数/token/步数上限、bullet points、去标点、换语言。
   **明确声明未涉及 tree search、sketching、symbolic reasoning。**
2. **只用大模型**：GPT-4o、GPT-4o-mini、Claude 3.5 Sonnet/Haiku、Llama 3.3 70B。
   **没有小模型。**

### 而且他们自己留了一道裂缝

> "Adherence to the universal trade-off curve is **better for more capable models**
> (i.e. GPT-4o and Claude-3.5-Sonnet) on easier benchmarks (i.e. GSM8K)."

**他们已经观察到「曲线对弱模型贴合更差」，但没有追下去。**

## C. Reasoning as Compression / CIB (2603.08462)

只拿到摘要级信息（HTML 全文未取到）。确认：条件信息瓶颈；用 surprisal 而非
token 计数度量代价；把长度惩罚作为均匀先验的特例包含。**范围限于 budget forcing /
长度控制，未涉及结构性风格，未分析容量依赖。**需要时再取 PDF 精读。

## D. Select-then-Solve (2604.06753)

- **六种范式**：Direct、CoT、ReAct、Plan-Execute、Reflection、ReCode
- **规模**：4 个 frontier LLM × 10 个 benchmark，约 18,000 次运行
- **发现**：结构效应高度任务依赖。ReAct 在 GAIA 上比 Direct 高 44pp；
  CoT 在 HumanEval 上比 Direct 低 15pp。
- **路由**：embedding router 把平均准确率 47.6% → 53.1%，回收约 37% 的
  best-fixed 到 oracle 的差距。
- **纯实证，无理论解释。**
- **容量线索**：zero-shot self-routing 只在 GPT-5 上有效（67.1%），弱模型上失败。

### 与 StyleBench 的重叠评估

**重叠有限**。他们测的是 **agent 范式**（ReAct/Plan-Execute/Reflection），
不是 CoT/ToT/SoT/CoD/AoT 这组**推理表示风格**；任务是 agentic benchmark；
**只用 frontier 模型，没有容量阶梯**。

主题上撞车的是「没有单一范式占优 + 路由有增益」这个叙事，所以
**StyleBench 原来的定位确实危险，但新方向不受影响**。

---

# 由精读得到的论文选题

## 核心命题

> **「普遍权衡曲线」不普遍。它是两个实验局限的产物：(a) 只变长度、不变结构；
> (b) 只测高容量模型。当结构变化且容量受限时，风格会分离到不同的曲线上，
> 而这种分离是可预测的。**

## 为什么这个选题强

1. **是一个证伪目标**，不是又一个观察。分析类论文最强的形态。
2. **同时检验两篇工作的共同预测**。2503.01141 的实证主张与 2502.07266 的
   理论模型**都预测单一曲线**（后者中 $T$ 固定时 $A$ 只随 $N$ 变化）。
   我们检验的是当前领域最好模型的**联合预测**。
3. **StyleBench 已有数据正好是所需数据**：结构性不同的风格 + 270M–120B 的
   容量跨度——**恰恰是两篇工作各自缺的那一半**。
4. **理论扩展有明确靶子**。在 2502.07266 的模型里一切都塌缩成一条曲线。
   要预测风格分离，必须加什么？两个候选：
   - **表示相关的容量** $M_s$：容量不是标量，而依赖于表示形式（符号 vs 自然语言）。
     这直接对应他们 $\sigma(T)$ 与表示无关的假设失效。
   - **分支破坏乘积结构**：$A = \alpha\rho^N$ 假设错误不可逆。搜索通过验证/回溯
     引入纠错，乘积结构不再成立。而验证步骤本身也有错误率——这就解释了
     为什么搜索只在高容量模型上有效。

## 几乎免费的 go/no-go

把 5 种风格 × 所有模型的 (token 数, 准确率) 全部画到同一张图上。

- 若大模型上各风格落在一条曲线、小模型上分离 → **这就是论文的头图**，
  而且直接证伪「普遍性」
- 若所有规模上都落在一条曲线 → 2503.01141 是对的，StyleBench 的发现是
  长度效应的伪装，选题需要重做

**这一步用已有数据即可完成，是动任何新计算之前必须先做的事。**

---

# 蒸馏方向的文献查证（2026-08-01）

## 已有工作

- **Small Models Struggle to Learn from Strong Reasoners** (arXiv:2502.12143) —
  Small Model Learnability Gap：≤3B 模型无法从长 CoT 或大模型蒸馏中稳定获益。
  提出 Mix Distillation：混合长/短 CoT 与大/小模型的推理数据。
  **只变长度与教师规模，不变结构。**

- **Revisiting the Capacity Gap in CoT Distillation** (arXiv:2604.08880) — **重要**。
  指出此前工作的方法论缺陷：**没有 pre-distillation baseline**。
  他们的关键发现：*"in most configurations, CoT distillation **degrades**
  performance compared to the student's pre-distillation baseline"*，
  归因于灾难性遗忘——在教师 rationale 上微调覆盖了学生预训练已有的推理能力。
  **明确声明：未测试任何结构变体，只有长度（长/短 CoT）与教师规模。**
  → 这是一条必须遵守的方法论要求：**任何蒸馏实验都必须带 pre-distillation baseline。**

- **In Their Own Words: Reasoning Traces Tailored for Small Models Make Them
  Better Reasoners** (arXiv:2509.22230) — **最接近的工作**。
  把教师轨迹改写成贴合学生自身分布的形式：词汇、措辞、结构复杂度、抽象层次。
  学生规模 1–3B。结果显著优于标准蒸馏。
  **但**：是启发式的「风格/分布匹配」，没有对「学生能解码什么结构」的原理性测量；
  且原文明确把 *"theoretical foundations explaining why distribution matching
  improves reasoning"* 列为未解决问题。

- **Reverse Speculative Decoding (RSD)** — 按学生的 surprisal 过滤教师轨迹的
  高惊异 token，使教师指导只注入学生「跟得上」的位置。
  **token 级过滤，不是结构级重编码。**

- 另有若干 curriculum distillation / structure-aware masking 工作
  (arXiv:2602.17686, 2606.06840 等)。

## 缺口

**两次独立确认：没有工作改变教师轨迹的结构/表示形式。**
2604.08880 与 2502.12143 都只动长度与教师规模；2509.22230 动的是风格分布。

更关键的区别：

> 2509.22230 匹配的是学生**已经会产生**的风格。
> 我们要预测的是学生**能解码**的结构。
> **这两者不同**——一个学生可能自然产出冗长 CoT，却对符号表示解码更好，反之亦然。

而且他们把「为什么分布匹配有效」的理论基础列为 open problem，
**而 $\tau_i^{\pi,s}$ 正是那个缺失的理论基础。**

