# J-lens 不训练读"出错"（Qwen3-8B，fresh 271 题）—— 预设判定标准（2026-11-04，跑之前写）

问题：金明宇提议用 Jacobian lens 看小模型读 GPT 解答时，残差流里有没有"可说出口"的出错概念。
不训练任何 probe，只把每层残差经 lens 映射到词表，看"错"类词的分数能否区分 GPT 对错。

设置：Qwen3-8B，Neuronpedia 现成 lens（wikitext 1000 条拟合）。读取位置与 probe_head_step.py 完全一致
（进度 0,0.1,…,0.9 不含答案步，+answer 含答案）。对照：logit lens（J=I）、模型自己的最终 logits。

词集（事先定，只保留在 Qwen3 词表里是单个 token 的）：
- WRONG：wrong incorrect error mistake false flawed invalid errors mistakes（带前导空格，含首字母大写）
- RIGHT：correct right true valid yes（同上）
- HESITATE：Wait But However Hmm Actually Alternatively（带前导空格）

分数（每层、每个读取位置各一个数，正类=GPT 答错）：
- S1 = logsumexp(WRONG) − logsumexp(RIGHT)
- S2 = log P(WRONG)（对全词表归一）
- S3 = log P(HESITATE)

主判定（事先固定，不挑层）：S1 在第 18 层（36 层的中间）、+answer 位置的混合 AUROC，按题 bootstrap 1000 次。
- ≥ 0.75（与残差 probe 的 0.778 差 0.03 以内）：lens 读出的"错"概念和 probe 相当。
- 0.60–0.75 且区间不含 0.5：有信号但弱于 probe。
- 区间含 0.5：lens 读不出。
次要：各层最大值（事后挑层，偏乐观，只做参考）；0.9 位置同样报；logit lens 对照；
在 WRONG∪RIGHT∪HESITATE 这 ~30 个 lens 分数上训一个小 LR（5 折），看 lens 词是否有用但方向定错。
基线：平均熵 0.736（Qwen3-8B fresh，不训练），残差 probe 0.778（含答案）。

## 结果（2026-11-04，WSL 3090，Neuronpedia Qwen3-8B lens，461 条 wikitext 收敛停止）

主判定：S1 第 18 层 +answer = **0.531 [0.460, 0.596]**，区间含 0.5 → **lens 读不出**。0.9 位置 0.540 [0.467, 0.611]，同样。

| 分数 | 位置 | L18 | 事后最好层 | 模型最终 logits |
|---|---|---|---|---|
| S1 错−对 | +answer | 0.531 | 0.681 (L23) | 0.570 |
| S1 错−对 | 0.9 | 0.540 | 0.604 (L32) | 0.483 |
| S2 logP(错) | +answer | 0.488 | 0.654 (L8) | 0.605 |
| S3 logP(犹豫) | +answer | 0.459 | 0.666 (L8) | 0.578 |
| logit lens S1 | +answer | 0.550 | 0.689 (L23) | 0.570 |

事后挑层最高 0.68–0.69，仍低于不训练的平均熵 0.736 和残差 probe 0.778。J-lens 与 logit lens 没有差别。

lens 在 +answer 位置读出的前 10 个词，对题错题一模一样，全是 markdown 格式符（" **"、" *["、" [$"、":\n"）：
读取位置紧接 `\boxed{..}$` 之后，残差流此时"准备说"的是下一段格式，不是对错判断。

次要：在 31 个预设词的 lens logit 上训小 LR（5 折）最高 0.77（L8），接近 probe；但这已经是训练的 probe，且
信号可能来自格式/语气而非"错"的概念本身。

结论：按预设标准，不训练的 J-lens 读不出"GPT 答错"。要让 lens 有机会，读取位置得放在一个模型准备
表态的地方（例如在解答后追加"Is this solution correct? Answer:"再读），那时的对照应是 Judge（Qwen2.5 的 0.63）。

文件：results/r_jlens_fresh.txt；特征 WSL ~/experiments/qwenprobe/orig_qwen3/out/fresh_gpt-5.1_none/jlens_step.npz
（含每题每层前 10 词）；code/jlens_step.py、code/ana_jlens.py。
