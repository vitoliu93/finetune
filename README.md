# LLM Fine-tuning Learning Project

## 背景

作者是一名有 10 年经验的全栈工程师（TypeScript / Next.js / React / Node.js / Python），目前在上海主导开发 KOX-ICC —— 一个 AI 短视频创作平台。

公司已在使用火山引擎知识库（托管 RAG），下一步目标是通过微调开源模型，让模型更懂业务领域（汽车短视频创作逻辑、爆款结构、团队风格）。

本项目是一个 **learn by doing** 的学习仓库，目标是从零掌握大模型微调，进而在公司落地应用。

---

## 硬件环境

- MacBook Pro M4，48GB 统一内存
- 使用 Apple MLX 框架，充分利用 Apple Silicon

---

## 目标模型

| 模型 | 用途 |
|---|---|
| `gemma-4-e4b` | 主力，原生多模态（文字 + 图像 + 音频），适合视频理解场景 |
| `Qwen3-4B` | 备选，中文表现强 |

---

## 学习路径规划

### Phase 1：跑通推理（✅ 完成）
- 搭建 Python 环境（uv）
- 安装 mlx-vlm
- 下载 `mlx-community/gemma-4-e4b-it-4bit`
- 本地推理验证（66 tokens/sec，Peak memory 5.28GB）

### Phase 2：数据准备
- 理解 SFT 数据格式（messages JSONL）
- 手写业务场景 QA（汽车短视频创作）
- 学习如何清洗、扩充、评估数据质量

### Phase 3：LoRA 微调
- 理解 LoRA 原理（rank、alpha、adapter）
- 配置训练参数
- 观察 train loss / val loss
- 识别过拟合

### Phase 4：评估
- 理解 loss 下降 ≠ 模型变好
- 构建业务对齐的评估集
- 人工 + 自动评估结合

### Phase 5：业务落地
- 迁移自有业务数据
- 微调 → 评估 → 迭代闭环
- 接入 KOX-ICC pipeline

---

## 技术栈

- **Python 包管理**：uv
- **训练框架**：mlx-vlm（Apple Silicon 原生）
- **模型来源**：Hugging Face / mlx-community
- **数据格式**：JSONL（messages 格式）

---

## 关键结论（学习过程中的认知积累）

- 微调工具链已商品化，真正的壁垒在**数据设计**和**评估能力**
- LoRA 微调产出 adapter（差量权重），不是完整模型；可合并也可单独挂载
- val loss 比 train loss 更重要；val loss 回升立刻停止训练
- 业务数据是护城河，通用模型答不出来的东西，微调后的模型可以
- 不需要提前学线性代数，应用层微调是纯工程问题