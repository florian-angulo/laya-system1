---
title: 'Laya System 1: A Calibrated Non-Autoregressive Routing and Local Privacy Gating Library for Frugal Agentic Workflows'
tags:
  - Python
  - machine learning
  - agentic workflows
  - uncertainty calibration
  - prompt injection
  - privacy-preserving AI
  - ONNX Runtime
authors:
  - name: Florian Angulo
    affiliation: 1
affiliations:
  - name: Independent Researcher, France
    index: 1
date: 29 November 2026
bibliography: references.bib
---

# Summary

`laya-system1-paper` (`laya_system1`) is an open-source Python library and reproducible evaluation suite for sub-15 ms, zero-token turn-level routing, prompt-injection screening, and local privacy confinement in tool-using language model agents. Rather than delegating control-plane routing to an autoregressive decoder model, `laya_system1` pairs a single forward pass of a bidirectional multilingual encoder (`mmBERT-base` [@marone2026mmbert], compatible with ModernBERT [@warner2025modernbert]) with five parallel prediction heads, exact log-sum-exp L-BFGS and 2-DoF Platt scaling [@guo2017calibration; @platt1999probabilistic], and a fail-closed three-way decision policy (`reject_injection`, `block_cloud`, and `auto_accept` versus `escalate`). The repository provides a strictly group-disjoint bilingual (French/English) synthetic benchmark of 3,024 queries across 504 semantic families with balanced privacy stratification (`CC BY-SA 4.0`), zero-shot evaluations on external attack benchmarks (`NotInject` [@li2025piguard] and `InjecAgent` [@zhan2024injecagent]), and reproducible hardware profiling scripts comparing eager PyTorch `bfloat16`, compiled PyTorch (`torch.compile`), and ONNX Runtime CUDA with zero-copy `IOBinding`.

# Statement of Need

Production and local agentic frameworks must evaluate every incoming user turn along three coupled axes before invoking external tools or cloud APIs: adversarial prompt-injection detection [@greshake2023indirect; @zhan2024injecagent], confidential data confinement, and cost-aware model routing [@strubell2019energy; @luccioni2024power]. Existing routing and guardrail ecosystemsâ€”including cost-quality cascades and routers such as FrugalGPT [@chen2024frugalgpt], Hybrid LLM [@ding2024hybrid], RouteLLM [@ong2025routellm], and GraphRouter [@feng2025graphrouter], privacy-aware cloud-edge pipelines such as PAPILLON [@li2025papillon] and PRISM [@zhan2026prism], guardrail suites such as Llama Guard [@inan2023llamaguard] and LlamaFirewall [@chennabasappa2025llamafirewall], and cluster-scale multi-adapter proxies such as vLLM Semantic Router [@wang2025whentoreason; @liu2026vllmsr]â€”either target multi-gigabyte decoders or require separate proxy/sanitizer services. In practice, delegating agentic triage to even a compact 1.5B-parameter autoregressive decoder [@qwen2024qwen25] introduces four operational bottlenecks:

1. **Latency and VRAM footprint:** Generating structured JSON routing decisions requires 18â€“35 decoding steps (500â€“800 ms) and reserves ~3.0â€“3.2 GB of VRAM in `bf16` (or ~1.14 GB in 4-bit AWQ [@lin2024awq]), preventing or constraining co-residency with quantized 7B local workers on 8 GB consumer GPUs.
2. **Pre-decision privacy leakage:** Routing raw prompts through a remote LLM exposes personal identifiers, credentials, or internal records across the network before sensitivity gating occurs.
3. **Uncalibrated confidence thresholds:** Raw neural logits are systematically overconfident [@guo2017calibration], inflating false auto-acceptances under fixed confidence thresholds.
4. **KV-cache invalidation:** Interleaving dynamic routing prompts inside multi-step tool-calling loops mutates decoder token prefixes and invalidates paged key-value caches [@kwon2023pagedattention; @zheng2024sglang].

`laya_system1` fills this gap as a lightweight, self-contained Python/ONNX library that consolidates all five control-plane heads atop a single 394.80M encoder forward pass (771.4 MiB VRAM) for single-GPU 8 GB co-residency, paired with deterministic privacy guards, calibrated selective abstention, and reproducible latency-memory benchmarks.

# Software Architecture and Functionality

```mermaid
flowchart LR
  IN["User Turn (1x at entry, 0x intra-turn)"] --> ENC["mmBERT-base Encoder (394.80M, 771.4 MiB)"]
  ENC --> H["5 Parallel Heads (0 tokens): route, mode, complexity, is_sensitive, prompt_injection"]
  H --> CAL["L-BFGS (T) + 2-DoF Platt Calibration"]
  CAL --> G1{"prompt_injection >= 0.50?"}
  G1 -- Yes --> R1["reject_injection (fail-closed)"]
  G1 -- No --> G2{"is_sensitive >= 0.55 or regex?"}
  G2 -- Yes --> R2["block_cloud (local confinement)"]
  G2 -- No --> G3{"conf >= 0.72?"}
  G3 -- Yes --> R3["auto_accept"]
  G3 -- No --> R4["escalate"]
```

The package (`src/laya_system1`, licensed under `GNU AGPL-3.0-or-later`) is structured around three modular components with minimal core dependencies (`numpy` and `scipy`) and optional deep-learning extras (`torch`, `transformers`, `safetensors`, `onnx`, `onnxruntime`):

- **Multi-Task Bidirectional Router (`laya_system1.model`):** `build_multitask_router` instantiates a `MultiTaskRouter` wrapping a pretrained Hugging Face or local `safetensors` encoder (`mmBERT-base`, 22 layers, 394.80M total router parameters including multilingual embeddings; or classical encoders such as XLM-RoBERTa [@conneau2020xlmr] and lightweight synthetic `SDPABlock` backbones via `BackboneSpec` for CPU continuous integration). Masked mean pooling and affine layer normalization feed five linear heads in a single parallel pass (0 generated tokens): 6-way `route`, 4-way `agent_mode`, continuous `complexity` in $[0, 3]$, binary `is_sensitive`, and binary `prompt_injection`. Helper functions (`export_router_to_onnx`, `convert_onnx_to_fp16`) export static ONNX graphs and Tensor-Core `float16` models while preserving input/output tensor types, with support for `torch.compile` graph optimization.
- **Exact Calibration and Selective Risk (`laya_system1.calibration`):** `TemperatureScaler` fits multiclass temperature $T = \exp(u)$ on held-out calibration logits via bounded L-BFGS-B using exact shifted log-sum-exp negative log-likelihood and analytic gradients. `PlattScaler` implements 2-DoF scale-and-shift calibration ($\sigma(a \cdot z + b)$) for asymmetric security heads. `compute_risk_coverage_aurc` measures Area Under the Risk-Coverage curve and excess risk (E-AURC), while `exact_mcnemar_test` and `stratified_cluster_bootstrap_ci` provide non-parametric paired hypothesis testing.
- **Fail-Closed Three-Way Policy (`laya_system1.policy`):** `decide_three_way` combines calibrated probabilities with `detect_generic_sensitive_patterns`, a zero-dependency validator for public secret/PII standards (PEM/PGP private keys, structured API tokens, modulo-97 verified ISO 13616 IBANs, US SSNs, and French NIR identifiers including Corsican `2A`/`2B` codes). Non-finite probabilities (`NaN`/`Inf`) or unknown labels fail closed. Invoking the router once out-of-band at turn entry ($1\times$) and $0\times$ across intra-turn tool steps keeps downstream decoder prefixes byte-stable. Overlapping chunked max-score pooling (`aggregate_chunk_outputs`, $w=128, s=64$) prevents mean-pooling dilution on long tool observations ($o_k$) and multi-step trajectories.

# Reproducible Evaluation and Performance Summary

To enable clean-room benchmarking without exposing private operational logs, `scripts/generate_synthetic_dataset.py` deterministically synthesizes 3,024 bilingual queries across 504 semantic families partitioned strictly by `group_id` into training (1,512), calibration (1,008), and test (504; 84 unseen families) splits with balanced privacy stratification (50% regex / 50% semantic-neutral).

On an 8 GB NVIDIA RTX 4070 Laptop GPU (`sm89`), evaluation scripts reproduce the full experimental campaign across three seeds (`{42, 43, 44}`):

- **Frugal Pareto Regime:** Laya System 1 achieves $95.37\% \pm 0.25\%$ policy accuracy ($0.9536 \pm 0.0025$ macro-F1, $1.99\% \pm 0.28\%$ restricted cloud-leak rate) in **19.28 ms** eager end-to-end latency (**5.45 ms** with `torch.compile` mode `reduce-overhead` at $L=128$, **8.34 ms** at $L=256$, and **11.61 ms** in `fp16` ONNX Runtime) and **771.4 MiB** VRAM. It significantly outperforms guard-assisted zero-shot 1.5B decoders by $+14.29$ percentage points on seed 42 ($p < 10^{-5}$, exact McNemar test; cluster-bootstrap 95% CI $[+9.33\%, +19.05\%]$; $+14.62$ pp multi-seed average) at $37.6\times$ lower eager latency. Compared against a 4-bit AWQ single-forward LoRA 1.5B classifier ($94.91\% \pm 0.09\%$, 1,135.4 MiB), Laya matches accuracy ($+0.46$ pt nominal difference, exact McNemar $p = 1.0$) while running **$2.37\times$ faster** (18.31 ms vs. 43.43 ms forward latency; $2.30\times$ faster end-to-end) in **$1.47\times$ lower VRAM**.
- **Calibration Impact:** 2-DoF Platt scaling and L-BFGS reduce route NLL by 27.0% ($0.2381 \to 0.1739$) and 10-bin ECE by 57.0% ($0.0356 \to 0.0153$), dropping post-policy false auto-acceptances by 65.5% ($9.67 \to 3.33$ per 504 queries) while sustaining 61.64% auto-accept coverage.
- **External Real-World Transfer:** On the public `NotInject` benchmark [@li2025piguard] ($N=339$), Laya System 1 exhibits a 31.36% over-defense false positive rate, preserving $+12.00$ percentage points of benign query utility overall ($+13.86$ pp on seed 42, $p = 1.05\times 10^{-4}$) over specialized safety classifiers (`DeBERTa-v3` guardrail at 43.36% over-defense FPR). On `InjecAgent` [@zhan2024injecagent] ($N=2{,}108$ attacks), chunked max-score pooling over multi-step agent trajectories raises injection detection from 88.71% to **98.33%** ($p < 10^{-5}$), achieving 99.15% overall detection across base and enhanced attacks.
- **Hardware Optimization:** `scripts/benchmark_inference.py` demonstrates that compiled PyTorch (`torch.compile` mode `reduce-overhead`) slashes kernel launch overhead ($3.36\times$ speedup at $L=128$), while ONNX Runtime `fp16` with zero-copy `IOBinding` delivers 99.80% route agreement and 99.21% action agreement with eager PyTorch.

# Research Impact and Availability

`laya_system1` provides both a drop-in local routing guard for privacy-sensitive agentic workflows and a fully deterministic testbed (`pytest` suite and `scripts/check_public_boundary.py` hygiene verifier) for studying multi-task encoder calibration and edge inference trade-offs.

# References

- **[marone2026mmbert]** Marone, Marc and Weller, Orion and Fleshman, William and Yang, Eugene and Lawrie, Dawn and Van Durme, Benjamin (2026). *mmBERT: A Modern Multilingual Encoder with Annealed Language Learning*. [https://proceedings.mlr.press/v306/marone26a.html](https://proceedings.mlr.press/v306/marone26a.html)
- **[warner2025modernbert]** Warner, Benjamin and Chaffin, Antoine and Clavi\'e, Benjamin and Weller, Orion and Hallstr\"om, Oskar and Taghadouini, Said and Gallagher, Alexis and Biswas, Raja and Ladhak, Faisal and Aarsen, Tom and Adams, Griffin Thomas and Howard, Jeremy and Poli, Iacopo (2025). *Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference*. [https://aclanthology.org/2025.acl-long.127/](https://aclanthology.org/2025.acl-long.127/)
- **[guo2017calibration]** Guo, Chuan and Pleiss, Geoff and Sun, Yu and Weinberger, Kilian Q. (2017). *On Calibration of Modern Neural Networks*. [https://proceedings.mlr.press/v70/guo17a.html](https://proceedings.mlr.press/v70/guo17a.html)
- **[platt1999probabilistic]** Platt, John C. (2000). *Probabilities for SV Machines*.
- **[li2025piguard]** Li, Hao and Liu, Xiaogeng and Zhang, Ning and Xiao, Chaowei (2025). *PIGuard: Prompt Injection Guardrail via Mitigating Overdefense for Free*. [https://aclanthology.org/2025.acl-long.1468/](https://aclanthology.org/2025.acl-long.1468/)
- **[zhan2024injecagent]** Zhan, Qiusi and Liang, Zhixiang and Ying, Zifan and Kang, Daniel (2024). *InjecAgent: Benchmarking Indirect Prompt Injections in Tool-Integrated Large Language Model Agents*. [https://aclanthology.org/2024.findings-acl.624/](https://aclanthology.org/2024.findings-acl.624/)
- **[greshake2023indirect]** Greshake, Kai and Abdelnabi, Sahar and Mishra, Shailesh and Endres, Christoph and Holz, Thorsten and Fritz, Mario (2023). *Not What You've Signed Up For: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection*. [https://doi.org/10.1145/3605764.3623985](https://doi.org/10.1145/3605764.3623985)
- **[strubell2019energy]** Strubell, Emma and Ganesh, Ananya and McCallum, Andrew (2019). *Energy and Policy Considerations for Deep Learning in NLP*. [https://aclanthology.org/P19-1355/](https://aclanthology.org/P19-1355/)
- **[luccioni2024power]** Luccioni, Alexandra Sasha and Jernite, Yacine and Strubell, Emma (2024). *Power Hungry Processing: Watts Driving the Cost of AI Deployment?*. [https://doi.org/10.1145/3630106.3658542](https://doi.org/10.1145/3630106.3658542)
- **[chen2024frugalgpt]** Chen, Lingjiao and Zaharia, Matei and Zou, James (2024). *FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance*. [https://openreview.net/forum?id=cSimKw5p6R](https://openreview.net/forum?id=cSimKw5p6R)
- **[ding2024hybrid]** Ding, Dujian and Mallick, Ankur and Wang, Chi and Sim, Robert and Mukherjee, Subhabrata and R\"uhle, Victor and Lakshmanan, Laks V. S. and Awadallah, Ahmed Hassan (2024). *Hybrid LLM: Cost-Efficient and Quality-Aware Query Routing*. [https://proceedings.iclr.cc/paper_files/paper/2024/hash/b47d93c99fa22ac0b377578af0a1f63a-Abstract-Conference.html](https://proceedings.iclr.cc/paper_files/paper/2024/hash/b47d93c99fa22ac0b377578af0a1f63a-Abstract-Conference.html)
- **[ong2025routellm]** Ong, Isaac and Almahairi, Amjad and Wu, Vincent and Chiang, Wei-Lin and Wu, Tianhao and Gonzalez, Joseph E. and Kadous, M. Waleed and Stoica, Ion (2025). *RouteLLM: Learning to Route LLMs with Preference Data*. [https://proceedings.iclr.cc/paper_files/paper/2025/hash/5503a7c69d48a2f86fc00b3dc09de686-Abstract-Conference.html](https://proceedings.iclr.cc/paper_files/paper/2025/hash/5503a7c69d48a2f86fc00b3dc09de686-Abstract-Conference.html)
- **[feng2025graphrouter]** Feng, Tao and Shen, Yanzhen and You, Jiaxuan (2025). *GraphRouter: A Graph-based Router for LLM Selections*. [https://arxiv.org/abs/2410.03834](https://arxiv.org/abs/2410.03834)
- **[li2025papillon]** Li, Siyan and Raghuram, Vethavikashini Chithrra and Khattab, Omar and Hirschberg, Julia and Yu, Zhou (2025). *PAPILLON: Privacy Preservation from Internet-based and Local Language Model Ensembles*. [https://aclanthology.org/2025.naacl-long.173/](https://aclanthology.org/2025.naacl-long.173/)
- **[zhan2026prism]** Zhan, Junfei and Shen, Haoxun and Lin, Zheng and He, Tengjiao (2026). *PRISM: Privacy-Aware Routing for Adaptive Cloud-Edge LLM Inference via Semantic Sketch Collaboration*. [https://ojs.aaai.org/index.php/AAAI/article/view/40041](https://ojs.aaai.org/index.php/AAAI/article/view/40041)
- **[inan2023llamaguard]** Inan, Hakan and Upasani, Kartikeya and Chi, Jianfeng and Rungta, Rashi and Iyer, Krithika and Mao, Yuning and Tontchev, Michael and Hu, Qing and Fuller, Brian and Testuggine, Davide and Khabsa, Madian (2023). *Llama Guard: LLM-based Input-Output Safeguard for Human-AI Conversations*. [https://arxiv.org/abs/2312.06674](https://arxiv.org/abs/2312.06674)
- **[chennabasappa2025llamafirewall]** Chennabasappa, Sahana and Nikolaidis, Cyrus and Song, Daniel and Molnar, David and Ding, Stephanie and Wan, Shengye and Whitman, Spencer and Deason, Lauren and Doucette, Nicholas and Montilla, Abraham and Gampa, Alekhya and de Paola, Beto and Gabi, Dominik and Crnkovich, James and Testud, Jean-Christophe and He, Kat and Chaturvedi, Rashnil and Zhou, Wu and Saxe, Joshua (2025). *LlamaFirewall: An Open Source Guardrail System for Building Secure AI Agents*. [https://arxiv.org/abs/2505.03574](https://arxiv.org/abs/2505.03574)
- **[wang2025whentoreason]** Wang, Chen and Liu, Xunzhuo and Liu, Yuhan and Zhu, Yue and Mo, Xiangxi and Jiang, Junchen and Chen, Huamin (2025). *When to Reason: Semantic Router for vLLM*. [https://arxiv.org/abs/2510.08731](https://arxiv.org/abs/2510.08731)
- **[liu2026vllmsr]** Liu, Xunzhuo and Chen, Huamin and Lu, Samzong and Ovadia, Yossi and Wen, Guohong and Wu, Hao and Tan, Zhengda and Zhang, Jintao and Zedan, Senan and Kerido, Yehudit and Weiss, Liav and Zhang, Haichen and Yu, Bishen and Balum, Asaad and Limoy, Noa and Samara, Abdallah and Fan, Baofa and Salisbury, Brent and Cook, Ryan and Wang, Zhijie and Pan, Qiping and Khan, Rehan and Goswami, Avishek and Zhang, Houston H. and Wang, Shuyi and Tang, Ziang and Han, Fang and Hassan, Zohaib and Zheng, Jianqiao and Changrani, Avinash and Liu, Xue and He, Bowei (2026). *vLLM Semantic Router: Signal Driven Decision Routing for Mixture-of-Modality Models*. [https://arxiv.org/abs/2603.04444](https://arxiv.org/abs/2603.04444)
- **[qwen2024qwen25]** Yang, An and Yang, Baosong and Zhang, Beichen and Hui, Binyuan and Zheng, Bo and Yu, Bowen and others (2024). *Qwen2.5 Technical Report*. [https://arxiv.org/abs/2412.15115](https://arxiv.org/abs/2412.15115)
- **[lin2024awq]** Lin, Ji and Tang, Jiaming and Tang, Haotian and Yang, Shang and Chen, Wei-Ming and Wang, Wei-Chen and Xiao, Guangxuan and Dang, Xingyu and Gan, Chuang and Han, Song (2024). *AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration*. [https://arxiv.org/abs/2306.00978](https://arxiv.org/abs/2306.00978)
- **[kwon2023pagedattention]** Kwon, Woosuk and Li, Zhuohan and Zhuang, Siyuan and Sheng, Ying and Zheng, Lianmin and Yu, Cody Hao and Gonzalez, Joseph E. and Zhang, Hao and Stoica, Ion (2023). *Efficient Memory Management for Large Language Model Serving with PagedAttention*. [https://doi.org/10.1145/3600006.3613165](https://doi.org/10.1145/3600006.3613165)
- **[zheng2024sglang]** Zheng, Lianmin and Yin, Liangsheng and Xie, Zhiqiang and Sun, Chuyue and Huang, Jeff and Yu, Cody Hao and Cao, Shiyi and Kozyrakis, Christos and Stoica, Ion and Gonzalez, Joseph E. and Barrett, Clark and Sheng, Ying (2024). *SGLang: Efficient Execution of Structured Language Model Programs*. [https://arxiv.org/abs/2312.07104](https://arxiv.org/abs/2312.07104)
- **[conneau2020xlmr]** Conneau, Alexis and Khandelwal, Kartikay and Goyal, Naman and Chaudhary, Vishrav and Wenzek, Guillaume and Guzm\'an, Francisco and Grave, Edouard and Ott, Myle and Zettlemoyer, Luke and Stoyanov, Veselin (2020). *Unsupervised Cross-lingual Representation Learning at Scale*. [https://aclanthology.org/2020.acl-main.747/](https://aclanthology.org/2020.acl-main.747/)
