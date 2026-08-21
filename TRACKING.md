# Open-VDiT-Scale: Master Execution & Progress Tracker

- **Target Duration:** 8 Months (25–30 Hours/Week)
- **Total Estimated Compute Time:** ~800 Engineering Hours
- **Primary Goal:** Production-grade Research Engineering portfolio simulating frontier lab work (OpenAI, Anthropic, Luma, Runway, Meta FAIR).

---

## Phase 1: Dataset Pipeline, 3D VAE Ingestion & Single-GPU Baseline (Months 1–2)

### Month 1: Data Infrastructure & Spatio-Temporal Math (~100 Hours)
- [ ] **Task 1.1: Dataset Filtering & Normalization Engine**
  - **File:** `src/data/filter_dataset.py`
  - **Estimated Hours:** 25 hrs
  - **Deliverable:** PyAV/OpenCV pipeline filtering video samples by resolution ($256 \times 256$ / $512 \times 512$), 24 fps, scene cuts, and optical flow motion. Generates filtering diagnostic JSON.
  
- [ ] **Task 1.2: 3D Causal VAE Pre-Computation & WebDataset Sharding**
  - **Files:** `src/data/preencode_latents.py`, `src/data/create_shards.py`
  - **Estimated Hours:** 30 hrs
  - **Deliverable:** Batch GPU script passing clips through frozen 3D Causal VAE to extract latents $(C, T', H', W')$, saved into contiguous POSIX `.tar` WebDataset shards.

- [ ] **Task 1.3: Video Patchification & 3D Rotary Position Embeddings (3D RoPE)**
  - **Files:** `src/models/patch_embed.py`, `src/models/rope3d.py`, `tests/test_rope3d.py`
  - **Estimated Hours:** 35 hrs
  - **Deliverable:** PyTorch module patchifying 5D video latents into continuous sequence tokens and applying 3D RoPE frequency rotations across $(t, y, x)$ axes with PyTest verification.

### Month 2: DiT Core, Continuous Flow Matching & Baseline Loop (~100 Hours)
- [ ] **Task 1.4: Single-GPU DiT Core Architecture**
  - **File:** `src/models/dit_core.py`
  - **Estimated Hours:** 55 hrs
  - **Deliverable:** Full PyTorch implementation of spatial-temporal DiT blocks featuring Joint Self-Attention and adaLN-Single timestep conditioning modules.

- [ ] **Task 1.5: Continuous Flow Matching Loss Objective**
  - **File:** `src/losses/flow_matching.py`
  - **Estimated Hours:** 35 hrs
  - **Deliverable:** Optimal Transport Flow Matching loss predicting linear velocity target $v_t = x_1 - x_0$ across continuous timesteps $t \sim U(0,1)$ with 100-step dummy convergence validation.

- [ ] **Task 1.6: Single-GPU Mixed-Precision Training Pipeline**
  - **File:** `train_single_gpu.py`
  - **Estimated Hours:** 25 hrs
  - **Deliverable:** Functional BFloat16 AMP training loop streaming pre-encoded WebDataset shards with W&B tracking for loss, learning rate decay, VRAM, and video latent previews.

---

## Phase 2: Distributed Multi-GPU Infrastructure & Sequence Scaling (Months 3–4)

### Month 3: Parameter Sharding & Asynchronous Streaming (~110 Hours)
- [ ] **Task 2.1: PyTorch FSDP2 Parameter Sharding & Checkpointing**
  - **Files:** `src/distributed/fsdp_wrapper.py`, `train_fsdp.py`
  - **Estimated Hours:** 45 hrs
  - **Deliverable:** Multi-GPU FSDP2 distributed training script with selective activation checkpointing. Logs peak VRAM (MB) and sample throughput vs standard DDP.

- [ ] **Task 2.3: High-Throughput Streaming Data Loader**
  - **File:** `src/data/distributed_loader.py`
  - **Estimated Hours:** 30 hrs
  - **Deliverable:** Prefetched async streaming data loader feeding WebDataset shards across multi-GPU ranks while maintaining >95% GPU compute utilization.

### Month 4: RingAttention Context Parallelism (~120 Hours)
- [ ] **Task 2.2: Context Parallelism via RingAttention for Long Videos**
  - **Files:** `src/distributed/context_parallel.py`, `tests/test_context_parallel.py`
  - **Estimated Hours:** 75 hrs
  - **Deliverable:** RingAttention module using `torch.distributed.p2p` NCCL circular communication primitives (`isend`/`irecv`). Verified against single-GPU attention outputs within $\epsilon = 10^{-4}$.

---

## Phase 3: Hardware Profiling & Custom OpenAI Triton Kernels (Month 5)

### Month 5: Nsight Systems Profiling & SRAM Fusion (~120 Hours)
- [ ] **Task 3.1: GPU Profiling via Nsight Systems & Bottleneck Analysis**
  - **Files:** `profiling/profile_dit.py`, `reports/profiling_report.md`
  - **Estimated Hours:** 25 hrs
  - **Deliverable:** PyTorch Profiler / Nsight Systems execution trace generating `.json` logs and `.nsys-rep` files, accompanied by a written diagnostic report on memory bandwidth bottlenecks.

- [ ] **Task 3.2: Custom Triton Kernel for Fused Temporal Attention**
  - **File:** `src/kernels/fused_temporal_attn.py`
  - **Estimated Hours:** 60 hrs
  - **Deliverable:** Custom OpenAI Triton kernel fusing LayerNorm, scale factors, and temporal attention execution directly inside GPU SRAM without intermediate HBM writes.

- [ ] **Task 3.3: Kernel Autograd Wrapper & TFLOPS Benchmarking**
  - **Files:** `tests/test_triton_kernel.py`, `benchmarks/kernel_benchmark.py`
  - **Estimated Hours:** 30 hrs
  - **Deliverable:** PyTorch autograd wrapper, precision unit tests (atol/rtol tolerances), and benchmark scripts generating latency (ms) and throughput (TFLOPS) comparison charts.

---

## Phase 4: Numerical Solvers, VLM Evaluation & Ablation Suite (Month 6)

### Month 6: Inference Systems & Scientific Evaluation (~110 Hours)
- [ ] **Task 4.1a: Quantitative Video Quality Metric Engine**
  - **File:** `eval/metrics_eval.py`
  - **Estimated Hours:** 30 hrs
  - **Deliverable:** Evaluation harness computing FVD (VideoCLIP/I3D), frame-to-frame SSIM (flicker detection), and CLIPSIM across 500 generated validation clips.

- [ ] **Task 4.1b: Systematic Ablation Matrix Engine**
  - **Files:** `eval/ablation_runner.py`, `reports/ablation_matrix.md`
  - **Estimated Hours:** 35 hrs
  - **Deliverable:** Automated script executing the 4 core ablation experiments (3D vs 2D RoPE, Flow Matching vs VP-SDE, Triton vs Eager, Interval CFG vs Static CFG) with Pareto trade-off curves.

- [ ] **Task 4.2: Automated VLM-as-a-Referee Evaluation Harness**
  - **File:** `eval/vlm_eval_harness.py`
  - **Estimated Hours:** 30 hrs
  - **Deliverable:** Evaluation script using vLLM to feed generated video frames to a local VLM (Qwen2-VL) to output structured JSON visual quality and motion fidelity scores.

- [ ] **Task 4.3a & 4.3b: Numerical Solvers, Guidance Systems & Acceleration**
  - **Files:** `src/inference/solvers.py`, `src/inference/pipeline.py`, `benchmarks/sampling_benchmark.py`
  - **Estimated Hours:** 70 hrs
  - **Deliverable:** Custom Euler and DPMSolver++ ODE integrators, Interval CFG wrappers, dynamic percentile latent clipping, and KV-cache accelerated inference pipeline using `torch.compile`.

---

## Phase 5: Open-Source Contributions, Packaging & Interview Loop (Months 7–8)

### Month 7: Open-Source Infrastructure PR & Systems Prep (~100 Hours)
- [ ] **Milestone 5.1: Open-Source Pull Request**
  - **Target Repos:** `pytorch/torchtitan`, `vllm-project/vllm`, or `triton-lang/triton`
  - **Target Issue:** GPU memory allocation fix, context parallelism buffer tests, or custom attention operator integration.
  - **Deliverable:** Submitted/reviewed GitHub Pull Request link.

- [ ] **Milestone 5.2: Distributed Systems & Algorithmic Problem Solving**
  - **Target:** Solve 50 Medium and 50 Hard LeetCode problems focused on graphs, sliding windows, memory queues, and dynamic programming.
  - **Theory Practice:** Master training memory estimation formulas (Params, Gradients, Optimizer States, Activations in BF16/FP32).

### Month 8: Portfolio Release & Mock Interview Loops (~100 Hours)
- [ ] **Task 4.4: Technical Report & Public Repository Release**
  - **Files:** `README.md`, `docs/technical_report.pdf`
  - **Deliverable:** Public GitHub repository release featuring setup instructions, architecture diagrams, benchmark tables, and a 4-page LaTeX Technical Report.

- [ ] **Milestone 5.3: Research Engineer Mock Interview Execution**
  - **Practice:** 5 timed live paper analysis sessions (24-hour arXiv paper reading to code pseudocode translation).
  - **Practice:** 5 mock interview rounds covering PyTorch backpropagation math, Triton kernel tile defense, and distributed ML system design.
