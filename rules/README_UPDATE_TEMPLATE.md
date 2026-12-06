# Template: Adding a New Method to `README.md` & `docs/Experiment_Log_and_Protocol.md`

Copy and fill out the snippets below whenever a new 5-fold method completes central paired evaluation.

## 1. Benchmark Table Row (`README.md` Section 1)
```markdown
| **<Rank>** | **<Letter>: <MethodName>** (<Venue Year>, seed <Seed>) | <Short Paradigm> | **<Native Macro AUPRC>** | <Native Pooled AUPRC> | <Native Macro AUROC> | <Residual Macro AUPRC or *N/A*> | <IXI Healthy MAE or *N/A*> | <Infer s/pat> |
```

## 2. Pinned Upstream Provenance Row (`README.md` Section 3)
```markdown
| **<Letter>: <MethodName>** | <FirstAuthor et al., Venue Year> ([arXiv:XXXX.XXXXX](https://arxiv.org/abs/XXXX.XXXXX)) | `<org>/<repo>` @ `<8-char-sha>` | `/gpfs/work/bio/.../<method_dir>/` |
```

## 3. Experiment Log Section (`docs/Experiment_Log_and_Protocol.md`)
```markdown
## <N>. Method <Letter>: <MethodName> (<Venue Year>)

- **Author / Owner**: <Hongyao Yang / Qinghan Yang>
- **Pinned Upstream Commit**: `<full-40-char-sha>` ([<org>/<repo>](https://github.com/<org>/<repo>))
- **Storage / Run Directory (Local or HPC)**: `<path/to/run_dir>`
- **Key Adaptation Notes**: <Input size, channels, training steps, batch size, GPU used, seed, native vs. residual track>
- **Execution Ledger**:
  - `<SmokeJobID>` (`<name>`, `<gpu_partition>`, `COMPLETED 0:0`, `<elapsed>`): schema & determinism verified
  - `<TrainJobID>` (`<name>`, `<gpu_partition>`, `COMPLETED 0:0`, `<elapsed>`): 5-fold training complete
  - `<EvalJobID>` (`<name>`, `<cpu_partition>`, `COMPLETED 0:0`, `<elapsed>`): central paired evaluation SHA256 PASS
```
