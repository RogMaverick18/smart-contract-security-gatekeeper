# External Smart Contract Benchmark Provenance & Prior-Work Reconciliation

This document records the exact provenance, URLs, licensing, DASP class coverage, Solidity `pragma` distributions, and prior-work literature findings for all external smart-contract vulnerability benchmarks collected under `bc project/benchmarks/datasets/`, together with the DIVE reference schema used by `CAL-CSNet`.

---

## 1. DIVE Reference Schema (Internal Training Corpus)

- **Paper:** S. J. Alsunaidi, H. Aljamaan, and M. Hammoudeh, *"DIVE: A Multi-Label Smart Contract Vulnerability Dataset"*, *Scientific Data* (Nature Portfolio), 2026. DOI: [`10.1038/s41597-026-07025-5`](https://doi.org/10.1038/s41597-026-07025-5).
- **Official Repository:** [`https://github.com/DIVE4Data/DIVE`](https://github.com/DIVE4Data/DIVE) (Zenodo DOI: `10.5281/zenodo.18519253`).
- **Local Files Inspected:**
  - `bc project/kaggle/DIVE_Labels.zip` -> `Labels/DIVE_Labels.csv` (**22,330 contracts**, 9 columns: `contractID` + 8 DASP labels) and `Labels/Tool_Results.csv` (26,071 rows x 49 columns across MAIAN, Mythril, Semgrep, Slither, Solhint, VeriSmart).
  - `bc project/kaggle/DIVE_Preprocessed_Data.zip` -> `Preprocessed/PRE/PRE_ProcessedData.csv` (**222 columns**).
  - `bc project/model_weights/cal_csnet_ondevice.pkl` & `cal_csnet_weights.json`.
- **Exact 8 DASP Target Classes & DIVE Positives (`n = 22,330`, Canonical 210-D `A1b` Platt):**

| Model / Manifest Key | `DIVE_Labels.csv` Column | Positives | Prevalence (%) | `cal_csnet` $\tau_c^*$ (Platt) |
| :--- | :--- | :---: | :---: | :---: |
| `Reentrancy` | `Reentrancy` | 11,400 | 51.05% | 0.4952 |
| `Access_Control` | `Access Control` | 16,723 | 74.89% | 0.4467 |
| `Arithmetic` | `Arithmetic` | 9,542 | 42.73% | 0.4564 |
| `Unchecked_Low_Level_Calls` | `Unchecked Return Values` | 5,911 | 26.47% | 0.4564 |
| `Denial_of_Service` | `DoS` | 3,781 | 16.93% | 0.4176 |
| `Bad_Randomness` | `Bad Randomness` | 634 | 2.84% | 0.3594 |
| `Front_Running` | `Front Running` | 606 | 2.71% | 0.2236 |
| `Time_Manipulation` | `Time manipulation` | 6,322 | 28.31% | 0.5436 |

- **222 vs. 210 Feature Alignment (`cal_csnet_ondevice.pkl['numeric_features']`):**
  - `PRE_ProcessedData.csv` contains **222 columns**.
  - Canonical `cal_csnet_ondevice.pkl` (`A1b`: Unweighted 3-model ensemble + Platt/Logistic calibration + post-hoc Bayes $\tau^*(\lambda)$) consumes **210 strictly pre-deployment numeric features** (`input_dim = 210`), dropping **12 columns**:
    the 10 non-numeric/hash/address metadata columns (`['CompilerVersion', 'EVMVersion', 'LicenseType', 'Experimental Features', 'Uses Hash Functions', 'mostFrequentOpcode', 'BLOBHASH_Distribution', 'ADDRESS_Distribution', 'BLOCKHASH_Distribution', 'EXTCODEHASH_Distribution']`) **plus** the 2 scrape-leakage columns **`['contractID', 'timeStamp']`**.
  - Note: DIVE's Kaggle zips contain preprocessed tabular features and multi-tool consensus labels, **not** raw `.sol` source files—motivating external `.sol` benchmarks for end-to-end compiler-backed evaluation.

---

## 2. Prior-Work Literature Findings & Honest Protocol Notes

Prior works cited in the CAL-CSNet notebook (`Reliable_SmartContract_Vulnerability_Detection.ipynb`, Cell 2) and draft report (`report_template_AIE.tex`, Table 4) primarily evaluated on **ESC (Ethereum Smart Contract)** and **VSC (VNT Chain Smart Contract)** benchmarks (originally introduced by Zhuang et al., IJCAI 2020) and/or **SmartBugs**, focusing on isolated binary tasks (principally Reentrancy, Timestamp Dependence, and Infinite Loop) rather than DIVE's 8-class multi-label corpus:

| Model | Verified Publication & Authors | Datasets Used in Literature | Scope / Task Formulation | Published / Reported Metrics | Project Notebook Reference Values (`Cell 2` / `Table 4`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **DA-GNN** | Z. Zhen, X. Zhao, J. Zhang, Y. Wang, H. Chen, *"DA-GNN: A smart contract vulnerability detection method based on Dual Attention Graph Neural Network"*, *Computer Networks*, Vol. 242, 2024 (2022 preprint lineage) | **ESC** (40,932 Ethereum contracts; graph subsets e.g. Reentrancy/Timestamp), **VSC** (4,170 VNT Chain contracts; Infinite Loop) | Isolated binary classification via opcode CFG + dual-attention GNN | Evaluated Precision / Recall / F1 on ESC & VSC isolated tasks | Reentrancy F1: `72.92%`, Time Manipulation F1: `55.13%` |
| **WIDENNet** | S. B. Osei, Z. Ma, R. Huang, *"Smart contract vulnerability detection using wide and deep neural network"*, *Science of Computer Programming*, 2024 (2023 lineage) | **ESC** / public Ethereum bytecode-opcode datasets | Isolated binary classification via Wide & Deep NN over EVM opcodes | ~`83.07%` avg accuracy (up to `0.86–0.92` F1 depending on split/task) | Reentrancy F1: `67.44%`, Time Manipulation F1: `54.78%` |
| **TMF-Net** | T. Wang, X. Zhao, J. Zhang, *"TMF-Net: Multimodal smart contract vulnerability detection based on multiscale transformer fusion"*, *Information Fusion*, 2025 | **ESC** / **VSC** / **SmartBugs** | Multimodal (AST/CFG graph + sequential tokens + visual code) binary/per-type detection | ~`93.58%` Reentrancy precision, ~`92.73%` Timestamp precision, ~`85.22%` avg F1 | Reentrancy F1: `75.43%`, Time Manipulation F1: `72.88%` |
| **CPGNet** | H. Liang, X. Lu, C. Yang, Y.-J. Wang, Y. Ding, T. Wang, *"CPGNet: A Cross-aligned Penetrative Graph Network for Smart Contract Vulnerability Detection"*, *Blockchain: Research and Applications*, 2026 | **ESC** / **VSC** | Cross-aligned penetrative Code Property Graph (AST+CFG+DDG) isolated binary detection | ~`89.15%` Reentrancy acc, ~`89.02%` Timestamp acc, ~`83.21%` Infinite Loop acc | Reentrancy F1: `78.10%`, Time Manipulation F1: `71.53%` |

> **Critical Methodological Caveat for `@evaluator`:**
> 1. DIVE (`Scientific Data`, 2026) was published independently after DA-GNN, WIDENNet, and TMF-Net. Therefore, comparing CAL-CSNet's DIVE test-split scores (`93.62%` Reentrancy F1, `90.21%` Time Manipulation F1) directly against prior works' published ESC/VSC numbers is an **uncontrolled cross-dataset / cross-split comparison** (as already noted in `report_template_AIE.tex` §Limitation 3).
> 2. Also note bibliographic discrepancies in the existing `report_template_AIE.tex` draft (`liu2026` vs. Liang et al. 2026; `zhang2025` IEEE TSE vs. Wang et al. *Information Fusion* 2025) so final tables report exact dataset & metric provenance transparently.
> 3. Because Messi-Q's full 40,932-contract ESC raw `.sol` archive (`Ethereum_smart_contract_datast.zip`) is hosted behind Google Drive (`1yFJSCiUuoiSx4uWYNcCESUvsEs5DOGM9`) which blocked unauthenticated programmatic download here, we include the **28 `.sol` source files** directly committed in `Messi-Q/GNNSCVulDetector` (`esc_gnnsc`) alongside the **11,825 pre-extracted ESC graph records** (`train_data/`), plus **four complete GitHub `.sol` benchmark suites** (`smartbugs_curated`, `solidifi_benchmark`, `verismart_benchmarks`, `not_so_smart_contracts`) totaling **997 indexed real Solidity contracts**.

---

## 3. Downloaded External Datasets & DASP Label Coverage

All datasets are stored under `bc project/benchmarks/datasets/<dataset_name>/` and carry matching `manifest.json` and `manifest.csv` index files.

### Summary Coverage Matrix (`pos / neg / unk`)

`unk` (`null` in JSON, empty cell/`NaN` in CSV) means the benchmark **does NOT cover/audit** that DASP class. Evaluators **MUST** mask out `unk` entries when computing Precision, Recall, F1, PR-AUC, ECE, and Brier Score—never assume missing labels are negative (`0`).

| Dataset Directory | Total `.sol` | `Reentrancy` | `Access_Control` | `Arithmetic` | `Unchecked_Low_Level_Calls` | `Denial_of_Service` | `Bad_Randomness` | `Front_Running` | `Time_Manipulation` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `smartbugs_curated` | **143** | 31 / 112 / 0 | 18 / 125 / 0 | 15 / 128 / 0 | 52 / 91 / 0 | 6 / 137 / 0 | 8 / 135 / 0 | 4 / 139 / 0 | 5 / 138 / 0 |
| `solidifi_benchmark` | **400** | 50 / 350 / 0 | 50 / 350 / 0 | 50 / 350 / 0 | 100 / 300 / 0 | 0 / 0 / **400** | 0 / 0 / **400** | 50 / 350 / 0 | 50 / 350 / 0 |
| `verismart_benchmarks` | **412** | 0 / 0 / **412** | 104 / 0 / **308** | 242 / 58 / **112** | 0 / 0 / **412** | 0 / 0 / **412** | 0 / 0 / **412** | 0 / 0 / **412** | 0 / 0 / **412** |
| `esc_gnnsc` | **28** | 14 / 3 / **11** | 0 / 0 / **28** | 0 / 0 / **28** | 0 / 0 / **28** | 0 / 0 / **28** | 0 / 0 / **28** | 0 / 0 / **28** | 11 / 0 / **17** |
| `not_so_smart_contracts` | **14** | 3 / 1 / **10** | 4 / 0 / **10** | 1 / 0 / **13** | 1 / 0 / **13** | 2 / 0 / **12** | 1 / 0 / **13** | 1 / 0 / **13** | 0 / 0 / **14** |
| **Total Indexed** | **997** | 98 / 466 / 433 | 176 / 475 / 346 | 308 / 536 / 153 | 153 / 391 / 453 | 8 / 137 / 852 | 9 / 135 / 853 | 55 / 489 / 453 | 66 / 488 / 443 |

---

### 3.1 `smartbugs_curated`
- **Source URL:** [`https://github.com/smartbugs/smartbugs-curated`](https://github.com/smartbugs/smartbugs-curated)
- **Citation:** T. Durieux, J. F. Ferreira, R. Abreu, and P. Cruz, *"Empirical Review of Automated Analysis Tools on 47,587 Ethereum Smart Contracts"*, ICSE 2020.
- **License:** MIT (annotations/scripts) + original Etherscan contract licenses.
- **Contract Count:** **143 `.sol` files** (139 across DIVE's 8 DASP classes + 1 `short_addresses` + 3 `other`).
- **Annotation Protocol & Caveats:**
  - Derived directly from `vulnerabilities.json` (`multi-cat = 0`, 1 curated primary category per file).
  - Non-annotated DASP classes are encoded as `0` under SmartBugs-Curated's single-category benchmark convention; note that secondary incidental flaws outside the curated primary category may occasionally exist in real contracts.
  - The 4 contracts in `short_addresses` (1) and `other` (3) fall outside the 8 DASP classes and carry `0` on all 8 DASP labels (`notes` preserves `non_dasp8_category=...`).
- **Top Solidity Pragmas (for `@extractor`):** `^0.4.19` (34), `^0.4.24` (27), `^0.4.25` (13), `^0.4.18` (11), `^0.4.23` (10), `^0.4.0` (10), `^0.4.15` (7), `^0.4.16` (6). All contracts are `0.4.x`.

### 3.2 `solidifi_benchmark`
- **Source URLs:**
  - Bug-injected contracts & injection logs: [`https://github.com/DependableSystemsLab/SolidiFI-benchmark`](https://github.com/DependableSystemsLab/SolidiFI-benchmark)
  - Original 50 clean base contracts (`clean_contracts/1.sol..50.sol`): [`https://github.com/DependableSystemsLab/SolidiFI`](https://github.com/DependableSystemsLab/SolidiFI) (`contracts/`)
- **Citation:** A. Ghaleb and K. Pattabiraman, *"How Effective Are Smart Contract Analysis Tools? Evaluating Smart Contract Static Analysis Tools Using Bug Injection"*, ISSTA 2020.
- **License:** MIT / Academic Research.
- **Contract Count:** **400 `.sol` files** = **350 bug-injected contracts** (50 files x 7 bug types, **9,369 total injected bugs** verified across `BugLog_*.csv`) + **50 original clean un-injected base contracts**.
- **DASP Class Mapping:**
  - `Re-entrancy` (1,343 bugs) -> `Reentrancy` (`50 pos`)
  - `tx.origin` (1,336 bugs) -> `Access_Control` (`50 pos`; note: `tx.origin` auth misuse only)
  - `Overflow-Underflow` (1,333 bugs) -> `Arithmetic` (`50 pos`)
  - `Unchecked-Send` (1,266 bugs) + `Unhandled-Exceptions` (1,374 bugs) -> `Unchecked_Low_Level_Calls` (`100 pos`)
  - `TOD` (1,336 bugs) -> `Front_Running` (`50 pos`)
  - `Timestamp-Dependency` (1,381 bugs) -> `Time_Manipulation` (`50 pos`)
  - `Denial_of_Service`, `Bad_Randomness` -> **Uncovered (`null`)**.
- **Leakage Guard (`contract_group` + SHA-256 Merge):** Each base contract `i` (`1..50`) and its 7 injected derivatives (`buggy_i.sol`) share `contract_group = "solidifi_base_<i>"`. A byte-level SHA-256 audit identified **8 exact duplicate pairs** (`clean_contracts/22.sol == 36.sol` and all 7 corresponding `buggy_22.sol == buggy_36.sol` files, identical labels); all 16 files were merged into `contract_group = "solidifi_base_22_36"` (**49 unique groups, 392 unique SHA-256 source files across 400 indexed contracts**), eliminating cross-fold duplicate leakage in Protocol B `GroupKFold` and few-shot splits.
- **Top Solidity Pragmas (for `@extractor`):** `^0.5.11` (80), `^0.5.0` (64), `>=0.4.22 <0.6.0` (48), `>=0.5.11` (40), `^0.5.1` (32), `^0.5.8` (16), `^0.5.10` (16), `^0.5.7` (16), `^0.5.2` (16). Predominantly `0.5.x`.

### 3.3 `verismart_benchmarks`
- **Source URL:** [`https://github.com/kupl/VeriSmart-benchmarks`](https://github.com/kupl/VeriSmart-benchmarks)
- **Citation:** S. So, M. Lee, J. Park, H. Lee, and H. Oh, *"VERISMART: A Highly Precise Safety Verifier for Ethereum Smart Contracts"*, IEEE S&P 2020 (and Smartest, USENIX Security 2021).
- **License:** MIT / Academic Research.
- **Contract Count:** **412 labeled real-world `.sol` contracts**:
  - **CVE Arithmetic Subset (`benchmarks/cve/` + `labels/cve_labels.csv`):** **308 indexed CVE rows** (`304` unique SHA-256 source files) audited for `Arithmetic` (`242` `VALIDITY=O` positive, `58` `VALIDITY=X` verified negative/false-positive, `8` `NaN` unknown -> `null`). A byte-level SHA-256 audit found 4 exact duplicate source pairs whose second copy carries `Arithmetic: null` (`2018-12078 == 2018-17050`, `2018-13188 == 2018-13202`, `2018-13225 == 2018-13779`, `2018-13232 == 2018-13782`); all 4 pairs are merged by SHA-256 into shared `contract_group` IDs in `manifest.{json,csv}`. All **`N = 300` labeled `Arithmetic` contracts** (`242` pos / `58` neg) evaluated in Protocol B have **300 unique SHA-256 source hashes**. Note: 179 additional duplicate/unlabeled files in `benchmarks/cve/` (`cve-meta.csv`) remain excluded from `manifest.json`.
  - **Leaking/Suicidal Access Control Subset (`benchmarks/leaking_suicidal/` + `labels/leaking_labels.csv`):** **104 contracts** audited strictly for `Access_Control` (Ether-leaking `LEAK` and/or kill-anyone `KA` suicidal flaws; all `104` are positive). Grouped via `contract_group = leak_<address_base>` to keep `_1/_2/_3` variants in the same fold.
  - Note: 25 unlabeled files under `benchmarks/zeus/` remain on disk for reference but are excluded from `manifest.json`.
- **Top Solidity Pragmas (for `@extractor`):** `^0.4.16` (126), `^0.4.18` (57), `^0.4.2` (33), `^0.4.24` (20), `^0.4.19` (20), `^0.4.13` (18). All `0.4.x`.

### 3.4 `esc_gnnsc`
- **Source URL:** [`https://github.com/Messi-Q/GNNSCVulDetector`](https://github.com/Messi-Q/GNNSCVulDetector)
- **Citation:** Y. Zhuang, Z. Liu, P. Qian, Q. Liu, X. Wang, and Q. He, *"Smart Contract Vulnerability Detection using Graph Neural Network"*, IJCAI 2020.
- **License:** MIT / Academic Research.
- **Contract Count:** **28 `.sol` source files** bundled in `data/*/source_code/` (17 Reentrancy: `14` pos + `3` fixed/safe neg `No_Reentrance.sol`, `simple_dao_fixed.sol`, `cross-function-reentrancy-fixed.sol`; 11 Time_Manipulation: `11` pos).
- **Pre-extracted Graph Reference (`train_data/`):** Also contains 6,200 Reentrancy graph JSONs (2,030 pos / 4,170 neg), 5,013 Timestamp graph JSONs (2,169 pos / 2,844 neg), and 612 Integer Overflow graph JSONs (204 pos / 408 neg) = **11,825 graph samples** (no raw `.sol` included in git for those 11,825; raw `.sol` 40K ESC archive is hosted on Google Drive).
- **Top Solidity Pragmas (for `@extractor`):** `^0.4.18` (6), `^0.4.19` (4), `^0.4.24` (4), `NONE` (4), `^0.4.15` (3), `^0.4.21` (3).

### 3.5 `not_so_smart_contracts`
- **Source URL:** [`https://github.com/crytic/not-so-smart-contracts`](https://github.com/crytic/not-so-smart-contracts)
- **License:** AGPL-3.0 / Original contract licenses.
- **Contract Count:** **14 DASP-mapped contracts** (13 vulnerable positives across 7 DASP classes + 1 verified non-vulnerable real-world control `SpankChain.sol`).
- **Excluded Non-DASP/Attacker Files (11 files left in repo, excluded from `manifest.json`):** `ReentrancyExploit.sol` (attacker harness), `Alice.sol` & `Bob.sol` (incorrect interface), `coin.sol` (forced ether reception), `inherited_state.sol` (variable shadowing), and 6 `honeypots/*` contracts.
- **Top Solidity Pragmas (for `@extractor`):** `^0.4.15` (7), `NONE` (2), `^0.4.16` (1), `^0.4.23` (1), `0.4.15` (1), `^0.4.19` (1).

---

## 4. Manifest Schema Specification (for `@extractor` & `@evaluator`)

Every dataset directory under `bc project/benchmarks/datasets/<dataset_name>/` contains:
1. `manifest.json` — structured metadata + per-contract array.
2. `manifest.csv` — tabular index aligned 1-to-1 with `manifest.json`.

### JSON Fields
- Top-level: `schema_version`, `dataset_name`, `display_name`, `source_url`, `license`, `total_contracts`, `dasp_classes` (exact 8 keys matching `cal_csnet_ondevice.pkl['target_vulnerabilities']`), `dive_label_aliases`, `covered_classes`, `uncovered_classes`, `annotation_protocol`, `null_label_semantics`, `class_counts`, `pragma_summary`, `contracts`.
- Per-contract entry in `contracts`:
  - `contract_id` (str, unique e.g. `solidifi_benchmark::buggy_contracts/Re-entrancy/buggy_1.sol`)
  - `file_name` (str)
  - `rel_path` (str, POSIX path relative to `manifest.json`'s directory)
  - `project_rel_path` (str, POSIX path relative to project root)
  - `pragma` (str or `null`, raw Solidity pragma)
  - `compiler_hint` (str or `null`, e.g. `"0.4.19"`, `"0.5.11"`)
  - `contract_group` (str, group ID for leakage-resistant `GroupKFold`)
  - `source_category` (str)
  - `labels` (`dict[str, int | None]`): `1` (positive), `0` (negative), or `null` (not covered — **exclude from evaluation**)
  - `covered_mask` (`dict[str, bool]`): convenience boolean mask (`labels[c] is not None`)
  - `notes` (str)
