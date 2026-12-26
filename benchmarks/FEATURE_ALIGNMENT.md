# DIVE 210-D Feature Alignment & Compiler Pipeline

This document specifies how `bc project/benchmarks/feature_extractor.py` aligns external `.sol` contracts to the exact **210-dimensional strictly pre-deployment numeric feature vector** expected by `bc project/model_weights/cal_csnet_ondevice.pkl` (`bundle["numeric_features"]`, `bundle["scaler"]`, `calibrator_type="platt"`, variant `A1b`), without any `class_prototypes` or keyword-label shortcuts.

---

## 1. DIVE Schema Reconciliation (222 CSV Columns -> 210 Model Features)

In `bc project/kaggle/DIVE_Preprocessed_Data.zip` (`PRE_ProcessedData.csv`, 22,330 rows x 222 columns), the canonical 210-D retraining suite (`run_dive_210_suite.py`) excludes the 10 non-numeric/hash/address metadata columns **plus** the 2 scrape-leakage columns (`contractID`, `timeStamp`):

| Excluded Column (12) | Reason Excluded |
| --- | --- |
| `CompilerVersion`, `EVMVersion`, `LicenseType`, `Experimental Features`, `mostFrequentOpcode` | Non-numeric string columns |
| `Uses Hash Functions`, `BLOBHASH_Distribution`, `BLOCKHASH_Distribution`, `EXTCODEHASH_Distribution` | Matched `"hash"` filter in `meta_cols` |
| `ADDRESS_Distribution` | Matched `"address"` filter in `meta_cols` |
| `contractID`, `timeStamp` | Scrape index / deployment timestamp (removed in 210-D schema to eliminate leakage) |

This yields the exact **210 numeric features** (`2` Compiler/Optimizer + `30` Source/AST + `15` ABI + `163` Bytecode Summary & Opcodes) stored in `bundle["numeric_features"]`, standardized via `bundle["scaler"]` (`StandardScaler`) and clipped to `[-10.0, 10.0]` after `np.nan_to_num(..., nan=0.0, posinf=10.0, neginf=-10.0)`.

---

## 2. Exact Feature Group Extraction & Verification

### 2.1 Compiler / Optimizer Metadata (2 features)
- `OptimizationUsed`, `Runs`: Set to the actual `solcx` settings used during compilation (`enabled=True`, `runs=200`), matching the DIVE dataset medians (`OptimizationUsed=1`, `Runs=200`). (`contractID` and `timeStamp` are **not** present in the 210-D schema.)

### 2.2 Source & AST Structural Metrics (30 features)
- **Line counts** (`Lines`, `nLines`, `nSLOC`, `Comment Lines`): Computed via a comment-aware lexer stripping `//` and `/* ... */` comments while respecting string literals.
- **Contract taxonomy** (`Contracts`, `Libraries`, `Abstract`, `Interfaces`, `Logic Contracts`): Extracted from `solc` Standard-JSON `ast` (`ContractDefinition` nodes, handling both `abstract` in `>=0.6` and `fullyImplemented == False` in `0.4.x`/`0.5.x`). Verified across all 22,330 DIVE rows that `Logic Contracts == Contracts + Libraries + Abstract` (max diff `0.0`).
- **Functions & state variables** (`Public/Payable/External/Internal/Private/Pure/View Functions`, `StateVariablesTotal`, `PublicStateVariables`): Extracted from `FunctionDefinition` and `VariableDeclaration` AST nodes (supporting both `stateMutability` and legacy `0.4.x` `constant`/`payable` AST attributes).
- **Capability flags** (`Can Receive Funds`, `Uses Assembly`, `Has Destroyable Contracts`, `Transfers ETH`, `Low-Level Calls`, `DelegateCall`, `ECRecover`, `New/Create/Create2`, `TryCatch`, `Unchecked`) & `Complex. Score`:
  - Verified across all 22,330 DIVE rows that `Can Receive Funds == (Payable Functions > 0)` (agreement `1.000`).
  - Verified in DIVE that `Low-Level Calls` is `0` across all 13,129 `solc >= 0.6` contracts (Solidity `>=0.6` `.call{value: ...}("")` `FunctionCallOptions` sets `Transfers ETH = 1`, not `Low-Level Calls = 1`).
- `NoOfExternalLib`: Count of unique 40-char unlinked library placeholders (`__$...$__` in `>=0.5` and `__Name____` in `0.4.x`) in creation bytecode.

### 2.3 Compiled Main-Contract ABI Metrics (15 features)
From the primary deployable contract (largest non-empty creation bytecode, filename stem tie-break):
- `NoOfFunctions`, `NoOfInputs`, `NoOfOutputs`, `NoOfConstantFunctions`, `NoPayableFunctions`, `NoOfUniqueInputTypes`, `NoOfUniqueOutputTypes`, `NoOfEvent`, `FallbackExists`, `ConstructorExists`, `avg_FunctionLength` (mean function identifier length; verified `avg_FunctionLength * NoOfFunctions` is integer to `6e-7` in DIVE), `max_InputsOutputs`, `avg_InputsOutputs`, `avg_ConstantPerFunction`, `avg_PayablePerFunction` (all three ratio formulas verified exact to `5e-10` in DIVE).
- Using real multi-version `solc` preserves DIVE's exact compiler-era behavior where `NoOfConstantFunctions` and `NoPayableFunctions` are populated for `0.4.x`/`0.5.x` ABIs and `0` for `>=0.6.0` ABIs.

### 2.4 Bytecode & Opcode Metrics (163 features)
Creation bytecode (`evm.bytecode.object`) is disassembled byte-by-byte across the **150 Cancun opcodes** (149 standard opcodes + `UNKNOWN` for trailing metadata bytes / unassigned opcodes):
- `noOfOpcodes`, `noOfUniqueOpcodes`, `uniqueOpcodesRatio` (`(noOfUniqueOpcodes / noOfOpcodes) * 100`, verified to `5e-9` in DIVE), `opcodeLength` (`sum(len(op) + 9)`, verified $R^2 = 0.999999999$ in DIVE).
- **13 Operation Category Counts** (`Arithmetic`, `Duplication`, `Bitwise Logic`, `Stop`, `System`, `Stack, Memory, Storage, and Flow`, `Logging`, `Push`, `Exchange`, `Comparison`, `KECCAK256`, `Environmental Information`, `Block Information`): Exact 150-opcode partition verified with **max error `0.0`** across all 22,330 DIVE rows.
- **146 `*_Distribution` columns**: `count(op) / noOfOpcodes`.
- **CBOR Metadata Tail Caveat:** Trailing `solc` CBOR metadata bytes (which embed the source file's IPFS hash) are disassembled identically to DIVE's own toolchain; hence two byte-identical `.sol` files under different filenames (e.g., SolidiFI `22.sol` vs. `36.sol`) can show tiny trailing opcode differences (`4776` vs. `4778` opcodes). Grouping external CV splits by exact source SHA-256 prevents such pairs from leaking across folds.

---

## 3. Multi-Version `solcx` Compilation & Fallback Accounting

`feature_extractor.py` parses Solidity `pragma` directives (plus optional `compiler_hint` from dataset manifests), dynamically matches/installs `solc` binaries via `py-solc-x` (`0.4.11` through `0.8.20+`), resolves local relative `import`s into `standard-json` inputs, and omits `--base-path` for `solc < 0.6.9`.

Only when all matching and fallback `solc` binaries fail does `_extract_regex_source_fallback` extract regex source/ABI counts while imputing uncompiled bytecode features to `scaler.mean_` (`z = 0.0`) and logging `compile_success=False, compile_mode="fallback_regex"`.

### Verified Compilation Rates on External Benchmarks (997 Contracts)

| Dataset | Total | Compiled (`solcx`) | Fallback (`regex`) | Compile Rate | Mean `\|X_scaled\|` (Compiled) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `smartbugs_curated` | 143 | 142 | 1 | 99.3% | 1.001 |
| `solidifi_benchmark` | 400 | 400 | 0 | 100.0% | 0.629 |
| `verismart_benchmarks` | 412 | 412 | 0 | 100.0% | 0.520 |
| `esc_gnnsc` | 28 | 27 | 1 | 96.4% | 0.865 |
| `not_so_smart_contracts` | 14 | 11 | 3 | 78.6% | 1.023 |
| **Overall** | **997** | **992** | **5** | **99.5%** | — |

The 5 uncompilable files across all 997 contracts (`parity_wallet_bug_1.sol` using pre-0.4.10 `jumpi` assembly, `SendBalance.sol` syntax error, `list_dos.sol` `0.4.15` type error, `DAO.sol`, and `WalletLibrary.sol`) fail genuine `solc` parsing and are explicitly flagged with `compile_success=False` in `metadata_df`.

---

## 4. Python API

```python
from feature_extractor import extract_features_for_contract, extract_dataset_matrix

x_raw, x_scaled, meta = extract_features_for_contract("path/to/Contract.sol")
# x_raw: (210,) float32, x_scaled: (210,) float32 clipped to [-10, 10]

X_raw, X_scaled, metadata_df = extract_dataset_matrix("path/to/manifest.json")
# X_raw: (N, 210) float32, X_scaled: (N, 210) float32, metadata_df: DataFrame (N rows)
```
