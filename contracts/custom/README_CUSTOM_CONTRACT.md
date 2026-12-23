# Custom Smart Contract Testing Guide

This directory is specifically prepared for you to write your own custom smart contract to demonstrate to your professor and evaluation committee that you understand Solidity vulnerabilities, EVM opcodes, and machine learning pre-deployment auditing.

---

## 1. How to Test Your Custom Contract in the Dashboard

1. Open `contracts/custom/CustomVulnerableContract.sol` in your editor.
2. Edit or add your custom function (e.g., a reentrancy loop, tx.origin authorization, or an unchecked math operation).
3. Open `http://127.0.0.1:8000/dashboard.html` in your browser.
4. Select **`[Custom Contract / Playground]`** from the dropdown selector, or paste your Solidity code directly into the editor.
5. In **Tab 1 (Vulnerability Attack Simulator)**: Click `SIMULATE LIVE EXPLOIT` to watch the exploit execute on the in-memory EVM.
6. In **Tab 2 (ML Detection & Security Gate)**: Click `RUN ML AUDIT & SIMULATE EVM GATE` to see the live 212-D feature vector extracted and observe how CAL-CSNet detects the flaw and triggers an on-chain `revert()`.

---

## 2. Recommended Experiments to Show Your Professor

### Experiment A: Introduce a Reentrancy Bug
```solidity
function withdrawVulnerable() public {
    uint256 bal = balances[msg.sender];
    (bool sent, ) = msg.sender.call{value: bal}(""); // External call before state update!
    balances[msg.sender] = 0;
}
```
* **Expected Result:** CAL-CSNet flags **Reentrancy Risk > 90%**; Gate reverts deployment.

### Experiment B: Fix the Reentrancy Bug (Checks-Effects-Interactions)
```solidity
function withdrawSecure() public {
    uint256 bal = balances[msg.sender];
    balances[msg.sender] = 0; // State updated BEFORE external call
    (bool sent, ) = msg.sender.call{value: bal}("");
    require(sent, "Failed");
}
```
* **Expected Result:** CAL-CSNet Reentrancy risk drops below threshold ($\tau^* = 0.408$); Gate approves deployment via `CREATE2`.

### Experiment C: Test tx.origin Access Control
```solidity
function setAdmin(address newAdmin) public {
    require(tx.origin == admin, "Not authorized"); // Flawed auth!
    admin = newAdmin;
}
```
* **Expected Result:** CAL-CSNet flags **Access Control Risk > 85%**; Gate reverts deployment.
