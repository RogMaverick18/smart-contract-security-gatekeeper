// SPDX-License-Identifier: MIT
pragma solidity ^0.7.6; // Pre-0.8 compiler without default checked arithmetic

/**
 * @title BatchTokenTransfer (Vulnerable to Arithmetic Overflow - SWC-101 / DASP-03)
 * @notice Batch transfer contract without SafeMath. Multiplication wraps around.
 */
contract BatchTokenTransfer {
    mapping(address => uint256) public balances;
    uint256 public totalSupply = 1000000;

    event Transfer(address indexed from, address indexed to, uint256 value);
    event BatchMint(address indexed recipient, uint256 count, uint256 value);

    constructor() {
        balances[msg.sender] = totalSupply;
    }

    // VULNERABLE FUNCTION: Unchecked multiplication in pre-0.8 Solidity!
    function batchMintOrTransfer(address[] memory receivers, uint256 value) public returns (bool) {
        uint256 cnt = receivers.length;
        
        // Overflow occurs here: cnt * value wraps around modulo 2^256!
        uint256 totalCost = cnt * value;
        require(value > 0, "Value must be positive");
        require(balances[msg.sender] >= totalCost, "Insufficient balance");

        balances[msg.sender] -= totalCost;
        for (uint256 i = 0; i < cnt; i++) {
            balances[receivers[i]] += value;
            emit Transfer(msg.sender, receivers[i], value);
        }
        return true;
    }

    function balanceOf(address account) external view returns (uint256) {
        return balances[account];
    }
}
