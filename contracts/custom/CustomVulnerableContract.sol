// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/**
 * @title CustomVulnerableContract (Student Custom Experiment Template)
 * @author [Your Name / Roll Number] - B.Tech Blockchain Technology
 * @notice Use this template to create and test your own custom smart contract!
 * 
 * EXERCISE INSTRUCTIONS:
 * 1. To test REENTRANCY: Make an external call `msg.sender.call{value: amount}("")`
 *    BEFORE setting `balances[msg.sender] -= amount;`.
 * 2. To test ACCESS CONTROL: Use `require(tx.origin == admin)` instead of `msg.sender`.
 * 3. To test UNCHECKED CALL: Use `recipient.call{value: amt}("");` without checking `(bool ok, )`.
 * 4. To test SECURE DEFENSE: Add a `nonReentrant` mutex and update state BEFORE external calls!
 */
contract CustomVulnerableContract {
    address public admin;
    mapping(address => uint256) public balances;
    bool private _locked;

    event FundsDeposited(address indexed user, uint256 amount);
    event FundsWithdrawn(address indexed user, uint256 amount);

    constructor() payable {
        admin = msg.sender;
    }

    function deposit() external payable {
        require(msg.value > 0, "Deposit must be > 0");
        balances[msg.sender] += msg.value;
        emit FundsDeposited(msg.sender, msg.value);
    }

    // Try modifying this function to test vulnerability detection!
    function withdraw(uint256 amount) external {
        require(balances[msg.sender] >= amount, "Insufficient balance");

        // [EXPERIMENT HERE]:
        // Insecure pattern (CEI violation): call occurs before balance deduction!
        (bool success, ) = msg.sender.call{value: amount}("");
        require(success, "Transfer failed");

        balances[msg.sender] -= amount;
        emit FundsWithdrawn(msg.sender, amount);
    }

    function getContractBalance() external view returns (uint256) {
        return address(this).balance;
    }
}
