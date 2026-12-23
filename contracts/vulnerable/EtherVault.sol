// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/**
 * @title EtherVault (Vulnerable to Reentrancy - SWC-107 / DASP-01)
 * @notice Insecure vault violating Checks-Effects-Interactions (CEI).
 * External transfer occurs BEFORE state balance update.
 */
contract EtherVault {
    mapping(address => uint256) public userBalances;
    bool public isVaultActive = true;

    event Deposited(address indexed user, uint256 amount);
    event Withdrawn(address indexed user, uint256 amount);

    function deposit() public payable {
        require(msg.value > 0, "Deposit must be > 0");
        userBalances[msg.sender] += msg.value;
        emit Deposited(msg.sender, msg.value);
    }

    // VULNERABLE FUNCTION: External raw call before balance update!
    function withdrawAll() public {
        uint256 balance = userBalances[msg.sender];
        require(balance > 0, "No balance to withdraw");

        // Checks-Effects-Interactions (CEI) violation:
        (bool success, ) = msg.sender.call{value: balance}("");
        require(success, "Transfer failed");

        // State update executed too late (after attacker's callback re-enters)
        userBalances[msg.sender] = 0;
        emit Withdrawn(msg.sender, balance);
    }

    function getVaultBalance() public view returns (uint256) {
        return address(this).balance;
    }
}
