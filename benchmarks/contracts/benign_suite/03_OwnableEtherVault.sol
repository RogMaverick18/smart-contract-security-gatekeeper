// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/// @title Two-step Ownable ETH vault with checks-effects-interactions accounting.
contract OwnableEtherVault {
    address public owner;
    address public pendingOwner;
    uint256 public totalVaultBalance;
    mapping(address => uint256) public deposits;

    event Deposited(address indexed account, uint256 amount);
    event Withdrawn(address indexed account, uint256 amount);
    event OwnershipTransferStarted(address indexed currentOwner, address indexed newOwner);
    event OwnershipTransferred(address indexed oldOwner, address indexed newOwner);

    error OnlyOwner();
    error OnlyPendingOwner();
    error ZeroAmount();
    error InsufficientDeposit();
    error EthTransferFailed();

    constructor() {
        owner = msg.sender;
    }

    function transferOwnership(address nextOwner) external {
        if (msg.sender != owner) revert OnlyOwner();
        pendingOwner = nextOwner;
        emit OwnershipTransferStarted(owner, nextOwner);
    }

    function acceptOwnership() external {
        if (msg.sender != pendingOwner) revert OnlyPendingOwner();
        address prev = owner;
        owner = pendingOwner;
        pendingOwner = address(0);
        emit OwnershipTransferred(prev, owner);
    }

    function deposit() external payable {
        if (msg.value == 0) revert ZeroAmount();
        deposits[msg.sender] += msg.value;
        totalVaultBalance += msg.value;
        emit Deposited(msg.sender, msg.value);
    }

    function withdraw(uint256 amount) external {
        if (amount == 0) revert ZeroAmount();
        uint256 bal = deposits[msg.sender];
        if (bal < amount) revert InsufficientDeposit();
        unchecked {
            deposits[msg.sender] = bal - amount;
            totalVaultBalance -= amount;
        }
        emit Withdrawn(msg.sender, amount);
        (bool ok, ) = payable(msg.sender).call{value: amount}("");
        if (!ok) revert EthTransferFailed();
    }
}
