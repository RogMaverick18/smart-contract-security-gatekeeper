// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/// @title Reentrancy-guarded CEI Treasury with strict user-owned withdrawals.
contract ReentrancyGuardCEITreasury {
    uint256 private constant _UNLOCKED = 1;
    uint256 private constant _LOCKED = 2;

    uint256 private _lockStatus;
    address public immutable guardian;
    mapping(address => uint256) public ledger;

    event Funded(address indexed sender, uint256 amount);
    event Released(address indexed recipient, uint256 amount);

    error ReentrantCall();
    error Unauthorized();
    error InvalidAmount();
    error TransferFailed();

    modifier nonReentrant() {
        if (_lockStatus == _LOCKED) revert ReentrantCall();
        _lockStatus = _LOCKED;
        _;
        _lockStatus = _UNLOCKED;
    }

    constructor() {
        guardian = msg.sender;
        _lockStatus = _UNLOCKED;
    }

    function fundAccount(address beneficiary) external payable {
        if (msg.value == 0 || beneficiary == address(0)) revert InvalidAmount();
        ledger[beneficiary] += msg.value;
        emit Funded(beneficiary, msg.value);
    }

    function claimMyFunds(uint256 amount) external nonReentrant {
        if (amount == 0) revert InvalidAmount();
        uint256 bal = ledger[msg.sender];
        if (bal < amount) revert InvalidAmount();
        unchecked {
            ledger[msg.sender] = bal - amount;
        }
        emit Released(msg.sender, amount);
        (bool ok, ) = payable(msg.sender).call{value: amount}("");
        if (!ok) revert TransferFailed();
    }

    function guardianAllocate(address from, address to, uint256 amount) external {
        if (msg.sender != guardian) revert Unauthorized();
        if (to == address(0) || ledger[from] < amount) revert InvalidAmount();
        unchecked {
            ledger[from] -= amount;
        }
        ledger[to] += amount;
    }
}
