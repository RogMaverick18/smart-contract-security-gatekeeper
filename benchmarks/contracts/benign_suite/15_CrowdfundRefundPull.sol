// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/// @title All-or-nothing crowdfund using safe pull-refunds after deadline block.
contract CrowdfundRefundPull {
    uint256 private _locked = 1;
    address public immutable creator;
    uint256 public immutable goalWei;
    uint256 public immutable deadlineBlock;
    uint256 public totalPledged;
    bool public finalized;
    mapping(address => uint256) public pledges;

    event Pledged(address indexed backer, uint256 amount);
    event GoalClaimed(address indexed creator, uint256 totalAmount);
    event Refunded(address indexed backer, uint256 amount);

    error Reentrant();
    error InvalidPhase();
    error ZeroAmount();
    error OnlyCreator();
    error TransferFailed();

    modifier nonReentrant() {
        if (_locked == 2) revert Reentrant();
        _locked = 2;
        _;
        _locked = 1;
    }

    constructor(uint256 _goalWei, uint256 _durationBlocks) {
        creator = msg.sender;
        goalWei = _goalWei;
        deadlineBlock = block.number + _durationBlocks;
    }

    function pledge() external payable {
        if (block.number > deadlineBlock) revert InvalidPhase();
        if (msg.value == 0) revert ZeroAmount();
        pledges[msg.sender] += msg.value;
        totalPledged += msg.value;
        emit Pledged(msg.sender, msg.value);
    }

    function claimGoal() external nonReentrant {
        if (msg.sender != creator) revert OnlyCreator();
        if (block.number <= deadlineBlock || totalPledged < goalWei || finalized) revert InvalidPhase();
        finalized = true;
        uint256 amount = totalPledged;
        emit GoalClaimed(creator, amount);
        (bool ok, ) = payable(creator).call{value: amount}("");
        if (!ok) revert TransferFailed();
    }

    function claimRefund() external nonReentrant {
        if (block.number <= deadlineBlock || totalPledged >= goalWei) revert InvalidPhase();
        uint256 amt = pledges[msg.sender];
        if (amt == 0) revert ZeroAmount();
        pledges[msg.sender] = 0;
        emit Refunded(msg.sender, amt);
        (bool ok, ) = payable(msg.sender).call{value: amt}("");
        if (!ok) revert TransferFailed();
    }
}
