// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/// @title Safe ETH staking pool using Scaled Reward-Per-Share accumulator.
contract StakingPoolSafe {
    uint256 private _locked = 1;
    uint256 private constant ACC_SCALE = 1e18;

    address public immutable admin;
    uint256 public totalStaked;
    uint256 public accRewardPerShare;

    mapping(address => uint256) public stakedBalance;
    mapping(address => uint256) public rewardDebt;
    mapping(address => uint256) public pendingPayout;

    event Staked(address indexed user, uint256 amount);
    event Unstaked(address indexed user, uint256 amount);
    event RewardDeposited(uint256 amount);
    event PayoutClaimed(address indexed user, uint256 amount);

    error Reentrant();
    error OnlyAdmin();
    error InvalidAmount();
    error TransferFailed();

    modifier nonReentrant() {
        if (_locked == 2) revert Reentrant();
        _locked = 2;
        _;
        _locked = 1;
    }

    constructor() {
        admin = msg.sender;
    }

    function depositRewards() external payable {
        if (msg.sender != admin) revert OnlyAdmin();
        if (msg.value == 0 || totalStaked == 0) revert InvalidAmount();
        accRewardPerShare += (msg.value * ACC_SCALE) / totalStaked;
        emit RewardDeposited(msg.value);
    }

    function stake() external payable nonReentrant {
        if (msg.value == 0) revert InvalidAmount();
        _accrue(msg.sender);
        stakedBalance[msg.sender] += msg.value;
        totalStaked += msg.value;
        rewardDebt[msg.sender] = (stakedBalance[msg.sender] * accRewardPerShare) / ACC_SCALE;
        emit Staked(msg.sender, msg.value);
    }

    function unstake(uint256 amount) external nonReentrant {
        uint256 cur = stakedBalance[msg.sender];
        if (amount == 0 || cur < amount) revert InvalidAmount();
        _accrue(msg.sender);
        stakedBalance[msg.sender] = cur - amount;
        totalStaked -= amount;
        rewardDebt[msg.sender] = (stakedBalance[msg.sender] * accRewardPerShare) / ACC_SCALE;
        pendingPayout[msg.sender] += amount;
        emit Unstaked(msg.sender, amount);
    }

    function claimPayout() external nonReentrant {
        _accrue(msg.sender);
        rewardDebt[msg.sender] = (stakedBalance[msg.sender] * accRewardPerShare) / ACC_SCALE;
        uint256 payout = pendingPayout[msg.sender];
        if (payout == 0) revert InvalidAmount();
        pendingPayout[msg.sender] = 0;
        emit PayoutClaimed(msg.sender, payout);
        (bool ok, ) = payable(msg.sender).call{value: payout}("");
        if (!ok) revert TransferFailed();
    }

    function _accrue(address user) internal {
        uint256 bal = stakedBalance[user];
        if (bal > 0) {
            uint256 entitled = (bal * accRewardPerShare) / ACC_SCALE;
            if (entitled > rewardDebt[user]) {
                pendingPayout[user] += entitled - rewardDebt[user];
            }
        }
    }
}
