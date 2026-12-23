// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/**
 * @title LendingPoolReward (Vulnerable to Unchecked Call - SWC-104 / DASP-04)
 * @notice Ignores boolean return value of low-level external call.
 * Internal rewards are zeroed even if transfer silently failed!
 */
contract LendingPoolReward {
    mapping(address => uint256) public rewards;
    address public poolAdmin;

    event RewardClaimed(address indexed recipient, uint256 amount);
    event RewardDistributeFailed(address indexed recipient, uint256 amount);

    constructor() payable {
        poolAdmin = msg.sender;
    }

    function setReward(address user, uint256 amount) external {
        require(msg.sender == poolAdmin, "Only admin");
        rewards[user] = amount;
    }

    // VULNERABLE FUNCTION: Ignores boolean return value of .call!
    function claimRewardsBatch(address[] calldata recipients) external {
        for (uint256 i = 0; i < recipients.length; i++) {
            uint256 rewardAmount = rewards[recipients[i]];
            if (rewardAmount > 0) {
                // Return value (bool success) is discarded and not checked with require()!
                recipients[i].call{value: rewardAmount}("");

                // State is updated as if transfer succeeded!
                rewards[recipients[i]] = 0;
                emit RewardClaimed(recipients[i], rewardAmount);
            }
        }
    }

    receive() external payable {}
}
