// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/**
 * @title StakingTimelock (Vulnerable to Timestamp Manipulation - SWC-116 / DASP-08)
 * @notice Insecurely relies on strict block.timestamp equality and modulo operations.
 * Miners can manipulate block timestamps by +/- 15 seconds to trigger instant payouts!
 */
contract StakingTimelock {
    uint256 public constant LUCKY_INTERVAL = 15; // 15-second block window
    uint256 public rewardPool;
    address public lastWinner;

    event JackpotClaimed(address indexed winner, uint256 payout);

    constructor() payable {
        rewardPool = msg.value;
    }

    // VULNERABLE FUNCTION: Direct reliance on block.timestamp modulo!
    function claimTimeBonus() external {
        require(rewardPool > 0, "No rewards remaining");

        // Miners can set timestamp to satisfy `block.timestamp % 15 == 0`!
        if (block.timestamp % LUCKY_INTERVAL == 0) {
            uint256 payout = rewardPool;
            rewardPool = 0;
            lastWinner = msg.sender;
            payable(msg.sender).transfer(payout);
            emit JackpotClaimed(msg.sender, payout);
        } else {
            revert("Bad timing! Wait for the lucky timestamp.");
        }
    }

    receive() external payable {}
}
