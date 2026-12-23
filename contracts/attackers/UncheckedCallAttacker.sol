// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/**
 * @title UncheckedCallAttacker
 * @notice Rejects incoming ether transfers via reverting fallback.
 * Proves that LendingPoolReward zeroes recipient balance without delivering ETH.
 */
contract UncheckedCallAttacker {
    event TransferRejected(uint256 amount);

    // Intentionally revert on incoming Ether transfers
    receive() external payable {
        emit TransferRejected(msg.value);
        revert("Rejecting Ether to simulate silent failure!");
    }
}
