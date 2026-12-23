// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/**
 * @title DEXOrderMatcher (Vulnerable to Front-Running / MEV - SWC-114 / DASP-07)
 * @notice Offers public arbitrage/solution bounty in plaintext without commit-reveal.
 * Bots monitor the mempool, copy the solution, and front-run with higher gas price!
 */
contract DEXOrderMatcher {
    bytes32 public puzzleHash;
    uint256 public rewardPool;
    address public winner;

    event ArbitrageBountyClaimed(address indexed solver, uint256 reward);

    constructor(bytes32 _puzzleHash) payable {
        puzzleHash = _puzzleHash;
        rewardPool = msg.value;
    }

    // VULNERABLE FUNCTION: Plaintext solution broadcast to public mempool!
    function claimArbitrage(string memory solution) external {
        require(winner == address(0), "Reward already claimed");
        require(keccak256(abi.encodePacked(solution)) == puzzleHash, "Incorrect solution");

        winner = msg.sender;
        uint256 payout = rewardPool;
        rewardPool = 0;
        payable(msg.sender).transfer(payout);

        emit ArbitrageBountyClaimed(msg.sender, payout);
    }
}
