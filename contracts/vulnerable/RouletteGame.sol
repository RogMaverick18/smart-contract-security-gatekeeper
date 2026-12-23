// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/**
 * @title RouletteGame (Vulnerable to Predictable RNG - SWC-120 / DASP-06)
 * @notice Insecurely derives random numbers using on-chain blockhash and block.timestamp.
 */
contract RouletteGame {
    uint256 public jackpotPool;
    address public lastWinner;

    event BetPlaced(address indexed player, uint256 guess);
    event JackpotWon(address indexed player, uint256 prize);

    constructor() payable {
        jackpotPool = msg.value;
    }

    // VULNERABLE FUNCTION: Uses deterministic on-chain global variables for RNG!
    function play(uint256 userGuess) external payable {
        require(msg.value == 1 ether, "Bet must be exactly 1 ETH");
        jackpotPool += msg.value;

        // Insecure pseudo-random number generation:
        uint256 seed = uint256(keccak256(abi.encodePacked(blockhash(block.number - 1), block.timestamp, msg.sender)));
        uint256 winningNumber = (seed % 10) + 1; // 1 to 10

        emit BetPlaced(msg.sender, userGuess);

        if (userGuess == winningNumber) {
            uint256 prize = jackpotPool;
            jackpotPool = 0;
            lastWinner = msg.sender;
            payable(msg.sender).transfer(prize);
            emit JackpotWon(msg.sender, prize);
        }
    }
}
