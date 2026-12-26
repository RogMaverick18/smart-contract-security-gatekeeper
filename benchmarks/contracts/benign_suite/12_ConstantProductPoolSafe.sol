// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/// @title Safe x*y=k internal-ledger AMM accounting invariant (multiply-before-divide).
contract ConstantProductPoolSafe {
    uint256 public reserveA;
    uint256 public reserveB;
    uint256 public totalLiquidity;
    mapping(address => uint256) public shares;
    mapping(address => uint256) public balA;
    mapping(address => uint256) public balB;

    event LiquidityAdded(address indexed provider, uint256 amtA, uint256 amtB, uint256 mintedShares);
    event SwappedAForB(address indexed trader, uint256 amtIn, uint256 amtOut);

    error ZeroAmount();
    error InsufficientLiquidity();
    error SlippageExceeded();

    function depositTokenBalances(uint256 amtA, uint256 amtB) external {
        if (amtA == 0 || amtB == 0) revert ZeroAmount();
        balA[msg.sender] += amtA;
        balB[msg.sender] += amtB;
    }

    function addLiquidity(uint256 amtA, uint256 amtB) external returns (uint256 minted) {
        if (amtA == 0 || amtB == 0) revert ZeroAmount();
        if (balA[msg.sender] < amtA || balB[msg.sender] < amtB) revert InsufficientLiquidity();
        balA[msg.sender] -= amtA;
        balB[msg.sender] -= amtB;

        if (totalLiquidity == 0) {
            minted = amtA + amtB;
        } else {
            uint256 shareA = (amtA * totalLiquidity) / reserveA;
            uint256 shareB = (amtB * totalLiquidity) / reserveB;
            minted = shareA < shareB ? shareA : shareB;
        }
        if (minted == 0) revert InsufficientLiquidity();
        reserveA += amtA;
        reserveB += amtB;
        totalLiquidity += minted;
        shares[msg.sender] += minted;
        emit LiquidityAdded(msg.sender, amtA, amtB, minted);
    }

    function swapAForB(uint256 amtAIn, uint256 minBOut) external returns (uint256 amtBOut) {
        if (amtAIn == 0 || balA[msg.sender] < amtAIn) revert ZeroAmount();
        if (reserveA == 0 || reserveB == 0) revert InsufficientLiquidity();

        uint256 amtInAfterFee = amtAIn * 997;
        uint256 num = amtInAfterFee * reserveB;
        uint256 den = (reserveA * 1000) + amtInAfterFee;
        amtBOut = num / den;
        if (amtBOut < minBOut || amtBOut >= reserveB) revert SlippageExceeded();

        balA[msg.sender] -= amtAIn;
        reserveA += amtAIn;
        reserveB -= amtBOut;
        balB[msg.sender] += amtBOut;
        emit SwappedAForB(msg.sender, amtAIn, amtBOut);
    }
}
