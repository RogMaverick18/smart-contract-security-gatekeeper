// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/// @title Minimal stateful counter with monotonic bounds and owner reset.
contract MinimalCounter {
    address public immutable owner;
    uint256 public count;

    event Incremented(address indexed caller, uint256 newValue);
    event Reset(address indexed caller);

    error Unauthorized();
    error StepZero();

    constructor() {
        owner = msg.sender;
    }

    function increment(uint256 delta) external returns (uint256) {
        if (delta == 0) revert StepZero();
        count += delta;
        emit Incremented(msg.sender, count);
        return count;
    }

    function reset() external {
        if (msg.sender != owner) revert Unauthorized();
        count = 0;
        emit Reset(msg.sender);
    }
}
