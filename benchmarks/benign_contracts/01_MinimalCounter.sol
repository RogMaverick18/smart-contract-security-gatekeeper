// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;
contract MinimalCounter {
    uint256 public count;
    address public immutable owner;
    event Incremented(address indexed caller, uint256 newValue);
    constructor() { owner = msg.sender; }
    function increment() external returns (uint256) {
        count += 1;
        emit Incremented(msg.sender, count);
        return count;
    }
    function reset() external {
        require(msg.sender == owner, "Not owner");
        count = 0;
    }
}
