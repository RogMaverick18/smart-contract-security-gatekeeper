// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/// @title Linear block-based vesting wallet for single beneficiary with safe arithmetic order.
contract LinearVestingWallet {
    uint256 private _locked = 1;
    address public immutable beneficiary;
    uint256 public immutable startBlock;
    uint256 public immutable durationBlocks;
    uint256 public totalGranted;
    uint256 public released;

    event GrantAdded(uint256 amount);
    event TokensReleased(address indexed beneficiary, uint256 amount);

    error Reentrant();
    error InvalidParams();
    error NothingVested();
    error TransferFailed();

    modifier nonReentrant() {
        if (_locked == 2) revert Reentrant();
        _locked = 2;
        _;
        _locked = 1;
    }

    constructor(address _beneficiary, uint256 _durationBlocks) payable {
        if (_beneficiary == address(0) || _durationBlocks == 0) revert InvalidParams();
        beneficiary = _beneficiary;
        startBlock = block.number;
        durationBlocks = _durationBlocks;
        totalGranted = msg.value;
    }

    function addFunding() external payable {
        if (msg.value == 0) revert InvalidParams();
        totalGranted += msg.value;
        emit GrantAdded(msg.value);
    }

    function vestedAmount(uint256 currentBlock) public view returns (uint256) {
        if (currentBlock <= startBlock) return 0;
        uint256 elapsed = currentBlock - startBlock;
        if (elapsed >= durationBlocks) return totalGranted;
        // Multiply before division to preserve full fixed-point precision
        return (totalGranted * elapsed) / durationBlocks;
    }

    function release() external nonReentrant {
        if (msg.sender != beneficiary) revert InvalidParams();
        uint256 vested = vestedAmount(block.number);
        if (vested <= released) revert NothingVested();
        uint256 releasable = vested - released;
        released += releasable;
        emit TokensReleased(beneficiary, releasable);
        (bool ok, ) = payable(beneficiary).call{value: releasable}("");
        if (!ok) revert TransferFailed();
    }
}
