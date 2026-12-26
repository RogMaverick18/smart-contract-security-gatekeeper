// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/// @title Pausable vault with emergency guardian circuit breaker and safe user exits.
contract PausableCircuitBreaker {
    uint256 private _locked = 1;
    address public immutable owner;
    bool public paused;
    mapping(address => uint256) public balances;

    event Paused(address indexed by);
    event Unpaused(address indexed by);
    event Deposited(address indexed user, uint256 amount);
    event EmergencyExited(address indexed user, uint256 amount);

    error Reentrant();
    error OnlyOwner();
    error ContractPaused();
    error ZeroAmount();
    error TransferFailed();

    modifier nonReentrant() {
        if (_locked == 2) revert Reentrant();
        _locked = 2;
        _;
        _locked = 1;
    }

    constructor() {
        owner = msg.sender;
    }

    function setPaused(bool _paused) external {
        if (msg.sender != owner) revert OnlyOwner();
        paused = _paused;
        if (_paused) emit Paused(msg.sender);
        else emit Unpaused(msg.sender);
    }

    function deposit() external payable {
        if (paused) revert ContractPaused();
        if (msg.value == 0) revert ZeroAmount();
        balances[msg.sender] += msg.value;
        emit Deposited(msg.sender, msg.value);
    }

    /// @notice Users can ALWAYS exit their own ETH even when deposits are paused.
    function withdraw() external nonReentrant {
        uint256 bal = balances[msg.sender];
        if (bal == 0) revert ZeroAmount();
        balances[msg.sender] = 0;
        emit EmergencyExited(msg.sender, bal);
        (bool ok, ) = payable(msg.sender).call{value: bal}("");
        if (!ok) revert TransferFailed();
    }
}
