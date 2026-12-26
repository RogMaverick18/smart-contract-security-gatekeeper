// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/// @title Buyer-payee milestone escrow with arbiter dispute resolution & pull release.
contract EscrowMilestone {
    uint256 private _locked = 1;
    address public immutable buyer;
    address public immutable payee;
    address public immutable arbiter;

    uint256 public totalFunded;
    uint256 public releasedToPayee;
    uint256 public refundedToBuyer;
    mapping(address => uint256) public claimable;

    event EscrowFunded(uint256 amount);
    event MilestoneApproved(uint256 amount);
    event DisputeResolved(uint256 buyerShare, uint256 payeeShare);
    event EscrowWithdrawn(address indexed caller, uint256 amount);

    error Reentrant();
    error InvalidParty();
    error InvalidAmount();
    error TransferFailed();

    modifier nonReentrant() {
        if (_locked == 2) revert Reentrant();
        _locked = 2;
        _;
        _locked = 1;
    }

    constructor(address _payee, address _arbiter) payable {
        if (_payee == address(0) || _arbiter == address(0)) revert InvalidParty();
        buyer = msg.sender;
        payee = _payee;
        arbiter = _arbiter;
        totalFunded = msg.value;
    }

    function fund() external payable {
        if (msg.sender != buyer) revert InvalidParty();
        if (msg.value == 0) revert InvalidAmount();
        totalFunded += msg.value;
        emit EscrowFunded(msg.value);
    }

    function approveMilestone(uint256 amount) external nonReentrant {
        if (msg.sender != buyer) revert InvalidParty();
        uint256 remaining = totalFunded - releasedToPayee - refundedToBuyer;
        if (amount == 0 || amount > remaining) revert InvalidAmount();
        releasedToPayee += amount;
        claimable[payee] += amount;
        emit MilestoneApproved(amount);
    }

    function resolveDispute(uint256 buyerShare, uint256 payeeShare) external nonReentrant {
        if (msg.sender != arbiter) revert InvalidParty();
        uint256 remaining = totalFunded - releasedToPayee - refundedToBuyer;
        if (buyerShare + payeeShare != remaining) revert InvalidAmount();
        refundedToBuyer += buyerShare;
        releasedToPayee += payeeShare;
        claimable[buyer] += buyerShare;
        claimable[payee] += payeeShare;
        emit DisputeResolved(buyerShare, payeeShare);
    }

    function withdrawClaimable() external nonReentrant {
        uint256 amt = claimable[msg.sender];
        if (amt == 0) revert InvalidAmount();
        claimable[msg.sender] = 0;
        emit EscrowWithdrawn(msg.sender, amt);
        (bool ok, ) = payable(msg.sender).call{value: amt}("");
        if (!ok) revert TransferFailed();
    }
}
