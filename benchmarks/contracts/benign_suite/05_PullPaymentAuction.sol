// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/// @title Pull-payment English auction immune to DoS-via-revert and reentrancy.
contract PullPaymentAuction {
    uint256 private _locked = 1;
    address public immutable seller;
    uint256 public immutable endBlock;
    address public highestBidder;
    uint256 public highestBid;
    bool public settled;
    mapping(address => uint256) public pendingReturns;

    event BidPlaced(address indexed bidder, uint256 amount);
    event ReturnWithdrawn(address indexed bidder, uint256 amount);
    event AuctionSettled(address indexed winner, uint256 amount);

    error Reentrant();
    error AuctionEnded();
    error AuctionActive();
    error AlreadySettled();
    error BidTooLow();
    error OnlySeller();
    error NothingToWithdraw();
    error TransferFailed();

    modifier nonReentrant() {
        if (_locked == 2) revert Reentrant();
        _locked = 2;
        _;
        _locked = 1;
    }

    constructor(uint256 durationBlocks) {
        seller = msg.sender;
        endBlock = block.number + durationBlocks;
    }

    function bid() external payable nonReentrant {
        if (block.number >= endBlock) revert AuctionEnded();
        if (msg.value <= highestBid) revert BidTooLow();
        if (highestBidder != address(0)) {
            pendingReturns[highestBidder] += highestBid;
        }
        highestBidder = msg.sender;
        highestBid = msg.value;
        emit BidPlaced(msg.sender, msg.value);
    }

    function withdrawOutbid() external nonReentrant {
        uint256 amount = pendingReturns[msg.sender];
        if (amount == 0) revert NothingToWithdraw();
        pendingReturns[msg.sender] = 0;
        emit ReturnWithdrawn(msg.sender, amount);
        (bool ok, ) = payable(msg.sender).call{value: amount}("");
        if (!ok) revert TransferFailed();
    }

    function settle() external nonReentrant {
        if (msg.sender != seller) revert OnlySeller();
        if (block.number < endBlock) revert AuctionActive();
        if (settled) revert AlreadySettled();
        settled = true;
        uint256 payout = highestBid;
        emit AuctionSettled(highestBidder, payout);
        if (payout > 0) {
            (bool ok, ) = payable(seller).call{value: payout}("");
            if (!ok) revert TransferFailed();
        }
    }
}
