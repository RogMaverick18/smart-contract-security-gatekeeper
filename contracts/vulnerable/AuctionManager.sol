// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/**
 * @title AuctionManager (Vulnerable to DoS via Revert - SWC-128 / DASP-05)
 * @notice Insecure push-over-pull auction refund pattern.
 * If highestBidder is a contract that reverts on receive, auction is permanently frozen!
 */
contract AuctionManager {
    address public highestBidder;
    uint256 public highestBid;
    bool public auctionFinalized;

    event NewHighestBid(address indexed bidder, uint256 amount);
    event RefundFailed(address indexed bidder, uint256 amount);

    function bid() external payable {
        require(!auctionFinalized, "Auction already finalized");
        require(msg.value > highestBid, "Bid too low");

        address previousBidder = highestBidder;
        uint256 previousBid = highestBid;

        // VULNERABLE REFUND: Synchronously pushes ETH to previous bidder!
        if (previousBidder != address(0)) {
            // If previousBidder is a malicious contract that reverts, bid() reverts!
            (bool ok, ) = payable(previousBidder).call{value: previousBid}("");
            require(ok, "Refund to previous bidder failed!");
        }

        highestBidder = msg.sender;
        highestBid = msg.value;
        emit NewHighestBid(msg.sender, msg.value);
    }
}
