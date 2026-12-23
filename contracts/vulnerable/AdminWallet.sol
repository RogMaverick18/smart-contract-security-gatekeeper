// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/**
 * @title AdminWallet (Vulnerable to Access Control Hijack - SWC-115 / DASP-02)
 * @notice Insecurely authenticates caller using tx.origin instead of msg.sender.
 */
contract AdminWallet {
    address public owner;
    uint256 public treasuryValue;

    event OwnershipTransferred(address indexed previousOwner, address indexed newOwner);
    event FundsWithdrawn(address indexed to, uint256 amount);

    constructor() payable {
        owner = msg.sender;
        treasuryValue = msg.value;
    }

    // VULNERABLE FUNCTION: Relies on tx.origin for authorization!
    function transferOwnership(address newOwner) public {
        // tx.origin is the original transaction signer, NOT immediate caller (msg.sender)
        require(tx.origin == owner, "Only owner authorized via tx.origin");
        emit OwnershipTransferred(owner, newOwner);
        owner = newOwner;
    }

    function emergencyWithdraw(address payable recipient) public {
        require(msg.sender == owner, "Only owner can withdraw");
        uint256 bal = address(this).balance;
        recipient.transfer(bal);
        emit FundsWithdrawn(recipient, bal);
    }

    receive() external payable {}
}
