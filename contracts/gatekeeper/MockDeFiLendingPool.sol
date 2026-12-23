// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

import "./VulnerabilityRegistry.sol";

/**
 * @title MockDeFiLendingPool
 * @notice Demonstrates smart contract composability with CAL-CSNet VulnerabilityRegistry.
 * @dev Queries `isContractSafe` or risk-budgeted `isContractSafeWithMaxRisk` before integrating collateral/vaults.
 */
contract MockDeFiLendingPool {
    VulnerabilityRegistry public registry;

    constructor(address _registry) {
        registry = VulnerabilityRegistry(_registry);
    }

    function integrateProtocolVault(address targetVault) external view returns (string memory) {
        require(
            registry.isContractSafe(targetVault),
            "DeFiPool: Integration REJECTED! Target contract not verified safe in VulnerabilityRegistry."
        );
        return "DeFiPool: Target verified SAFE by CAL-CSNet Oracle. Liquidity integration approved!";
    }

    function integrateProtocolVaultWithRisk(address targetVault, uint16 maxRisk)
        external
        view
        returns (string memory)
    {
        require(
            registry.isContractSafeWithMaxRisk(targetVault, maxRisk),
            "DeFiPool: Integration REJECTED! Target failed safety or exceeded maxRisk threshold."
        );
        return "DeFiPool: Target verified SAFE within maxRisk budget. Liquidity integration approved!";
    }
}
