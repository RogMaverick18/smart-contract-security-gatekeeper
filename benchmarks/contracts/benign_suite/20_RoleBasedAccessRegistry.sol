// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/// @title Least-privilege RBAC registry with explicit role admins and zero-address guards.
contract RoleBasedAccessRegistry {
    bytes32 public constant DEFAULT_ADMIN_ROLE = 0x00;
    bytes32 public constant AUDITOR_ROLE = keccak256("AUDITOR_ROLE");
    bytes32 public constant OPERATOR_ROLE = keccak256("OPERATOR_ROLE");

    mapping(bytes32 => mapping(address => bool)) public hasRole;
    mapping(bytes32 => bytes32) public roleAdmin;
    mapping(address => bytes32) public certifiedHash;

    event RoleGranted(bytes32 indexed role, address indexed account, address indexed sender);
    event RoleRevoked(bytes32 indexed role, address indexed account, address indexed sender);
    event ContractCertified(address indexed target, bytes32 indexed digest, address indexed auditor);

    error MissingRole(bytes32 role, address account);
    error ZeroAddress();

    constructor() {
        hasRole[DEFAULT_ADMIN_ROLE][msg.sender] = true;
        roleAdmin[AUDITOR_ROLE] = DEFAULT_ADMIN_ROLE;
        roleAdmin[OPERATOR_ROLE] = DEFAULT_ADMIN_ROLE;
        emit RoleGranted(DEFAULT_ADMIN_ROLE, msg.sender, msg.sender);
    }

    function grantRole(bytes32 role, address account) external {
        bytes32 adminRole = roleAdmin[role];
        if (!hasRole[adminRole][msg.sender]) revert MissingRole(adminRole, msg.sender);
        if (account == address(0)) revert ZeroAddress();
        if (!hasRole[role][account]) {
            hasRole[role][account] = true;
            emit RoleGranted(role, account, msg.sender);
        }
    }

    function revokeRole(bytes32 role, address account) external {
        bytes32 adminRole = roleAdmin[role];
        if (!hasRole[adminRole][msg.sender]) revert MissingRole(adminRole, msg.sender);
        if (hasRole[role][account]) {
            hasRole[role][account] = false;
            emit RoleRevoked(role, account, msg.sender);
        }
    }

    function certifyTarget(address target, bytes32 digest) external {
        if (!hasRole[AUDITOR_ROLE][msg.sender]) revert MissingRole(AUDITOR_ROLE, msg.sender);
        if (target == address(0)) revert ZeroAddress();
        certifiedHash[target] = digest;
        emit ContractCertified(target, digest, msg.sender);
    }
}
