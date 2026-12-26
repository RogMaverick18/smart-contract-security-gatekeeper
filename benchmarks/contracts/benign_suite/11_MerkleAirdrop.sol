// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/// @title Merkle-verified ETH airdrop with nullifier bitmap and CEI pull claims.
contract MerkleAirdrop {
    uint256 private _locked = 1;
    address public immutable coordinator;
    bytes32 public immutable merkleRoot;
    uint256 public immutable reclaimAfterBlock;
    mapping(address => bool) public claimed;

    event Claimed(address indexed account, uint256 amount);
    event Reclaimed(address indexed coordinator, uint256 amount);

    error Reentrant();
    error InvalidProof();
    error AlreadyClaimed();
    error TooEarly();
    error TransferFailed();

    modifier nonReentrant() {
        if (_locked == 2) revert Reentrant();
        _locked = 2;
        _;
        _locked = 1;
    }

    constructor(bytes32 _merkleRoot, uint256 _durationBlocks) payable {
        coordinator = msg.sender;
        merkleRoot = _merkleRoot;
        reclaimAfterBlock = block.number + _durationBlocks;
    }

    function claim(uint256 amount, bytes32[] calldata proof) external nonReentrant {
        if (claimed[msg.sender]) revert AlreadyClaimed();
        if (proof.length > 32) revert InvalidProof();

        bytes32 node = keccak256(abi.encodePacked(msg.sender, amount));
        for (uint256 i = 0; i < proof.length; i++) {
            bytes32 sibling = proof[i];
            node = node <= sibling
                ? keccak256(abi.encodePacked(node, sibling))
                : keccak256(abi.encodePacked(sibling, node));
        }
        if (node != merkleRoot) revert InvalidProof();

        claimed[msg.sender] = true;
        emit Claimed(msg.sender, amount);
        (bool ok, ) = payable(msg.sender).call{value: amount}("");
        if (!ok) revert TransferFailed();
    }

    function reclaimRemaining() external nonReentrant {
        if (msg.sender != coordinator || block.number <= reclaimAfterBlock) revert TooEarly();
        uint256 bal = address(this).balance;
        if (bal < 1) revert TooEarly();
        emit Reclaimed(coordinator, bal);
        (bool ok, ) = payable(coordinator).call{value: bal}("");
        if (!ok) revert TransferFailed();
    }
}
