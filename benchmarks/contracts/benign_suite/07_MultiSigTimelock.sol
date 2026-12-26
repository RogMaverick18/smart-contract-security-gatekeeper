// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/// @title Block-delay 2-of-3 MultiSig Timelock controller for safe parameter updates.
contract MultiSigTimelock {
    address public immutable signerA;
    address public immutable signerB;
    address public immutable signerC;
    uint256 public immutable minDelayBlocks;
    uint256 public configuredFeeBps;

    struct Proposal {
        uint256 newFeeBps;
        uint256 etaBlock;
        uint8 approvals;
        bool executed;
    }

    uint256 public nextProposalId;
    mapping(uint256 => Proposal) public proposals;
    mapping(uint256 => mapping(address => bool)) public approvedBy;

    event Proposed(uint256 indexed id, uint256 newFeeBps, uint256 etaBlock);
    event Approved(uint256 indexed id, address indexed signer);
    event Executed(uint256 indexed id, uint256 newFeeBps);

    error NotSigner();
    error InvalidConfig();
    error AlreadyApproved();
    error QuorumNotMet();
    error DelayNotElapsed();
    error AlreadyExecuted();

    constructor(address _a, address _b, address _c, uint256 _delayBlocks) {
        if (_a == address(0) || _b == address(0) || _c == address(0)) revert InvalidConfig();
        if (_a == _b || _a == _c || _b == _c) revert InvalidConfig();
        signerA = _a;
        signerB = _b;
        signerC = _c;
        minDelayBlocks = _delayBlocks;
        configuredFeeBps = 25;
    }

    function _isSigner(address acct) internal view returns (bool) {
        return acct == signerA || acct == signerB || acct == signerC;
    }

    function proposeFeeUpdate(uint256 newFeeBps) external returns (uint256 id) {
        if (!_isSigner(msg.sender)) revert NotSigner();
        if (newFeeBps > 1000) revert InvalidConfig();
        id = nextProposalId++;
        uint256 eta = block.number + minDelayBlocks;
        proposals[id] = Proposal({newFeeBps: newFeeBps, etaBlock: eta, approvals: 1, executed: false});
        approvedBy[id][msg.sender] = true;
        emit Proposed(id, newFeeBps, eta);
    }

    function approve(uint256 id) external {
        if (!_isSigner(msg.sender)) revert NotSigner();
        Proposal storage p = proposals[id];
        if (p.executed) revert AlreadyExecuted();
        if (approvedBy[id][msg.sender]) revert AlreadyApproved();
        approvedBy[id][msg.sender] = true;
        p.approvals += 1;
        emit Approved(id, msg.sender);
    }

    function execute(uint256 id) external {
        if (!_isSigner(msg.sender)) revert NotSigner();
        Proposal storage p = proposals[id];
        if (p.executed) revert AlreadyExecuted();
        if (p.approvals < 2) revert QuorumNotMet();
        if (block.number < p.etaBlock) revert DelayNotElapsed();
        p.executed = true;
        configuredFeeBps = p.newFeeBps;
        emit Executed(id, p.newFeeBps);
    }
}
