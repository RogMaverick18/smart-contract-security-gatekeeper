// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/// @title Two-phase commit-reveal bounty submission immune to front-running.
contract CommitRevealBounty {
    uint256 private _locked = 1;
    address public immutable sponsor;
    uint256 public immutable revealDeadlineBlock;
    uint256 public totalPool;
    bool public claimed;

    mapping(address => bytes32) public commitments;
    mapping(address => uint256) public commitBlocks;
    mapping(address => uint256) public claimableRewards;

    event Committed(address indexed solver, bytes32 commitHash, uint256 blockNum);
    event RewardAllocated(address indexed solver, uint256 amount);
    event RewardClaimed(address indexed solver, uint256 amount);

    error Reentrant();
    error OnlySponsor();
    error ZeroAmount();
    error InvalidReveal();
    error TooEarly();
    error PastDeadline();
    error TransferFailed();

    modifier nonReentrant() {
        if (_locked == 2) revert Reentrant();
        _locked = 2;
        _;
        _locked = 1;
    }

    constructor(uint256 revealWindowBlocks) payable {
        sponsor = msg.sender;
        revealDeadlineBlock = block.number + revealWindowBlocks;
        totalPool = msg.value;
    }

    function fundBounty() external payable {
        if (msg.sender != sponsor) revert OnlySponsor();
        if (msg.value == 0) revert ZeroAmount();
        totalPool += msg.value;
    }

    function submitCommitment(bytes32 commitHash) external {
        if (block.number >= revealDeadlineBlock) revert PastDeadline();
        commitments[msg.sender] = commitHash;
        commitBlocks[msg.sender] = block.number;
        emit Committed(msg.sender, commitHash, block.number);
    }

    function revealAndAward(bytes32 secretSolution, bytes32 salt, uint256 reward) external nonReentrant {
        if (block.number <= commitBlocks[msg.sender]) revert TooEarly();
        if (block.number > revealDeadlineBlock) revert PastDeadline();
        bytes32 expected = keccak256(abi.encodePacked(msg.sender, secretSolution, salt));
        if (commitments[msg.sender] == bytes32(0) || commitments[msg.sender] != expected) {
            revert InvalidReveal();
        }
        if (claimed || reward > totalPool || reward == 0) revert ZeroAmount();
        claimed = true;
        commitments[msg.sender] = bytes32(0);
        totalPool -= reward;
        claimableRewards[msg.sender] += reward;
        emit RewardAllocated(msg.sender, reward);
    }

    function withdrawReward() external nonReentrant {
        uint256 amt = claimableRewards[msg.sender];
        if (amt == 0) revert ZeroAmount();
        claimableRewards[msg.sender] = 0;
        emit RewardClaimed(msg.sender, amt);
        (bool ok, ) = payable(msg.sender).call{value: amt}("");
        if (!ok) revert TransferFailed();
    }

    function reclaimUnused() external nonReentrant {
        if (msg.sender != sponsor) revert OnlySponsor();
        if (block.number <= revealDeadlineBlock) revert TooEarly();
        uint256 rem = totalPool;
        if (rem == 0) revert ZeroAmount();
        totalPool = 0;
        (bool ok, ) = payable(sponsor).call{value: rem}("");
        if (!ok) revert TransferFailed();
    }
}
