// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/// @title Block-snapshot token-weighted Voting Governor + Timelock queue.
contract VotingGovernorTimelock {
    uint256 public immutable quorumVotes;
    uint256 public immutable votingPeriodBlocks;
    uint256 public immutable timelockDelayBlocks;
    uint256 public protocolParameter;

    struct GovProposal {
        uint256 targetParam;
        uint256 startBlock;
        uint256 endBlock;
        uint256 etaBlock;
        uint256 forVotes;
        uint256 againstVotes;
        bool queued;
        bool executed;
    }

    uint256 public proposalCount;
    mapping(address => uint256) public votingPower;
    mapping(uint256 => GovProposal) public proposals;
    mapping(uint256 => mapping(address => bool)) public hasVoted;

    event ProposalCreated(uint256 indexed id, uint256 targetParam, uint256 endBlock);
    event VoteCast(uint256 indexed id, address indexed voter, bool support, uint256 weight);
    event ProposalQueued(uint256 indexed id, uint256 etaBlock);
    event ProposalExecuted(uint256 indexed id, uint256 newParam);

    error NoVotingPower();
    error InvalidPhase();
    error AlreadyVoted();
    error QuorumFailed();

    constructor(uint256 _quorumVotes, uint256 _votingBlocks, uint256 _delayBlocks) {
        quorumVotes = _quorumVotes;
        votingPeriodBlocks = _votingBlocks;
        timelockDelayBlocks = _delayBlocks;
        votingPower[msg.sender] = _quorumVotes;
    }

    function registerVoter(address voter, uint256 weight) external {
        if (votingPower[msg.sender] == 0) revert NoVotingPower();
        if (votingPower[voter] != 0) revert InvalidPhase();
        votingPower[voter] = weight;
    }

    function propose(uint256 newParam) external returns (uint256 id) {
        if (votingPower[msg.sender] == 0) revert NoVotingPower();
        id = proposalCount++;
        proposals[id] = GovProposal({
            targetParam: newParam,
            startBlock: block.number,
            endBlock: block.number + votingPeriodBlocks,
            etaBlock: 0,
            forVotes: 0,
            againstVotes: 0,
            queued: false,
            executed: false
        });
        emit ProposalCreated(id, newParam, proposals[id].endBlock);
    }

    function castVote(uint256 id, bool support) external {
        uint256 weight = votingPower[msg.sender];
        if (weight == 0) revert NoVotingPower();
        GovProposal storage p = proposals[id];
        if (block.number < p.startBlock || block.number > p.endBlock) revert InvalidPhase();
        if (hasVoted[id][msg.sender]) revert AlreadyVoted();
        hasVoted[id][msg.sender] = true;
        if (support) {
            p.forVotes += weight;
        } else {
            p.againstVotes += weight;
        }
        emit VoteCast(id, msg.sender, support, weight);
    }

    function queue(uint256 id) external {
        GovProposal storage p = proposals[id];
        if (block.number <= p.endBlock || p.queued) revert InvalidPhase();
        if (p.forVotes <= p.againstVotes || p.forVotes < quorumVotes) revert QuorumFailed();
        p.queued = true;
        p.etaBlock = block.number + timelockDelayBlocks;
        emit ProposalQueued(id, p.etaBlock);
    }

    function execute(uint256 id) external {
        GovProposal storage p = proposals[id];
        if (!p.queued || p.executed || block.number < p.etaBlock) revert InvalidPhase();
        p.executed = true;
        protocolParameter = p.targetParam;
        emit ProposalExecuted(id, p.targetParam);
    }
}
