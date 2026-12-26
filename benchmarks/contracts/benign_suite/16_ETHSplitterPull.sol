// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/// @title Loop-free 3-way ETH revenue splitter using independent pull claims.
contract ETHSplitterPull {
    uint256 private _locked = 1;
    address public immutable payeeA;
    address public immutable payeeB;
    address public immutable payeeC;
    uint256 public immutable bpsA;
    uint256 public immutable bpsB;
    uint256 public immutable bpsC;

    uint256 public totalReceived;
    uint256 public totalReleased;
    mapping(address => uint256) public releasedTo;

    event PaymentReceived(address indexed from, uint256 amount);
    event ShareReleased(address indexed payee, uint256 amount);

    error Reentrant();
    error InvalidShares();
    error NothingDue();
    error TransferFailed();

    modifier nonReentrant() {
        if (_locked == 2) revert Reentrant();
        _locked = 2;
        _;
        _locked = 1;
    }

    constructor(address _a, address _b, address _c, uint256 _bpsA, uint256 _bpsB, uint256 _bpsC) {
        if (_a == address(0) || _b == address(0) || _c == address(0)) revert InvalidShares();
        if (_a == _b || _a == _c || _b == _c) revert InvalidShares();
        if (_bpsA + _bpsB + _bpsC != 10000) revert InvalidShares();
        payeeA = _a;
        payeeB = _b;
        payeeC = _c;
        bpsA = _bpsA;
        bpsB = _bpsB;
        bpsC = _bpsC;
    }

    function depositRevenue() external payable {
        if (msg.value == 0) revert NothingDue();
        totalReceived += msg.value;
        emit PaymentReceived(msg.sender, msg.value);
    }

    function releasableOf(address account) public view returns (uint256) {
        uint256 bps = 0;
        if (account == payeeA) bps = bpsA;
        else if (account == payeeB) bps = bpsB;
        else if (account == payeeC) bps = bpsC;
        if (bps == 0) return 0;
        uint256 entitled = (totalReceived * bps) / 10000;
        return entitled > releasedTo[account] ? (entitled - releasedTo[account]) : 0;
    }

    function releaseShare() external nonReentrant {
        uint256 due = releasableOf(msg.sender);
        if (due == 0) revert NothingDue();
        releasedTo[msg.sender] += due;
        totalReleased += due;
        emit ShareReleased(msg.sender, due);
        (bool ok, ) = payable(msg.sender).call{value: due}("");
        if (!ok) revert TransferFailed();
    }
}
