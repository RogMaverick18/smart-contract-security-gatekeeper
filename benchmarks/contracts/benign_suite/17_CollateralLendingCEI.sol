// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/// @title Over-collateralized lending vault enforcing 150% LTV and CEI withdrawals.
contract CollateralLendingCEI {
    uint256 private _locked = 1;
    uint256 public constant MIN_COLLATERAL_RATIO_PCT = 150;

    mapping(address => uint256) public collateralEth;
    mapping(address => uint256) public debtUnits;
    uint256 public unitPriceWei;
    address public immutable riskAdmin;

    event CollateralDeposited(address indexed user, uint256 weiAmt);
    event DebtBorrowed(address indexed user, uint256 units);
    event DebtRepaid(address indexed user, uint256 units);
    event CollateralWithdrawn(address indexed user, uint256 weiAmt);

    error Reentrant();
    error Unauthorized();
    error UnhealthyPosition();
    error ZeroAmount();
    error TransferFailed();

    modifier nonReentrant() {
        if (_locked == 2) revert Reentrant();
        _locked = 2;
        _;
        _locked = 1;
    }

    constructor(uint256 _initialUnitPriceWei) {
        riskAdmin = msg.sender;
        unitPriceWei = _initialUnitPriceWei;
    }

    function setUnitPrice(uint256 newPriceWei) external {
        if (msg.sender != riskAdmin) revert Unauthorized();
        if (newPriceWei == 0) revert ZeroAmount();
        unitPriceWei = newPriceWei;
    }

    function depositCollateral() external payable {
        if (msg.value == 0) revert ZeroAmount();
        collateralEth[msg.sender] += msg.value;
        emit CollateralDeposited(msg.sender, msg.value);
    }

    function borrow(uint256 units) external nonReentrant {
        if (units == 0) revert ZeroAmount();
        debtUnits[msg.sender] += units;
        if (!_isHealthy(msg.sender)) revert UnhealthyPosition();
        emit DebtBorrowed(msg.sender, units);
    }

    function repay(uint256 units) external nonReentrant {
        uint256 cur = debtUnits[msg.sender];
        if (units == 0 || units > cur) revert ZeroAmount();
        debtUnits[msg.sender] = cur - units;
        emit DebtRepaid(msg.sender, units);
    }

    function withdrawCollateral(uint256 weiAmt) external nonReentrant {
        uint256 col = collateralEth[msg.sender];
        if (weiAmt == 0 || weiAmt > col) revert ZeroAmount();
        collateralEth[msg.sender] = col - weiAmt;
        if (!_isHealthy(msg.sender)) revert UnhealthyPosition();
        emit CollateralWithdrawn(msg.sender, weiAmt);
        (bool ok, ) = payable(msg.sender).call{value: weiAmt}("");
        if (!ok) revert TransferFailed();
    }

    function _isHealthy(address user) internal view returns (bool) {
        uint256 d = debtUnits[user];
        if (d == 0) return true;
        uint256 requiredEth = (d * unitPriceWei * MIN_COLLATERAL_RATIO_PCT) / 100;
        return collateralEth[user] >= requiredEth;
    }
}
