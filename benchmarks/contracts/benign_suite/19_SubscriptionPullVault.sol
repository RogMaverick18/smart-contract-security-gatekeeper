// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/// @title Block-epoch streaming subscription vault with subscriber cancellation & pull refund.
contract SubscriptionPullVault {
    uint256 private _locked = 1;
    address public immutable serviceProvider;
    uint256 public immutable pricePerEpochWei;
    uint256 public immutable epochBlocks;

    struct Sub {
        uint256 startBlock;
        uint256 prepaidAmount;
        uint256 claimedByProvider;
        bool cancelled;
    }

    mapping(address => Sub) public subscriptions;
    mapping(address => uint256) public pendingRefunds;

    event Subscribed(address indexed user, uint256 amount);
    event Cancelled(address indexed user, uint256 refundAmount);
    event ProviderClaimed(address indexed user, uint256 amount);
    event RefundWithdrawn(address indexed user, uint256 amount);

    error Reentrant();
    error OnlyProvider();
    error InvalidAmount();
    error TransferFailed();

    modifier nonReentrant() {
        if (_locked == 2) revert Reentrant();
        _locked = 2;
        _;
        _locked = 1;
    }

    constructor(uint256 _pricePerEpochWei, uint256 _epochBlocks) {
        serviceProvider = msg.sender;
        pricePerEpochWei = _pricePerEpochWei;
        epochBlocks = _epochBlocks;
    }

    function subscribe() external payable {
        if (msg.value < pricePerEpochWei) revert InvalidAmount();
        Sub storage s = subscriptions[msg.sender];
        if (s.prepaidAmount > 0 && !s.cancelled) revert InvalidAmount();
        subscriptions[msg.sender] = Sub({
            startBlock: block.number,
            prepaidAmount: msg.value,
            claimedByProvider: 0,
            cancelled: false
        });
        emit Subscribed(msg.sender, msg.value);
    }

    function _earned(Sub storage s) internal view returns (uint256) {
        if (s.prepaidAmount < 1 || epochBlocks < 1) return 0;
        uint256 elapsedBlocks = block.number - s.startBlock;
        uint256 earned = (elapsedBlocks * pricePerEpochWei) / epochBlocks;
        return earned > s.prepaidAmount ? s.prepaidAmount : earned;
    }

    function cancelSubscription() external nonReentrant {
        Sub storage s = subscriptions[msg.sender];
        if (s.cancelled || s.prepaidAmount < 1) revert InvalidAmount();
        s.cancelled = true;
        uint256 used = _earned(s);
        uint256 refund = s.prepaidAmount > used ? (s.prepaidAmount - used) : 0;
        s.prepaidAmount = used;
        pendingRefunds[msg.sender] += refund;
        emit Cancelled(msg.sender, refund);
    }

    function claimEarned(address subscriber) external nonReentrant {
        if (msg.sender != serviceProvider) revert OnlyProvider();
        Sub storage s = subscriptions[subscriber];
        uint256 target = s.cancelled ? s.prepaidAmount : _earned(s);
        if (target <= s.claimedByProvider) revert InvalidAmount();
        uint256 due = target - s.claimedByProvider;
        s.claimedByProvider += due;
        emit ProviderClaimed(subscriber, due);
        (bool ok, ) = payable(serviceProvider).call{value: due}("");
        if (!ok) revert TransferFailed();
    }

    function withdrawRefund() external nonReentrant {
        uint256 amt = pendingRefunds[msg.sender];
        if (amt < 1) revert InvalidAmount();
        pendingRefunds[msg.sender] = 0;
        emit RefundWithdrawn(msg.sender, amt);
        (bool ok, ) = payable(msg.sender).call{value: amt}("");
        if (!ok) revert TransferFailed();
    }
}
