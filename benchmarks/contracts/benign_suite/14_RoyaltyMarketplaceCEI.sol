// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/// @title Pull-settlement royalty marketplace strictly adhering to CEI and nonReentrant.
contract RoyaltyMarketplaceCEI {
    uint256 private _locked = 1;
    uint256 public constant MAX_ROYALTY_BPS = 1000;

    struct Listing {
        address seller;
        address creator;
        uint256 royaltyBps;
        uint256 price;
        bool active;
    }

    uint256 public nextListingId;
    mapping(uint256 => Listing) public listings;
    mapping(address => uint256) public pendingProceeds;

    event Listed(uint256 indexed id, address indexed seller, uint256 price, uint256 royaltyBps);
    event Purchased(uint256 indexed id, address indexed buyer, uint256 price);
    event ProceedsWithdrawn(address indexed account, uint256 amount);

    error Reentrant();
    error InvalidListing();
    error WrongPayment();
    error NothingPending();
    error TransferFailed();

    modifier nonReentrant() {
        if (_locked == 2) revert Reentrant();
        _locked = 2;
        _;
        _locked = 1;
    }

    function createListing(address creator, uint256 royaltyBps, uint256 price) external returns (uint256 id) {
        if (creator == address(0) || royaltyBps > MAX_ROYALTY_BPS || price == 0) revert InvalidListing();
        id = nextListingId++;
        listings[id] = Listing({
            seller: msg.sender,
            creator: creator,
            royaltyBps: royaltyBps,
            price: price,
            active: true
        });
        emit Listed(id, msg.sender, price, royaltyBps);
    }

    function purchase(uint256 id) external payable nonReentrant {
        Listing storage lst = listings[id];
        if (!lst.active) revert InvalidListing();
        if (msg.value != lst.price) revert WrongPayment();

        lst.active = false;
        uint256 royalty = (msg.value * lst.royaltyBps) / 10000;
        uint256 sellerProceeds = msg.value - royalty;
        pendingProceeds[lst.creator] += royalty;
        pendingProceeds[lst.seller] += sellerProceeds;
        emit Purchased(id, msg.sender, msg.value);
    }

    function withdrawProceeds() external nonReentrant {
        uint256 amt = pendingProceeds[msg.sender];
        if (amt == 0) revert NothingPending();
        pendingProceeds[msg.sender] = 0;
        emit ProceedsWithdrawn(msg.sender, amt);
        (bool ok, ) = payable(msg.sender).call{value: amt}("");
        if (!ok) revert TransferFailed();
    }
}
