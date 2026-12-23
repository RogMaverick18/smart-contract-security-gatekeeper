// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

// ============================================================================
// CAL-CSNet Full Gatekeeper & Demo Bundle (100% ABI Parity with Standalone Contracts)
// ============================================================================

// ============================================================================
// CONTRACT 1: ON-CHAIN VULNERABILITY REGISTRY (3-SLOT PACKED + REVOCATION)
// ============================================================================
/**
 * @title VulnerabilityRegistry
 * @notice On-Chain Decentralized Security Oracle & Immutable Audit Attestation Registry for CAL-CSNet.
 * @dev AuditReport is tightly packed into exactly 3 EVM storage slots (96 bytes):
 *      - Slot 0 (32 bytes): targetContract (20B) + isSafe (1B) + vulnerabilityBitmask (1B) + riskScore (2B) + packedProbs (8B)
 *      - Slot 1 (32 bytes): auditReportHash (32B)
 *      - Slot 2 (31 bytes): auditorOracle (20B) + timestamp (8B) + reliabilityMask (1B) + hasDelegateCall (1B) + revoked (1B)
 *      Packing `hasDelegateCall` and `revoked` into Slot 2's trailing free bytes incurs zero extra storage slots.
 *      Once recorded (`timestamp == 0` guard), historical audit data is immutable; `revokeAudit` flips only `revoked = true`.
 */
contract VulnerabilityRegistry {

    struct AuditReport {
        // Slot 0 (32 bytes)
        address targetContract;
        bool isSafe;
        uint8 vulnerabilityBitmask;    // 8-bit DASP vulnerability mask
        uint16 riskScore;              // Composite calibrated risk score [0, 1000]
        uint64 packedProbs;            // 8 x uint8 quantized probs round(p_c * 255), class c in bits [8*c .. 8*c+7]
        // Slot 1 (32 bytes)
        bytes32 auditReportHash;       // SHA-256 / IPFS CID hash of full audit payload
        // Slot 2 (31 bytes; 1 byte unused)
        address auditorOracle;         // Authorized oracle or Guardian submitting the attestation
        uint64 timestamp;              // Block timestamp when audit was recorded (0 = unrecorded)
        uint8 reliabilityMask;         // 8-bit mask indicating calibrated/reliable class predictions
        bool hasDelegateCall;          // True if DELEGATECALL (0xF4) appeared in creation or runtime bytecode
        bool revoked;                  // True if post-deployment revocation was triggered
    }

    address public owner;
    mapping(address => bool) public authorizedOracles;
    mapping(address => AuditReport) public auditReports;
    uint256 public totalAuditedContracts;

    // Bitmask enumeration for DASP Top-10 vulnerabilities
    uint8 public constant VULN_REENTRANCY              = 1 << 0; // 00000001 (DASP-01)
    uint8 public constant VULN_ACCESS_CONTROL          = 1 << 1; // 00000010 (DASP-02)
    uint8 public constant VULN_ARITHMETIC              = 1 << 2; // 00000100 (DASP-03)
    uint8 public constant VULN_UNCHECKED_CALLS         = 1 << 3; // 00001000 (DASP-04)
    uint8 public constant VULN_DENIAL_OF_SERVICE       = 1 << 4; // 00010000 (DASP-05)
    uint8 public constant VULN_BAD_RANDOMNESS          = 1 << 5; // 00100000 (DASP-06)
    uint8 public constant VULN_FRONT_RUNNING           = 1 << 6; // 01000000 (DASP-07)
    uint8 public constant VULN_TIME_MANIPULATION       = 1 << 7; // 10000000 (DASP-08)

    event AuditRecorded(
        address indexed targetContract,
        bool indexed isSafe,
        uint16 riskScore,
        uint8 vulnerabilityBitmask,
        uint64 packedProbs,
        uint8 reliabilityMask,
        bool hasDelegateCall,
        bytes32 auditReportHash,
        address oracle
    );

    event AuditRevoked(
        address indexed targetContract,
        bytes32 indexed reasonHash,
        address indexed revoker,
        uint64 revokedAt
    );

    event OracleAuthorizationChanged(address indexed oracle, bool authorized);

    modifier onlyOwner() {
        require(msg.sender == owner, "Only owner permitted");
        _;
    }

    modifier onlyOracle() {
        require(authorizedOracles[msg.sender], "Caller is not an authorized security oracle");
        _;
    }

    constructor() {
        owner = msg.sender;
        authorizedOracles[msg.sender] = true;
        emit OracleAuthorizationChanged(msg.sender, true);
    }

    function setOracleAuthorization(address oracle, bool authorized) external onlyOwner {
        require(oracle != address(0), "Invalid oracle address");
        authorizedOracles[oracle] = authorized;
        emit OracleAuthorizationChanged(oracle, authorized);
    }

    /**
     * @notice Records an immutable AI-generated CAL-CSNet security audit on-chain.
     */
    function recordAudit(
        address target,
        bool isSafe,
        uint16 riskScore,
        uint8 bitmask,
        uint64 packedProbs,
        uint8 reliabilityMask,
        bool hasDelegateCall,
        bytes32 reportHash
    ) external onlyOracle {
        require(target != address(0), "Invalid target address");
        require(auditReports[target].timestamp == 0, "Audit immutable: already recorded");

        auditReports[target] = AuditReport({
            targetContract: target,
            isSafe: isSafe,
            vulnerabilityBitmask: bitmask,
            riskScore: riskScore,
            packedProbs: packedProbs,
            auditReportHash: reportHash,
            auditorOracle: msg.sender,
            timestamp: uint64(block.timestamp),
            reliabilityMask: reliabilityMask,
            hasDelegateCall: hasDelegateCall,
            revoked: false
        });

        totalAuditedContracts++;
        emit AuditRecorded(
            target,
            isSafe,
            riskScore,
            bitmask,
            packedProbs,
            reliabilityMask,
            hasDelegateCall,
            reportHash,
            msg.sender
        );
    }

    /**
     * @notice Revokes safety status of a previously audited contract without altering historical audit fields.
     * @dev Gated to authorized oracles (including Guardian multi-oracle quorum revocation).
     */
    function revokeAudit(address target, bytes32 reasonHash) external onlyOracle {
        AuditReport storage report = auditReports[target];
        require(report.timestamp != 0, "Audit not found");
        require(!report.revoked, "Audit already revoked");

        report.revoked = true;
        emit AuditRevoked(target, reasonHash, msg.sender, uint64(block.timestamp));
    }

    /**
     * @notice Read-only query for external smart contracts (returns false if unrecorded, unsafe, or revoked).
     */
    function isContractSafe(address target) external view returns (bool safe) {
        AuditReport storage report = auditReports[target];
        if (report.timestamp == 0 || report.revoked) return false;
        return report.isSafe;
    }

    /**
     * @notice Checks whether a contract is verified safe, unrevoked, AND within a caller-specified risk budget.
     */
    function isContractSafeWithMaxRisk(address target, uint16 maxRisk) external view returns (bool) {
        AuditReport storage report = auditReports[target];
        if (report.timestamp == 0 || report.revoked || !report.isSafe) return false;
        return report.riskScore <= maxRisk;
    }

    /**
     * @notice Returns whether DELEGATECALL (0xF4) was observed in creation or runtime bytecode.
     */
    function hasContractDelegateCall(address target) external view returns (bool) {
        return auditReports[target].hasDelegateCall;
    }

    /**
     * @notice Returns whether an audit record has been revoked post-deployment.
     */
    function isAuditRevoked(address target) external view returns (bool) {
        return auditReports[target].revoked;
    }

    /**
     * @notice Unpacks the 8 quantized DASP class probabilities [0..255] from Slot 0 `packedProbs`.
     */
    function getCalibratedProbs(address target) external view returns (uint8[8] memory probs) {
        uint64 packed = auditReports[target].packedProbs;
        for (uint256 i = 0; i < 8; i++) {
            probs[i] = uint8((packed >> (i * 8)) & 0xFF);
        }
    }

    /**
     * @notice Checks if a target contract has a specific vulnerability type.
     */
    function hasVulnerability(address target, uint8 vulnMask) external view returns (bool) {
        AuditReport storage report = auditReports[target];
        return (report.vulnerabilityBitmask & vulnMask) != 0;
    }
}


// ============================================================================
// CONTRACT 2: SECURE DEPLOYER GUARDIAN (YUL + POST-CREATE + t-OF-n QUORUM)
// ============================================================================
/**
 * @title SecureDeployerGuardian
 * @notice EIP-712 Multi-Oracle Quorum Enforced On-Chain Guardian & Payable Factory for CAL-CSNet.
 * @dev Features:
 *      - t-of-n sorted ascending ECDSA multi-oracle quorum (`quorumThreshold`, strict EIP-2 low-s & v in {27, 28})
 *      - Dynamic EIP-712 domain bound to `block.chainid` and `address(this)`, plus `msg.sender`, `nonce`, `deadline`, `initCodeHash`
 *      - Single-copy `initCode` memory pipeline + Yul calldata opcode scan on `creationCode`
 *      - Post-`CREATE` Yul `extcodesize`/`extcodecopy` runtime bytecode scan (blocks XOR-obfuscated constructors with atomic revert)
 *      - Post-deployment `revokeAuditWithQuorum(...)` forwarding quorum-signed revocations to `VulnerabilityRegistry`
 *      - `payable` deployment via `create(callvalue(), ...)` and gas-efficient Solidity Custom Errors.
 */
contract SecureDeployerGuardian {

    VulnerabilityRegistry public immutable registry;
    address public owner;
    uint256 public quorumThreshold;

    mapping(address => uint256) public nonces;

    bytes32 public constant DOMAIN_TYPEHASH = keccak256(
        "EIP712Domain(string name,string version,uint256 chainId,address verifyingContract)"
    );
    bytes32 public constant NAME_HASH = keccak256("CAL-CSNet SecureDeployerGuardian");
    bytes32 public constant VERSION_HASH = keccak256("1");
    bytes32 public constant AUDIT_ATTESTATION_TYPEHASH = keccak256(
        "AuditAttestation(address deployer,bytes32 initCodeHash,bytes32 auditHash,bool isSafe,uint8 vulnerabilityBitmask,uint16 riskScore,uint64 packedProbs,uint8 reliabilityMask,bool allowDelegateCall,bool scanOpcodes,uint256 nonce,uint256 deadline)"
    );
    bytes32 public constant REVOKE_ATTESTATION_TYPEHASH = keccak256(
        "RevokeAttestation(address target,bytes32 reasonHash,uint256 nonce,uint256 deadline)"
    );

    uint256 private constant SECP256K1_N_DIV_2 =
        0x7FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF5D576E7357A4501DDFE92F46681B20A0;

    error EmptyCreationCode();
    error AttestationExpired(uint256 deadline, uint256 currentTimestamp);
    error InvalidQuorumThreshold();
    error SignatureLengthMismatch();
    error InsufficientQuorum(uint256 provided, uint256 required);
    error DuplicateOrUnsortedSigner(address signer, address previousSigner);
    error InvalidSignatureV(uint8 v);
    error MalleableSignatureS();
    error InvalidOracleSignature(address recoveredSigner);
    error DeploymentBlocked(bytes32 auditHash, uint8 vulnerabilityBitmask, uint8 reasonCode);
    error ForbiddenSelfDestruct();
    error ForbiddenDelegateCall();
    error CreateFailed();

    event ContractSafelyDeployed(
        address indexed newContract,
        bytes32 indexed auditHash,
        address indexed deployer,
        uint16 riskScore
    );

    event QuorumThresholdUpdated(uint256 previousThreshold, uint256 newThreshold);

    modifier onlyOwner() {
        require(msg.sender == owner, "Only owner can call");
        _;
    }

    constructor(address _registryAddress, uint256 _quorumThreshold) {
        require(_registryAddress != address(0), "Invalid registry address");
        if (_quorumThreshold == 0) revert InvalidQuorumThreshold();
        registry = VulnerabilityRegistry(_registryAddress);
        owner = msg.sender;
        quorumThreshold = _quorumThreshold;
        emit QuorumThresholdUpdated(0, _quorumThreshold);
    }

    function setQuorumThreshold(uint256 newThreshold) external onlyOwner {
        if (newThreshold == 0) revert InvalidQuorumThreshold();
        uint256 oldThreshold = quorumThreshold;
        quorumThreshold = newThreshold;
        emit QuorumThresholdUpdated(oldThreshold, newThreshold);
    }

    function domainSeparator() public view returns (bytes32) {
        return keccak256(
            abi.encode(
                DOMAIN_TYPEHASH,
                NAME_HASH,
                VERSION_HASH,
                block.chainid,
                address(this)
            )
        );
    }

    function computeAttestationDigest(
        address deployer,
        bytes32 initCodeHash,
        bytes32 auditHash,
        bool isSafe,
        uint8 vulnerabilityBitmask,
        uint16 riskScore,
        uint64 packedProbs,
        uint8 reliabilityMask,
        bool allowDelegateCall,
        bool scanOpcodes,
        uint256 nonce,
        uint256 deadline
    ) public view returns (bytes32) {
        bytes32 structHash = keccak256(
            bytes.concat(
                abi.encode(
                    AUDIT_ATTESTATION_TYPEHASH,
                    deployer,
                    initCodeHash,
                    auditHash,
                    isSafe,
                    vulnerabilityBitmask,
                    riskScore
                ),
                abi.encode(
                    packedProbs,
                    reliabilityMask,
                    allowDelegateCall,
                    scanOpcodes,
                    nonce,
                    deadline
                )
            )
        );
        return keccak256(abi.encodePacked("\x19\x01", domainSeparator(), structHash));
    }

    function computeRevokeDigest(
        address target,
        bytes32 reasonHash,
        uint256 nonce,
        uint256 deadline
    ) public view returns (bytes32) {
        bytes32 structHash = keccak256(
            abi.encode(
                REVOKE_ATTESTATION_TYPEHASH,
                target,
                reasonHash,
                nonce,
                deadline
            )
        );
        return keccak256(abi.encodePacked("\x19\x01", domainSeparator(), structHash));
    }

    /**
     * @notice Yul assembly opcode scanner directly over `calldata` (zero memory allocation).
     * @dev Scans 32-byte calldata words in registers, skipping valid trailing CBOR metadata
     *      (`0 < cborLen <= 128`, `len >= cborLen + 2`, CBOR map header in `0xa1..0xa5`)
     *      and `PUSH1..PUSH32` (`0x60..0x7F`) immediates.
     *      Post-Cancun EIP-6780 note: EIP-6780 restricts `SELFDESTRUCT` outside the creation
     *      transaction to ETH forwarding without code deletion, while creation-time and legacy
     *      EVM chains retain full self-destruction; hence `0xFF` remains unconditionally blocked.
     */
    function _scanBytecodeCalldataYul(bytes calldata bytecode)
        internal
        pure
        returns (bool hasDelegateCall, bool hasSelfDestruct)
    {
        assembly ("memory-safe") {
            let offset := bytecode.offset
            let len := bytecode.length
            if gt(len, 0) {
                let scanLen := len
                if iszero(lt(len, 2)) {
                    let b0 := byte(0, calldataload(add(offset, sub(len, 2))))
                    let b1 := byte(0, calldataload(add(offset, sub(len, 1))))
                    let cborLen := or(shl(8, b0), b1)
                    if and(gt(cborLen, 0), iszero(gt(cborLen, 128))) {
                        let needed := add(cborLen, 2)
                        if iszero(lt(len, needed)) {
                            let hdrPos := sub(len, needed)
                            let cborHdr := byte(0, calldataload(add(offset, hdrPos)))
                            if and(iszero(lt(cborHdr, 0xa1)), iszero(gt(cborHdr, 0xa5))) {
                                scanLen := hdrPos
                            }
                        }
                    }
                }

                let i := 0
                for { } lt(i, scanLen) { } {
                    let word := calldataload(add(offset, i))
                    let j := 0
                    for { } and(lt(j, 32), lt(add(i, j), scanLen)) { } {
                        let op := byte(j, word)
                        if and(iszero(lt(op, 0x60)), iszero(gt(op, 0x7F))) {
                            let pushBytes := add(sub(op, 0x60), 1)
                            j := add(j, add(pushBytes, 1))
                            continue
                        }
                        if eq(op, 0xF4) {
                            hasDelegateCall := 1
                        }
                        if eq(op, 0xFF) {
                            hasSelfDestruct := 1
                        }
                        j := add(j, 1)
                    }
                    i := add(i, j)
                }
            }
        }
    }

    /**
     * @notice Yul assembly post-`CREATE` runtime bytecode scanner via `extcodesize`/`extcodecopy`.
     * @dev Catches metamorphic or XOR-obfuscated constructors that synthesize `0xF4`/`0xFF` at runtime.
     */
    function _scanRuntimeBytecodeYul(address target)
        internal
        view
        returns (bool hasDelegateCall, bool hasSelfDestruct)
    {
        assembly ("memory-safe") {
            let len := extcodesize(target)
            if gt(len, 0) {
                let ptr := mload(0x40)
                mstore(0x40, add(ptr, and(add(len, 31), not(31))))
                extcodecopy(target, ptr, 0, len)

                let scanLen := len
                if iszero(lt(len, 2)) {
                    let b0 := byte(0, mload(add(ptr, sub(len, 2))))
                    let b1 := byte(0, mload(add(ptr, sub(len, 1))))
                    let cborLen := or(shl(8, b0), b1)
                    if and(gt(cborLen, 0), iszero(gt(cborLen, 128))) {
                        let needed := add(cborLen, 2)
                        if iszero(lt(len, needed)) {
                            let hdrPos := sub(len, needed)
                            let cborHdr := byte(0, mload(add(ptr, hdrPos)))
                            if and(iszero(lt(cborHdr, 0xa1)), iszero(gt(cborHdr, 0xa5))) {
                                scanLen := hdrPos
                            }
                        }
                    }
                }

                let i := 0
                for { } lt(i, scanLen) { } {
                    let word := mload(add(ptr, i))
                    let j := 0
                    for { } and(lt(j, 32), lt(add(i, j), scanLen)) { } {
                        let op := byte(j, word)
                        if and(iszero(lt(op, 0x60)), iszero(gt(op, 0x7F))) {
                            let pushBytes := add(sub(op, 0x60), 1)
                            j := add(j, add(pushBytes, 1))
                            continue
                        }
                        if eq(op, 0xF4) {
                            hasDelegateCall := 1
                        }
                        if eq(op, 0xFF) {
                            hasSelfDestruct := 1
                        }
                        j := add(j, 1)
                    }
                    i := add(i, j)
                }
            }
        }
    }

    /**
     * @notice Public pure opcode scanner backed by Yul calldata inspection.
     */
    function scanDangerousOpcodes(bytes calldata bytecode)
        public
        pure
        returns (bool hasDelegateCall, bool hasSelfDestruct)
    {
        return _scanBytecodeCalldataYul(bytecode);
    }

    function _verifySingleOracleSig(
        bytes32 digest,
        uint8 v,
        bytes32 r,
        bytes32 s,
        address lastSigner
    ) internal view returns (address signer) {
        if (v != 27 && v != 28) revert InvalidSignatureV(v);
        if (uint256(s) > SECP256K1_N_DIV_2) revert MalleableSignatureS();
        signer = ecrecover(digest, v, r, s);
        if (signer == address(0) || !registry.authorizedOracles(signer)) {
            revert InvalidOracleSignature(signer);
        }
        if (signer <= lastSigner) {
            revert DuplicateOrUnsortedSigner(signer, lastSigner);
        }
    }

    function _verifyQuorumSignatures(
        bytes32 digest,
        uint8[] calldata vs,
        bytes32[] calldata rs,
        bytes32[] calldata ss
    ) internal view {
        uint256 sigCount = vs.length;
        if (sigCount != rs.length || sigCount != ss.length) revert SignatureLengthMismatch();
        uint256 reqQuorum = quorumThreshold;
        if (sigCount < reqQuorum) revert InsufficientQuorum(sigCount, reqQuorum);

        address lastSigner = address(0);
        for (uint256 i = 0; i < sigCount; i++) {
            lastSigner = _verifySingleOracleSig(digest, vs[i], rs[i], ss[i], lastSigner);
        }
    }

    function _verifyQuorumSignaturesMemory(
        bytes32 digest,
        uint8[] memory vs,
        bytes32[] memory rs,
        bytes32[] memory ss
    ) internal view {
        uint256 sigCount = vs.length;
        if (sigCount != rs.length || sigCount != ss.length) revert SignatureLengthMismatch();
        uint256 reqQuorum = quorumThreshold;
        if (sigCount < reqQuorum) revert InsufficientQuorum(sigCount, reqQuorum);

        address lastSigner = address(0);
        for (uint256 i = 0; i < sigCount; i++) {
            lastSigner = _verifySingleOracleSig(digest, vs[i], rs[i], ss[i], lastSigner);
        }
    }

    function _buildInitCodeSingleCopy(bytes calldata creationCode, bytes calldata constructorArgs)
        internal
        pure
        returns (uint256 initPtr, uint256 totalLen, bytes32 initCodeHash)
    {
        assembly ("memory-safe") {
            let cLen := creationCode.length
            let aLen := constructorArgs.length
            totalLen := add(cLen, aLen)
            initPtr := mload(0x40)
            mstore(0x40, add(initPtr, and(add(totalLen, 31), not(31))))
            calldatacopy(initPtr, creationCode.offset, cLen)
            calldatacopy(add(initPtr, cLen), constructorArgs.offset, aLen)
            initCodeHash := keccak256(initPtr, totalLen)
        }
    }

    function _packDeployFlags(
        bool isSafe,
        uint8 vulnerabilityBitmask,
        uint16 riskScore,
        uint64 packedProbs,
        uint8 reliabilityMask,
        bool allowDelegateCall,
        bool scanOpcodes
    ) internal pure returns (uint256 packed) {
        packed = uint256(vulnerabilityBitmask)
            | (isSafe ? (uint256(1) << 8) : 0)
            | (uint256(riskScore) << 16)
            | (uint256(packedProbs) << 32)
            | (uint256(reliabilityMask) << 96)
            | (allowDelegateCall ? (uint256(1) << 104) : 0)
            | (scanOpcodes ? (uint256(1) << 105) : 0);
    }

    function _computeAttestationDigestPacked(
        bytes32 initCodeHash,
        bytes32 auditHash,
        uint256 deadline,
        uint256 packedFlags,
        uint256 currentNonce
    ) internal view returns (bytes32) {
        bytes32 structHash;
        {
            bytes memory part1 = abi.encode(
                AUDIT_ATTESTATION_TYPEHASH,
                msg.sender,
                initCodeHash,
                auditHash,
                ((packedFlags >> 8) & 1) == 1,
                uint8(packedFlags & 0xff),
                uint16((packedFlags >> 16) & 0xffff)
            );
            bytes memory part2 = abi.encode(
                uint64((packedFlags >> 32) & 0xffffffffffffffff),
                uint8((packedFlags >> 96) & 0xff),
                ((packedFlags >> 104) & 1) == 1,
                ((packedFlags >> 105) & 1) == 1,
                currentNonce,
                deadline
            );
            structHash = keccak256(bytes.concat(part1, part2));
        }
        return keccak256(abi.encodePacked("\x19\x01", domainSeparator(), structHash));
    }

    function _executeCreateFromBuffer(uint256 initPtr, uint256 totalLen)
        internal
        returns (address deployedAddress)
    {
        assembly ("memory-safe") {
            deployedAddress := create(callvalue(), initPtr, totalLen)
        }
        if (deployedAddress == address(0)) revert CreateFailed();
    }

    function _verifyPackedAttestationAndConsumeNonce(
        bytes32 initCodeHash,
        bytes32 auditHash,
        uint256 deadline,
        uint256 packedFlags,
        uint8[] calldata vs,
        bytes32[] calldata rs,
        bytes32[] calldata ss
    ) internal {
        uint256 currentNonce = nonces[msg.sender];
        bytes32 digest = _computeAttestationDigestPacked(
            initCodeHash,
            auditHash,
            deadline,
            packedFlags,
            currentNonce
        );
        _verifyQuorumSignatures(digest, vs, rs, ss);
        nonces[msg.sender] = currentNonce + 1;
    }

    function _recordDeploymentAndEmit(
        address deployedAddress,
        bytes32 auditHash,
        uint256 packedFlags,
        bool hasDelegateCall
    ) internal {
        uint16 riskScore = uint16((packedFlags >> 16) & 0xffff);
        registry.recordAudit(
            deployedAddress,
            true,
            riskScore,
            uint8(packedFlags & 0xff),
            uint64((packedFlags >> 32) & 0xffffffffffffffff),
            uint8((packedFlags >> 96) & 0xff),
            hasDelegateCall,
            auditHash
        );
        emit ContractSafelyDeployed(deployedAddress, auditHash, msg.sender, riskScore);
    }

    /**
     * @notice Full CAL-CSNet Guardian deployment:
     *         1) Single-copy initCode buffer + keccak256
     *         2) EIP-712 t-of-n sorted oracle quorum + nonce consumption
     *         3) Policy verdict enforcement (`isSafe && bitmask == 0`)
     *         4) Yul calldata scan on `creationCode`
     *         5) Payable `CREATE`
     *         6) Post-`CREATE` Yul `extcodecopy` runtime scan (atomic revert on hidden 0xFF/0xF4)
     *         7) 3-slot `VulnerabilityRegistry.recordAudit`
     */
    function deployContractIfSafe(
        bytes calldata creationCode,
        bytes calldata constructorArgs,
        bytes32 auditHash,
        bool isSafe,
        uint8 vulnerabilityBitmask,
        uint16 riskScore,
        uint64 packedProbs,
        uint8 reliabilityMask,
        bool allowDelegateCall,
        uint256 deadline,
        uint8[] calldata vs,
        bytes32[] calldata rs,
        bytes32[] calldata ss
    ) external payable returns (address deployedAddress) {
        if (creationCode.length == 0) revert EmptyCreationCode();
        if (block.timestamp > deadline) revert AttestationExpired(deadline, block.timestamp);

        uint256 packedFlags = _packDeployFlags(
            isSafe,
            vulnerabilityBitmask,
            riskScore,
            packedProbs,
            reliabilityMask,
            allowDelegateCall,
            true
        );

        (uint256 initPtr, uint256 totalLen, bytes32 initCodeHash) = _buildInitCodeSingleCopy(
            creationCode,
            constructorArgs
        );

        _verifyPackedAttestationAndConsumeNonce(
            initCodeHash,
            auditHash,
            deadline,
            packedFlags,
            vs,
            rs,
            ss
        );

        if (!isSafe || vulnerabilityBitmask != 0) {
            revert DeploymentBlocked(auditHash, vulnerabilityBitmask, 1);
        }

        (bool cHasDC, bool cHasSD) = _scanBytecodeCalldataYul(creationCode);
        if (cHasSD) revert ForbiddenSelfDestruct();
        if (cHasDC && !allowDelegateCall) revert ForbiddenDelegateCall();

        deployedAddress = _executeCreateFromBuffer(initPtr, totalLen);

        (bool rHasDC, bool rHasSD) = _scanRuntimeBytecodeYul(deployedAddress);
        if (rHasSD) revert ForbiddenSelfDestruct();
        if (rHasDC && !allowDelegateCall) revert ForbiddenDelegateCall();

        _recordDeploymentAndEmit(deployedAddress, auditHash, packedFlags, (cHasDC || rHasDC));
        return deployedAddress;
    }

    /**
     * @notice Attestation-only deployment path (EIP-712 quorum + 3-slot Registry + payable CREATE,
     *         omitting on-chain bytecode opcode scanning) for controlled 4-way gas decomposition.
     */
    function deployWithAttestationOnly(
        bytes calldata creationCode,
        bytes calldata constructorArgs,
        bytes32 auditHash,
        bool isSafe,
        uint8 vulnerabilityBitmask,
        uint16 riskScore,
        uint64 packedProbs,
        uint8 reliabilityMask,
        bool allowDelegateCall,
        uint256 deadline,
        uint8[] memory vs,
        bytes32[] memory rs,
        bytes32[] memory ss
    ) external payable returns (address deployedAddress) {
        if (creationCode.length == 0) revert EmptyCreationCode();
        if (block.timestamp > deadline) revert AttestationExpired(deadline, block.timestamp);

        uint256 packedFlags = _packDeployFlags(
            isSafe,
            vulnerabilityBitmask,
            riskScore,
            packedProbs,
            reliabilityMask,
            allowDelegateCall,
            false
        );

        uint256 initPtr;
        uint256 totalLen;
        bytes32 initCodeHash;
        // Single-copy initCode assembly kept local to attestation-only path so Yul inlines
        // `_buildInitCodeSingleCopy` in `deployContractIfSafe` without spilling stack slots.
        assembly ("memory-safe") {
            let cLen := creationCode.length
            let aLen := constructorArgs.length
            totalLen := add(cLen, aLen)
            initPtr := mload(0x40)
            mstore(0x40, add(initPtr, and(add(totalLen, 31), not(31))))
            calldatacopy(initPtr, creationCode.offset, cLen)
            calldatacopy(add(initPtr, cLen), constructorArgs.offset, aLen)
            initCodeHash := keccak256(initPtr, totalLen)
        }

        {
            uint256 currentNonce = nonces[msg.sender];
            bytes32 digest = _computeAttestationDigestPacked(
                initCodeHash,
                auditHash,
                deadline,
                packedFlags,
                currentNonce
            );
            _verifyQuorumSignaturesMemory(digest, vs, rs, ss);
            nonces[msg.sender] = currentNonce + 1;
        }

        if (!isSafe || vulnerabilityBitmask != 0) {
            revert DeploymentBlocked(auditHash, vulnerabilityBitmask, 1);
        }

        assembly ("memory-safe") {
            deployedAddress := create(callvalue(), initPtr, totalLen)
        }
        if (deployedAddress == address(0)) revert CreateFailed();

        registry.recordAudit(
            deployedAddress,
            true,
            riskScore,
            vulnerabilityBitmask,
            packedProbs,
            reliabilityMask,
            allowDelegateCall,
            auditHash
        );
        emit ContractSafelyDeployed(deployedAddress, auditHash, msg.sender, riskScore);
        return deployedAddress;
    }

    /**
     * @notice Post-deployment quorum-signed audit revocation forwarded to `VulnerabilityRegistry`.
     */
    function revokeAuditWithQuorum(
        address target,
        bytes32 reasonHash,
        uint256 deadline,
        uint8[] calldata vs,
        bytes32[] calldata rs,
        bytes32[] calldata ss
    ) external {
        if (block.timestamp > deadline) revert AttestationExpired(deadline, block.timestamp);
        uint256 currentNonce = nonces[msg.sender];
        bytes32 digest = computeRevokeDigest(target, reasonHash, currentNonce, deadline);
        _verifyQuorumSignatures(digest, vs, rs, ss);
        nonces[msg.sender] = currentNonce + 1;
        registry.revokeAudit(target, reasonHash);
    }

    /**
     * @notice Read-only query for downstream DeFi protocols.
     */
    function verifyContractSafety(address target) external view returns (bool isSafe) {
        return registry.isContractSafe(target);
    }
}


// ============================================================================
// CONTRACT 3: DOWNSTREAM DEFI COMPOSABILITY GATEKEEPER
// ============================================================================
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


// ============================================================================
// CONTRACT 4: SAMPLE VULNERABLE CONTRACT (REENTRANCY DEMO)
// ============================================================================
contract VulnerableEtherBank {
    mapping(address => uint256) public userBalances;

    function deposit() public payable {
        require(msg.value > 0, "Must deposit ETH");
        userBalances[msg.sender] += msg.value;
    }

    // VULNERABLE: State update happens AFTER external low-level call (SWC-107)
    function withdrawAll() public {
        uint256 balance = userBalances[msg.sender];
        require(balance > 0, "No balance");

        (bool success, ) = msg.sender.call{value: balance}("");
        require(success, "Transfer failed");

        userBalances[msg.sender] = 0; // State updated after external call!
    }
}


// ============================================================================
// CONTRACT 5: SAMPLE SECURE CONTRACT (OPENZEPPELIN MUTEX + CEI)
// ============================================================================
contract SecureEtherVault {
    mapping(address => uint256) private _balances;
    bool private _locked;

    modifier nonReentrant() {
        require(!_locked, "ReentrancyGuard: reentrant call");
        _locked = true;
        _;
        _locked = false;
    }

    function deposit() external payable {
        require(msg.value > 0, "Must deposit ETH");
        _balances[msg.sender] += msg.value;
    }

    // SECURE: Checks-Effects-Interactions (CEI) + nonReentrant Mutex
    function withdraw(uint256 amount) external nonReentrant {
        require(_balances[msg.sender] >= amount, "Insufficient balance");

        // 1. Effects first:
        _balances[msg.sender] -= amount;

        // 2. Interaction last:
        (bool success, ) = msg.sender.call{value: amount}("");
        require(success, "ETH transfer failed");
    }
}
