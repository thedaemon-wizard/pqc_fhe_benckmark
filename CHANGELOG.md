# Changelog

All notable changes to the PQC-FHE Integration Platform.

## 2026-12-04 - History rewritten for author addresses

### Changed
- **History**: commits that carried a personal e-mail address now carry the author's GitHub no-reply address. No file changed, but the ids of those commits and of every later commit on `main` did, so the report's commit `5e8641e` is now `eef99cc` (README, Status and known issues). The tags v2.3.4 and v2.3.5 point to the rewritten commits; v3.2.0 and v3.5.0 are unchanged.

## 2026-12-04 - Remaining claims corrected

### Changed
- **IoT demo**: reports how many demos failed instead of "ALL DEMOS COMPLETED", and prints what ran instead of its compliance and security takeaways (README, Known issues 20).
- **`pqc_fhe_integration.py`** (top level and `src/`): no longer prints or states "NIST FIPS 203/204/205 compliant" (Known issues 21).

### Fixed
- **`requirements.txt`**: an unresolved merge conflict over `vitaldb` that made `pip install -r requirements.txt` fail (Known issues 19).

### Known issues
- Three more problems (19 to 21) were found while checking the correction of 2026-12-03; 19 is fixed, 20 and 21 are corrected in what the code says, not in what it does.

## 2026-12-03 - Claims corrected, repository archived

### Changed
- **Status**: the repository is an archived research prototype, not maintained and not for production use (README, Status and known issues; SECURITY.md).
- **Demos**: the financial, healthcare and blockchain demos print what actually ran (the real libraries or this repository's mocks) instead of their "[OK]" security summaries, which claimed an ML-KEM key exchange, verified signatures, computation on ciphertexts alone and HIPAA/GDPR or FIPS 203/204 compliance that the code does not provide.
- **README**: "Production-ready" and "Production" statuses replaced, the hybrid X25519 + ML-KEM exchange marked as not implemented, a stray merge marker removed.
- **SECURITY.md**: no supported versions; the security-category table corrected (it named broken SIKE parameter sets as the quantum levels).

### Fixed
- **`pqc_fhe_integration.py`** (top level): two unresolved merge conflicts left by the 2026-03-29 update, which made the module fail to import, resolved toward the newer side.

### Known issues
- Seventeen problems, thirteen of them reported privately on 2026-12-03, are listed in the README and not fixed; an eighteenth, the merge conflicts above, is fixed.

## [3.5.0] - 2026-03-29

### Fixed
- **ibm_torino processor type**: Corrected from Heron R2 (156Q) to Heron r1 (133Q, Dec 2023)
- **HERON_R2_FALLBACK**: Changed from `ibm_torino` to `ibm_fez` (actual Heron r2 processor)
- **ibm_heron_r2 noise profile description**: Updated reference from ibm_torino to ibm_fez
- **Exception fallback in API**: `ibm_torino/Heron R2/156Q` → `ibm_fez/Heron r2/156Q`
- **`ibm_least_busy()` fallback**: Returns `ibm_fez` instead of `ibm_torino`
- **Default `backend_name` parameter**: `noisy-ibm` endpoint defaults to `ibm_fez`
- **WebUI dropdown**: "IBM Heron R2 (156Q, Fallback Profile)" → "IBM Heron r2 (156Q, ibm_fez Specs)"

### Added
- **3 new Heron r2 backends**: `ibm_fez`, `ibm_kingston`, `ibm_marrakesh` (156Q each) in KNOWN_PROCESSORS
- **KNOWN_PROCESSORS expanded**: 3 → 6 backends (torino, brisbane, sherbrooke, fez, kingston, marrakesh)
- **BenchmarkResultsManager**: New class for persistent storage of benchmark results and circuit diagrams
  - `save_benchmark_result()`: Saves JSON to `data/benchmark_results/`
  - `save_circuit_diagram_png()`: Saves PNG to `data/circuit_diagrams/`
  - `list_results()` / `get_result()` / `list_diagrams()`: Query saved data
  - Path-traversal prevention in `get_result()`
- **Prometheus `/metrics` endpoint**: Zero-dependency Prometheus exposition format
  - Thread-safe HTTP middleware tracks request count, duration, status codes
  - Exposes: `process_uptime_seconds`, `process_resident_memory_bytes`, `python_gc_objects_collected`, `http_requests_total`, `http_requests_by_status_total`, `http_requests_by_method_total`, `http_request_duration_seconds_sum/count`, `pqc_fhe_ciphertexts_stored`, `pqc_fhe_info`
  - No external dependency (no `prometheus_client` library)
- **4 new API endpoints** (70 → 90 total routes)
  - `GET /benchmarks/results` — List saved benchmark results
  - `GET /benchmarks/results/{filename}` — Retrieve specific benchmark result
  - `GET /benchmarks/diagrams` — List saved circuit diagrams
  - `GET /metrics` — Prometheus-compatible metrics endpoint
- **Circuit diagram auto-save**: Shor/Grover/ECC diagram endpoints now persist PNG files
- **All-Sector circuit diagrams**: Button 5 now fetches and displays circuit diagrams (same as Button 4)
- **17 new tests** (221 → 238 total)
  - `TestIBMQuantumV350`: 10 tests for Heron r1/r2 correctness
  - `TestBenchmarkResultsSaving`: 7 tests for result persistence
- **2026 PQC research references**: NIST IR 8547 timeline, HQC, CRQC estimates, Hybrid TLS

### Infrastructure & Monitoring
- **Docker image**: `pqc-fhe-api:v3.5.0` (420MB) — multi-stage build with liboqs 0.14.0, pkg-config for OpenSSL detection
- **Docker Compose monitoring profile**: API + Prometheus + Grafana with `--profile monitoring`
- **Prometheus scrape targets**: `pqc-fhe-api:8000/metrics` — verified UP with 1ms scrape time
- **Grafana data source**: Connected to Prometheus via Docker internal DNS (`pqc-fhe-prometheus:9090`)
- **Grafana dashboard**: `process_uptime_seconds` visualization verified
- **Grafana port**: Configurable via `${GRAFANA_PORT:-3000}` environment variable
- **Helm chart validated**: `helm lint` passed, `helm template` renders 8 manifests (Deployment, Service, Ingress, HPA, NetworkPolicy, ServiceAccount, Role, RoleBinding)
- **Dockerfile.gpu**: CUDA 12.2 + liboqs 0.14.0 multi-stage GPU build available

### Documentation
- **Technical Report v3.5.0**: Comprehensive 44-page report (python-docx, `docs/generate_v350_report.py`, 1,778 lines)
  - 21 major sections, 50 tables, 68+ references organized by 9 categories
  - Carries forward all v3.2.0 content (BKZ, quantum sieve, Shor multi-era, side-channel, CKKS/FHE)
  - Adds v3.3.0-v3.5.0 content (IBM QPU, FHE bootstrap, benchmark persistence, 2026 research)
  - Platform validation section with academic justification for small-qubit demonstrations
  - Infrastructure section (Docker 420MB, Prometheus 9 metrics, Helm 8 manifests)
  - DOCX (69KB) + PDF via LibreOffice (183KB, 44 pages)
- **Infographic updated**: v3.5.0 with Heron r1/r2 distinction, 2026 research cards, 90 API routes
- **README.md updated**: Platform Validation section, IBM QPU corrections, 8 new references [33]-[40]

### Changed
- `ibm_torino` noise parameters: T1 250→160µs, T2 150→100µs, 1Q error 2.4e-4→3.0e-4, 2Q error 3.8e-3→5.0e-3
- `run_sector_circuit_benchmark()` and `run_all_sectors()` now auto-save results to disk
- Footer version: v3.4.0 → v3.5.0
- **Shor factoring tests stabilized**: `test_shor_factoring_143` and `test_shor_factoring_221` now retry up to 3 attempts (probabilistic algorithm)

## [3.4.0] - 2026-03-29

### Added
- **Dynamic QPU Backend Discovery** (`src/ibm_quantum_backend.py`)
  - `startup_connect_and_discover()`: Server startup connects to IBM Quantum API and discovers all operational QPU backends
  - JSON file cache (`data/ibm_backends_cache.json`): Persists dynamically fetched backend info for offline fallback
  - 3-tier fallback chain: IBM Quantum Runtime API → JSON cache file → KNOWN_PROCESSORS (hardcoded)
  - `get_least_busy()`: Automatic backend selection via `service.least_busy()` with fallback
  - Module-level Singleton pattern: `get_ibm_manager()` shares cache across all API endpoints

- **Processor-Specific basis_gates**
  - Heron (ibm_torino): CZ-based `['cz', 'id', 'rz', 'sx', 'x']`
  - Eagle (ibm_brisbane, ibm_sherbrooke): ECR-based `['ecr', 'id', 'rz', 'sx', 'x']`
  - Nighthawk: CZ-based (Heron technology stack, grid topology)
  - `PROCESSOR_BASIS_GATES` class constant for processor family → basis gates mapping
  - `build_noise_model()` applies 2Q gate errors only on native gates (CZ or ECR)
  - `_get_pass_manager_for_backend()` in NoiseAwareQuantumSimulator for correct transpilation

- **All-Sector noise_backend Propagation**
  - `run_all_sectors(noise_backend=)`: Propagates IBM QPU noise backend to all 5 sectors
  - `POST /benchmarks/sector-all/circuit-benchmark?noise_backend=ibm_torino` API parameter
  - WebUI "All-Sector Circuit Comparison" button now passes selected noise backend
  - "IBM QPU Noise: ibm_torino" badge displayed in all-sector results

- **New API Endpoints**
  - `GET /quantum/ibm/least-busy` — Get least busy IBM QPU backend
  - Background IBM Quantum connection in server `lifespan()` (daemon thread, non-blocking)

- **WebUI Enhancements**
  - Noise Backend dropdown shows all backends: API-sourced, JSON-cached, and fallback
  - Backend labels include source indicator (Cached, Fallback)
  - All 5 Sector Benchmark buttons verified functional with IBM QPU noise

- **15 New Tests** (206 → 221 total)
  - `TestIBMQuantumV340`: Singleton pattern, cache sharing, reset, startup discovery,
    JSON cache save/load, least_busy fallback, basis_gates per processor,
    PROCESSOR_BASIS_GATES mapping, noise profile basis_gates, status JSON cache info,
    list_backends source/basis_gates fields, all-sectors noise_backend propagation,
    noise model 2Q gate correctness

### Changed
- IBM endpoints now use `get_ibm_manager()` singleton instead of creating new instances
- `_build_sector_noise_model()` uses basis_gates-aware 2Q gate list
- `compare_with_ibm_noise()` uses backend-specific pass manager for correct transpilation
- `get_noise_params()` fallback chain: API → JSON cache → KNOWN_PROCESSORS → Heron r2
- `list_backends()` returns `processor_family`, `basis_gates`, and `source` fields

## [3.3.0] - 2026-03-29

### Added
- **IBM Quantum QPU Noise Integration** (`src/ibm_quantum_backend.py`, NEW)
  - `IBMQuantumBackendManager`: Dynamic QPU backend discovery from IBM Quantum Platform
  - Real-time noise parameter fetching (T1/T2/gate errors/readout errors) via `qiskit-ibm-runtime`
  - 1-hour parameter cache to reduce API calls
  - Fallback to IBM Heron R2 (156Q, T1~250µs, CZ error ~3.8e-3) published specs when API unavailable
  - Known processor database: ibm_torino (Heron R2), ibm_brisbane (Eagle r3), ibm_sherbrooke (Eagle r3)
  - `build_noise_model()`: Constructs Qiskit NoiseModel from real QPU parameters (thermal relaxation + depolarizing + readout)
  - `get_noise_profile_for_sector()`: EnhancedNoiseSimulator-compatible profile format output
  - `.env` credentials: `IBM_QUANTUM_TOKEN`, `IBM_QUANTUM_INSTANCE`, `IBM_QUANTUM_CHANNEL`

- **FHE Bootstrap Key Deferred Loading** (~24GB memory optimization)
  - `FHEConfig.defer_bootstrap=True`: Skips bootstrap key creation at server startup
  - `FHEEngine.ensure_bootstrap_keys()`: On-demand bootstrap key creation (~24GB: small 223MB + lossy 11.3GB + full 12.3GB)
  - `FHEEngine.release_bootstrap_keys()`: Frees bootstrap keys from memory with `gc.collect()`
  - `FHEEngine.bootstrap_keys_loaded` property: Reports current bootstrap key state
  - Auto-bootstrap guards on `bootstrap()`, `lossy_bootstrap()`, `sign_bootstrap()` methods
  - Server startup memory reduced: ~28GB → ~3.7GB (core keys only)

- **IBM Heron R2 Noise Profile** in EnhancedNoiseSimulator
  - `ibm_heron_r2` profile added to `NOISE_PROFILES` (6th profile)
  - SQ error: 2.4e-4, 2Q error: 3.8e-3, T1: 250µs, T2: 150µs, readout: 1.2e-2
  - `noise_backend` parameter on `run_sector_noise_profile()` and `run_sector_circuit_benchmark()`
  - IBM QPU noise comparison in circuit benchmark results (default profile vs IBM QPU)

- **IBM QPU Noise Comparison** in NoiseAwareQuantumSimulator
  - `compare_with_ibm_noise()`: Ideal vs sector noise vs IBM QPU noise three-way comparison
  - Circuit execution under IBM QPU NoiseModel for Grover and QFT circuits

- **5 New API Endpoints**
  - `GET /quantum/ibm/backends` — List available IBM QPU backends (API or fallback)
  - `GET /quantum/ibm/backend/{name}/noise-params` — QPU noise parameters (T1/T2/errors)
  - `POST /quantum/simulate/noisy-ibm` — IBM QPU noise model circuit simulation
  - `GET /fhe/memory-status` — FHE bootstrap key memory status (loaded/deferred)
  - `POST /fhe/release-bootstrap-keys` — Release bootstrap keys (~24GB freed)

- **WebUI IBM Quantum Noise Backend Selector**
  - Backend selector dropdown in circuit benchmark section
  - Options: Default (Sector Profile), IBM Heron R2, dynamically discovered IBM QPU backends
  - IBM QPU Noise Comparison display card in circuit results
  - Noise Backend indicator when non-default backend selected

- **28 New Tests** (178 → 206 total)
  - `TestIBMQuantumBackend` (14): Manager init, fallback params, known processors, list backends,
    noise params, unknown backend, profile compatibility, noise model build, Heron profile,
    IBM noise comparison, status, cache mechanism
  - `TestFHEBootstrapDeferred` (8): Deferred config, skip key creation, ensure on demand,
    release keys, loaded property, encrypt/decrypt without bootstrap, release empty, no-op when loaded,
    immediate bootstrap
  - `TestFHEBootstrapConfig` (3): Default false, set true, defer with no bootstrap
  - `TestSectorCircuitBenchmarkIBMNoise` (3): Heron profile exists, noise with IBM backend,
    circuit benchmark with noise backend

- **Agentic AI × PQC Research Documentation**
  - wolfSSL SLIM (2025): MLS-based PQ channel binding for AI agents
  - IETF draft-mpsb-agntcy-messaging-01: Multi-agent PQ messaging protocol
  - IBM Pinnacle Architecture (Feb 2026): qLDPC codes, RSA-2048 ~100K physical qubits
  - Google Quantum AI revised Q-Day to ~2029
  - Q-Fusion diffusion model: Circuit layout from natural language
  - NVIDIA GQE: GPU-accelerated quantum error decoding

### Changed
- `api/server.py`: `_get_fhe_engine()` now uses `defer_bootstrap=True` for both GPU and CPU modes
- `api/server.py`: Server lifespan log shows bootstrap deferred/loaded status
- `api/server.py`: `sector_circuit_benchmark` endpoint accepts `noise_backend` query parameter
- `src/sector_quantum_circuit_benchmark.py`: `run_sector_noise_profile()` accepts `noise_backend` parameter
- `src/sector_quantum_circuit_benchmark.py`: `_run_noise_analysis()` includes IBM noise comparison
- `requirements.txt`: Added `qiskit-ibm-runtime>=0.37.0`

## [3.2.0] - 2026-03-20

### Fixed
- **GPU Not Used for Circuit Execution**: All circuit verifiers (ShorCircuitVerifier,
  GroverCircuitVerifier, NoiseAwareQuantumSimulator, EnhancedNoiseSimulator,
  ECCDiscreteLogCircuit) now use `AerSimulator(device='GPU')` with automatic CPU
  fallback. Previously all used CPU-only `AerSimulator()` despite GPU detection.
  Result: ~25% speedup (Healthcare: 119.9s→89.5s).
- **Shor Trivial GCD UnboundLocalError**: Fixed `UnboundLocalError` for
  `original_gate_count` when Shor's algorithm finds factors via trivial GCD
  (e.g., N=143 with base sharing a factor). Added default initializations for
  `original_gate_count`, `optimized_gate_count`, and `original_depth`.
- **Test QFT Gate Check**: Updated `test_shor_circuit_has_qft` to accept
  Pass Manager decomposed basis gates (`sx`+`rz`) in addition to `h` gates.
- **WebUI Sector Switch Bug**: Switching sectors now properly clears circuit results
  and All-Sector Circuit Comparison data (previously only performance/quantum security
  results were cleared).
- **WebUI Null Safety**: Fixed `total_execution_time_ms` null reference errors in
  circuit benchmark and All-Sector comparison displays using nullish coalescing.
- **Circuit Benchmark Error Handling**: Added proper error state management and
  user-facing error display for circuit benchmark and All-Sector circuit operations.

### Added
- **Qiskit Pass Manager Integration (IBM Quantum Learning Recommended)**
  - Replaced `transpile()` with `generate_preset_pass_manager()` across all circuit code
  - Shor's algorithm: `optimization_level=2` (IBM Quantum Learning recommendation)
  - Grover's algorithm: `optimization_level=3` (IBM Quantum Learning recommendation for deep circuits)
  - ECC discrete log and noise simulators: `optimization_level=2`
  - Basis gates: `['cx', 'id', 'rz', 'sx', 'x']` (standard hardware gate set)
  - `optimization_info` dict in all circuit results: original/optimized gates, depth, reduction %
  - Refs: IBM Quantum Learning Shor's, IBM Quantum Learning Grover's

- **Circuit Visualization (Diagram Generation)**
  - `generate_circuit_diagram()` function: matplotlib-based circuit rendering to base64 PNG
  - 3 new API endpoints: `/quantum/circuit/shor-diagram`, `/quantum/circuit/grover-diagram`,
    `/quantum/circuit/ecc-diagram`
  - WebUI diagram panel: auto-fetched after circuit benchmark, shows optimized circuit diagrams
  - Requires `pylatexenc` library (auto-installed)

- **5 New Tests (Pass Manager + Circuit Diagrams)**
  - `test_pass_manager_shor_optimization`: Shor level=2 optimization_info verification
  - `test_pass_manager_grover_optimization`: Grover level=3 optimization_info verification
  - `test_pass_manager_ecc_optimization`: ECC level=2 optimization_info verification
  - `test_circuit_diagram_generation`: Base64 PNG diagram generation from QuantumCircuit
  - `test_circuit_diagram_large_circuit_skipped`: >20 qubit circuits return None

- **WebUI Optimization Info Display**
  - Shor table: added "Opt. Gates" and "Reduction" columns
  - Grover table: added "Opt. Gates" and "Reduction" columns
  - ECC info: optimization gate reduction display with percentage

### Fixed (previously)
- **BKZ Block Size Estimation**: Replaced broken GSA binary search with NIST reference
  lookup table validated against Lattice Estimator. Prior formula did not converge for
  Module-LWE parameters, returning beta=1500 for all algorithms.
- **CBD Sigma Calculation**: Fixed Centered Binomial Distribution standard deviation from
  `eta * sqrt(2/3)` (incorrect) to `sqrt(eta/2)` (correct). ML-KEM-768 sigma: 1.633 → 1.0.
- **NIST Level Thresholds**: Calibrated Core-SVP thresholds to match what NIST actually
  accepts (L1: 118, L3: 176, L5: 244 bits classical), accounting for Core-SVP model's
  underestimation of actual security.
- **Quantum Sieve Constant**: Updated from 0.265 (Laarhoven 2015) to 0.257 (Dutch team,
  Oct 2025), reflecting ~8% improvement in quantum sieving efficiency.
- **Version Inconsistencies**: Fixed api/server.py (2.3.0/2.3.5 → 3.2.0) and
  pqc_fhe_integration.py (2.1.2 → 3.2.0).
- **SLH-DSA Comments**: Corrected misleading Grover impact description.
- **Shor API Endpoint**: Extended `/quantum/verify/shor` to support N=143 and N=221
  factorizations (previously only N=15, 21, 35 were allowed).
- **WebUI Noise Simulation**: Fixed POST request to send query parameters instead of
  JSON body (matching FastAPI endpoint signature). Fixed result display to use correct
  API response keys (`ideal_probability`, `noisy_results` dict with `degradation`).

### Added
- **Multi-Era Shor Resource Estimation**
  - 4-generation comparison: Gidney-Ekera 2021 (20M), Chevignard 2024 (4M),
    Gidney 2025 (1M), Pinnacle 2026 (100K physical qubits)
  - `ShorResourceEra` enum and `SHOR_RESOURCE_MODELS` dictionary
  - `estimate_rsa_resources_multi_era()` method on QuantumThreatSimulator
  - Updated `_extrapolate_to_rsa()` with multi-era output

- **Extended Shor Factorization Targets**
  - N=143 (11×13): 24 qubits, AerSimulator verified
  - N=221 (13×17): 24 qubits, AerSimulator verified

- **Side-Channel Risk Assessment** (`src/side_channel_assessment.py`)
  - ML-KEM: Critical risk — SPA key recovery in 30s (Berzati 2025), KyberSlash timing
  - ML-DSA: High risk — signing vector leakage
  - SLH-DSA: Low risk — inherently resistant (hash-based)
  - Per-algorithm mitigation recommendations
  - Implementation hardening checks (liboqs, pqcrystals, pqm4)

- **Noise-Aware Quantum Simulation** (`NoiseAwareQuantumSimulator` class)
  - Depolarizing error channel simulation
  - Ideal vs noisy circuit comparison at multiple error rates
  - Error threshold estimation (point where success drops below 50%)

- **4 New API Endpoints**
  - `GET /quantum/shor-resources/multi-era` — 4-generation Shor comparison
  - `POST /quantum/simulate/noisy` — Noise-aware quantum simulation
  - `GET /security/side-channel/{algorithm}` — Per-algorithm side-channel risk
  - `GET /security/side-channel/all` — All-algorithm side-channel assessment

- **WebUI Enhancements**
  - Shor dropdown: added N=143 and N=221 factoring targets
  - Multi-era Shor comparison section with bar chart
  - Noise-aware quantum simulation panel (circuit type selector, qubit slider, error rate checkboxes, ideal vs noisy comparison)
  - Side-channel risk assessment card with per-algorithm display

- **Algorithm Diversity Assessment** (`SecurityScoringEngine.assess_algorithm_diversity()`)
  - Lattice monoculture detection (ML-KEM + ML-DSA only = single point of failure)
  - PQC family classification: lattice, hash-based, code-based
  - Diversity scoring (0-100) with per-family breakdown
  - Recommendations for SLH-DSA and HQC deployment

- **CNSA 2.0 Phase Gate Assessment** (`SecurityScoringEngine.assess_cnsa_2_0_readiness()`)
  - 5-phase milestone tracking (2025-2035)
  - Per-algorithm compliance check (ML-KEM-1024, ML-DSA-87, AES-256, SHA-384)
  - Gap analysis with remediation guidance
  - Phase gate status: inventory, hybrid, full PQC, CNSA compliance, NIST disallow

- **Masking Deployment Verification** (`SideChannelRiskAssessment.verify_masking_deployment()`)
  - Per-implementation masking status (liboqs, pqcrystals, pqm4)
  - Critical finding: ML-KEM on liboqs lacks SPA protection
  - Recommendation: pqm4 for ARM, custom masking for x86

- **HQC (Code-Based KEM) Integration**
  - HQC-128/192/256 in algorithm knowledge base (NIST IR 8545)
  - HQC side-channel assessment (timing vulnerability, patched in liboqs v0.12.0+)
  - HQC in algorithm diversity scoring as code-based family
  - HQC implementation hardening status

- **3 New API Endpoints**
  - `GET /security/algorithm-diversity` — PQC family diversity assessment
  - `GET /security/cnsa-readiness` — CNSA 2.0 phase gate compliance
  - `GET /security/masking-verification` — SPA countermeasure check

- **WebUI Enhancements**
  - Algorithm Diversity card with family breakdown and scoring
  - CNSA 2.0 Readiness card with per-algorithm compliance status
  - Masking Verification card with per-implementation SPA check
  - Side-channel assessment now includes HQC (4-algorithm grid)

- **CKKS / FHE Quantum Security Verification** (`CKKSSecurityVerifier` class)
  - Ring-LWE security assessment against HE Standard (homomorphicencryption.org) bounds
  - 7 predefined configs verified: Light, Medium, Standard, Heavy, MPC-HE default/linear/NN
  - Lattice monoculture risk analysis: CKKS shares Ring-LWE with ML-KEM/ML-DSA
  - Business impact assessment per sector (healthcare, finance, IoT, MPC)
  - **Key finding**: MPC-HE default (num_scales=40, log_n=15) exceeds 128-bit security bound

- **FHE Quantum Risk Assessment** (`SecurityScoringEngine.assess_fhe_quantum_security()`)
  - Risk scoring (0-100) with lattice monoculture penalty
  - Shared lattice risk correlation between FHE and PQC
  - Diversification strategy recommendations (HQC for KEM, conservative FHE params)

- **CKKS/FHE Side-Channel Assessment**
  - CKKS-FHE added to side-channel vulnerability database
  - Noise flooding leakage (CKKS decryption noise patterns, Li & Micciancio 2021)
  - Key generation power analysis (low risk for server-side deployments)
  - DESILO FHE and OpenFHE implementation hardening status

- **Sector Quantum Security Context**
  - Per-sector quantum risk profiles (data retention risk, compliance framework)
  - Business recommendations for FHE parameter selection per industry
  - MPC-FHE sector: CRITICAL warning about parameter validation

- **3 New API Endpoints**
  - `GET /quantum/ckks-security` — CKKS Ring-LWE security verification
  - `GET /quantum/ckks-security/all-configs` — All CKKS config comparison
  - `GET /security/fhe-quantum-risk` — FHE deployment quantum risk scoring

- **WebUI Enhancements**
  - CKKS / FHE Quantum Security card with log_n and max_levels selectors
  - NIST level display, BKZ block size, HE Standard bound check
  - Lattice monoculture warning banner

- **45 New Tests** (88 → 133 total)
  - `TestBKZAccuracyFixes` (5): CBD sigma, BKZ block size range, sieve constant, all-pass
  - `TestShorMultiEra` (4): 4 models, Gidney 2025 <2M qubits, Pinnacle <200K, EC config
  - `TestSideChannelAssessment` (3): ML-KEM critical, SLH-DSA low, mitigations
  - `TestNoiseAwareSimulation` (3): noisy < ideal, noise model, multiple rates
  - `TestExtendedFactorization` (1): N=143 = 11×13
  - `TestAlgorithmDiversity` (5): lattice monoculture, govt SLH-DSA, HQC knowledge base
  - `TestCNSA20Readiness` (3): enterprise readiness, govt higher, phase gates
  - `TestMaskingVerification` (4): liboqs lacks masking, pqm4 has masking, HQC assessment
  - `TestCKKSSecurityVerification` (6): NIST level, MPC-HE warning, heavy config, all-configs, monoculture, NN demo
  - `TestFHEQuantumRisk` (4): risk score, monoculture penalty, insecure params critical, diversification
  - `TestCKKSSideChannel` (4): CKKS in assess_all, normalize, masking verification, scoring
  - `TestSectorQuantumContext` (3): healthcare context, MPC-FHE context, all sectors

- **Dynamic Version Management**
  - `version.json`: Centralized version configuration for all modules
  - `src/version_loader.py`: Shared version loading utility with caching
  - All 14 source files updated to dynamically load version from `version.json`
  - Eliminates hardcoded version strings across the codebase

- **Browser-Verified Sector Benchmarks (All 5 Sectors)**
  - Healthcare (HIPAA): 5 benchmarks verified — patient record encryption,
    FHE vital signs, medical IoT PQC, key rotation, compliance
  - Finance (PCI-DSS): 5 benchmarks verified — transaction batch, trade settlement,
    key rotation, compliance assessment, real-time signing
  - IoT/Edge: 10 benchmarks verified — ML-KEM-512/768 at 64B/256B/1KB/4KB payloads,
    constrained device, gateway
  - Blockchain: 5 benchmarks verified — ML-DSA-44/65/87 throughput, batch verification,
    full TX pipeline
  - MPC-FHE: 9 benchmarks verified — engine setup, encrypted computation, 2-party
    inference, CKKS operations, GL Scheme status

- **Browser-Verified Quantum Algorithm Security**
  - Shor's algorithm: N=15 (3×5), N=143 (11×13), N=221 (13×17) — all factors verified
  - Grover's search: 4-qubit, 96.6% success probability confirmed
  - NIST Level verification: 9 algorithms (ML-KEM-512/768/1024, ML-DSA-44/65/87,
    SLH-DSA-128s/192s/256s) — all PASSED
  - Multi-Era Shor Resources: 4 generations displayed correctly (20M/4M/1M/100K)
  - Noise Simulation: Ideal 96.6% → Error 0.05: 15.3% degradation verified
  - Side-Channel Assessment: 6 algorithms (ML-KEM CRITICAL, ML-DSA HIGH,
    SLH-DSA LOW, HQC LOW, CKKS-FHE CRITICAL, GL-FHE HIGH)
  - Security Scoring, Algorithm Diversity, CNSA 2.0 Readiness — all verified

- **2026 Research Updates (March 2026, Updated)**
  - CKKS-FHE side-channel severity upgraded to CRITICAL: neural network classifier
    achieves 98.6% accuracy extracting secret key from single NTT power trace
    (arXiv:2505.11058). **Random delay insertion and masking alone are INEFFECTIVE.**
    At -O3 optimization, guard/mul_root operations expose new leakage points.
  - **Threshold FHE CPAD attack (CEA 2025)**: Full key recovery in < 1 hour without
    smudging noise. MPC-HE `individual_decrypt()` now enforces smudging noise
    (`smudging_noise_bits=40` default). Decryption count tracking added.
  - **PKC 2025 Noise-Flooding key recovery**: Non-worst-case noise estimation
    enables CKKS key recovery. `max_decryptions_per_key=1000` limit implemented.
  - **Quantum 3-tuple sieve (Oct 2025)**: Exponent reduced 0.3098 → 0.2846
    (Engelberts et al., ePrint 2025/2189). ML-KEM/ML-DSA margins narrowed.
  - ML-KEM EM fault injection: 89.5% success rate on ARM Cortex-M4 (2025)
  - IBM Quantum roadmap: Kookaburra (4,158 qubits), Relay-BP decoder (<480ns,
    10x accuracy, Nov 2025), Cockatoo (2027), Starling (2029), Blue Jay (2029+)
  - Quantinuum Helios: 98 trapped-ion qubits, 94 logical qubits in GHZ state,
    better-than-break-even fidelity (Nov 2025, $10B valuation)
  - BDGL sieve optimality confirmed: overlattice lower bound (MDPI Jan 2026)
  - DESILO GL scheme: announced FHE.org 2026 Taipei (Mar 7, 2026), Google HEIR #2408
  - OpenFHE v1.5.0 (Feb 26, 2026): BFV, BGV, CKKS, TFHE, LMKCDEY with bootstrapping
  - Qiskit 2.3.1 (Mar 2026) + Aer 0.17.2 verified compatible
  - Microsoft SEAL added to implementation hardening database (vulnerable to NTT SPA)
  - JVG algorithm (Mar 2026): DISMISSED — precomputing classical values doesn't provide
    quantum speedup. Expert consensus (Aaronson, PostQuantum.com) confirms no threat.
  - NIST HQC draft standard expected early 2026, final standard 2027 (code-based KEM backup)
  - Iceberg Quantum Pinnacle Architecture (Feb 2026): RSA-2048 < 100K physical qubits via QLDPC
  - Ubuntu 26.04 LTS (Apr 2026) to ship with PQC enabled by default in OpenSSH/OpenSSL

- **Sector Quantum Security Simulator** (`src/sector_quantum_security.py`, NEW)
  - `SectorQuantumSecurityAssessor`: Comprehensive per-sector quantum security analysis
  - 7 simulation types per sector: Shor vs RSA, Shor vs Hybrid, Shor vs PQC Primary,
    Shor vs PQC Only, Grover vs AES-128, Grover vs AES-256, HNDL threat window
  - 5 sectors assessed: Healthcare (HIPAA), Finance (PCI-DSS/CNSA 2.0), Blockchain,
    IoT/Edge, MPC-FHE Multi-Party Private Inference
  - 4 migration strategy comparison: RSA Only → Hybrid → PQC Primary → PQC Only
  - Migration urgency scoring (0-100) with weighted components:
    SNDL risk (30%), compliance proximity (25%), side-channel (20%),
    FHE lattice risk (15%), data retention (10%)
  - HNDL (Harvest-Now-Decrypt-Later) threat window per sector with 3 Q-Day scenarios
  - Lattice-native sector support: MPC-FHE shows CKKS Ring-LWE security (124.5 bits
    after quantum sieve BKZ reduction) instead of RSA/ECC-based assessment
  - FHE-specific risk display: CPAD impossibility, shared lattice assumption, NTT SPA
  - Cross-sector comparison with urgency ranking and HNDL critical sector identification

- **2 New API Endpoints (Sector Quantum Security)**
  - `GET /benchmarks/sector/{sector}/quantum-security` — Single sector full simulation
  - `GET /benchmarks/sector-all/quantum-security` — All 5 sectors with cross-sector comparison

- **WebUI Sector Quantum Security (NEW)**
  - "Quantum Security Simulation" button (purple) per sector
  - "All-Sector Comparison" button (red) for cross-sector view
  - Migration Urgency Gauge with color-coded bar (0-100)
  - 4-strategy comparison table: Shor Resistant, Security (bits), Threat Year, CNSA 2.0, HNDL Safe
  - Grover vs AES-128/256 side-by-side cards with sector compliance check
  - HNDL threat window with 3 Q-Day scenarios (optimistic/moderate/conservative)
  - Shor vs Current RSA/ECC detail table (4-generation qubit estimates)
  - PQC Only residual risk cards (FHE-specific risks for FHE sectors)
  - Side-channel risk summary with assessed algorithms
  - Prioritized recommendations with deadlines
  - All-Sector Comparison: urgency ranking bar chart + 5 sector summary cards

- **10 New Tests (Sector Quantum Security)**
  - `test_shor_vs_rsa_healthcare`: RSA-2048 VULNERABLE verdict
  - `test_shor_vs_hybrid_finance`: Hybrid Shor-resistant with 192-bit security
  - `test_shor_vs_pqc_only_blockchain`: Shor neutralized, lattice family deployed
  - `test_grover_vs_aes128_finance`: 64-bit PQ security, not CNSA compliant
  - `test_grover_vs_aes256_all_sectors`: 128-bit PQ security, all sectors safe
  - `test_hndl_healthcare_critical`: CRITICAL risk, >20yr window
  - `test_hndl_mpc_fhe_low`: LOW risk (1yr session data)
  - `test_migration_urgency_range`: All sectors 0-100
  - `test_all_sectors_complete_results`: 5 sectors × all expected keys
  - `test_iot_side_channel_critical`: IoT SPA exposure CRITICAL

- **Browser-Verified Sector Quantum Security (All 5 Sectors)**
  - Healthcare: Migration Urgency 87/100 (CRITICAL), HNDL 45yr exposure, 6 recommendations
  - Finance: Urgency 70.5/100 (HIGH), HNDL 2yr exposure, CNSA 2.0 deadline 2030
  - Blockchain: Urgency 73/100 (HIGH), HNDL 994yr exposure (999yr retention), 3 recommendations
  - IoT/Edge: Urgency 59/100 (MODERATE), Side-Channel CRITICAL (SPA), 3 recommendations
  - MPC-FHE: Urgency 56.5/100 (MODERATE), HNDL LOW, 3 FHE-specific risks, 4 recommendations
  - All-Sector Comparison: Urgency ranking, HNDL critical sectors, per-sector summary cards

- **Real Quantum Circuit Sector Benchmarks** (`src/sector_quantum_circuit_benchmark.py`, NEW)
  - `SectorCircuitBenchmarkRunner`: Real Qiskit circuit execution per sector
  - `GPUQuantumBackend`: GPU/CPU auto-detection with cuStateVec support (RTX 6000 PRO 96GB)
  - Shor's algorithm circuits: N=15, 21, 35 real factoring + RSA-2048/3072/4096 extrapolation
  - ECC discrete log circuits: GF(2^4) demo + P-256/P-384/Ed25519/secp256k1 extrapolation
  - Grover's search circuits: 4-16 qubit real execution + AES-128/256 extrapolation
  - `RegevAlgorithmDemo`: Regev (2023) vs Shor resource comparison (JACM 2025)
  - `EnhancedNoiseSimulator`: 5 sector-specific noise profiles (medical_iot, datacenter,
    adversarial, constrained_device, lattice_correlated) with thermal relaxation and readout errors
  - HNDL circuit demonstration: Shor proof-of-concept attack sequence
  - Cross-sector circuit-verified risk ranking
  - AES extrapolation: CCQC 2025 (-45.2% FDW), ASIACRYPT 2025 (T-depth=30)
  - ECC extrapolation: Roetteler 2017 + arXiv:2503.02984 (March 2025)

- **7 New API Endpoints (Quantum Circuit Benchmarks)**
  - `POST /benchmarks/sector/{sector}/circuit-benchmark` — Per-sector real circuit benchmark
  - `POST /benchmarks/sector-all/circuit-benchmark` — All 5 sectors circuit comparison
  - `POST /quantum/circuit/shor-demo` — Shor factoring circuit demo
  - `POST /quantum/circuit/ecc-dlog-demo` — ECC discrete log circuit demo
  - `POST /quantum/circuit/grover-demo` — Grover search circuit demo
  - `GET /quantum/circuit/regev-comparison` — Regev vs Shor resource comparison
  - `GET /quantum/circuit/gpu-status` — GPU/CPU quantum simulation backend status

- **WebUI Circuit Benchmark Panel (NEW)**
  - "Real Quantum Circuit Benchmark" button (emerald) per sector
  - "All-Sector Circuit Comparison" button (cyan)
  - GPU/CPU status badge, circuit count, execution time display
  - Shor circuit results table (N, factors, qubits, depth, time)
  - ECC discrete log results with curve extrapolation
  - Grover circuit results with AES-128/256 extrapolation cards
  - Regev vs Shor resource comparison table
  - Sector noise profile analysis (ideal vs noisy fidelity)
  - HNDL circuit demonstration with attack sequence
  - Overall circuit-verified risk assessment

- **Quantum Security Infographic** (`docs/infographic.html`, NEW)
  - Standalone HTML infographic with CSS animations
  - 7 sections: sector threat map, Q-Day timeline, Grover vs AES, circuit benchmarks,
    migration strategies, HNDL threat windows, 2026 recommendations

- **12 New Tests (Sector Circuit Benchmarks)**
  - `test_gpu_backend_detection`: GPU/CPU capabilities
  - `test_shor_circuit_n15_healthcare`: N=15 factoring (3×5)
  - `test_shor_circuit_n21_finance`: N=21 factoring + RSA extrapolation
  - `test_ecc_dlog_demo_blockchain`: GF(2^4) + P-256 extrapolation (2330 qubits)
  - `test_grover_4qubit_iot`: 4-qubit speedup demonstration
  - `test_grover_8qubit_finance`: 8-qubit + AES-128 (64-bit effective) / AES-256 (128-bit)
  - `test_regev_vs_shor_comparison`: Regev fewer gates at 2048-bit
  - `test_noise_profile_medical_iot`: Medical IoT noise degradation
  - `test_noise_profile_datacenter`: Datacenter noise (higher fidelity)
  - `test_hndl_circuit_demo_healthcare`: CRITICAL HNDL with Shor PoC
  - `test_all_sectors_circuit_benchmark`: All 5 sectors complete
  - `test_circuit_benchmark_has_all_keys`: Result structure validation

- **GL Scheme Integration (NEW)**
  - `src/gl_scheme_engine.py`: GL (Gentry-Lee) 5th generation FHE engine wrapper
  - `GLSchemeEngine`: encrypt, decrypt, matrix_multiply, hadamard, transpose, conjugate
  - `GLCKKSHybridEngine`: Combined GL + CKKS for matrix and vector operations
  - `GLPrivateInference`: 2-party private inference using GL native matrix multiplication
  - O(1) matrix multiply vs CKKS O(n) rotations — significant speedup for ML inference
  - Security assessment: GL inherits CKKS NTT side-channel surface (arXiv:2505.11058)
  - Referenced: RhombusEnd2End_HEonGPU GPU-accelerated 2PC, DESILO FHE GLEngine API

- **3 New GL Scheme API Endpoints**
  - `GET /fhe/gl-scheme/info`: GL capabilities and supported shapes
  - `GET /fhe/gl-scheme/security`: GL security info, known vulnerabilities, CKKS comparison
  - `GET /mpc-he/gl-inference/info`: GL private inference capabilities

- **18 New Tests (133 → 151)**
  - TestGLSchemeEngine: GL info, config, shapes, security (5 tests)
  - TestGLPrivateInference: info, protocol_info, security_notes, references (4 tests)
  - TestGLSideChannelAssessment: assess_all, inherited risks, key findings (3 tests)
  - TestQuantumThreatGLScheme: PQC comparison, security details, resistant list (3 tests)
  - TestSectorBenchmarkGL: MPC-FHE includes GL status, metadata (2 tests)
  - TestExtendedFactorization: test_shor_factoring_221 (N=221 = 13×17) (1 test)

### Changed
- Updated version to 3.2.0 across all 14 files
- DEFAULT_EC_OVERHEAD reduced from 1000 to 500 (2025 moderate estimate)
- BKZ improvement correction: -3.5 bits per Zhao & Ding (2025)
- NIST verification now uses classical Core-SVP (0.292*β) for level determination
- Quantum Core-SVP (0.257*β - 3.5) reported as supplementary information
- Qiskit-Aer noise model integration for depolarizing channels

### References (Key Sources for v3.2.0 — 50+ Citations)

**NIST Standards & Guidance:**
- NIST FIPS 203 (ML-KEM), FIPS 204 (ML-DSA), FIPS 205 (SLH-DSA) — August 2024
- NIST FIPS 203/204 Errata — February 2026 (minor corrections to both standards)
- NIST FIPS 206 (FN-DSA/FALCON) — Initial Public Draft pending internal clearance, ~666 byte signatures. Final standard expected late 2026/early 2027.
- NIST IR 8545 (Mar 2025): HQC selected as 4th-round code-based KEM. Draft standard expected early 2026, final 2027.
- NIST IR 8547 — Transition to PQC Standards (still DRAFT as of March 2026). Deprecate 112-bit by 2031, all quantum-vulnerable by 2035.
- NIST SP 800-227 — KEM operational guidance (Finalized September 18, 2025). Covers composite KEM, X-Wing KEM (ML-KEM + X25519), ephemeral key one-time use.
- NIST CSWP 39 — Cryptographic Agility (Finalized December 19, 2025). Maturity model, CBOM practices, policy-mechanism separation.
- NIST CSWP 48 — PQC Migration Mappings to CSF 2.0 and SP 800-53 (IPD September 18, 2025).
- NIST Additional Signature Onramp Round 2 (Oct 2024): 14 candidates — CROSS, FAEST, HAWK, LESS, MAYO, Mirath, MQOM, PERK, QR-UOV, RYDE, SDitH, SNOVA, SQIsign, UOV.
- CNSA 2.0 (May 2025 update): Dec 2025 CNSA 1.0 sunset, Jan 2027 mandatory, 2030 full PQC migration.

**Shor Algorithm Resource Estimation:**
- Gidney & Ekerå (2021): 20M physical qubits, Quantum 5, 433
- Chevignard et al. (2024): 4M physical qubits, ePrint 2024/222, CRYPTO 2025
- Gidney (May 2025): Magic state cultivation → ~1M physical qubits, arXiv:2505.15917
- Pinnacle Architecture (Feb 2026): QLDPC codes → ~100K physical qubits
- Q-Day median estimate: 2029-2032 (ECC falls before RSA)

**Lattice Cryptography & Quantum Sieving:**
- Dutch team (Oct 2025): Quantum sieve exponent 0.3098 → 0.2846 (~8% improvement, ~2^25 theoretical speedup at d=1000)
- Zhao & Ding (PQCrypto 2025): BKZ improvements → 3-4 bit security reduction
- Li & Nguyen (Journal of Cryptology 38, 2025): First rigorous dynamic BKZ analysis
- BDGL sieve optimality (Jan 2026): NNS paradigm proven optimal
- Ducas, Engelberts & Perthuis (ASIACRYPT 2025): Module-lattice reduction prediction
- Ducas & Loyer (Oct 2025): Dense Sublattice approach ruled out (No-Go for cryptanalysis)
- VERDE AI cryptanalysis (2025): Transformer-based red-team for lattice schemes, 30% faster training vs SALSA

**Side-Channel Attacks:**
- Berzati et al. (CASCADE 2025, LNCS 15952): ML-KEM SPA key recovery in 30s, 100% success rate
- Nagpal et al. (SAC 2025): RNR countermeasure for ML-KEM NTT (62.8% overhead)
- ML-DSA rejection sampling key recovery (TCHES 2025, Vol. 2025 No. 4, pp. 817-847)
- ML-DSA factor-graph key recovery from rejected + valid signatures (ePrint 2025/582)
- ML-DSA attack on y in masked impl (ePrint 2025/276)
- ML-DSA CPA attack on hardware (HOST 2025, ePrint 2025/009)
- ML-DSA implicit hint attack generalized from BLISS (SAC 2025, LNCS 16207)
- ML-DSA template attack (DATE 2026, ePrint 2026/056)
- ML-DSA/ML-KEM higher-order non-profiled SCA (IACR CiC 2025)
- arXiv:2505.11058 (May 2025): CKKS NTT neural network SPA (98.6% key extraction)
- CEA 2025: Threshold FHE CPAD attack, key recovery < 1 hour without smudging noise
- PKC 2025: CKKS Noise-Flooding key recovery (non-worst-case noise estimation)
- CPAD impossibility for HELLHO schemes (ePrint 2026/203): fundamental limitation for BFV/BGV/CKKS
- Scheme switching attacks — PEGASUS (ePrint 2026/285): key recovery via CKKS-to-FHEW switching
- EM fault injection on ML-KEM (2025): 89.5% success rate on ARM Cortex-M4
- GlitchFHE (USENIX Security 2025): Single corrupted RNS limb breaks FHE confidentiality

**Quantum Hardware:**
- IBM Quantum (Mar 2026): Kookaburra 1,386-qubit processor, 4,158 qubits linked (3 chips). qLDPC codes reduce overhead up to 90%.
- IBM Roadmap: Starling (2029, ~200 logical qubits, 100M gates), Blue Jay (2033, billion-gate, 2000+ logical qubits)
- Google Quantum AI: Willow (105 qubits, below-threshold QEC), Quantum Echoes (Oct 2025, 13,000x classical)
- Microsoft Majorana 1 (Feb 2025): 8 topological qubits, topoconductor material. Unvalidated — 2018 paper retracted.
- Quantinuum Helios (Nov 2025): 98 physical qubits, 94 logical GHZ, 48 fully error-corrected (2:1 encoding), 50 error-detected. Sol (2027), Apollo (2029).
- Magic state distillation: optimal scaling gamma=0 (Nature Physics Nov 2025), QuEra first experimental (Nature Jul 2025), low-cost 53-qubit (npj QI 2026)
- Constant-overhead magic state injection into qLDPC codes (arXiv:2505.06981, May 2025)

**FHE & PQC Integration:**
- Gentry & Lee (2025): GL scheme, ePrint 2025/1935 (5th gen FHE for matrix arithmetic)
- FHE.org 2026 Taipei (Mar 7, 2026): GL scheme announcement; sub-ms TFHE bootstrapping on GPU
- DESILO FHE v1.10.0 (Feb 11, 2026): GLEngine API for matrix FHE
- OpenFHE v1.5.0 (Feb 26, 2026): BFV/BGV/CKKS/TFHE/LMKCDEY with bootstrapping
- TFHE-rs v1.5.0 (Jan 2026): 42% faster ZK verification, MultiBit blind rotation
- Theodosian (Dec 2025): 1.45-1.83x improvement over Cheddar via memory-hierarchy optimization
- FHE GPU acceleration: Cheddar (ASPLOS 2026), WarpDrive (HPCA 2025, 73% instruction reduction), CAT (2173x speedup over CPU)
- Arbitrary-Threshold FHE (USENIX Security 2025): O(N^2+K) complexity, 3.83-15.4x speedup for 1000-party
- NIST MPTS 2026 Workshop (Jan 2026): Dedicated FHE session for threshold standardization (NIST IR 8214C category S5)
- RhombusEnd2End_HEonGPU: GPU-accelerated 2PC inference
- Google HEIR project: GL scheme investigation (GitHub Issue #2408)

**Migration & Compliance:**
- EU PQC Roadmap (Jun 2025): National plans by end 2026, hybrid pilots 2026-2027, critical infra by 2030, full by 2035. EU Quantum Act expected Q2 2026.
- UK NCSC (Mar 2025): 3-phase roadmap — Phase 1 (by 2028) discover, Phase 2 (2028-2031) upgrade, Phase 3 (2031-2035) complete.
- Japan CRYPTREC: 2035 target, NEDO PQC program with PQShield/AIST/Mitsubishi/UTokyo.
- Hybrid TLS: Only 8.6% of top 1M websites support PQC (F5 Labs, Jun 2025). Top 100: 42%. Banking: 3%.
- Ubuntu 26.04 LTS (Apr 2026): PQC enabled by default in OpenSSH/OpenSSL
- SNDL/HNDL active threat: DHS, UK NCSC, ENISA, Australian ACSC confirm adversaries harvesting encrypted data now.
- Supply chain risk: PQC library supply chains identified as attack surface (Feb 2026 analysis)

**Other:**
- JVG Algorithm (Mar 2026): Debunked quantum factoring claims (Aaronson)
- Qiskit 2.3.1 (Mar 2026) + Aer 0.17.2 verified compatible

## [3.1.0] - 2026-03-18

### Added
- **Quantum Algorithm Verification (Qiskit AerSimulator)**
  - `src/quantum_verification.py` - Real quantum circuit simulation module
  - `ShorCircuitVerifier` - Shor's algorithm with QFT-based period finding (N=15, 21, 35)
  - `GroverCircuitVerifier` - Grover's search with amplitude amplification (3-20 qubits)
  - `NISTLevelVerifier` - Lattice parameter BKZ/Core-SVP analysis for ML-KEM and ML-DSA
  - Resource extrapolation from small circuits to RSA-2048 and AES-256

- **Sector-Specific Benchmarks**
  - `src/sector_benchmarks.py` - Real PQC+FHE benchmarks for 5 industry sectors
  - Healthcare (HIPAA): Patient record encryption, FHE vital signs, medical IoT
  - Finance (PCI-DSS/SOX): Transaction batch, trade settlement, key rotation
  - Blockchain: ML-DSA-44/65/87 throughput, batch verification, full TX pipeline
  - IoT: ML-KEM-512 vs 768 at varying payload sizes (64B-4KB)
  - MPC-FHE: Engine setup, encrypted computation, 2-party inference

- **New API Endpoints (5 endpoints)**
  - `POST /quantum/verify/shor` - Real Shor's circuit execution
  - `POST /quantum/verify/grover` - Real Grover's circuit execution
  - `GET /quantum/verify/nist-levels` - NIST level verification
  - `GET /benchmarks/sector/{sector}` - Per-sector benchmarks
  - `GET /benchmarks/sector-all` - All-sector benchmarks

- **WebUI Enhancements**
  - Quantum Circuit Verification section in Quantum Threat tab
  - Shor's algorithm circuit demo with measurement results display
  - Grover's algorithm demo with amplitude amplification bar chart
  - NIST level verification table with pass/fail status
  - New "Sector Benchmarks" tab with per-sector benchmark execution

- **21 New Tests** (67 → 88 total)
  - `TestShorVerification` (5 tests): factoring 15/21, QFT verification, RSA-2048 extrapolation
  - `TestGroverVerification` (6 tests): 3/4/5-qubit search, probability evolution, AES extrapolation
  - `TestNISTLevelVerification` (5 tests): ML-KEM/DSA verification, ordering, serialization
  - `TestSectorBenchmarks` (5 tests): healthcare, finance, blockchain, IoT, serialization

### Changed
- Updated version to 3.1.0 across all files
- Added Qiskit 2.3.1 + qiskit-aer 0.17.2 to dependencies
- Version numbers synchronized across pyproject.toml, __init__.py, api/server.py

## [2.3.5] - 2025-12-30

### Added
- **X25519 + ML-KEM Hybrid Key Exchange**
  - `POST /pqc/hybrid/keypair` - Generate hybrid keypair
  - `POST /pqc/hybrid/encapsulate` - Hybrid encapsulation (sender)
  - `POST /pqc/hybrid/decapsulate` - Hybrid decapsulation (receiver)
  - `GET /pqc/hybrid/compare` - Algorithm comparison
  - `GET /pqc/hybrid/migration-strategy` - Enterprise migration roadmap
  - `GET /pqc/hybrid/keypairs` - List stored keypairs

- **Web UI Hybrid Migration Tab**
  - Interactive 4-phase migration timeline visualization
  - Live X25519 + ML-KEM demo with step-by-step logging
  - Algorithm comparison table (Classical vs Hybrid vs PQC)
  - Security analysis and HNDL protection explanation

- **Kubernetes Helm Chart**
  - Production-ready deployment with HPA (2-10 replicas)
  - GPU worker deployment with NVIDIA device plugin
  - Redis cache integration (Bitnami dependency)
  - Prometheus and Grafana integration
  - NetworkPolicy for security isolation
  - PodDisruptionBudget for high availability
  - Ingress with TLS termination
  - ConfigMap for cryptographic parameters

- **Monitoring and Observability**
  - Prometheus ServiceMonitor configuration
  - Pre-configured alerting rules:
    - PQCFHEHighErrorRate (error rate > 5%)
    - PQCFHEHighLatency (p95 > 5s)
    - PQCFHEPodNotReady (pods not ready)
    - PQCFHESlowEncryption (encrypt > 10s)
    - PQCFHEGPUMemoryHigh (GPU memory > 90%)

- **File-Based Logging**
  - Rotating log files (10MB max, 5 backups)
  - Separate log files:
    - `pqc_fhe_server.log` - All logs
    - `pqc_fhe_error.log` - Errors only
    - `pqc_fhe_access.log` - HTTP access logs
  - Configurable via LOG_LEVEL environment variable

- **IETF Compliance**
  - Follows draft-ietf-tls-ecdhe-mlkem pattern for TLS 1.3
  - SHA-256 combination of shared secrets

### Changed
- Updated API version to 2.3.5
- Enhanced Swagger documentation with hybrid endpoints
- Web UI now has 5 tabs (added Hybrid Migration)
- Comprehensive README with K8s and monitoring docs
- Technical reports updated (PDF and Word)

## [2.3.4] - 2025-12-30

### Fixed
- Web UI: Healthcare example missing `addLog` function definition (JS ReferenceError)
- API Server: Healthcare demo numpy array boolean check error (ValueError)
- Ethereum RPC: Added Ankr (`rpc.ankr.com/eth`) as primary endpoint (no API key)
- Ethereum RPC: Better error handling for hex parsing and empty responses
- VitalDB: Improved numpy array handling for vital signs data
- VitalDB: Proper fallback when library not installed

### Changed
- RPC endpoint priority: Ankr > PublicNode > Cloudflare > DRPC > 1RPC
- Increased RPC timeout from 10s to 15s for reliability
- Added detailed logging for successful RPC connections

### Added
- Technical Report v2.3.4 (18 pages) with comprehensive documentation
  - Multi-platform installation guide (Debian/Ubuntu, Fedora/RHEL, Arch, macOS)
  - liboqs-python build instructions (automatic and manual options)
  - Complete References section with 12 academic citations
  - KeepTogether for tables (prevents page splits)
  - Proper code block formatting with Preformatted style

## [2.3.3] - 2025-12-30

### Fixed
- VitalDB API UTF-8 BOM handling (decode with `utf-8-sig`)
- Etherscan V1 API deprecation: Migrated to public Ethereum RPC endpoints
  - Primary: cloudflare-eth.com
  - Fallback: publicnode.com, llamarpc.com
- No API key required for blockchain data fetching

### Changed
- Blockchain data source now uses standard Ethereum JSON-RPC
- Multiple RPC endpoint fallback for reliability

## [2.3.2] - 2025-12-30

### Fixed
- VitalDB API gzip response handling (`'utf-8' codec can't decode byte 0x8b` error)
- FHE multiply TypeError when using scalar multiplication (removed erroneous relin key)
- Healthcare demo mean calculation (now correctly computes average)

### Changed
- `multiply()` method now auto-detects scalar vs ciphertext multiplication
- Healthcare demo uses proper mean formula: `sum(values * (1/n))`
- Live data fetcher handles gzip-compressed API responses

## [2.3.1] - 2025-12-30

### Added
- Live data fetching from external APIs (VitalDB, Yahoo Finance, UCI, Etherscan)
- `api/live_data_fetcher.py` module for real-time data retrieval
- LIVE/Embedded status indicators in Web UI
- Automatic fallback to embedded samples when APIs unavailable

### Changed
- Enterprise endpoints now attempt live API calls first
- Web UI shows data source status (LIVE green badge when live data)
- Sign/Verify endpoints now properly pass algorithm parameter

### Fixed
- HTTP 500 error in blockchain signing demo (algorithm parameter not passed)
- Sign endpoint tuple unpacking for signature return value
- Verify endpoint algorithm handling

## [2.3.0] - 2025-12-30

### Added
- Real data sources with full academic citations
- Healthcare: VitalDB Open Dataset integration (DOI: 10.1038/s41597-022-01411-5)
- Finance: Yahoo Finance API with real stock prices (yfinance library)
- IoT: UCI ML Repository power consumption dataset (DOI: 10.24432/C52G6F)
- Blockchain: Etherscan API with real Ethereum transaction references
- GET /enterprise/citations endpoint for all data source citations
- Data verification methods with SHA256 integrity checks
- Clinical reference ranges from AHA, WHO, CDC guidelines

### Changed
- Enterprise data module completely rewritten with citation support
- All enterprise endpoints now return data_source and verification fields
- Updated API documentation with data source information
- Technical report updated with academic references

### Fixed
- Proper attribution for all external data sources
- License compliance for CC BY-NC-SA 4.0 (VitalDB) and CC BY 4.0 (UCI)

## [2.2.0] - 2025-12-29

### Added
- Multi-algorithm PQC support (ML-KEM-512/768/1024, ML-DSA-44/65/87)
- Algorithm selection API endpoints
- Enterprise data verification examples
- Algorithm comparison endpoint
- Web UI algorithm selectors

### Changed
- PQCManager supports dynamic algorithm selection
- Updated Web UI with algorithm dropdown menus

## [2.1.2] - 2025-12-29

### Fixed
- ML-DSA-65 signature size validation (3309 bytes)
- Web UI API path corrections
- Technical report table layouts

## [2.1.0] - 2025-12-28

### Added
- RealPQCManager using liboqs-python
- Swagger UI integration guide
- Smart Default feature for API testing
- React-based Web UI with crypto simulations
- Enterprise examples (Healthcare, Finance, IoT, Blockchain)

### Removed
- MockPQCManager (replaced with real implementation)

## [2.0.0] - 2025-12-27

### Added
- FastAPI REST API server
- DESILO FHE integration with GPU support
- WebSocket server for real-time operations
- Comprehensive API documentation

### Changed
- Complete architecture redesign
- Modular component structure

## [1.0.0] - 2025-12-26

### Added
- Initial PQC-FHE integration implementation
- Basic Kyber/Dilithium support
- FHE operations (encrypt, decrypt, add, multiply)
- CLI interface
