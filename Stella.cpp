/* (c) 2017-present Pttn and contributors (https://riecoin.xyz/rieMiner)
(c) 2018-2020 Michael Bell/Rockhawk (CPUID tools and Avx detection, assembly optimizations, improvements of work management between threads, and some more) (https://github.com/MichaelBell/) */

#include "Stella.hpp"
#include <cstdio>
#include <cstdlib>
#if defined(__linux__)
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace Stella {
SysInfo::SysInfo() : _os("Unknown/Unsupported"), _cpuArchitecture("Unknown") {
#if defined(__linux__)
	_os = "Linux";
#elif defined(_WIN32)
	_os = "Windows";
#endif
#if defined(__x86_64__)
	_cpuArchitecture = "x64";
#elif defined(__i386__)
	_cpuArchitecture = "x86";
#elif defined(__aarch64__)
	_cpuArchitecture = "Arm64";
#elif defined(__arm__)
	_cpuArchitecture = "Arm";
#endif
}

// Below this size, the usual allocation is used (and the memory is zeroed by the calling thread).
constexpr size_t largeAllocThreshold(2097152);
#if defined(__linux__) && defined(MADV_HUGEPAGE)
static bool hugePagesWanted() { // RIEMINER_HUGEPAGES=0 disables the request for Transparent Huge Pages (for benchmarking).
	static const bool wanted([]() {
		const char* value(std::getenv("RIEMINER_HUGEPAGES"));
		return value == nullptr || std::string(value) != "0";
	}());
	return wanted;
}
#endif
void* largeAlloc(const size_t bytes, const bool zeroed) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
	if (bytes >= largeAllocThreshold) {
		const size_t alignment(2097152), length((bytes + alignment - 1) & ~(alignment - 1));
		void* mapping(mmap(nullptr, length + alignment, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
		if (mapping == MAP_FAILED) return nullptr;
		const uintptr_t start(reinterpret_cast<uintptr_t>(mapping)), aligned((start + alignment - 1) & ~(alignment - 1));
		if (aligned > start) munmap(mapping, aligned - start);
		if (start + alignment > aligned) munmap(reinterpret_cast<void*>(aligned + length), start + alignment - aligned);
		if (hugePagesWanted())
			madvise(reinterpret_cast<void*>(aligned), length, MADV_HUGEPAGE); // If refused, normal pages are used.
		return reinterpret_cast<void*>(aligned);
	}
#endif
	void* pointer(::operator new(std::max<size_t>(bytes, 1), std::align_val_t(64), std::nothrow));
	if (pointer != nullptr && zeroed) memset(pointer, 0, bytes);
	return pointer;
}
void largeFree(void* pointer, const size_t bytes) {
	if (pointer == nullptr) return;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
	if (bytes >= largeAllocThreshold) {
		munmap(pointer, (bytes + 2097151) & ~static_cast<size_t>(2097151));
		return;
	}
#endif
	(void) bytes;
	::operator delete(pointer, std::align_val_t(64));
}

// Asks for the pages of a large allocation (not touched yet) to be taken from the given Numa node when it has free memory (Linux). The automatic Numa balancing of the kernel
// then also leaves this memory where it is, rather than moving it towards whichever thread used it last.
void largePreferNode(void* pointer, const size_t bytes, const uint32_t node) {
#if defined(__linux__) && defined(SYS_mbind)
	if (pointer == nullptr || bytes < largeAllocThreshold || node >= 1024) return;
	unsigned long nodes[1024/(8*sizeof(unsigned long))] = {0};
	nodes[node/(8*sizeof(unsigned long))] |= 1UL << (node % (8*sizeof(unsigned long)));
	syscall(SYS_mbind, pointer, (bytes + 2097151) & ~static_cast<size_t>(2097151), 1 /* MPOL_PREFERRED */, nodes, 1025UL, 0U); // If refused, the first thread writing to a page decides.
#else
	(void) pointer;
	(void) bytes;
	(void) node;
#endif
}

std::vector<uint64_t> generatePrimeTable(const uint64_t limit) {
	if (limit < 2) return {};
	std::vector<uint64_t> compositeTable(limit/128ULL + 1ULL, 0ULL); // Booleans indicating whether an odd number is composite: 0000100100101100...
	for (uint64_t f(3ULL) ; f*f <= limit ; f += 2ULL) { // Eliminate f and its multiples m for odd f from 3 to square root of the limit
		if (compositeTable[f >> 7ULL] & (1ULL << ((f >> 1ULL) & 63ULL))) continue; // Skip if f is composite (f and its multiples were already eliminated)
		for (uint64_t m((f*f) >> 1ULL) ; m <= (limit >> 1ULL) ; m += f) // Start eliminating at f^2 (multiples of f below were already eliminated)
			compositeTable[m >> 6ULL] |= 1ULL << (m & 63ULL);
	}
	std::vector<uint64_t> primeTable(1, 2);
	for (uint64_t i(1ULL) ; (i << 1ULL) + 1ULL <= limit ; i++) { // Fill the prime table using the composite table
		if (!(compositeTable[i >> 6ULL] & (1ULL << (i & 63ULL))))
			primeTable.push_back((i << 1ULL) + 1ULL); // Add prime number 2i + 1
	}
	return primeTable;
}

// n mod p for a positive n. mpz_tdiv_ui takes an unsigned long, which only has 32 bits on Windows: mpn_mod_1 is used instead when the limbs can hold p.
static inline uint64_t remainderU64(const mpz_class &n, const uint64_t p) {
	if (sizeof(mp_limb_t) >= sizeof(uint64_t))
		return mpn_mod_1(n.get_mpz_t()->_mp_d, static_cast<mp_size_t>(mpz_size(n.get_mpz_t())), static_cast<mp_limb_t>(p));
	return mpz_tdiv_ui(n.get_mpz_t(), p);
}

// Prime numbers up to the limit with a segmented sieve of Eratosthenes run by all the threads, stored directly in the compact tables: _primes32, and for the primes >= 2^32,
// _primes64Low with _primes64RangeStarts. The segments are sieved twice: first to count the primes of each one, which tells where they go in the tables, then to store them.
// As before, the last prime is dropped if their number is odd. Returns false if the memory could not be allocated.
bool Instance::_generatePrimes(const uint64_t limit) {
	constexpr uint64_t segmentSize(8388608), segmentOdds(segmentSize/2ULL), segmentWords(segmentOdds/64ULL), segmentsPerRange(4294967296ULL/segmentSize); // A segment covers 2^23 numbers: 2^22 odd ones, 512 KiB
	const uint64_t nSegments(limit/segmentSize + 1ULL);
	uint64_t root(std::sqrt(static_cast<double>(limit)));
	while (root*root <= limit) root++;
	const std::vector<uint64_t> basePrimes(generatePrimeTable(root)); // All the primes whose square is <= limit, and maybe a few more
	std::vector<uint64_t> segmentStarts(nSegments + 1ULL, 0ULL);
	// Bit i of a segment is for the number start + 2i + 1 and is set if it is composite (or larger than the limit).
	const auto sieveSegment([&](const uint64_t segment, uint64_t *bits) {
		const uint64_t start(segment*segmentSize), end(start + segmentSize);
		memset(bits, 0, sizeof(uint64_t)*segmentWords);
		for (uint64_t k(1) ; k < basePrimes.size() ; k++) {
			const uint64_t q(basePrimes[k]);
			if (q*q >= end) break;
			uint64_t m(std::max<uint64_t>(q*q, ((start + q - 1ULL)/q)*q)); // First odd multiple of q to eliminate in the segment
			if ((m & 1ULL) == 0ULL) m += q;
			for (uint64_t i((m - start) >> 1) ; i < segmentOdds ; i += q)
				bits[i >> 6] |= 1ULL << (i & 63ULL);
		}
		if (segment == 0) bits[0] |= 1ULL; // 1 is not prime
		if (end > limit + 1ULL) {
			for (uint64_t i((limit - start + 1ULL)/2ULL) ; i < segmentOdds ; i++)
				bits[i >> 6] |= 1ULL << (i & 63ULL);
		}
	});
	const auto forEachSegment([&](const std::function<void(const uint64_t, uint64_t*)> &function) {
		std::atomic<uint64_t> next(0);
		std::vector<std::thread> threads;
		for (uint16_t j(0) ; j < _threads ; j++) {
			threads.push_back(std::thread([&, j]() {
				CpuInfo::applyThreadPlacement(j, _threads);
				std::vector<uint64_t> bits(segmentWords);
				for (uint64_t segment(next.fetch_add(1)) ; segment < nSegments ; segment = next.fetch_add(1))
					function(segment, bits.data());
			}));
		}
		for (auto &thread : threads) thread.join();
	});
	forEachSegment([&](const uint64_t segment, uint64_t *bits) {
		sieveSegment(segment, bits);
		uint64_t count(segment == 0 ? 1 : 0); // 2
		for (uint64_t w(0) ; w < segmentWords ; w++)
			count += __builtin_popcountll(~bits[w]);
		segmentStarts[segment + 1ULL] = count;
	});
	for (uint64_t segment(0) ; segment < nSegments ; segment++)
		segmentStarts[segment + 1ULL] += segmentStarts[segment];
	uint64_t total(segmentStarts[nSegments]);
	if (total % 2 == 1) total--; // Needs to be even to use SIMD sieving optimizations
	const uint64_t n32(std::min(total, segmentStarts[std::min(nSegments, segmentsPerRange)]));
	try {
		_primes32.resize(n32);
		_primes64Low.resize(total - n32);
	}
	catch (std::bad_alloc& ba) {
		return false;
	}
	_primes64RangeStarts.clear();
	for (uint64_t high(0) ; high <= (limit >> 32) + 1ULL ; high++)
		_primes64RangeStarts.push_back(std::max(n32, std::min(total, segmentStarts[std::min(nSegments, high*segmentsPerRange)])) - n32);
	forEachSegment([&](const uint64_t segment, uint64_t *bits) {
		sieveSegment(segment, bits);
		const uint64_t start(segment*segmentSize);
		uint64_t index(segmentStarts[segment]);
		const auto store([&](const uint64_t prime) {
			if (index >= total) return;
			if (index < n32) _primes32[index] = static_cast<uint32_t>(prime);
			else _primes64Low[index - n32] = static_cast<uint32_t>(prime);
			index++;
		});
		if (segment == 0) store(2);
		for (uint64_t w(0) ; w < segmentWords ; w++) {
			for (uint64_t word(~bits[w]) ; word != 0 ; word &= word - 1ULL)
				store(start + 2ULL*(64ULL*w + __builtin_ctzll(word)) + 1ULL);
		}
	});
	return true;
}

#ifdef __SSE2__
#include "external/gmp_util.h"

#ifdef STELLA_X64
// Fermat Test implementation used for the candidates: 52 (AVX-512 IFMA, 52 bit limbs), 512 (AVX-512 F, 28 bit limbs), 28 (AVX2, 28 bit limbs), 0 (ISPC code, needs AVX2 and BMI2)
// or -1 (GMP, for processors without AVX2 or when the operating system did not enable the AVX registers).
// The fastest one that the processor supports is chosen. For benchmarking, another one can be forced with the environment variable RIEMINER_FERMAT (52, 512, 28, ispc or gmp);
// a value that the processor does not support is ignored, with the warning returned in the string.
static int fermatTestKind(std::string *warning = nullptr) {
	const int best(sysInfo.hasAVX512IFMA() ? 52 : (sysInfo.hasAVX512() ? 512 : (sysInfo.hasAVX2() ? 28 : -1)));
	const char* forced(std::getenv("RIEMINER_FERMAT"));
	if (forced == nullptr) return best;
	const std::string value(forced);
	if (value == "gmp") return -1;
	if (value == "ispc" && sysInfo.hasAVX2() && sysInfo.hasBMI2()) return 0;
	if (value == "28" && sysInfo.hasAVX2()) return 28;
	if (value == "512" && sysInfo.hasAVX512()) return 512;
	if (value == "52" && sysInfo.hasAVX512IFMA()) return 52;
	if (warning != nullptr)
		*warning = "RIEMINER_FERMAT="s + value + " is unknown or not supported by this processor, ignored"s;
	return best;
}
static std::string fermatTestName(const int kind) {
	if (kind == 52) return "fermat52 (AVX-512 IFMA)"s;
	if (kind == 512) return "fermat28avx512 (AVX-512 F)"s;
	if (kind == 28) return "fermat28 (AVX2)"s;
	if (kind == 0) return sysInfo.hasAVX512() ? "ISPC (AVX-512 F)"s : "ISPC (AVX2)"s;
	return "GMP"s;
}
#endif
extern "C" {
	void rie_mod_1s_4p_cps(uint64_t *cps, uint64_t p);
	mp_limb_t rie_mod_1s_4p(mp_srcptr ap, mp_size_t n, uint64_t ps, uint64_t cnt, uint64_t* cps);
	mp_limb_t rie_mod_1s_2p_4times(mp_srcptr ap, mp_size_t n, uint32_t* ps, uint32_t cnt, uint64_t* cps, uint64_t* remainders); // Needs AVX
	mp_limb_t rie_mod_1s_2p_8times(mp_srcptr ap, mp_size_t n, uint32_t* ps, uint32_t cnt, uint64_t* cps, uint64_t* remainders); // Needs AVX2
}
// The rie_mod_1s_2p_Ntimes assembly follows the System V calling convention and uses xmm6-xmm15 as scratch registers.
// On Windows x64 they must be preserved by the callee, and the Windows prologue added by mod_1_2_avx_win.sed does not save them.
// Declaring them as clobbered right after the call makes the compiler save and restore them in the calling function.
#if defined(_WIN32) && defined(__x86_64__)
#define CLOBBER_XMM6_TO_15 asm volatile("" : : : "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15")
#else
#define CLOBBER_XMM6_TO_15
#endif
#else
uint64_t mulMod(uint64_t a, uint64_t b, const uint64_t c) { // (ab) % c without assembly optimizations
	if (c <= 0xFFFFFFFFULL) { // The product of the reduced numbers fits in 64 bits, which avoids the much slower division of a 128 bit number
		if (a >= c) a %= c;
		if (b >= c) b %= c;
		return (a*b) % c;
	}
#ifdef __SIZEOF_INT128__
	return (static_cast<__uint128_t>(a)*b) % c;
#else
	mpz_class tmp;
	mpz_set_ui(tmp.get_mpz_t(), a);
	mpz_mul_ui(tmp.get_mpz_t(), tmp.get_mpz_t(), b);
	return mpz_tdiv_ui(tmp.get_mpz_t(), c);
#endif
}
#endif

constexpr uint64_t nPrimesTo2p32(203280221);
constexpr uint32_t flushPieceSize(1024); // The staged factors are distributed by pieces of this number of entries
constexpr uint64_t localBufferSize(flushPieceSize + 16); // Entries in the local buffer of a bucket: a piece could go entirely to it, in addition to an incomplete line
constexpr uint32_t bucketChunkSize(512); // The Presieve Tasks reserve the room in the buckets (additionalFactorsToEliminate) by chunks of this number of entries
constexpr uint64_t presieveTasksPerThread(8); // Presieve Tasks per thread for the primes that go to the buckets
constexpr uint16_t maxSieveWorkers(64); // There is a noticeable performance penalty using Std Vector or Arrays so we are using Raw Arrays.
// Staging buffers of a thread for the Presieve Tasks. The primorial factors to eliminate found for a Sieve are first written one after the other in a small buffer (staged),
// which is distributed to the buckets of the Sieve Iterations when it is full. For each Sieve and Sieve Iteration, the thread owns a chunk of the bucket (cursors/cursorEnds)
// and a small local buffer (local/localPositions) from which full lines of 16 entries are written to the chunk.
struct PresieveBuffers {
	uint32_t *staged{nullptr}, *stagedCounts{nullptr}, *stagedFiltered{nullptr}, **cursors{nullptr}, **cursorEnds{nullptr}, *local{nullptr}, **localPositions{nullptr}, *spare{nullptr};
	uint64_t *wide{nullptr}; // Lane mode: factors to eliminate (among the ones of all the lanes) before they are staged for their lane
	uint64_t stride{0};
};
thread_local PresieveBuffers presieveBuffers;
thread_local uint16_t threadId(65535);
thread_local uint32_t threadGroup(0);

// Test instrumentation, enabled with the environment variable RIEMINER_SIEVEDUMP=<file>, in order to compare the results of different sieve implementations.
// A line is appended to the file for every Sieve Iteration: Job number, Sieve, Sieve Iteration, number of candidates, and hashes of the factors table after the sieving
// for different classes of prime numbers (see _processSieveDense), for all the primes < denseLimit, and at the end (before the extraction of the candidates).
// Also printed to the standard error output: for every Sieve Iteration, another hash of the final table, and for every job and Sieve the number and an order independent
// hash of the factors to eliminate found by the Presieve Tasks for the primes >= denseLimit (before they are filtered and stored in the buckets).
static const char* const sieveDumpFile(std::getenv("RIEMINER_SIEVEDUMP"));
static const bool sieveDump(sieveDumpFile != nullptr);
static const bool jobTimes(std::getenv("RIEMINER_JOBTIMES") != nullptr); // Prints the time spent by all the threads in each kind of task and in some parts of them for every job
enum Phase {PhaseFirstFactors, PhaseOtherFactors, PhaseFlush, PhaseDenseSieve, PhaseBuckets, PhaseLaneFilter, PhaseFlushFilter, nPhases};
static std::atomic<uint64_t> phaseTimes[nPhases];
static inline uint64_t phaseClock() {return jobTimes ? std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count() : 0ULL;}
static std::atomic<uint64_t> sieveDumpCounts[maxSieveWorkers], sieveDumpSums[maxSieveWorkers];
static std::mutex sieveDumpMutex;
static inline uint64_t sieveDumpMix(uint64_t x) {
	x *= 0x9E3779B97F4A7C15ULL; x ^= x >> 32; x *= 0xD6E8FEB86659FD93ULL; x ^= x >> 29;
	return x;
}
static uint64_t sieveDumpHash(const uint64_t *table, const uint64_t words) {
	uint64_t h(0x9E3779B97F4A7C15ULL);
	for (uint64_t i(0) ; i < words ; i++) {
		h ^= i == 0 ? (table[i] & ~1ULL) : table[i]; // The factor 0 is ignored, as only some implementations eliminate it before the factors of the buckets.
		h *= 0xFF51AFD7ED558CCDULL;
		h ^= h >> 29;
	}
	return h;
}
// To also compare the eliminations of classes of primes that would otherwise be hidden by the ones of the other primes (nearly all the factors are eliminated several times),
// each class is sieved alone in the emptied table, which is hashed, and the results are merged at the end.
static void sieveDumpClassDone(uint64_t *table, const uint64_t words, std::vector<uint64_t> &accumulated, uint64_t &classHash) {
	classHash = sieveDumpHash(table, words);
	for (uint64_t i(0) ; i < words ; i++) {
		accumulated[i] |= table[i];
		table[i] = 0;
	}
}
static void sieveDumpClassesMerge(uint64_t *table, const uint64_t words, const std::vector<uint64_t> &accumulated) {
	for (uint64_t i(0) ; i < words ; i++)
		table[i] |= accumulated[i];
}
// hashes: of the two classes and after the sieving for all the primes < denseLimit
static void sieveDumpWrite(const uint64_t jobNumber, const uint64_t jobKey, const uint32_t sieveId, const uint64_t iteration, const uint64_t *hashes, const uint64_t *table, const uint64_t words) {
	uint64_t candidates(0), mixHash(0);
	for (uint64_t i(0) ; i < words ; i++) {
		candidates += __builtin_popcountll(~table[i]);
		mixHash = sieveDumpMix(mixHash ^ table[i]);
	}
	const uint64_t hash(sieveDumpHash(table, words));
	std::lock_guard<std::mutex> lock(sieveDumpMutex);
	FILE *file(fopen(sieveDumpFile, "a"));
	if (file != nullptr) {
		fprintf(file, "%llu %u %llu %llu %016llx %016llx %016llx %016llx\n", static_cast<unsigned long long>(jobNumber), sieveId, static_cast<unsigned long long>(iteration), static_cast<unsigned long long>(candidates), static_cast<unsigned long long>(hashes[0]), static_cast<unsigned long long>(hashes[1]), static_cast<unsigned long long>(hashes[2]), static_cast<unsigned long long>(hash));
		fclose(file);
	}
	std::cerr << "SIEVEDUMP " << std::hex << jobKey << std::dec << " " << sieveId << " " << iteration << " " << candidates << " " << std::hex << mixHash << std::dec << std::endl;
}

void Instance::init(const Configuration &configuration) {
	_initMessages = {};
	if (_inited) {
		_initMessages.push_back("The miner is already initialized\n"s);
		return;
	}
	
	// By default, use every logical processor that the process is allowed to use: all the processor groups on Windows (machines with more than 64 logical processors),
	// and not more than the affinity mask or the Cgroup Cpu quota allow (taskset, containers...). See CpuInfo.
	_threads = configuration.threads;
	std::string threadsSource("config"s);
	if (_threads == 0) {
		uint32_t threads(CpuInfo::defaultThreads());
		threadsSource = CpuInfo::defaultThreadsSource();
		if (threads == 0) {
			threads = std::thread::hardware_concurrency();
			threadsSource = "auto"s;
		}
		if (threads == 0) {
			_initMessages.push_back("Could not detect number of Threads, setting to 1.\n"s);
			threads = 1;
		}
		_threads = std::min(threads, 65535U);
	}
	_useAvx = false;
	_useAvx2 = false;
	_fermatTest = -1;
	std::string fermatTestWarning;
#ifdef STELLA_X64
	_useAvx = sysInfo.hasAVX();
	_useAvx2 = sysInfo.hasAVX2();
	_useAvx512Presieve = sysInfo.hasAVX512();
	_useAvx2Presieve = sysInfo.hasAVX2() && sysInfo.hasFMA();
	_fermatTest = fermatTestKind(&fermatTestWarning);
	// For testing and benchmarking: RIEMINER_FERMATCODE=generic makes the batched Fermat Tests use their generic loops rather than the code specialized for each size,
	// and RIEMINER_CHECK=unbatched restores the Check Tasks that only use them for the first member of the tuples of full tasks (and GMP for the rest).
	const char *fermatCode(std::getenv("RIEMINER_FERMATCODE")), *checkMode(std::getenv("RIEMINER_CHECK"));
	const bool genericFermatCode(fermatCode != nullptr && std::string(fermatCode) == "generic");
	fermatTest52UseUnrolledCode(!genericFermatCode);
	fermatTest28UseFusedCode(!genericFermatCode);
	fermatTest28Avx512UseFusedCode(!genericFermatCode);
	_batchedChecks = !(checkMode != nullptr && std::string(checkMode) == "unbatched");
#endif
	
	_groups = CpuInfo::placementGroups();
	_tasks.setGroups(_groups);
	_presieveTasks.setGroups(_groups);
	_jobCount = 0;
	
	_pattern = configuration.pattern;
#ifdef RIEMINERCUDA
	_gpuFermatTest = configuration.gpuFermatTest;
	_gpuFermatTestId = configuration.gpuFermatTestId;
#endif
	std::transform(_pattern.begin(), _pattern.end(), std::back_inserter(_halfPattern), [](uint64_t n) {return n >> 1;});
	_patternMin = configuration.patternMin;
	_primeCountTarget = configuration.primeCountTarget;
	_primeCountMin = configuration.primeCountMin;
	_primorialOffsetsU64 = configuration.primorialOffsets;
	if (_primorialOffsetsU64.size() == 0) { // Set the default Primorial Offsets if not chosen (must be chosen if the chosen pattern is not hardcoded)
		auto defaultPrimorialOffsetsIterator(std::find_if(defaultConstellationData.begin(), defaultConstellationData.end(), [this](const auto& constellationData) {return constellationData.first == _pattern;}));
		if (defaultPrimorialOffsetsIterator == defaultConstellationData.end()) {
			_initMessages.push_back("No hardcoded Constellation Offsets chosen and no Primorial Offset set.\n"s);
			return;
		}
		_primorialOffsetsU64 = defaultPrimorialOffsetsIterator->second;
		// Optimized Primorial Offsets if available.
		if (configuration.initialBits < 2180 && (_pattern == std::vector<uint64_t>{0, 2, 4, 2, 4, 6, 2} || _pattern == std::vector<uint64_t>{0, 2, 4, 2, 4, 6, 2, 6} || _pattern == std::vector<uint64_t>{0, 2, 4, 2, 4, 6, 2, 6, 4} || _pattern == std::vector<uint64_t>{0, 2, 4, 2, 4, 6, 2, 6, 4, 2}))
			_primorialOffsetsU64 = {114023297140211ULL, 114189340938131ULL, 114355384736051ULL, 114521428533971ULL, 145799289681161ULL, 145844141558231ULL, 145888993435301ULL, 145933845312371ULL, 220452326319761ULL, 220469307413891ULL, 220486288508021ULL, 220503269602151ULL, 235290683530361ULL, 235367427477641ULL, 235444171424921ULL, 235520915372201ULL, 294911989246991ULL, 295129811972111ULL, 295347634697231ULL, 295565457422351ULL, 345279548696891ULL, 345390797864921ULL, 345502047032951ULL, 345613296200981ULL, 353247262660751ULL, 353395658218061ULL, 353544053775371ULL, 353692449332681ULL, 393391977659951ULL, 393554263173341ULL, 393716548686731ULL, 393878834200121ULL, 437171043550511ULL, 437359375794611ULL, 437547708038711ULL, 437736040282811ULL, 547374026909441ULL, 547566452933231ULL, 547758878957021ULL, 547951304980811ULL, 624475220164331ULL, 624728375797061ULL, 624981531429791ULL, 625234687062521ULL, 727343907387941ULL, 727564067888501ULL, 727784228389061ULL, 728004388889621ULL, 770217042177041ULL, 770410293094901ULL, 770603544012761ULL, 770796794930621ULL, 942173182708601ULL, 942393875821241ULL, 942614568933881ULL, 942835262046521ULL, 987033700014821ULL, 987192352739051ULL, 987351005463281ULL, 987509658187511ULL, 992287041033131ULL, 992305282156031ULL, 992323523278931ULL, 992341764401831ULL, 1196266900300931ULL, 1196331655791731ULL, 1196396411282531ULL, 1196461166773331ULL, 1363806213708551ULL, 1363923696714191ULL, 1364041179719831ULL, 1364158662725471ULL, 1504145477032811ULL, 1504390303845041ULL, 1504635130657271ULL, 1504879957469501ULL, 1506606424567241ULL, 1506633383579321ULL, 1506660342591401ULL, 1506687301603481ULL, 1547277513006761ULL, 1547538621604511ULL, 1547799730202261ULL, 1548060838800011ULL, 1551543396451661ULL, 1551708809259221ULL, 1551874222066781ULL, 1552039634874341ULL, 1554535163864141ULL, 1554630942026621ULL, 1554726720189101ULL, 1554822498351581ULL};
		else if (configuration.initialBits < 2180 && _pattern == std::vector<uint64_t>{0, 2, 6, 4, 2, 4, 2})
			_primorialOffsetsU64 = {226193845148639ULL, 226374233346629ULL, 226554621544619ULL, 226735009742609ULL, 301570107719129ULL, 301713410008259ULL, 301856712297389ULL, 302000014586519ULL, 443216221842839ULL, 443355092154419ULL, 443493962465999ULL, 443632832777579ULL, 594353915119409ULL, 594554524107989ULL, 594755133096569ULL, 594955742085149ULL, 602484187049189ULL, 602527797215789ULL, 602571407382389ULL, 602615017548989ULL, 620850037212269ULL, 621267059407859ULL, 621684081603449ULL, 622101103799039ULL, 631774346860829ULL, 632202123099719ULL, 632629899338609ULL, 633057675577499ULL, 638409170551289ULL, 638417212765469ULL, 638425254979649ULL, 638433297193829ULL, 652691407502999ULL, 652768901389469ULL, 652846395275939ULL, 652923889162409ULL, 715627356082349ULL, 715866860827829ULL, 716106365573309ULL, 716345870318789ULL, 751355932060829ULL, 751594040050949ULL, 751832148041069ULL, 752070256031189ULL, 847107141137429ULL, 847125608236079ULL, 847144075334729ULL, 847162542433379ULL, 850067287283309ULL, 850306665932819ULL, 850546044582329ULL, 850785423231839ULL, 963140918896139ULL, 963391264321469ULL, 963641609746799ULL, 963891955172129ULL, 1322395947238349ULL, 1322624640823469ULL, 1322853334408589ULL, 1323082027993709ULL, 1426366146255299ULL, 1426606782441089ULL, 1426847418626879ULL, 1427088054812669ULL, 1450867151696099ULL, 1450935595771799ULL, 1451004039847499ULL, 1451072483923199ULL};
		else if (configuration.initialBits < 2180 && _pattern == std::vector<uint64_t>{0, 6, 2, 6, 4, 2, 4, 2})
			_primorialOffsetsU64 = {226193845148633ULL, 226374233346623ULL, 226554621544613ULL, 226735009742603ULL, 301570107719123ULL, 301713410008253ULL, 301856712297383ULL, 302000014586513ULL, 443216221842833ULL, 443355092154413ULL, 443493962465993ULL, 443632832777573ULL, 594353915119403ULL, 594554524107983ULL, 594755133096563ULL, 594955742085143ULL, 602484187049183ULL, 602527797215783ULL, 602571407382383ULL, 602615017548983ULL, 620850037212263ULL, 621267059407853ULL, 621684081603443ULL, 622101103799033ULL, 631774346860823ULL, 632202123099713ULL, 632629899338603ULL, 633057675577493ULL, 638409170551283ULL, 638417212765463ULL, 638425254979643ULL, 638433297193823ULL, 652691407502993ULL, 652768901389463ULL, 652846395275933ULL, 652923889162403ULL, 715627356082343ULL, 715866860827823ULL, 716106365573303ULL, 716345870318783ULL, 751355932060823ULL, 751594040050943ULL, 751832148041063ULL, 752070256031183ULL, 847107141137423ULL, 847125608236073ULL, 847144075334723ULL, 847162542433373ULL, 850067287283303ULL, 850306665932813ULL, 850546044582323ULL, 850785423231833ULL, 963140918896133ULL, 963391264321463ULL, 963641609746793ULL, 963891955172123ULL, 1322395947238343ULL, 1322624640823463ULL, 1322853334408583ULL, 1323082027993703ULL, 1426366146255293ULL, 1426606782441083ULL, 1426847418626873ULL, 1427088054812663ULL, 1450867151696093ULL, 1450935595771793ULL, 1451004039847493ULL, 1451072483923193ULL};
		else if (configuration.initialBits < 2180 && _pattern == std::vector<uint64_t>{0, 4, 6, 2, 6, 4, 2, 4, 2})
			_primorialOffsetsU64 = {226193845148629ULL, 226374233346619ULL, 226554621544609ULL, 226735009742599ULL, 301570107719119ULL, 301713410008249ULL, 301856712297379ULL, 302000014586509ULL, 443216221842829ULL, 443355092154409ULL, 443493962465989ULL, 443632832777569ULL, 594353915119399ULL, 594554524107979ULL, 594755133096559ULL, 594955742085139ULL, 602484187049179ULL, 602527797215779ULL, 602571407382379ULL, 602615017548979ULL, 620850037212259ULL, 621267059407849ULL, 621684081603439ULL, 622101103799029ULL, 631774346860819ULL, 632202123099709ULL, 632629899338599ULL, 633057675577489ULL, 638409170551279ULL, 638417212765459ULL, 638425254979639ULL, 638433297193819ULL, 652691407502989ULL, 652768901389459ULL, 652846395275929ULL, 652923889162399ULL, 715627356082339ULL, 715866860827819ULL, 716106365573299ULL, 716345870318779ULL, 751355932060819ULL, 751594040050939ULL, 751832148041059ULL, 752070256031179ULL, 847107141137419ULL, 847125608236069ULL, 847144075334719ULL, 847162542433369ULL, 850067287283299ULL, 850306665932809ULL, 850546044582319ULL, 850785423231829ULL, 963140918896129ULL, 963391264321459ULL, 963641609746789ULL, 963891955172119ULL, 1322395947238339ULL, 1322624640823459ULL, 1322853334408579ULL, 1323082027993699ULL, 1426366146255289ULL, 1426606782441079ULL, 1426847418626869ULL, 1427088054812659ULL, 1450867151696089ULL, 1450935595771789ULL, 1451004039847489ULL, 1451072483923189ULL};
		else if (configuration.initialBits < 2180 && _pattern == std::vector<uint64_t>{0, 2, 4, 6, 2, 6, 4, 2, 4, 2})
			_primorialOffsetsU64 = {226193845148627ULL, 226374233346617ULL, 226554621544607ULL, 226735009742597ULL, 301570107719117ULL, 301713410008247ULL, 301856712297377ULL, 302000014586507ULL, 443216221842827ULL, 443355092154407ULL, 443493962465987ULL, 443632832777567ULL, 594353915119397ULL, 594554524107977ULL, 594755133096557ULL, 594955742085137ULL, 602484187049177ULL, 602527797215777ULL, 602571407382377ULL, 602615017548977ULL, 620850037212257ULL, 621267059407847ULL, 621684081603437ULL, 622101103799027ULL, 631774346860817ULL, 632202123099707ULL, 632629899338597ULL, 633057675577487ULL, 638409170551277ULL, 638417212765457ULL, 638425254979637ULL, 638433297193817ULL, 652691407502987ULL, 652768901389457ULL, 652846395275927ULL, 652923889162397ULL, 715627356082337ULL, 715866860827817ULL, 716106365573297ULL, 716345870318777ULL, 751355932060817ULL, 751594040050937ULL, 751832148041057ULL, 752070256031177ULL, 847107141137417ULL, 847125608236067ULL, 847144075334717ULL, 847162542433367ULL, 850067287283297ULL, 850306665932807ULL, 850546044582317ULL, 850785423231827ULL, 963140918896127ULL, 963391264321457ULL, 963641609746787ULL, 963891955172117ULL, 1322395947238337ULL, 1322624640823457ULL, 1322853334408577ULL, 1323082027993697ULL, 1426366146255287ULL, 1426606782441077ULL, 1426847418626867ULL, 1427088054812657ULL, 1450867151696087ULL, 1450935595771787ULL, 1451004039847487ULL, 1451072483923187ULL};
	}
	_primorialOffsets = v64ToVMpz(_primorialOffsetsU64);
	
	const auto initialBits(configuration.initialBits);
	_sieveWorkers = configuration.sieveWorkers;
	std::string sieveWorkersSource(_sieveWorkers == 0 ? "auto"s : "config"s);
	const double primorialLog2Approx(static_cast<double>(configuration.initialTargetBits) - 40.);
	if (_sieveWorkers == 0) {
		double proportion(0.);
		if (_pattern.size() >= 10) proportion = std::exp(-0.00053*primorialLog2Approx);
		else if (_pattern.size() == 9) proportion = std::exp(-0.00065*primorialLog2Approx);
		else if (_pattern.size() == 8) proportion = std::exp(-0.00088*primorialLog2Approx);
		else if (_pattern.size() == 7) proportion = std::exp(-0.0013*primorialLog2Approx);
		else if (_pattern.size() == 6) proportion = std::exp(-0.0021*primorialLog2Approx);
		else if (_pattern.size() == 5) proportion = std::exp(-0.0037*primorialLog2Approx);
		else if (_pattern.size() == 4) proportion = std::exp(-0.0059*primorialLog2Approx);
		if (proportion > 1.) proportion = 1.;
#ifdef STELLA_X64
		// The proportions above were tuned for the ISPC primality testing code. Without AVX-512, the Fermat Test using 28 bit limbs is used instead and completes the Check Tasks about twice as fast,
		// so the Sieve Workers must take a larger share of the threads to produce enough candidates for the other ones (otherwise threads end up waiting for work).
		// The ratio between sieving and checking is multiplied by 2.5 (benchmarked with an i9-14900K at Difficulty 1050: 4.3 blocks/day with 10 Sieve Workers out of 32 threads, 4.7-4.8 with 16 to 26).
		// The same is done for the 28 bit limbs test using AVX-512 F (processors without IFMA), which could not be benchmarked on such a processor.
		if (_fermatTest == 28 || _fermatTest == 512)
			proportion = 2.5*proportion/(1. + 1.5*proportion);
		// With AVX-512 IFMA, the Fermat Test using 52 bit limbs is used, which is faster still. Benchmarked at Difficulty 1165 with 8 threads of an EPYC 9V45, an EPYC 9V74 and
		// a Xeon Platinum 8573C: 4 Sieve Workers gave 2.14, 1.39 and 1.26 blocks/day, against 1.84, 1.31 and 1.10 with 3, and 1.87, 1.28 and 1.05 with 5.
		else if (_fermatTest == 52)
			proportion = 2.8*proportion/(1. + 1.8*proportion);
		// When mining (Solo or Pool), the Primorial is smaller than in the Benchmark Mode (776 bits instead of 1048 around Difficulty 1100), which makes the proportions above larger,
		// but giving more than half of the threads to the sieve was slower. Measured on a pool at Difficulty 1105: 4 Sieve Workers out of 8 threads gave 2.20, 1.66 and 1.26 blocks/day
		// with the processors above against 2.07, 1.44 and 1.13 with 5. With the 28 bit limbs test, 36, 40, 45, 48 and 58 Sieve Workers out of 96 threads of an EPYC 7763 gave
		// 8.17, 8.15, 7.98, 7.73 and 6.98 blocks/day (5.70 with the ISPC code and its 36 Sieve Workers).
		// With the ISPC code or GMP (processors without AVX2), the original proportions are kept.
		const double proportionMax(_fermatTest == 52 ? 0.5 : 0.42);
		if (_fermatTest > 0 && proportion > proportionMax)
			proportion = proportionMax;
#endif
		_sieveWorkers = std::ceil(proportion*static_cast<double>(_threads));
	}
	// Lane mode: the Sieves share the first Primorial Offset and each one takes its own range of primorial factors (see Stella.hpp). The primes >= factorMax are then
	// handled once for all the Sieves, which makes much larger Prime Table Limits worth it. RIEMINER_LANES=0 or 1 forces the usual mode or the lane one (benchmarking, testing).
	_laneMode = true;
	if (const char* lanes = std::getenv("RIEMINER_LANES"))
		_laneMode = std::string(lanes) != "0";
	const uint16_t sieveWorkersWanted(_sieveWorkers);
	_sieveWorkers = std::min(static_cast<int>(_sieveWorkers), static_cast<int>(_threads) - 1);
	_sieveWorkers = std::max(static_cast<int>(_sieveWorkers), 1);
	_sieveWorkers = std::min(_sieveWorkers, maxSieveWorkers);
	if (!_laneMode)
		_sieveWorkers = std::min(static_cast<int>(_sieveWorkers), static_cast<int>(_primorialOffsets.size()));
	_sieveThreads = _sieveWorkers;
	if (_laneMode) {
		// In lane mode, SieveWorkers is the number of threads that sieve first, and the number of Sieves (lanes) is chosen independently: at least one per thread,
		// so that all the threads can sieve when there is nothing to check (start, new block).
		int lanes(std::max<int>(_threads, 2));
		if (const char* laneCount = std::getenv("RIEMINER_LANECOUNT")) lanes = std::atoi(laneCount);
		_sieveWorkers = std::min<int>(std::max(lanes, 1), maxSieveWorkers);
	}
	if (_laneMode)
		sieveWorkersSource += ", "s + std::to_string(_sieveThreads) + " threads sieve first"s;
	else if (_sieveWorkers != sieveWorkersWanted)
		sieveWorkersSource += ", limited from "s + std::to_string(sieveWorkersWanted);
	
	// Lane mode: number of Sieve Iterations of each lane when it is not set, from the number of primorial factors wanted for a Job (all the lanes). The work for the
	// primes >= factorMax does not depend on this number, so the more primes there are, the more factors are wanted; the limits are the block interval (a Job takes
	// about 14 s with 2^33 factors and 16 threads at Difficulty 1152), and the table of the survivor filter (one bit for 64 factors), which must stay in the cache.
	// Benchmarked with 16 threads of an EPYC 9V74 at Difficulty 1152, blocks/day with 2^31, 2^32 and 2^33 factors:
	// 7.2, 7.3 and 7.4 with the primes up to 2^33; 8.0, 8.3 and 8.6 up to 2^34; 7.9, 8.3 and 8.8 up to 2^35; 8.0 and 8.7 with 2^32 and 2^33 factors up to 2^36 (5.8 with 2^34 factors).
	const auto laneIterations([&](const uint64_t limit, const double sieveSize) {
		if (configuration.sieveIterations != 0) return static_cast<uint64_t>(configuration.sieveIterations);
		uint64_t factors(limit >= 12884901888ULL ? 8589934592ULL : (limit >= 6442450944ULL ? 4294967296ULL : 2147483648ULL));
		factors = std::min<uint64_t>(factors, std::max<uint64_t>(1073741824ULL, 536870912ULL*static_cast<uint64_t>(_threads)));
		return std::min<uint64_t>(std::max<uint64_t>(1ULL, static_cast<uint64_t>(static_cast<double>(factors)/(static_cast<double>(_sieveWorkers)*sieveSize))), 256ULL);
	});
	_primeTableLimit = configuration.primeTableLimit;
	std::string memoryNote;
	if (_primeTableLimit == 0) {
		uint64_t primeTableLimitMax(4294967296ULL);
		if (sysInfo.getPhysicalMemory() == 0ULL) // Could not detect Ram, reasonable default for a machine with 4 GiB.
			primeTableLimitMax = 1073741824ULL;
		else if (sysInfo.getPhysicalMemory() < 536870912ULL) // A Vintage Computer, maybe...
			primeTableLimitMax = 67108864ULL;
		else if (sysInfo.getPhysicalMemory() < 34359738368ULL)
			primeTableLimitMax = sysInfo.getPhysicalMemory()/8ULL;
		else if (_laneMode) // About 9 GiB are used with 2^33, 18 with 2^34, 26 with 2^35 and 39 with 2^36 (16 threads, Difficulty 1152)
			primeTableLimitMax = std::min<uint64_t>(sysInfo.getPhysicalMemory()/4ULL, 68719476736ULL);
		_primeTableLimit = std::pow(initialBits, 6.)/std::pow(2., 3.*static_cast<double>(_pattern.size()) + 7.);
		if (_laneMode) // The number of threads does not matter, and the best limit is higher: 2^34 to 2^36 gave about the same at Difficulty 1152 (see above), 2^35 is chosen there
			_primeTableLimit *= 4;
		else if (_threads > 32) {
			_primeTableLimit *= 32;
			_primeTableLimit /= static_cast<double>(_threads);
		}
		_primeTableLimit = std::min(_primeTableLimit, primeTableLimitMax);
		// The tables of the Sieves grow with the limit and their number with the threads: lower the limit if they would not fit in the memory (many threads and little Ram).
		// Estimation of what init allocates: 16 bytes per prime < 2^32 and 9 for the other ones, and for each Sieve the tables of the Sieve Iterations, 4 bytes for each pattern offset for each prime < Sieve Size,
		// and the buckets: 4 bytes for each factor < factorMax eliminated by the larger primes that is kept by the survivor filter (see additionalFactorsCountEstimation and keptProportion below).
		if (sysInfo.getPhysicalMemory() != 0ULL) {
			const double sieveBits(configuration.sieveBits != 0 ? configuration.sieveBits : (sysInfo.getCpuArchitecture() == "x64" ? (_sieveWorkers <= 4 ? 25. : 24.) : (_sieveWorkers <= 4 ? 23. : 22.))),
			             sieveSize(std::pow(2., sieveBits)), tupleSize(_pattern.size()), memoryMax(0.75*static_cast<double>(sysInfo.getPhysicalMemory()));
			const auto primesUpTo([](const double x) {return 1.085*x/std::log(x);});
			// Proportion of the factors that are still candidates after the sieving for the primes < Sieve Size, from the largest prime of the primorial (about its logarithm).
			const double primorialPrime(std::max(16., 0.69*(static_cast<double>(configuration.initialTargetBits) - (_laneMode ? 33. : std::log2((configuration.sieveIterations != 0 ? configuration.sieveIterations : 16)*sieveSize))))),
			             survivorDensity(std::pow(std::min(1., std::log(primorialPrime)/std::log(sieveSize)), tupleSize)),
			             keptProportion(std::min(1., 1.3*(1. - std::pow(1. - survivorDensity, 64.)) + 0.01));
			const auto memoryNeeded([&](const double limit) {
				const double iterations(_laneMode ? laneIterations(limit, sieveSize) : (configuration.sieveIterations != 0 ? configuration.sieveIterations : 16)), factorMax(iterations*sieveSize);
				double perSieve(iterations*(sieveSize/8. + 2.*std::min(524288., sieveSize/16.)) + 4.*tupleSize*primesUpTo(std::min(limit, sieveSize)));
				if (limit > sieveSize)
					perSieve += 4.25*keptProportion*tupleSize*factorMax*(std::log(std::log(limit)) - std::log(std::log(sieveSize)))
					          + 4.*iterations*static_cast<double>((presieveTasksPerThread*_threads + 3ULL)*bucketChunkSize);
				return 16.*primesUpTo(std::min(limit, 4294967296.)) + (limit > 4294967296. ? 9.*(primesUpTo(limit) - primesUpTo(4294967296.)) : 0.) + static_cast<double>(_sieveWorkers)*perSieve;
			});
			const uint64_t primeTableLimitWanted(_primeTableLimit);
			while (_primeTableLimit > 16777216ULL && memoryNeeded(_primeTableLimit) > memoryMax)
				_primeTableLimit -= _primeTableLimit/16ULL;
			if (_primeTableLimit != primeTableLimitWanted)
				memoryNote = "PrimeTableLimit lowered from "s + std::to_string(primeTableLimitWanted) + " to "s + std::to_string(_primeTableLimit) + " for the tables of the "s + std::to_string(_sieveWorkers)
				           + " Sieve Workers to fit in the memory ("s + std::to_string(sysInfo.getPhysicalMemory() >> 20) + " MiB). More memory or fewer threads would allow a faster search."s;
		}
	}
	
	if (_primeTableLimit > 1099511627775ULL) { // The primes >= 2^32 are stored with 40 bits
		_primeTableLimit = 1099511627775ULL;
		memoryNote += (memoryNote.empty() ? ""s : " "s) + "PrimeTableLimit lowered to 2^40 - 1, the largest supported value."s;
	}
	uint64_t primeTableFileBytes, savedPrimes(0), largestSavedPrime;
	std::fstream file(primeTableFile);
	if (file) {
		file.seekg(0, std::ios::end);
		primeTableFileBytes = file.tellg();
		savedPrimes = primeTableFileBytes/sizeof(uint64_t);
		if (savedPrimes > 0) {
			file.seekg(-static_cast<int64_t>(sizeof(uint64_t)), std::ios::end);
			file.read(reinterpret_cast<char*>(&largestSavedPrime), sizeof(uint64_t));
		}
	}
	std::chrono::time_point<std::chrono::steady_clock> t0(std::chrono::steady_clock::now());
	_primeTableExtracted = false;
	_primes32.clear();
	_primes64Low.clear();
	_primes64RangeStarts.clear();
	if (savedPrimes > 0 && _primeTableLimit >= 1048576 && _primeTableLimit <= largestSavedPrime) {
		uint64_t nPrimesUpperBound(std::min(1.085*static_cast<double>(_primeTableLimit)/std::log(static_cast<double>(_primeTableLimit)), static_cast<double>(savedPrimes))); // 1.085 = max(π(p)log(p)/p) for p >= 2^20
		try {
			std::vector<uint64_t> primes(nPrimesUpperBound);
			file.seekg(0, std::ios::beg);
			file.read(reinterpret_cast<char*>(primes.data()), nPrimesUpperBound*sizeof(uint64_t));
			file.close();
			for (auto i(primes.size() - 1) ; i > 0 ; i--) {
				if (primes[i] <= _primeTableLimit) {
					primes.resize(i + 1);
					break;
				}
			}
			if (primes.size() % 2 == 1) // Needs to be even to use SIMD sieving optimizations
				primes.pop_back();
			const uint64_t n32(std::lower_bound(primes.begin(), primes.end(), 4294967296ULL) - primes.begin());
			_primes32.resize(n32);
			_primes64Low.resize(primes.size() - n32);
			for (uint64_t i(0) ; i < primes.size() ; i++) {
				if (i < n32) _primes32[i] = static_cast<uint32_t>(primes[i]);
				else _primes64Low[i - n32] = static_cast<uint32_t>(primes[i]);
			}
			for (uint64_t high(0) ; high <= (_primeTableLimit >> 32) + 1ULL ; high++)
				_primes64RangeStarts.push_back(std::max<uint64_t>(n32, std::lower_bound(primes.begin(), primes.end(), high << 32) - primes.begin()) - n32);
		}
		catch (std::bad_alloc& ba) {
			_initMessages.push_back("Unable to allocate memory for the prime table. Try to reduce the PrimeTableLimit parameter.\n"s);
			return;
		}
		_primeTableExtracted = true;
		_primeTableGenerationTime = timeSince(t0);
	}
	else {
		bool generated(false);
		try {
			generated = _generatePrimes(_primeTableLimit);
		}
		catch (std::bad_alloc& ba) {}
		if (!generated) {
			_initMessages.push_back("Unable to allocate memory for the prime table. Try to reduce the PrimeTableLimit parameter.\n"s);
			return;
		}
		_primeTableGenerationTime = timeSince(t0);
	}
	_nPrimes32 = _primes32.size();
	_nPrimes = _nPrimes32 + _primes64Low.size();

	_sieveBits = configuration.sieveBits;
	const std::string sieveBitsSource(_sieveBits == 0 ? "auto"s : "config"s);
	if (_sieveBits == 0) {
		if (sysInfo.getCpuArchitecture() == "x64")
			_sieveBits = _sieveWorkers <= 4 ? 25 : 24;
		else
			_sieveBits = _sieveWorkers <= 4 ? 23 : 22;
	}
	_sieveSize = 1 << _sieveBits;
	_sieveWords = _sieveSize/64;
	_sieveIterations = configuration.sieveIterations;
	if (_sieveIterations == 0)
		_sieveIterations = _laneMode ? laneIterations(_primeTableLimit, _sieveSize) : 16;
	_primorialOffsetDiff.resize(_laneMode ? 0 : _sieveWorkers - 1);
	_patternCumulative = std::vector<uint64_t>(_pattern.size(), 0);
	std::partial_sum(_pattern.begin(), _pattern.end(), _patternCumulative.begin(), std::plus<uint64_t>());
	const uint64_t constellationDiameter(_patternCumulative.back() - _patternCumulative[0]); // The first offset of the pattern is not used (it is taken as 0 everywhere)
	for (int j(1) ; j < _sieveWorkers && !_laneMode ; j++)
		_primorialOffsetDiff[j - 1] = _primorialOffsetsU64[j] - _primorialOffsetsU64[j - 1] - constellationDiameter;
	// The AVX-512 and AVX2 presieves compute the adjustments for the Primorial Offsets with double precision numbers, which requires the differences to be exactly representable,
	// and handle the usual patterns (gaps of at most 6).
	_primorialOffsetDiffDouble.clear();
	bool vectorPresieveUsable(_pattern.size() <= 16);
	for (const auto &diff : _primorialOffsetDiff) {
		if (diff >= (1ULL << 52)) vectorPresieveUsable = false;
		_primorialOffsetDiffDouble.push_back(static_cast<double>(diff));
	}
	for (const auto &halfGap : _halfPattern) {
		if (halfGap > 3) vectorPresieveUsable = false;
	}
	_useAvx512Presieve = _useAvx512Presieve && vectorPresieveUsable;
	_useAvx2Presieve = _useAvx2Presieve && vectorPresieveUsable;
	const std::string presieveForced(std::getenv("RIEMINER_PRESIEVE") != nullptr ? std::getenv("RIEMINER_PRESIEVE") : "");
	// For benchmarking and testing: RIEMINER_PRESIEVE=scalar disables the AVX-512 and AVX2 presieves, avx2 the AVX-512 one
	if (presieveForced == "scalar") _useAvx512Presieve = _useAvx2Presieve = false;
	if (presieveForced == "avx2") _useAvx512Presieve = false;
	if (_useAvx512Presieve) _useAvx2Presieve = false;
	// The presieves for the larger primes have the same requirements, and also multiply by the first Primorial Offset.
	_useAvx512Presieve64 = _useAvx512Presieve && _primorialOffsetsU64[0] < (1ULL << 52);
	_useAvx2Presieve64 = _useAvx2Presieve && _primorialOffsetsU64[0] < (1ULL << 52);
	_firstOffsetDouble = static_cast<double>(_primorialOffsetsU64[0]);
	if (presieveForced == "scalar64") // Only disables them for these primes
		_useAvx512Presieve64 = _useAvx2Presieve64 = false;
	_plan = ""s;
#ifdef STELLA_X64
	_plan += "Fermat "s + fermatTestName(_fermatTest) + (genericFermatCode ? " (generic code)"s : ""s) + (_batchedChecks ? ""s : " (unbatched checks)"s) + ", sieve "s + (_useAvx2 ? "AVX2"s : (_useAvx ? "SSE2 + AVX presieve"s : "SSE2"s)) + (_useAvx512Presieve ? " + AVX-512 presieve"s : (_useAvx2Presieve ? " + AVX2 presieve"s : ""s)) + (_laneMode ? ", lane mode ("s + std::to_string(_sieveWorkers) + " lanes)"s : ""s) + ", "s;
#endif
	_plan += "Threads "s + std::to_string(_threads) + " ("s + threadsSource + "), SieveWorkers "s + std::to_string(_sieveWorkers) + " ("s + sieveWorkersSource + "), SieveBits "s
	      + std::to_string(_sieveBits) + " ("s + sieveBitsSource + "), Affinity "s + CpuInfo::threadPlacementDescription()
	      + (CpuInfo::threadsBoundToProcessors(_threads) ? ", threads bound to their logical processor"s : ""s);
	if (!fermatTestWarning.empty())
		_plan += "\n\tWarning: "s + fermatTestWarning;
	if (!memoryNote.empty())
		_plan += "\n\tNote: "s + memoryNote;
	_factorMax = _sieveIterations*_sieveSize;
	if (_sieveBits > 31 || _factorMax > 4294967296ULL) { // The primorial factors are handled as 32 bit integers
		_initMessages.push_back("The Sieve Size times the Sieve Iterations must not exceed 2^32. Try to decrease SieveBits or SieveIterations.\n"s);
		return;
	}
	_totalFactorMax = _laneMode ? _factorMax*_sieveWorkers : _factorMax; // At most 2^38
	_laneMagic = (4294967296ULL + _sieveIterations - 1ULL)/_sieveIterations; // (i*_laneMagic) >> 32 = i/_sieveIterations for the indexes i of the Sieve Iterations of all the lanes (i < 2^14)
	_wideCapacity = 8ULL*_pattern.size()*(static_cast<uint64_t>(_sieveWorkers) + 1ULL) + 16384ULL;
	
	// The primorial times the maximum factor should be smaller than the allowed limit for the target offset.
	mpz_class primorialLimit(1);
	primorialLimit <<= configuration.initialTargetBits;
	primorialLimit--;
	primorialLimit /= u64ToMpz(_totalFactorMax);
	if (primorialLimit == 0) {
		_initMessages.push_back("The Difficulty is too low. Try to increase it or decrease the Sieve Size/Iterations.\n"s);
		return;
	}
	mpz_set_ui(_primorial.get_mpz_t(), 1);
	for (uint64_t i(0) ; i < _primes32.size() ; i++) {
		if (_primorial*_primes32[i] >= primorialLimit) {
			_primorialNumber = i;
			break;
		}
		_primorial *= _primes32[i];
		if (i + 1 == _primes32.size())
			_primorialNumber = i + 1;
	}
	
	// Precomputing data used to speed up presieving computations.
	t0 = std::chrono::steady_clock::now();
	const uint64_t nPrimes64(_nPrimes - _nPrimes32);
	try {
		_modularInverses32.resize(_nPrimes32); // Table of inverses of the primorial modulo a prime number in the table with index >= primorialNumber.
		_modularInverses64Low.resize(nPrimes64);
		_modularInverses64High.resize(nPrimes64);
#ifdef __SSE2__
		_modPrecompute.resize(_nPrimes32); // Only for the primes < 2^32
#endif
	}
	catch (std::bad_alloc& ba) {
		_initMessages.push_back("Unable to allocate memory for the precomputed data. Try to reduce the PrimeTableLimit parameter.\n"s);
		return;
	}
	// Each thread handles a block of the primes < 2^32 and a block of the other ones (the Presieve Tasks for these primes are then given to the threads of the same
	// placement group, see _manageTasks).
	std::vector<double> primorialLimbs; // 32 bit limbs of the primorial, most significant first
	{
		std::vector<uint32_t> limbs((mpz_sizeinbase(_primorial.get_mpz_t(), 2) + 31)/32, 0);
		size_t count(0);
		mpz_export(limbs.data(), &count, 1, 4, 0, 0, _primorial.get_mpz_t());
		for (size_t l(0) ; l < count ; l++) primorialLimbs.push_back(limbs[l]);
	}
	const uint64_t blockSize32((_nPrimes32 - _primorialNumber + _threads - 1)/_threads), blockSize64((nPrimes64 + _threads - 1)/_threads);
	std::thread threads[_threads];
	for (uint16_t j(0) ; j < _threads ; j++) {
		threads[j] = std::thread([&, j]() {
			CpuInfo::applyThreadPlacement(j, _threads);
			mpz_class modularInverse, prime;
			const uint64_t endIndex(std::min(_primorialNumber + (j + 1)*blockSize32, _nPrimes32));
			for (uint64_t i(_primorialNumber + j*blockSize32) ; i < endIndex ; i++) {
				const uint64_t p(_primes32[i]);
				mpz_set_ui(prime.get_mpz_t(), p);
				mpz_invert(modularInverse.get_mpz_t(), _primorial.get_mpz_t(), prime.get_mpz_t()); // modularInverse*primorial ≡ 1 (mod prime)
				_modularInverses32[i] = static_cast<uint32_t>(mpz_get_ui(modularInverse.get_mpz_t()));
#ifdef __SSE2__
				rie_mod_1s_4p_cps(&_modPrecompute[i], p);
#endif
			}
			uint64_t first64(std::min(j*blockSize64, nPrimes64));
			const uint64_t end64(std::min((j + 1)*blockSize64, nPrimes64));
#ifdef STELLA_X64
			if (sysInfo.hasAVX512() && end64 - first64 >= 16 && std::getenv("RIEMINER_SCALARINVERSES") == nullptr) {
				_modularInverses64Avx512(first64, end64, primorialLimbs.data(), primorialLimbs.size());
				first64 = end64;
			}
			else if (sysInfo.hasAVX2() && sysInfo.hasFMA() && end64 - first64 >= 8 && std::getenv("RIEMINER_SCALARINVERSES") == nullptr) {
				_modularInverses64Avx2(first64, end64, primorialLimbs.data(), primorialLimbs.size());
				first64 = end64;
			}
#endif
			for (uint64_t i(first64) ; i < end64 ; i++) {
				const uint64_t p(_getPrime(_nPrimes32 + i));
				mpz_import(prime.get_mpz_t(), 1, 1, 8, 0, 0, &p);
				mpz_invert(modularInverse.get_mpz_t(), _primorial.get_mpz_t(), prime.get_mpz_t());
				uint64_t inverse(0);
				mpz_export(&inverse, nullptr, 1, 8, 0, 0, modularInverse.get_mpz_t());
				_modularInverses64Low[i] = static_cast<uint32_t>(inverse);
				_modularInverses64High[i] = static_cast<uint8_t>(inverse >> 32);
			}
		});
	}
	for (uint16_t j(0) ; j < _threads ; j++)
		threads[j].join();
	_modularInversesGenerationTime = timeSince(t0);
	
	uint64_t additionalFactorsCountEstimation(0); // tupleSize*factorMax*(sum of 1/p, for p in the prime table >= factorMax); it is the estimation of how many such p will eliminate a factor (factorMax/p being the probability of the modulo p being < factorMax)
	double sumInversesOfPrimes(0.), survivorDensity(1.); // survivorDensity: proportion of the factors that are still candidates after the sieving for the prime numbers < denseLimit
	// The prime numbers smaller than the Sieve Size eliminate factors in every Sieve Iteration and keep one entry per constellation offset, updated at each iteration (factorsToEliminate).
	// For the larger ones, most iterations have nothing to eliminate: all their factors to eliminate (several ones if p < factorMax) are computed once by the Presieve Tasks
	// and stored in buckets, one per Sieve Iteration (additionalFactorsToEliminate), so the Sieve Tasks do not go through all these prime numbers again at every iteration.
	_denseLimit = std::min(_factorMax, _sieveSize);
	if (const char* denseBits = std::getenv("RIEMINER_DENSE_BITS")) { // For benchmarking, RIEMINER_DENSE_BITS=n sets this limit to 2^n (at least 2^16, at most factorMax)
		const int bits(std::atoi(denseBits));
		if (bits >= 16 && bits <= 40) _denseLimit = std::min(_factorMax, static_cast<uint64_t>(1) << bits);
	}
	_primesIndexThreshold = 0; // Number of prime numbers smaller than denseLimit in the table
	for (uint64_t i(0) ; i < _nPrimes32 ; i++) {
		const uint64_t p(_primes32[i]);
		if (p >= _denseLimit) {
			if (_primesIndexThreshold == 0) {
				_primesIndexThreshold = i;
				if (_primesIndexThreshold % 2 == 1) // Needs to be even to use SIMD sieving optimizations
					_primesIndexThreshold--;
			}
			sumInversesOfPrimes += 1./static_cast<double>(p);
		}
		else if (i >= _primorialNumber && p > _pattern.size())
			survivorDensity *= 1. - static_cast<double>(_pattern.size())/static_cast<double>(p);
	}
	if (_primesIndexThreshold == 0)
		_primesIndexThreshold = _nPrimes32;
	if (_nPrimes > _nPrimes32) // Sum of the inverses of the primes from 2^32 to the largest one, which is known accurately enough without going through them
		sumInversesOfPrimes += std::log(std::log(static_cast<double>(_getPrime(_nPrimes - 1ULL)))) - std::log(std::log(4294967296.));
	// In lane mode, a prime >= factorMax is handled once for all the lanes.
	_lanePrimesStart = _factorMax >= 4294967296ULL ? _nPrimes32 : std::lower_bound(_primes32.begin(), _primes32.end(), static_cast<uint32_t>(_factorMax)) - _primes32.begin();
	_lanePrimesStart = std::max(_lanePrimesStart, _primesIndexThreshold);
	const uint64_t factorsToEliminateEntries(_pattern.size()*_primesIndexThreshold); // PatternLength entries for every prime < denseLimit
	additionalFactorsCountEstimation = _pattern.size()*ceil(static_cast<double>(_factorMax)*sumInversesOfPrimes);
	// Have some margin, and room for the chunks that each Presieve Task leaves partially used (they are completed with copies of an entry).
	// Only the factors to eliminate in a group of 64 factors that still has a candidate are stored.
	_survivorGroupBits = 6;
	if (const char* groupBits = std::getenv("RIEMINER_GROUP_BITS")) _survivorGroupBits = std::min(10, std::max(6, std::atoi(groupBits)));
	_useSurvivorFilter = (_sieveWords % (32ULL << (_survivorGroupBits - 6ULL)) == 0ULL) && std::getenv("RIEMINER_NOFILTER") == nullptr;
	const double keptProportion(_useSurvivorFilter ? std::min(1., 1.3*(1. - std::pow(1. - survivorDensity, static_cast<double>(1ULL << _survivorGroupBits))) + 0.01) : 1.);
	_additionalFactorsCapacity = 17ULL*static_cast<uint64_t>(keptProportion*static_cast<double>(additionalFactorsCountEstimation/_sieveIterations))/16ULL + 64ULL + (presieveTasksPerThread*_threads + 2ULL)*bucketChunkSize;
	_additionalFactorsCapacity += bucketChunkSize - (_additionalFactorsCapacity % bucketChunkSize);
	// Largest number of factors to eliminate that one prime can produce for one Sieve: from the smallest prime that goes to the buckets, which can be the last one below
	// denseLimit (the index of the first one is made even above).
	const uint64_t smallestBucketPrime(_primesIndexThreshold < _nPrimes32 ? std::min<uint64_t>(_primes32[_primesIndexThreshold], _denseLimit) : _denseLimit);
	_stagedNeedPerPrime = _pattern.size()*((_factorMax - 1ULL)/std::max<uint64_t>(smallestBucketPrime, 1ULL) + 1ULL);
	// Staging buffer of a thread for a Sieve: large enough for the factors of 16 primes, and, as long as the buffers of all the Sieves fit in the L2 cache, larger,
	// so the part of survivorGroups read when filtering the staged factors (see _flushStagedFactors) is used several times while it is in the cache.
	uint64_t stagedCapacityWanted(std::min(static_cast<uint64_t>(16384), std::max(static_cast<uint64_t>(4096), static_cast<uint64_t>(131072)/_sieveWorkers)));
	if (const char* staged = std::getenv("RIEMINER_STAGED")) stagedCapacityWanted = std::max(1024, std::atoi(staged)); // For benchmarking
	_stagedCapacity = std::max(stagedCapacityWanted, static_cast<uint64_t>(16)*_stagedNeedPerPrime);
	_bucketOverflow = false;
#ifdef STELLA_X64
	_initDenseSieve();
#endif
	// Each Sieve Iteration has its table, followed by the room that the blocked sieve needs after it (see _initDenseSieve).
	_tableStride = _sieveWords + _densePadWords + 8ULL;
	_factorsTableBytes = sizeof(uint64_t)*_tableStride*_sieveIterations;
	_survivorGroupsBytes = sizeof(uint32_t)*((_sieveWords*_sieveIterations) >> (_survivorGroupBits - 1ULL)); // One bit per group
	_survivorGroupsAllBytes = _survivorGroupsBytes*_sieveWorkers + 256ULL;
	_kernelFilter = _useSurvivorFilter && (std::getenv("RIEMINER_KERNELFILTER") != nullptr ? std::string(std::getenv("RIEMINER_KERNELFILTER")) != "0" : !sieveDump); // The dump needs all the factors
	// Estimation of the number of Check Tasks of a job, from the proportion of candidates after the whole sieving.
	_checkTasksPerJobEstimation = static_cast<double>(_totalFactorMax)*(_laneMode ? 1. : static_cast<double>(_sieveWorkers))*survivorDensity/static_cast<double>(maxCandidatesPerCheckTask);
	if (_nPrimes > 0 && static_cast<double>(_getPrime(_nPrimes - 1ULL)) > static_cast<double>(_denseLimit))
		_checkTasksPerJobEstimation *= std::pow(std::log(static_cast<double>(_denseLimit))/std::log(static_cast<double>(_getPrime(_nPrimes - 1ULL))), static_cast<double>(_pattern.size()));
	_factorsToEliminateBytes = sizeof(uint32_t)*(factorsToEliminateEntries + 16ULL); // A few more for the SIMD code reading past the last entry
	try {
		_sieves = std::vector<Sieve>(_sieveWorkers);
		_survivorGroupsAll = static_cast<uint32_t*>(largeAlloc(_survivorGroupsAllBytes));
		bool allocated(_survivorGroupsAll != nullptr);
		for (std::vector<Sieve>::size_type i(0) ; i < _sieves.size() ; i++) {
			_sieves[i].id = i;
			_sieves[i].additionalFactorsToEliminateCounts = new std::atomic<uint64_t>[_sieveIterations];
			_sieves[i].group = _groups > 1 ? CpuInfo::placementGroupOfWorker(i, _sieveWorkers) : 0; // The Sieves are distributed over the groups like the threads
			_sieves[i].factorsTable = static_cast<uint64_t*>(largeAlloc(_factorsTableBytes));
			_sieves[i].survivorGroups = _survivorGroupsAll + i*(_survivorGroupsBytes/sizeof(uint32_t));
			_sieves[i].factorsToEliminate = static_cast<uint32_t*>(largeAlloc(_factorsToEliminateBytes));
			allocated = allocated && _sieves[i].factorsTable != nullptr && _sieves[i].factorsToEliminate != nullptr;
			if (_denseStreams > 0)
				_sieves[i].denseStreams = new uint64_t[_denseStreams];
			if (sieveDump)
				_sieves[i].dumpClassHashes = new uint64_t[3ULL*_sieveIterations]();
			_sieves[i].additionalFactorsToEliminate = new uint32_t*[_sieveIterations];
			for (uint64_t j(0) ; j < _sieveIterations ; j++) {
				_sieves[i].additionalFactorsToEliminate[j] = static_cast<uint32_t*>(largeAlloc(sizeof(uint32_t)*_additionalFactorsCapacity, false));
				allocated = allocated && _sieves[i].additionalFactorsToEliminate[j] != nullptr;
			}
		}
		if (!allocated) throw std::bad_alloc();
	}
	catch (std::bad_alloc& ba) {
		_initMessages.push_back("Unable to allocate memory for the sieves. Try to reduce the PrimeTableLimit parameter.\n"s);
		return;
	}
	// With several placement groups, the memory of a Sieve is touched first by a thread of the group that will process it, so that it is allocated on its Numa node.
	if (_groups > 1) {
		const auto &groupNodes(CpuInfo::topology().cacheGroupNodes);
		const bool severalNodes(std::adjacent_find(groupNodes.begin(), groupNodes.end(), std::not_equal_to<>()) != groupNodes.end());
		std::vector<std::thread> touchers;
		for (auto &sieve : _sieves) {
			touchers.push_back(std::thread([this, &sieve, &groupNodes, severalNodes]() {
				CpuInfo::bindThreadToPlacementGroup(sieve.group);
				if (severalNodes && sieve.group < groupNodes.size()) {
					largePreferNode(sieve.factorsTable, _factorsTableBytes, groupNodes[sieve.group]);
					largePreferNode(sieve.factorsToEliminate, _factorsToEliminateBytes, groupNodes[sieve.group]);
					for (uint64_t j(0) ; j < _sieveIterations ; j++)
						largePreferNode(sieve.additionalFactorsToEliminate[j], sizeof(uint32_t)*_additionalFactorsCapacity, groupNodes[sieve.group]);
				}
				const auto touch([](void* memory, const uint64_t bytes) {
					volatile uint8_t* m(static_cast<uint8_t*>(memory));
					for (uint64_t i(0) ; i < bytes ; i += 4096) m[i] = 0;
				});
				touch(sieve.factorsTable, _factorsTableBytes);
				touch(sieve.survivorGroups, _survivorGroupsBytes);
				touch(sieve.factorsToEliminate, _factorsToEliminateBytes);
				for (uint64_t j(0) ; j < _sieveIterations ; j++)
					touch(sieve.additionalFactorsToEliminate[j], sizeof(uint32_t)*_additionalFactorsCapacity);
			}));
		}
		for (auto &toucher : touchers) toucher.join();
	}
	// Initial guess at a value for the Target.
	_nRemainingCheckTasksTarget = 32U*_threads*_sieveWorkers;
	if (_laneMode) // The Check Tasks of a job are meant to be done while the next job is sieved
		_nRemainingCheckTasksTarget = std::max(64.*_threads, 0.5*_checkTasksPerJobEstimation);
	_inited = true;
}

void Instance::startThreads() {
	assert(_inited && !_running);
	_running = true;
	if (!_keepStats)
		_tupleCounts = std::vector<uint64_t>(_pattern.size() + 1, 0ULL);
	_keepStats = false;
	_masterThread = std::thread(&Instance::_manageTasks, this);
	for (uint16_t i(0) ; i < _threads ; i++)
		_workerThreads.push_back(std::thread(&Instance::_doTasks, this, i));
}

void Instance::stopThreads() {
	assert(_running);
	_running = false;
	invalidateWork();
	_tasksDoneInfos.push_front(TaskDoneInfo{Task::Type::Dummy, {}}); // Unblock if master thread stuck in blocking_pop_front().
	_masterThread.join();
	for (uint16_t i(0) ; i < _threads ; i++)
		_tasks.push_front(Task{Task::Type::Dummy, 0, {}}, i); // Unblock worker threads stuck in blocking_pop_front().
	for (auto &workerThread : _workerThreads)
		workerThread.join();
	_workerThreads.clear();
	_availableJobs.clear();
	_presieveTasks.clear();
	_tasks.clear();
	_tasksDoneInfos.clear();
	for (auto &work : _works) work.clear();
}

void Instance::clear() {
	assert(_inited && !_running);
	_inited = false;
	for (auto &sieve : _sieves) {
		largeFree(sieve.factorsTable, _factorsTableBytes);
		largeFree(sieve.factorsToEliminate, _factorsToEliminateBytes);
		delete[] sieve.denseStreams;
		delete[] sieve.dumpClassHashes;
		for (uint64_t j(0) ; j < _sieveIterations ; j++)
			largeFree(sieve.additionalFactorsToEliminate[j], sizeof(uint32_t)*_additionalFactorsCapacity);
		delete[] sieve.additionalFactorsToEliminate;
		delete[] sieve.additionalFactorsToEliminateCounts;
	}
	_sieves.clear();
	largeFree(_survivorGroupsAll, _survivorGroupsAllBytes);
	_survivorGroupsAll = nullptr;
	decltype(_primes32)().swap(_primes32); // Also frees the memory
	decltype(_primes64Low)().swap(_primes64Low);
	_primes64RangeStarts.clear();
	decltype(_modularInverses32)().swap(_modularInverses32);
	decltype(_modularInverses64Low)().swap(_modularInverses64Low);
	decltype(_modularInverses64High)().swap(_modularInverses64High);
#ifdef __SSE2__
	decltype(_modPrecompute)().swap(_modPrecompute);
#endif
	_primorialOffsets.clear();
	_primorialOffsetsU64.clear();
	_pattern.clear();
	_halfPattern.clear();
	_primorialOffsetDiff.clear();
	_primorialOffsetDiffDouble.clear();
	_patternMin.clear();
}

// Reserves a chunk of the bucket of the given Sieve Iteration. If the bucket is full (which should not happen given the margin taken in init), the entries go to the spare
// chunk of the thread and are lost: the corresponding candidates are then not eliminated and just get tested for nothing.
uint32_t* Instance::_newBucketChunk(Sieve &sieve, const uint64_t sieveIteration, uint32_t *spare) {
	const uint64_t position(sieve.additionalFactorsToEliminateCounts[sieveIteration].fetch_add(bucketChunkSize));
	if (position + bucketChunkSize > _additionalFactorsCapacity) {
		_bucketOverflow = true;
		return spare;
	}
	return &sieve.additionalFactorsToEliminate[sieveIteration][position];
}

// Writes a full line of 16 entries to a bucket. The destination is not read afterwards by this thread and is much larger than the caches, so non temporal stores are used
// when possible: the processor does not have to load the destination first, which halves the memory traffic of the Presieve Tasks.
static inline void writeBucketLine(uint32_t *dst, const uint32_t *src) {
#ifdef __SSE2__
	_mm_stream_si128(reinterpret_cast<__m128i*>(dst), _mm_load_si128(reinterpret_cast<const __m128i*>(src)));
	_mm_stream_si128(reinterpret_cast<__m128i*>(dst + 4), _mm_load_si128(reinterpret_cast<const __m128i*>(src + 4)));
	_mm_stream_si128(reinterpret_cast<__m128i*>(dst + 8), _mm_load_si128(reinterpret_cast<const __m128i*>(src + 8)));
	_mm_stream_si128(reinterpret_cast<__m128i*>(dst + 12), _mm_load_si128(reinterpret_cast<const __m128i*>(src + 12)));
#else
	memcpy(dst, src, 16*sizeof(uint32_t));
#endif
}

// Survivor filter: among the factors with indexes from 'kept' to count - 1, only keeps the ones in a group that still has a candidate (moved to the front, after the first
// 'kept' ones) and returns the new count. With ahead > 0, the parts of survivorGroups needed are asked for some factors in advance. The function is inlined with a
// constant groupBits for the usual group size: shifts by a variable are slow on some processors without the BMI2 instructions, which the portable builds do not use.
template <class Factor> static inline __attribute__((always_inline)) uint64_t filterSurvivors(Factor *factors, uint64_t kept, const uint64_t count, const uint32_t *survivorGroups, const uint32_t groupBits, const uint64_t ahead) {
	const uint32_t wordBits(groupBits + 5U);
	uint64_t i(kept);
	if (ahead > 0) {
		for ( ; i + ahead < count ; i++) {
			__builtin_prefetch(&survivorGroups[factors[i + ahead] >> wordBits]);
			const Factor factor(factors[i]);
			factors[kept] = factor;
			kept += (survivorGroups[factor >> wordBits] >> ((factor >> groupBits) & 31U)) & 1U;
		}
	}
	for ( ; i < count ; i++) {
		const Factor factor(factors[i]);
		factors[kept] = factor;
		kept += (survivorGroups[factor >> wordBits] >> ((factor >> groupBits) & 31U)) & 1U;
	}
	return kept;
}

// Distributes the staged factors of a Sieve to the buckets of the Sieve Iterations. They first go to a small local buffer per bucket, with a loop as simple as possible
// (no unpredictable branch), then the full lines of 16 entries of the local buffers are written to the chunks reserved in the buckets.
void Instance::_flushStagedFactors(PresieveBuffers &buffers, const uint64_t sieveIndex, const uint64_t need) {
	Sieve &sieve(_sieves[sieveIndex]);
	const uint64_t t0(phaseClock());
	const uint32_t sieveBits(_sieveBits), mask(_sieveSize - 1), stagedCount(buffers.stagedCounts[sieveIndex]);
	const uint64_t sieveIterations(_sieveIterations);
	uint32_t *staged(buffers.staged + sieveIndex*buffers.stride);
	uint32_t count(buffers.stagedFiltered[sieveIndex]); // The first entries were already filtered
	uint32_t **cursors(buffers.cursors + sieveIndex*sieveIterations), **cursorEnds(buffers.cursorEnds + sieveIndex*sieveIterations), **positions(buffers.localPositions + sieveIndex*sieveIterations);
	uint32_t *local(buffers.local + sieveIndex*sieveIterations*localBufferSize);
	if (sieveDump) {
		uint64_t sum(0);
		for (uint32_t i(count) ; i < stagedCount ; i++) sum += sieveDumpMix(staged[i]);
		sieveDumpCounts[sieve.id] += stagedCount - count;
		sieveDumpSums[sieve.id] += sum;
	}
	// Only keep the factors in the groups of 64 that still have a candidate after the sieving for the prime numbers < denseLimit: eliminating the other ones would change nothing.
	if (_useSurvivorFilter) {
		const uint32_t groupBits(_survivorGroupBits);
		const uint64_t ahead(_laneMode ? 32 : 0);
		count = groupBits == 6U ? filterSurvivors(staged, count, stagedCount, sieve.survivorGroups, 6U, ahead) : filterSurvivors(staged, count, stagedCount, sieve.survivorGroups, groupBits, ahead);
	}
	else
		count = stagedCount;
	if (jobTimes) phaseTimes[PhaseFlushFilter] += phaseClock() - t0;
	if (need <= _stagedCapacity && count + need <= _stagedCapacity && count <= _stagedCapacity/4ULL) { // Enough room was made, distribute later
		buffers.stagedCounts[sieveIndex] = count;
		buffers.stagedFiltered[sieveIndex] = count;
		phaseTimes[PhaseFlush] += phaseClock() - t0;
		return;
	}
	for (uint32_t start(0) ; start < count ; start += flushPieceSize) {
		const uint32_t end(std::min(count, start + flushPieceSize));
		for (uint32_t i(start) ; i < end ; i++) {
			const uint32_t factor(staged[i]), sieveIteration(factor >> sieveBits);
			uint32_t *position(positions[sieveIteration]);
			*position = factor & mask; // factor % sieveSize
			positions[sieveIteration] = position + 1;
		}
		for (uint64_t sieveIteration(0) ; sieveIteration < sieveIterations ; sieveIteration++) {
			uint32_t *line(local + sieveIteration*localBufferSize), *position(positions[sieveIteration]);
			if (position - line < 16) continue;
			uint32_t *cursor(cursors[sieveIteration]), *cursorEnd(cursorEnds[sieveIteration]);
			uint32_t* const lineStart(line);
			for ( ; position - line >= 16 ; line += 16) {
				if (__builtin_expect(cursor == cursorEnd, 0)) {
					cursor = _newBucketChunk(sieve, sieveIteration, buffers.spare);
					cursorEnd = cursor + bucketChunkSize;
				}
				writeBucketLine(cursor, line);
				cursor += 16;
			}
			cursors[sieveIteration] = cursor;
			cursorEnds[sieveIteration] = cursorEnd;
			memcpy(lineStart, line, 16*sizeof(uint32_t)); // Move the remaining entries (less than 16) to the start of the local buffer
			positions[sieveIteration] = lineStart + (position - line);
		}
	}
	buffers.stagedCounts[sieveIndex] = 0;
	buffers.stagedFiltered[sieveIndex] = 0;
	phaseTimes[PhaseFlush] += phaseClock() - t0;
}

// Writes the incomplete lines, and completes the chunks that the thread reserved and did not fill. This is done with copies of an entry (eliminating a factor several times is harmless).
void Instance::_fillOpenBucketChunks(PresieveBuffers &buffers) {
	for (uint64_t j(0) ; j < _sieveWorkers ; j++) {
		for (uint64_t sieveIteration(0) ; sieveIteration < _sieveIterations ; sieveIteration++) {
			const uint64_t i(j*_sieveIterations + sieveIteration);
			uint32_t *cursor(buffers.cursors[i]), *end(buffers.cursorEnds[i]), *line(&buffers.local[i*localBufferSize]);
			const uint64_t n(buffers.localPositions[i] - line); // Less than 16 as the buffers are always left this way by _flushStagedFactors
			if (n > 0) {
				for (uint64_t k(n) ; k < 16 ; k++) line[k] = line[0];
				if (cursor == end) {
					cursor = _newBucketChunk(_sieves[j], sieveIteration, buffers.spare);
					end = cursor + bucketChunkSize;
				}
				writeBucketLine(cursor, line);
				cursor += 16;
			}
			if (cursor != nullptr) {
				const uint32_t first(*(end - bucketChunkSize));
				while (cursor < end) *(cursor++) = first;
			}
			buffers.cursors[i] = nullptr;
			buffers.cursorEnds[i] = nullptr;
			buffers.localPositions[i] = line;
		}
	}
#ifdef __SSE2__
	_mm_sfence();
#endif
}

// Lane mode: stages factors to eliminate given among the ones of all the lanes (< totalFactorMax) for the Sieve of their lane.
// Unless told not to (see _kernelFilter), only the factors in a group that still has a candidate are kept, which is first checked here for all the lanes at once: the
// order of the factors is random, so nearly each of them needs a part of survivorGroups that is not in the cache, and it is asked for some factors ahead.
void Instance::_stageLaneFactors(PresieveBuffers &buffers, uint64_t *factors, uint64_t count) {
	const uint64_t sieveBits(_sieveBits), laneMagic(_laneMagic), factorMax(_factorMax), stride(buffers.stride);
	if (_kernelFilter) {
		constexpr uint64_t ahead(32);
		const uint64_t t0(phaseClock());
		const uint32_t *survivorGroups(_survivorGroupsAll);
		const uint32_t groupBits(_survivorGroupBits);
		for (uint64_t i(0) ; i < std::min(count, ahead) ; i++)
			__builtin_prefetch(&survivorGroups[factors[i] >> (groupBits + 5U)]);
		count = groupBits == 6U ? filterSurvivors(factors, 0, count, survivorGroups, 6U, ahead) : filterSurvivors(factors, 0, count, survivorGroups, groupBits, ahead);
		const uint64_t dt(phaseClock() - t0);
		phaseTimes[PhaseFlush] += dt;
		phaseTimes[PhaseLaneFilter] += dt;
	}
	const uint32_t stagedCapacity(_stagedCapacity);
	uint32_t* const staged(buffers.staged);
	uint32_t* const stagedCounts(buffers.stagedCounts);
	for (uint64_t i(0) ; i < count ; i++) {
		const uint64_t factor(factors[i]), lane(((factor >> sieveBits)*laneMagic) >> 32);
		uint32_t stagedCount(stagedCounts[lane]);
		if (__builtin_expect(stagedCount >= stagedCapacity, 0)) {
			_flushStagedFactors(buffers, lane, 1);
			stagedCount = stagedCounts[lane];
		}
		staged[lane*stride + stagedCount] = static_cast<uint32_t>(factor - lane*factorMax);
		stagedCounts[lane] = stagedCount + 1U;
	}
}

#ifdef STELLA_X64
#define STELLA_INLINE_AVX512 static inline __attribute__((always_inline, target("avx512f,fma,popcnt")))
// (x - y) mod p for 16 primes, with 0 <= x, y < p < 2^32.
STELLA_INLINE_AVX512 __m512i subMod16(const __m512i x, const __m512i y, const __m512i p) {
	const __m512i d(_mm512_sub_epi32(x, y));
	return _mm512_mask_add_epi32(d, _mm512_cmplt_epu32_mask(x, y), d, p);
}
// Brings r from [-p, 2p[ to [0, p[.
STELLA_INLINE_AVX512 __m512d reduceOnce8(__m512d r, const __m512d p) {
	r = _mm512_mask_add_pd(r, _mm512_cmp_pd_mask(r, _mm512_setzero_pd(), _CMP_LT_OQ), r, p);
	return _mm512_mask_sub_pd(r, _mm512_cmp_pd_mask(r, p, _CMP_GE_OQ), r, p);
}
// (c*a) mod p for 8 primes, with the integers c < 2^52 and a < p < 2^32 given as double precision numbers and pInv ~ 1/p.
// The quotients are estimated with pInv (they can be off by one) and the remainders are then computed exactly thanks to the fused multiply-add.
STELLA_INLINE_AVX512 __m256i mulConstMod8(const __m512d c, const __m512d a, const __m512d p, const __m512d pInv) {
	const __m512d cr(reduceOnce8(_mm512_fnmadd_pd(_mm512_roundscale_pd(_mm512_mul_pd(c, pInv), _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC), p, c), p)); // c mod p
	const __m512d h(_mm512_mul_pd(a, cr)), l(_mm512_fmsub_pd(a, cr, h)); // a*cr = h + l exactly
	const __m512d q(_mm512_roundscale_pd(_mm512_mul_pd(h, pInv), _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC));
	return _mm512_cvttpd_epu32(reduceOnce8(_mm512_add_pd(_mm512_fnmadd_pd(q, p, h), l), p));
}

// Presieve for the prime numbers with indexes from firstPrimeIndex to lastPrimeIndex (a multiple of 16 of them, all >= denseLimit and < 2^32), 16 at once and without unpredictable branches.
// Computes the same factors to eliminate as the generic code in _doPresieveTask. Returns false if the work was invalidated meanwhile.
STELLA_TARGET_AVX512 bool Instance::_presieveBucketsAvx512(const uint64_t workIndex, const mpz_class &firstCandidate, const uint64_t firstPrimeIndex, const uint64_t lastPrimeIndex, PresieveBuffers &buffers) {
	constexpr uint64_t blockSize(256);
	const uint64_t tupleSize(_pattern.size()), sieveWorkers(_sieveWorkers), factorMax(_factorMax), stagedCapacity(_stagedCapacity);
	const mp_srcptr candidateLimbs(firstCandidate.get_mpz_t()->_mp_d);
	const mp_size_t candidateSize(firstCandidate.get_mpz_t()->_mp_size);
	const uint32_t *primes(_primes32.data()), *inverses(_modularInverses32.data());
	const uint64_t *offsetDiffs(_primorialOffsetDiff.data());
	const double *offsetDiffsDouble(_primorialOffsetDiffDouble.data());
	uint32_t halfPattern[16];
	for (uint64_t f(0) ; f < tupleSize ; f++) halfPattern[f] = _halfPattern[f];
	const __m512i factorLast(_mm512_set1_epi32(static_cast<int>(static_cast<uint32_t>(factorMax - 1ULL))));
	const bool laneMode(_laneMode);
	const __m512d one(_mm512_set1_pd(1.));
	uint32_t fps[blockSize], ps32[16];
	uint64_t remainders[16];
	for (uint64_t blockStart(firstPrimeIndex) ; blockStart < lastPrimeIndex ; blockStart += blockSize) {
		if (!_works[workIndex].current)
			return false;
		const uint64_t blockEnd(std::min(blockStart + blockSize, lastPrimeIndex)), t0(phaseClock());
		// First eliminated primorial factor fp for the first number of the constellation and the first Primorial Offset, see _doPresieveTask.
		for (uint64_t i(blockStart) ; i < blockEnd ; i += 16) {
			const uint32_t cnt(__builtin_clz(primes[i]));
			uint32_t *fp(&fps[i - blockStart]);
			if (static_cast<uint32_t>(__builtin_clz(primes[i + 15])) == cnt) {
				const __m512i inverse(_mm512_loadu_si512(&inverses[i]));
				_mm512_storeu_si512(ps32, _mm512_sll_epi32(_mm512_loadu_si512(&primes[i]), _mm_cvtsi32_si128(static_cast<int>(cnt))));
				_mm512_storeu_si512(&remainders[0], _mm512_cvtepu32_epi64(_mm512_castsi512_si256(inverse)));
				_mm512_storeu_si512(&remainders[8], _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64(inverse, 1)));
				rie_mod_1s_2p_8times(candidateLimbs, candidateSize, &ps32[0], cnt, &_modPrecompute[i], &remainders[0]);
				rie_mod_1s_2p_8times(candidateLimbs, candidateSize, &ps32[8], cnt, &_modPrecompute[i + 8], &remainders[8]);
				CLOBBER_XMM6_TO_15;
				_mm256_storeu_si256(reinterpret_cast<__m256i*>(&fp[0]), _mm512_cvtepi64_epi32(_mm512_loadu_si512(&remainders[0])));
				_mm256_storeu_si256(reinterpret_cast<__m256i*>(&fp[8]), _mm512_cvtepi64_epi32(_mm512_loadu_si512(&remainders[8])));
			}
			else { // The 16 primes do not have the same number of bits (happens once per power of 2)
				for (uint64_t j(0) ; j < 16 ; j++) {
					const uint64_t p(primes[i + j]), cnt64(__builtin_clzll(p)), ps(p << cnt64);
					const uint64_t remainder(rie_mod_1s_4p(candidateLimbs, candidateSize, ps, cnt64, &_modPrecompute[i + j]));
					const uint64_t pa(ps - remainder);
					uint64_t r, n[2];
					umul_ppmm(n[1], n[0], pa, static_cast<uint64_t>(inverses[i + j]));
					udiv_rnnd_preinv(r, n[1], n[0], ps, _modPrecompute[i + j]);
					fp[j] = r >> cnt64;
				}
			}
		}
		const uint64_t t1(phaseClock());
		phaseTimes[PhaseFirstFactors] += t1 - t0;
		// Factors to eliminate for every Sieve and constellation offset.
		for (uint64_t i(blockStart) ; i < blockEnd ; i += 16) {
			const __m512i p(_mm512_loadu_si512(&primes[i])), inverse(_mm512_loadu_si512(&inverses[i]));
			__m512i fp(_mm512_loadu_si512(&fps[i - blockStart]));
			__m512i mi[4]; // mi[k] = (2*k*inverse) % p for k > 0
			mi[0] = inverse;
			mi[1] = subMod16(inverse, _mm512_sub_epi32(p, inverse), p);
			mi[2] = subMod16(mi[1], _mm512_sub_epi32(p, mi[1]), p);
			mi[3] = subMod16(mi[1], _mm512_sub_epi32(p, mi[2]), p);
			const __m512d pLow(_mm512_cvtepu32_pd(_mm512_castsi512_si256(p))), pHigh(_mm512_cvtepu32_pd(_mm512_extracti64x4_epi64(p, 1))),
			              pInvLow(_mm512_div_pd(one, pLow)), pInvHigh(_mm512_div_pd(one, pHigh)),
			              inverseLow(_mm512_cvtepu32_pd(_mm512_castsi512_si256(inverse))), inverseHigh(_mm512_cvtepu32_pd(_mm512_extracti64x4_epi64(inverse, 1)));
			const uint64_t pMin(primes[i]);
			const bool severalFactors(pMin < factorMax); // Whether a prime can eliminate several factors for a given Sieve and constellation offset
			const uint64_t stagedNeed(severalFactors ? 16ULL*tupleSize*((factorMax - 1ULL)/pMin + 1ULL) : 16ULL*tupleSize);
			__m512i r(_mm512_setzero_si512());
			const __m512i fpFirst(fp);
			for (uint64_t j(0) ; j < sieveWorkers ; j++) {
				if (j > 0) { // Adjust to the Primorial Offset of this Sieve, or to its lane
					if (laneMode) {
						if (j == 1) { // The first factor of a lane is the one of the previous lane minus factorMax, and fp is now the factor for the last constellation offset
							const __m512d c(_mm512_set1_pd(static_cast<double>(factorMax)));
							const __m512i laneStep(_mm512_inserti64x4(_mm512_castsi256_si512(mulConstMod8(c, one, pLow, pInvLow)), mulConstMod8(c, one, pHigh, pInvHigh), 1)); // factorMax % p
							r = subMod16(laneStep, subMod16(fpFirst, fp, p), p);
						}
					}
					else if (j == 1 || offsetDiffs[j - 1] != offsetDiffs[j - 2]) {
						const __m512d c(_mm512_set1_pd(offsetDiffsDouble[j - 1]));
						r = _mm512_inserti64x4(_mm512_castsi256_si512(mulConstMod8(c, inverseLow, pLow, pInvLow)), mulConstMod8(c, inverseHigh, pHigh, pInvHigh), 1);
					}
					fp = subMod16(fp, r, p);
				}
				uint32_t* const staged(buffers.staged + j*buffers.stride);
				uint64_t stagedCount(buffers.stagedCounts[j]);
				if (stagedCount + stagedNeed > stagedCapacity) {
					buffers.stagedCounts[j] = stagedCount;
					_flushStagedFactors(buffers, j, stagedNeed);
					stagedCount = buffers.stagedCounts[j];
				}
				uint32_t *dst(staged + stagedCount);
				if (!severalFactors) {
					for (uint64_t f(0) ; ; ) {
						const __mmask16 k(_mm512_cmple_epu32_mask(fp, factorLast)); // fp < factorMax
						_mm512_storeu_si512(dst, _mm512_maskz_compress_epi32(k, fp));
						dst += _mm_popcnt_u32(k);
						if (++f == tupleSize) break;
						fp = subMod16(fp, mi[halfPattern[f]], p);
					}
				}
				else {
					for (uint64_t f(0) ; ; ) {
						__m512i g(fp);
						__mmask16 k(_mm512_cmple_epu32_mask(g, factorLast));
						while (k != 0) { // g, g + p, g + 2p... while < factorMax
							_mm512_storeu_si512(dst, _mm512_maskz_compress_epi32(k, g));
							dst += _mm_popcnt_u32(k);
							g = _mm512_mask_add_epi32(g, k, g, p);
							k = _mm512_mask_cmple_epu32_mask(_mm512_mask_cmpge_epu32_mask(k, g, p), g, factorLast); // g >= p unless the addition overflowed
						}
						if (++f == tupleSize) break;
						fp = subMod16(fp, mi[halfPattern[f]], p);
					}
				}
				buffers.stagedCounts[j] = dst - staged;
			}
		}
		phaseTimes[PhaseOtherFactors] += phaseClock() - t1; // Includes PhaseFlush
	}
	return true;
}

// The code below handles 8 primes at once in 64 bit lanes, for primes from 2^24 to 2^40. The modular arithmetic that needs multiplications is done with double precision
// numbers, which represent the integers below 2^53 exactly: quotients are estimated with pInv ~ 1/p (they can be off by one) and the remainders are then exact thanks
// to the fused multiply-add. Only AVX-512 F is needed (the conversions of 64 bit integers are AVX-512 DQ, so they are done by hand).
STELLA_INLINE_AVX512 __m512d u52ToDouble(const __m512i x) { // x < 2^52
	const __m512i magic(_mm512_set1_epi64(0x4330000000000000LL)); // 2^52 as a double precision number
	return _mm512_sub_pd(_mm512_castsi512_pd(_mm512_or_si512(x, magic)), _mm512_castsi512_pd(magic));
}
STELLA_INLINE_AVX512 __m512i doubleToU52(const __m512d x) { // x: an integer in [0, 2^52[
	const __m512i magic(_mm512_set1_epi64(0x4330000000000000LL));
	return _mm512_xor_si512(_mm512_castpd_si512(_mm512_add_pd(x, _mm512_castsi512_pd(magic))), magic);
}
STELLA_INLINE_AVX512 __m512d truncate8(const __m512d x) {return _mm512_roundscale_pd(x, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);}
// c mod p for an integer 0 <= c < 2^52.
STELLA_INLINE_AVX512 __m512d constMod8(const __m512d c, const __m512d p, const __m512d pInv) {
	return reduceOnce8(_mm512_fnmadd_pd(truncate8(_mm512_mul_pd(c, pInv)), p, c), p);
}
// (a*b) mod p for integers 0 <= a, b < p.
STELLA_INLINE_AVX512 __m512d mulMod8(const __m512d a, const __m512d b, const __m512d p, const __m512d pInv) {
	const __m512d h(_mm512_mul_pd(a, b)), l(_mm512_fmsub_pd(a, b, h)); // a*b = h + l exactly
	return reduceOnce8(_mm512_add_pd(_mm512_fnmadd_pd(truncate8(_mm512_mul_pd(h, pInv)), p, h), l), p);
}
// n mod p for a large number given by its 32 bit limbs, the most significant one first (Horner's method; the intermediate values stay within ]-2p, 2p + 2^32[).
STELLA_INLINE_AVX512 __m512d limbsMod8(const double *limbs, const uint64_t nLimbs, const __m512d p, const __m512d pInv) {
	const __m512d two32(_mm512_set1_pd(4294967296.));
	__m512d s(nLimbs > 0 ? _mm512_set1_pd(limbs[0]) : _mm512_setzero_pd());
	for (uint64_t l(1) ; l < nLimbs ; l++) {
		const __m512d h(_mm512_mul_pd(s, two32));
		s = _mm512_add_pd(_mm512_fnmadd_pd(truncate8(_mm512_mul_pd(h, pInv)), p, h), _mm512_set1_pd(limbs[l]));
	}
	return reduceOnce8(_mm512_fnmadd_pd(truncate8(_mm512_mul_pd(s, pInv)), p, s), p);
}
// (x + y) mod p and (x - y) mod p for 0 <= x, y < p < 2^63.
STELLA_INLINE_AVX512 __m512i addMod8(const __m512i x, const __m512i y, const __m512i p) {
	const __m512i s(_mm512_add_epi64(x, y));
	return _mm512_mask_sub_epi64(s, _mm512_cmpge_epu64_mask(s, p), s, p);
}
STELLA_INLINE_AVX512 __m512i subMod8(const __m512i x, const __m512i y, const __m512i p) {
	const __m512i d(_mm512_sub_epi64(x, y));
	return _mm512_mask_add_epi64(d, _mm512_cmplt_epu64_mask(x, y), d, p);
}
// 8 consecutive prime numbers >= 2^32 from the compact table (index: in this table; *high: range of the previous call or 1, updated).
STELLA_INLINE_AVX512 __m512i loadPrimes64(const uint32_t *low, const uint64_t *rangeStarts, const uint64_t index, uint64_t *high) {
	while (index >= rangeStarts[*high + 1ULL]) (*high)++;
	const __m512i lows(_mm512_cvtepu32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(&low[index]))));
	if (__builtin_expect(index + 8ULL <= rangeStarts[*high + 1ULL], 1))
		return _mm512_or_si512(lows, _mm512_set1_epi64(static_cast<long long>(*high << 32)));
	uint64_t primes[8], h(*high);
	for (uint64_t l(0) ; l < 8 ; l++) {
		while (index + l >= rangeStarts[h + 1ULL]) h++;
		primes[l] = (h << 32) | low[index + l];
	}
	return _mm512_loadu_si512(primes);
}

// Modular inverses of the primorial for the primes >= 2^32 with indexes from first to last (in their table, at least 16 of them), 16 at once: remainder of the primorial,
// then extended Euclidean algorithm, whose values are all exact as double precision numbers (see _presieveBuckets64Avx512 for the arithmetic).
STELLA_TARGET_AVX512 void Instance::_modularInverses64Avx512(const uint64_t first, const uint64_t last, const double *primorialLimbs, const uint64_t nLimbs) {
	const __m512d one(_mm512_set1_pd(1.)), zero(_mm512_setzero_pd());
	uint64_t high(1);
	for (uint64_t start(first) ; start < last ; start += 16) {
		const uint64_t index(std::min<uint64_t>(start, last - 16ULL)); // The last primes may be done twice
		if (index != start) high = 1;
		__m512d p[2], r0[2], r1[2], t0[2], t1[2];
		for (uint64_t g(0) ; g < 2 ; g++) {
			p[g] = u52ToDouble(loadPrimes64(_primes64Low.data(), _primes64RangeStarts.data(), index + 8ULL*g, &high));
			r0[g] = p[g];
			r1[g] = limbsMod8(primorialLimbs, nLimbs, p[g], _mm512_div_pd(one, p[g]));
			t0[g] = zero;
			t1[g] = one;
		}
		// r0 = t0*primorial and r1 = t1*primorial modulo p at every step; at the end, r0 = 1 (r1 = 0) and t0 is the inverse, between -p and p.
		for (;;) {
			const __mmask8 active0(_mm512_cmp_pd_mask(r1[0], zero, _CMP_NEQ_OQ)), active1(_mm512_cmp_pd_mask(r1[1], zero, _CMP_NEQ_OQ));
			if ((active0 | active1) == 0) break;
			const __mmask8 active[2] = {active0, active1};
			for (uint64_t g(0) ; g < 2 ; g++) {
				const __m512d q(truncate8(_mm512_maskz_div_pd(active[g], r0[g], r1[g]))); // Exact: the quotient of two integers < 2^40 is never rounded up to the next integer
				const __m512d r2(_mm512_fnmadd_pd(q, r1[g], r0[g])), t2(_mm512_fnmadd_pd(q, t1[g], t0[g]));
				r0[g] = _mm512_mask_mov_pd(r0[g], active[g], r1[g]);
				r1[g] = _mm512_mask_mov_pd(r1[g], active[g], r2);
				t0[g] = _mm512_mask_mov_pd(t0[g], active[g], t1[g]);
				t1[g] = _mm512_mask_mov_pd(t1[g], active[g], t2);
			}
		}
		for (uint64_t g(0) ; g < 2 ; g++) {
			const __m512i inverse(doubleToU52(_mm512_mask_add_pd(t0[g], _mm512_cmp_pd_mask(t0[g], zero, _CMP_LT_OQ), t0[g], p[g])));
			_mm256_storeu_si256(reinterpret_cast<__m256i*>(&_modularInverses64Low[index + 8ULL*g]), _mm512_cvtepi64_epi32(inverse));
			_mm_storel_epi64(reinterpret_cast<__m128i*>(&_modularInverses64High[index + 8ULL*g]), _mm512_cvtepi64_epi8(_mm512_srli_epi64(inverse, 32)));
		}
	}
}

// Presieve for the prime numbers with indexes from firstPrimeIndex to lastPrimeIndex (a multiple of 8 of them, all in the same table), 8 at once.
// In lane mode: primes >= factorMax, whose factors to eliminate are found for all the lanes at once, in [0, totalFactorMax[. Else: primes >= 2^32, for which each Sieve
// and constellation offset has at most one factor to eliminate. Computes the same factors as the generic code in _doPresieveTask. Returns false if the work was invalidated meanwhile.
// The first factor fp for the first Primorial Offset is the solution of firstCandidate + primorial*f = 0 modulo p. As firstCandidate = primorial*k + primorialOffset
// (kLimbs: 32 bit limbs of k, most significant first), fp = -(k + primorialOffset*inverse) mod p, which is much cheaper than a remainder of the whole candidate.
STELLA_TARGET_AVX512 bool Instance::_presieveBuckets64Avx512(const uint64_t workIndex, const double *kLimbs, const uint64_t nLimbs, const uint64_t firstPrimeIndex, const uint64_t lastPrimeIndex, PresieveBuffers &buffers) {
	constexpr uint64_t blockSize(256);
	const uint64_t tupleSize(_pattern.size()), sieveWorkers(_sieveWorkers), factorMax(_factorMax), totalFactorMax(_totalFactorMax), stagedCapacity(_stagedCapacity), wideCapacity(_wideCapacity), nPrimes32(_nPrimes32);
	const bool laneMode(_laneMode), primes64(firstPrimeIndex >= nPrimes32);
	const uint32_t *primesLow(primes64 ? _primes64Low.data() : _primes32.data()), *inversesLow(primes64 ? _modularInverses64Low.data() : _modularInverses32.data());
	const uint8_t *inversesHigh(_modularInverses64High.data());
	const uint64_t *rangeStarts(_primes64RangeStarts.data());
	const uint64_t tableOffset(primes64 ? nPrimes32 : 0ULL);
	const uint64_t *offsetDiffs(_primorialOffsetDiff.data());
	const double *offsetDiffsDouble(_primorialOffsetDiffDouble.data());
	uint32_t halfPattern[16];
	for (uint64_t f(0) ; f < tupleSize ; f++) halfPattern[f] = _halfPattern[f];
	const __m512i limit(_mm512_set1_epi64(static_cast<long long>(laneMode ? totalFactorMax : factorMax)));
	const __m512d one(_mm512_set1_pd(1.)), zero(_mm512_setzero_pd()), firstOffset(_mm512_set1_pd(_firstOffsetDouble));
	uint64_t fps[blockSize], high(1);
	uint64_t* const wide(buffers.wide);
	uint64_t wideCount(0);
	for (uint64_t blockStart(firstPrimeIndex) ; blockStart < lastPrimeIndex ; blockStart += blockSize) {
		if (!_works[workIndex].current)
			return false;
		const uint64_t blockEnd(std::min(blockStart + blockSize, lastPrimeIndex)), t0(phaseClock()), highAtStart(high);
		for (uint64_t i(blockStart) ; i < blockEnd ; i += 8) {
			const uint64_t index(i - tableOffset);
			__m512i p, inverse(_mm512_cvtepu32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(&inversesLow[index]))));
			if (primes64) {
				p = loadPrimes64(primesLow, rangeStarts, index, &high);
				inverse = _mm512_or_si512(inverse, _mm512_slli_epi64(_mm512_cvtepu8_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(&inversesHigh[index]))), 32));
			}
			else
				p = _mm512_cvtepu32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(&primesLow[index])));
			const __m512d pd(u52ToDouble(p)), pInv(_mm512_div_pd(one, pd));
			__m512d s(_mm512_add_pd(limbsMod8(kLimbs, nLimbs, pd, pInv), mulMod8(constMod8(firstOffset, pd, pInv), u52ToDouble(inverse), pd, pInv)));
			s = _mm512_mask_sub_pd(s, _mm512_cmp_pd_mask(s, pd, _CMP_GE_OQ), s, pd);
			_mm512_storeu_si512(&fps[i - blockStart], doubleToU52(_mm512_mask_sub_pd(s, _mm512_cmp_pd_mask(s, zero, _CMP_NEQ_OQ), pd, s))); // p - s, or 0 if s = 0
		}
		const uint64_t t1(phaseClock());
		phaseTimes[PhaseFirstFactors] += t1 - t0;
		high = highAtStart;
		for (uint64_t i(blockStart) ; i < blockEnd ; i += 8) {
			const uint64_t index(i - tableOffset);
			__m512i p, inverse(_mm512_cvtepu32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(&inversesLow[index]))));
			if (primes64) {
				p = loadPrimes64(primesLow, rangeStarts, index, &high);
				inverse = _mm512_or_si512(inverse, _mm512_slli_epi64(_mm512_cvtepu8_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(&inversesHigh[index]))), 32));
			}
			else
				p = _mm512_cvtepu32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(&primesLow[index])));
			__m512i fp(_mm512_loadu_si512(&fps[i - blockStart]));
			__m512i mi[4]; // mi[k] = (2*k*inverse) % p for k > 0
			mi[0] = inverse;
			mi[1] = addMod8(inverse, inverse, p);
			mi[2] = addMod8(mi[1], mi[1], p);
			mi[3] = addMod8(mi[1], mi[2], p);
			if (laneMode) {
				uint64_t pMin[1];
				_mm_storel_epi64(reinterpret_cast<__m128i*>(pMin), _mm512_castsi512_si128(p));
				const bool severalFactors(pMin[0] < totalFactorMax); // Whether a prime can eliminate several factors for a given constellation offset
				const uint64_t wideNeed(severalFactors ? 8ULL*tupleSize*((totalFactorMax - 1ULL)/pMin[0] + 1ULL) : 8ULL*tupleSize);
				if (wideCount + wideNeed > wideCapacity) {
					_stageLaneFactors(buffers, wide, wideCount);
					wideCount = 0;
				}
				for (uint64_t f(0) ; ; ) {
					__mmask8 k(_mm512_cmplt_epu64_mask(fp, limit));
					_mm512_storeu_si512(&wide[wideCount], _mm512_maskz_compress_epi64(k, fp));
					wideCount += _mm_popcnt_u32(k);
					if (severalFactors) {
						__m512i g(fp);
						for (;;) { // g + p, g + 2p... while < totalFactorMax
							g = _mm512_mask_add_epi64(g, k, g, p);
							k = _mm512_mask_cmplt_epu64_mask(k, g, limit);
							if (k == 0) break;
							_mm512_storeu_si512(&wide[wideCount], _mm512_maskz_compress_epi64(k, g));
							wideCount += _mm_popcnt_u32(k);
						}
					}
					if (++f == tupleSize) break;
					fp = subMod8(fp, mi[halfPattern[f]], p);
				}
			}
			else {
				const __m512d pd(u52ToDouble(p)), pInv(_mm512_div_pd(one, pd)), inverseD(u52ToDouble(inverse));
				__m512i r(_mm512_setzero_si512());
				for (uint64_t j(0) ; j < sieveWorkers ; j++) {
					if (j > 0) { // Adjust to the Primorial Offset of this Sieve
						if (j == 1 || offsetDiffs[j - 1] != offsetDiffs[j - 2])
							r = doubleToU52(mulMod8(constMod8(_mm512_set1_pd(offsetDiffsDouble[j - 1]), pd, pInv), inverseD, pd, pInv));
						fp = subMod8(fp, r, p);
					}
					uint32_t* const staged(buffers.staged + j*buffers.stride);
					uint64_t stagedCount(buffers.stagedCounts[j]);
					if (stagedCount + 8ULL*tupleSize > stagedCapacity) {
						_flushStagedFactors(buffers, j, 8ULL*tupleSize);
						stagedCount = buffers.stagedCounts[j];
					}
					uint32_t *dst(staged + stagedCount);
					for (uint64_t f(0) ; ; ) {
						const __mmask8 k(_mm512_cmplt_epu64_mask(fp, limit)); // fp < factorMax <= 2^32 <= p
						_mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), _mm512_cvtepi64_epi32(_mm512_maskz_compress_epi64(k, fp)));
						dst += _mm_popcnt_u32(k);
						if (++f == tupleSize) break;
						fp = subMod8(fp, mi[halfPattern[f]], p);
					}
					buffers.stagedCounts[j] = dst - staged;
				}
			}
		}
		phaseTimes[PhaseOtherFactors] += phaseClock() - t1; // Includes PhaseFlush
	}
	if (wideCount > 0)
		_stageLaneFactors(buffers, wide, wideCount);
	return true;
}

// Same as subMod16, reduceOnce8 and mulConstMod8 with AVX2 and FMA, for the processors without AVX-512: 8 primes at once (4 for the double precision part).
#define STELLA_INLINE_AVX2FMA static inline __attribute__((always_inline, target("avx2,fma,popcnt")))
STELLA_INLINE_AVX2FMA __m256i subMod8(const __m256i x, const __m256i y, const __m256i p) {
	const __m256i d(_mm256_sub_epi32(x, y)), noBorrow(_mm256_cmpeq_epi32(_mm256_max_epu32(x, y), x)); // x >= y (there are no unsigned comparisons)
	return _mm256_add_epi32(d, _mm256_andnot_si256(noBorrow, p));
}
STELLA_INLINE_AVX2FMA __m256d reduceOnce4(__m256d r, const __m256d p) {
	r = _mm256_add_pd(r, _mm256_and_pd(_mm256_cmp_pd(r, _mm256_setzero_pd(), _CMP_LT_OQ), p));
	return _mm256_sub_pd(r, _mm256_and_pd(_mm256_cmp_pd(r, p, _CMP_GE_OQ), p));
}
// The conversions between unsigned 32 bit integers and double precision numbers only exist for signed integers: 2^31 is subtracted before and added after.
STELLA_INLINE_AVX2FMA __m256d u32ToDouble4(const __m128i x) {
	return _mm256_add_pd(_mm256_cvtepi32_pd(_mm_xor_si128(x, _mm_set1_epi32(static_cast<int>(0x80000000U)))), _mm256_set1_pd(2147483648.));
}
STELLA_INLINE_AVX2FMA __m128i mulConstMod4(const __m256d c, const __m256d a, const __m256d p, const __m256d pInv) {
	const __m256d cr(reduceOnce4(_mm256_fnmadd_pd(_mm256_round_pd(_mm256_mul_pd(c, pInv), _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC), p, c), p)); // c mod p
	const __m256d h(_mm256_mul_pd(a, cr)), l(_mm256_fmsub_pd(a, cr, h)); // a*cr = h + l exactly
	const __m256d q(_mm256_round_pd(_mm256_mul_pd(h, pInv), _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC));
	const __m256d r(reduceOnce4(_mm256_add_pd(_mm256_fnmadd_pd(q, p, h), l), p));
	return _mm_xor_si128(_mm256_cvttpd_epi32(_mm256_sub_pd(r, _mm256_set1_pd(2147483648.))), _mm_set1_epi32(static_cast<int>(0x80000000U)));
}
// AVX2 has no instruction to bring the entries selected by a mask to the front of a vector: this is done with a permutation taken from a table indexed by the mask.
struct CompressTable8 {
	alignas(64) uint8_t indexes[256][8];
	constexpr CompressTable8() : indexes() {
		for (uint32_t mask(0) ; mask < 256 ; mask++) {
			uint32_t n(0);
			for (uint32_t i(0) ; i < 8 ; i++) {
				if (((mask >> i) & 1U) != 0U) indexes[mask][n++] = static_cast<uint8_t>(i);
			}
		}
	}
};
static constexpr CompressTable8 compressTable8;
STELLA_INLINE_AVX2FMA uint32_t* compressStore8(uint32_t *dst, const __m256i x, const uint32_t mask) { // Writes 8 entries, the selected ones first, and returns the position after these
	_mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), _mm256_permutevar8x32_epi32(x, _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(compressTable8.indexes[mask])))));
	return dst + _mm_popcnt_u32(mask);
}
STELLA_INLINE_AVX2FMA __m256i notAbove8(const __m256i x, const __m256i limit) {return _mm256_cmpeq_epi32(_mm256_min_epu32(x, limit), x);} // x <= limit
STELLA_INLINE_AVX2FMA uint32_t mask8(const __m256i x) {return static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(x)));}

// Presieve for the prime numbers with indexes from firstPrimeIndex to lastPrimeIndex (a multiple of 8 of them, all >= denseLimit and < 2^32), 8 at once and without unpredictable branches.
// Computes the same factors to eliminate as _presieveBucketsAvx512 and the generic code in _doPresieveTask. Returns false if the work was invalidated meanwhile.
STELLA_TARGET_AVX2FMA bool Instance::_presieveBucketsAvx2(const uint64_t workIndex, const mpz_class &firstCandidate, const uint64_t firstPrimeIndex, const uint64_t lastPrimeIndex, PresieveBuffers &buffers) {
	constexpr uint64_t blockSize(256);
	const uint64_t tupleSize(_pattern.size()), sieveWorkers(_sieveWorkers), factorMax(_factorMax), stagedCapacity(_stagedCapacity);
	const mp_srcptr candidateLimbs(firstCandidate.get_mpz_t()->_mp_d);
	const mp_size_t candidateSize(firstCandidate.get_mpz_t()->_mp_size);
	const uint32_t *primes(_primes32.data()), *inverses(_modularInverses32.data());
	const uint64_t *offsetDiffs(_primorialOffsetDiff.data());
	const double *offsetDiffsDouble(_primorialOffsetDiffDouble.data());
	const bool laneMode(_laneMode);
	uint32_t halfPattern[16];
	for (uint64_t f(0) ; f < tupleSize ; f++) halfPattern[f] = _halfPattern[f];
	uint32_t fps[blockSize], ps32[8];
	uint64_t remainders[8];
	for (uint64_t blockStart(firstPrimeIndex) ; blockStart < lastPrimeIndex ; blockStart += blockSize) {
		if (!_works[workIndex].current)
			return false;
		const uint64_t blockEnd(std::min(blockStart + blockSize, lastPrimeIndex)), t0(phaseClock());
		// First eliminated primorial factor fp for the first number of the constellation and the first Primorial Offset, see _doPresieveTask.
		for (uint64_t i(blockStart) ; i < blockEnd ; i += 8) {
			const uint32_t cnt(__builtin_clz(primes[i]));
			uint32_t *fp(&fps[i - blockStart]);
			if (static_cast<uint32_t>(__builtin_clz(primes[i + 7])) == cnt) {
				for (uint64_t j(0) ; j < 8 ; j++) {
					ps32[j] = primes[i + j] << cnt;
					remainders[j] = inverses[i + j];
				}
				rie_mod_1s_2p_8times(candidateLimbs, candidateSize, &ps32[0], cnt, &_modPrecompute[i], &remainders[0]);
				CLOBBER_XMM6_TO_15;
				for (uint64_t j(0) ; j < 8 ; j++)
					fp[j] = static_cast<uint32_t>(remainders[j]);
			}
			else { // The 8 primes do not have the same number of bits (happens once per power of 2)
				for (uint64_t j(0) ; j < 8 ; j++) {
					const uint64_t p(primes[i + j]), cnt64(__builtin_clzll(p)), ps(p << cnt64);
					const uint64_t remainder(rie_mod_1s_4p(candidateLimbs, candidateSize, ps, cnt64, &_modPrecompute[i + j]));
					const uint64_t pa(ps - remainder);
					uint64_t r, n[2];
					umul_ppmm(n[1], n[0], pa, static_cast<uint64_t>(inverses[i + j]));
					udiv_rnnd_preinv(r, n[1], n[0], ps, _modPrecompute[i + j]);
					fp[j] = r >> cnt64;
				}
			}
		}
		const uint64_t t1(phaseClock());
		phaseTimes[PhaseFirstFactors] += t1 - t0;
		// Factors to eliminate for every Sieve and constellation offset.
		const __m256i factorLast(_mm256_set1_epi32(static_cast<int>(static_cast<uint32_t>(factorMax - 1ULL))));
		const __m256d one(_mm256_set1_pd(1.));
		for (uint64_t i(blockStart) ; i < blockEnd ; i += 8) {
			const __m256i p(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(&primes[i]))), inverse(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(&inverses[i])));
			__m256i fp(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(&fps[i - blockStart])));
			__m256i mi[4]; // mi[k] = (2*k*inverse) % p for k > 0
			mi[0] = inverse;
			mi[1] = subMod8(inverse, _mm256_sub_epi32(p, inverse), p);
			mi[2] = subMod8(mi[1], _mm256_sub_epi32(p, mi[1]), p);
			mi[3] = subMod8(mi[1], _mm256_sub_epi32(p, mi[2]), p);
			// What must be subtracted from the factor of the first number of the constellation to get the one of each other number: the factors of a Sieve are then computed
			// independently from each other rather than one from the previous one, so the processor does not have to wait for a result to start the next computation.
			__m256i shifts[16];
			shifts[0] = _mm256_setzero_si256();
			for (uint64_t f(1) ; f < tupleSize ; f++)
				shifts[f] = subMod8(shifts[f - 1], _mm256_sub_epi32(p, mi[halfPattern[f]]), p); // (shifts[f - 1] + mi[halfPattern[f]]) % p
			const __m256i shiftLast(shifts[tupleSize - 1ULL]);
			const __m256d pLow(u32ToDouble4(_mm256_castsi256_si128(p))), pHigh(u32ToDouble4(_mm256_extracti128_si256(p, 1))),
			              pInvLow(_mm256_div_pd(one, pLow)), pInvHigh(_mm256_div_pd(one, pHigh)),
			              inverseLow(u32ToDouble4(_mm256_castsi256_si128(inverse))), inverseHigh(u32ToDouble4(_mm256_extracti128_si256(inverse, 1)));
			const uint64_t pMin(primes[i]);
			const bool severalFactors(pMin < factorMax); // Whether a prime can eliminate several factors for a given Sieve and constellation offset
			const uint64_t stagedNeed(severalFactors ? 8ULL*tupleSize*((factorMax - 1ULL)/pMin + 1ULL) : 8ULL*tupleSize);
			__m256i r(_mm256_setzero_si256()); // From the first number of the constellation for a Sieve to the first one for the next Sieve
			for (uint64_t j(0) ; j < sieveWorkers ; j++) {
				if (j > 0) { // Adjust to the Primorial Offset of this Sieve, or to its lane
					if (laneMode) {
						if (j == 1) { // The first factor of a lane is the one of the previous lane minus factorMax
							const __m256d c(_mm256_set1_pd(static_cast<double>(factorMax)));
							r = _mm256_inserti128_si256(_mm256_castsi128_si256(mulConstMod4(c, one, pLow, pInvLow)), mulConstMod4(c, one, pHigh, pInvHigh), 1); // factorMax % p
						}
					}
					else if (j == 1 || offsetDiffs[j - 1] != offsetDiffs[j - 2]) {
						const __m256d c(_mm256_set1_pd(offsetDiffsDouble[j - 1]));
						r = _mm256_inserti128_si256(_mm256_castsi128_si256(mulConstMod4(c, inverseLow, pLow, pInvLow)), mulConstMod4(c, inverseHigh, pHigh, pInvHigh), 1);
						r = subMod8(r, _mm256_sub_epi32(p, shiftLast), p); // (r + shiftLast) % p
					}
					fp = subMod8(fp, r, p);
				}
				uint32_t* const staged(buffers.staged + j*buffers.stride);
				uint64_t stagedCount(buffers.stagedCounts[j]);
				if (stagedCount + stagedNeed > stagedCapacity) {
					buffers.stagedCounts[j] = stagedCount;
					_flushStagedFactors(buffers, j, stagedNeed);
					stagedCount = buffers.stagedCounts[j];
				}
				uint32_t *dst(staged + stagedCount);
				if (!severalFactors) {
					for (uint64_t f(0) ; f < tupleSize ; f++) {
						const __m256i g(subMod8(fp, shifts[f], p));
						dst = compressStore8(dst, g, mask8(notAbove8(g, factorLast))); // g < factorMax
					}
				}
				else {
					for (uint64_t f(0) ; f < tupleSize ; f++) {
						__m256i g(subMod8(fp, shifts[f], p)), selected(notAbove8(g, factorLast));
						uint32_t k(mask8(selected));
						while (k != 0) { // g, g + p, g + 2p... while < factorMax
							dst = compressStore8(dst, g, k);
							g = _mm256_add_epi32(g, _mm256_and_si256(selected, p));
							selected = _mm256_and_si256(selected, _mm256_and_si256(_mm256_cmpeq_epi32(_mm256_max_epu32(g, p), g), notAbove8(g, factorLast))); // g >= p unless the addition overflowed
							k = mask8(selected);
						}
					}
				}
				buffers.stagedCounts[j] = dst - staged;
			}
		}
		phaseTimes[PhaseOtherFactors] += phaseClock() - t1; // Includes PhaseFlush
	}
	return true;
}

// The code below is the AVX2 and FMA version of _presieveBuckets64Avx512 and _modularInverses64Avx512 (see there for the arithmetic), for the processors without AVX-512:
// 4 primes < 2^40 at once in 64 bit lanes.
STELLA_INLINE_AVX2FMA __m256d u52ToDouble4(const __m256i x) { // x < 2^52
	const __m256i magic(_mm256_set1_epi64x(0x4330000000000000LL)); // 2^52 as a double precision number
	return _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(x, magic)), _mm256_castsi256_pd(magic));
}
STELLA_INLINE_AVX2FMA __m256i doubleToU52x4(const __m256d x) { // x: an integer in [0, 2^52[
	const __m256i magic(_mm256_set1_epi64x(0x4330000000000000LL));
	return _mm256_xor_si256(_mm256_castpd_si256(_mm256_add_pd(x, _mm256_castsi256_pd(magic))), magic);
}
STELLA_INLINE_AVX2FMA __m256d truncate4(const __m256d x) {return _mm256_round_pd(x, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);}
STELLA_INLINE_AVX2FMA __m256d constMod4(const __m256d c, const __m256d p, const __m256d pInv) { // c mod p for an integer 0 <= c < 2^52
	return reduceOnce4(_mm256_fnmadd_pd(truncate4(_mm256_mul_pd(c, pInv)), p, c), p);
}
STELLA_INLINE_AVX2FMA __m256d mulMod4(const __m256d a, const __m256d b, const __m256d p, const __m256d pInv) { // (a*b) mod p for integers 0 <= a, b < p
	const __m256d h(_mm256_mul_pd(a, b)), l(_mm256_fmsub_pd(a, b, h)); // a*b = h + l exactly
	return reduceOnce4(_mm256_add_pd(_mm256_fnmadd_pd(truncate4(_mm256_mul_pd(h, pInv)), p, h), l), p);
}
STELLA_INLINE_AVX2FMA __m256d limbsMod4(const double *limbs, const uint64_t nLimbs, const __m256d p, const __m256d pInv) { // n mod p, n given by its 32 bit limbs, the most significant one first
	const __m256d two32(_mm256_set1_pd(4294967296.));
	__m256d s(nLimbs > 0 ? _mm256_set1_pd(limbs[0]) : _mm256_setzero_pd());
	for (uint64_t l(1) ; l < nLimbs ; l++) {
		const __m256d h(_mm256_mul_pd(s, two32));
		s = _mm256_add_pd(_mm256_fnmadd_pd(truncate4(_mm256_mul_pd(h, pInv)), p, h), _mm256_set1_pd(limbs[l]));
	}
	return reduceOnce4(_mm256_fnmadd_pd(truncate4(_mm256_mul_pd(s, pInv)), p, s), p);
}
// (x + y) mod p and (x - y) mod p for 0 <= x, y < p < 2^62 in 64 bit lanes (signed comparisons, the only ones that exist).
STELLA_INLINE_AVX2FMA __m256i addMod4(const __m256i x, const __m256i y, const __m256i p) {
	const __m256i s(_mm256_add_epi64(x, y));
	return _mm256_sub_epi64(s, _mm256_andnot_si256(_mm256_cmpgt_epi64(p, s), p));
}
STELLA_INLINE_AVX2FMA __m256i subMod4(const __m256i x, const __m256i y, const __m256i p) {
	return _mm256_add_epi64(_mm256_sub_epi64(x, y), _mm256_and_si256(_mm256_cmpgt_epi64(y, x), p));
}
// 4 consecutive prime numbers >= 2^32 from the compact table (index: in this table; *high: range of the previous call or 1, updated).
STELLA_INLINE_AVX2FMA __m256i loadPrimes64x4(const uint32_t *low, const uint64_t *rangeStarts, const uint64_t index, uint64_t *high) {
	while (index >= rangeStarts[*high + 1ULL]) (*high)++;
	const __m256i lows(_mm256_cvtepu32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(&low[index]))));
	if (__builtin_expect(index + 4ULL <= rangeStarts[*high + 1ULL], 1))
		return _mm256_or_si256(lows, _mm256_set1_epi64x(static_cast<long long>(*high << 32)));
	uint64_t primes[4], h(*high);
	for (uint64_t l(0) ; l < 4 ; l++) {
		while (index + l >= rangeStarts[h + 1ULL]) h++;
		primes[l] = (h << 32) | low[index + l];
	}
	return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(primes));
}
// 4 inverses of the primorial from the tables of the primes >= 2^32 (32 low bits and 8 high bits).
STELLA_INLINE_AVX2FMA __m256i loadInverses64x4(const uint32_t *low, const uint8_t *high, const uint64_t index) {
	uint32_t highs;
	memcpy(&highs, &high[index], sizeof(uint32_t));
	return _mm256_or_si256(_mm256_cvtepu32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(&low[index]))), _mm256_slli_epi64(_mm256_cvtepu8_epi64(_mm_cvtsi32_si128(static_cast<int>(highs))), 32));
}
// Writes the four 64 bit entries of x, the ones selected by the mask first (mask: the 8 sign bits of the 32 bit halves, as given by mask8), and returns the number of selected ones.
STELLA_INLINE_AVX2FMA uint64_t compressStore4(uint64_t *dst, const __m256i x, const uint32_t mask) {
	_mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), _mm256_permutevar8x32_epi32(x, _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(compressTable8.indexes[mask])))));
	return static_cast<uint64_t>(_mm_popcnt_u32(mask)) >> 1;
}

STELLA_TARGET_AVX2FMA void Instance::_modularInverses64Avx2(const uint64_t first, const uint64_t last, const double *primorialLimbs, const uint64_t nLimbs) {
	const __m256d one(_mm256_set1_pd(1.)), zero(_mm256_setzero_pd());
	uint64_t high(1);
	for (uint64_t start(first) ; start < last ; start += 8) {
		const uint64_t index(std::min<uint64_t>(start, last - 8ULL)); // The last primes may be done twice
		if (index != start) high = 1;
		__m256d p[2], r0[2], r1[2], t0[2], t1[2];
		for (uint64_t g(0) ; g < 2 ; g++) {
			p[g] = u52ToDouble4(loadPrimes64x4(_primes64Low.data(), _primes64RangeStarts.data(), index + 4ULL*g, &high));
			r0[g] = p[g];
			r1[g] = limbsMod4(primorialLimbs, nLimbs, p[g], _mm256_div_pd(one, p[g]));
			t0[g] = zero;
			t1[g] = one;
		}
		// r0 = t0*primorial and r1 = t1*primorial modulo p at every step; at the end, r0 = 1 (r1 = 0) and t0 is the inverse, between -p and p.
		for (;;) {
			const __m256d active[2] = {_mm256_cmp_pd(r1[0], zero, _CMP_NEQ_OQ), _mm256_cmp_pd(r1[1], zero, _CMP_NEQ_OQ)};
			if (_mm256_movemask_pd(_mm256_or_pd(active[0], active[1])) == 0) break;
			for (uint64_t g(0) ; g < 2 ; g++) {
				const __m256d q(truncate4(_mm256_and_pd(active[g], _mm256_div_pd(r0[g], _mm256_blendv_pd(one, r1[g], active[g]))))); // Exact, see _modularInverses64Avx512
				const __m256d r2(_mm256_fnmadd_pd(q, r1[g], r0[g])), t2(_mm256_fnmadd_pd(q, t1[g], t0[g]));
				r0[g] = _mm256_blendv_pd(r0[g], r1[g], active[g]);
				r1[g] = _mm256_blendv_pd(r1[g], r2, active[g]);
				t0[g] = _mm256_blendv_pd(t0[g], t1[g], active[g]);
				t1[g] = _mm256_blendv_pd(t1[g], t2, active[g]);
			}
		}
		for (uint64_t g(0) ; g < 2 ; g++) {
			uint64_t inverses[4];
			_mm256_storeu_si256(reinterpret_cast<__m256i*>(inverses), doubleToU52x4(_mm256_add_pd(t0[g], _mm256_and_pd(_mm256_cmp_pd(t0[g], zero, _CMP_LT_OQ), p[g]))));
			for (uint64_t l(0) ; l < 4 ; l++) {
				_modularInverses64Low[index + 4ULL*g + l] = static_cast<uint32_t>(inverses[l]);
				_modularInverses64High[index + 4ULL*g + l] = static_cast<uint8_t>(inverses[l] >> 32);
			}
		}
	}
}

// Same as _presieveBuckets64Avx512, 4 primes at once (indexes from firstPrimeIndex to lastPrimeIndex: a multiple of 4 of them, all in the same table).
STELLA_TARGET_AVX2FMA bool Instance::_presieveBuckets64Avx2(const uint64_t workIndex, const double *kLimbs, const uint64_t nLimbs, const uint64_t firstPrimeIndex, const uint64_t lastPrimeIndex, PresieveBuffers &buffers) {
	constexpr uint64_t blockSize(256);
	const uint64_t tupleSize(_pattern.size()), sieveWorkers(_sieveWorkers), factorMax(_factorMax), totalFactorMax(_totalFactorMax), stagedCapacity(_stagedCapacity), wideCapacity(_wideCapacity), nPrimes32(_nPrimes32);
	const bool laneMode(_laneMode), primes64(firstPrimeIndex >= nPrimes32);
	const uint32_t *primesLow(primes64 ? _primes64Low.data() : _primes32.data()), *inversesLow(primes64 ? _modularInverses64Low.data() : _modularInverses32.data());
	const uint8_t *inversesHigh(_modularInverses64High.data());
	const uint64_t *rangeStarts(_primes64RangeStarts.data());
	const uint64_t tableOffset(primes64 ? nPrimes32 : 0ULL);
	const uint64_t *offsetDiffs(_primorialOffsetDiff.data());
	const double *offsetDiffsDouble(_primorialOffsetDiffDouble.data());
	uint32_t halfPattern[16];
	for (uint64_t f(0) ; f < tupleSize ; f++) halfPattern[f] = _halfPattern[f];
	const __m256i limit(_mm256_set1_epi64x(static_cast<long long>(laneMode ? totalFactorMax : factorMax)));
	const __m256d one(_mm256_set1_pd(1.)), zero(_mm256_setzero_pd()), firstOffset(_mm256_set1_pd(_firstOffsetDouble));
	uint64_t fps[blockSize], high(1);
	uint64_t* const wide(buffers.wide);
	uint64_t wideCount(0);
	for (uint64_t blockStart(firstPrimeIndex) ; blockStart < lastPrimeIndex ; blockStart += blockSize) {
		if (!_works[workIndex].current)
			return false;
		const uint64_t blockEnd(std::min(blockStart + blockSize, lastPrimeIndex)), t0(phaseClock()), highAtStart(high);
		for (uint64_t i(blockStart) ; i < blockEnd ; i += 4) {
			const uint64_t index(i - tableOffset);
			__m256i p, inverse;
			if (primes64) {
				p = loadPrimes64x4(primesLow, rangeStarts, index, &high);
				inverse = loadInverses64x4(inversesLow, inversesHigh, index);
			}
			else {
				p = _mm256_cvtepu32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(&primesLow[index])));
				inverse = _mm256_cvtepu32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(&inversesLow[index])));
			}
			const __m256d pd(u52ToDouble4(p)), pInv(_mm256_div_pd(one, pd));
			__m256d s(_mm256_add_pd(limbsMod4(kLimbs, nLimbs, pd, pInv), mulMod4(constMod4(firstOffset, pd, pInv), u52ToDouble4(inverse), pd, pInv)));
			s = _mm256_sub_pd(s, _mm256_and_pd(_mm256_cmp_pd(s, pd, _CMP_GE_OQ), pd));
			_mm256_storeu_si256(reinterpret_cast<__m256i*>(&fps[i - blockStart]), doubleToU52x4(_mm256_and_pd(_mm256_cmp_pd(s, zero, _CMP_NEQ_OQ), _mm256_sub_pd(pd, s)))); // p - s, or 0 if s = 0
		}
		const uint64_t t1(phaseClock());
		phaseTimes[PhaseFirstFactors] += t1 - t0;
		high = highAtStart;
		for (uint64_t i(blockStart) ; i < blockEnd ; i += 4) {
			const uint64_t index(i - tableOffset);
			__m256i p, inverse;
			if (primes64) {
				p = loadPrimes64x4(primesLow, rangeStarts, index, &high);
				inverse = loadInverses64x4(inversesLow, inversesHigh, index);
			}
			else {
				p = _mm256_cvtepu32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(&primesLow[index])));
				inverse = _mm256_cvtepu32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(&inversesLow[index])));
			}
			__m256i fp(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(&fps[i - blockStart])));
			__m256i mi[4]; // mi[k] = (2*k*inverse) % p for k > 0
			mi[0] = inverse;
			mi[1] = addMod4(inverse, inverse, p);
			mi[2] = addMod4(mi[1], mi[1], p);
			mi[3] = addMod4(mi[1], mi[2], p);
			if (laneMode) {
				const uint64_t pMin(primes64 ? (high << 32) | primesLow[index] : primesLow[index]);
				const bool severalFactors(pMin < totalFactorMax); // Whether a prime can eliminate several factors for a given constellation offset
				const uint64_t wideNeed(severalFactors ? 4ULL*tupleSize*((totalFactorMax - 1ULL)/pMin + 1ULL) : 4ULL*tupleSize);
				if (wideCount + wideNeed > wideCapacity) {
					_stageLaneFactors(buffers, wide, wideCount);
					wideCount = 0;
				}
				for (uint64_t f(0) ; ; ) {
					__m256i selected(_mm256_cmpgt_epi64(limit, fp)); // fp < totalFactorMax
					wideCount += compressStore4(&wide[wideCount], fp, mask8(selected));
					if (severalFactors) {
						__m256i g(fp);
						for (;;) { // g + p, g + 2p... while < totalFactorMax
							g = _mm256_add_epi64(g, _mm256_and_si256(selected, p));
							selected = _mm256_and_si256(selected, _mm256_cmpgt_epi64(limit, g));
							const uint32_t k(mask8(selected));
							if (k == 0) break;
							wideCount += compressStore4(&wide[wideCount], g, k);
						}
					}
					if (++f == tupleSize) break;
					fp = subMod4(fp, mi[halfPattern[f]], p);
				}
			}
			else {
				const __m256d pd(u52ToDouble4(p)), pInv(_mm256_div_pd(one, pd)), inverseD(u52ToDouble4(inverse));
				__m256i r(_mm256_setzero_si256());
				for (uint64_t j(0) ; j < sieveWorkers ; j++) {
					if (j > 0) { // Adjust to the Primorial Offset of this Sieve
						if (j == 1 || offsetDiffs[j - 1] != offsetDiffs[j - 2])
							r = doubleToU52x4(mulMod4(constMod4(_mm256_set1_pd(offsetDiffsDouble[j - 1]), pd, pInv), inverseD, pd, pInv));
						fp = subMod4(fp, r, p);
					}
					uint32_t* const staged(buffers.staged + j*buffers.stride);
					uint64_t stagedCount(buffers.stagedCounts[j]);
					if (stagedCount + 8ULL*tupleSize > stagedCapacity) {
						_flushStagedFactors(buffers, j, 8ULL*tupleSize);
						stagedCount = buffers.stagedCounts[j];
					}
					uint32_t *dst(staged + stagedCount);
					for (uint64_t f(0) ; ; ) {
						const uint32_t k(mask8(_mm256_cmpgt_epi64(limit, fp))); // fp < factorMax <= 2^32 <= p
						// The selected entries are brought to the front as 64 bit ones, then their low halves are kept.
						const __m256i front(_mm256_permutevar8x32_epi32(fp, _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(compressTable8.indexes[k])))));
						_mm_storeu_si128(reinterpret_cast<__m128i*>(dst), _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(front, _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0))));
						dst += _mm_popcnt_u32(k) >> 1;
						if (++f == tupleSize) break;
						fp = subMod4(fp, mi[halfPattern[f]], p);
					}
					buffers.stagedCounts[j] = dst - staged;
				}
			}
		}
		phaseTimes[PhaseOtherFactors] += phaseClock() - t1; // Includes PhaseFlush
	}
	if (wideCount > 0)
		_stageLaneFactors(buffers, wide, wideCount);
	return true;
}
#endif

void Instance::_doPresieveTask(const Task &task) {
	const uint64_t workIndex(task.workIndex), firstPrimeIndex(task.presieve.start), lastPrimeIndex(task.presieve.end);
	const mpz_class firstCandidate(_works[workIndex].primorialMultipleStart + _primorialOffsets[0]);
	PresieveBuffers &buffers(presieveBuffers);
	if (lastPrimeIndex > _primesIndexThreshold) {
		for (int j(0) ; j < _sieveWorkers ; j++) {
			buffers.stagedCounts[j] = 0;
			buffers.stagedFiltered[j] = 0;
		}
	}
#ifdef __SSE2__
	const uint64_t precompLimit(_modPrecompute.size()), tupleSize(_pattern.size());
	uint64_t avxLimit(0);
	// Remainders of the first candidate by several primes at once, if the processor allows it: 8 with AVX2, 4 with AVX.
#ifdef STELLA_X64
	const bool useAvx2(_useAvx2);
	const uint64_t avxWidth(useAvx2 ? 8 : 4);
#else
	const uint64_t avxWidth(4);
#endif
	if (_useAvx) {
		avxLimit = nPrimesTo2p32 - avxWidth;
		avxLimit -= (avxLimit - firstPrimeIndex) & (avxWidth - 1);  // Must be enough primes in range to use AVX
	}
	uint64_t nextRemainder[8];
	uint64_t nextRemainderIndex(8);
#else
	const uint64_t tupleSize(_pattern.size());
#endif
#ifdef STELLA_X64
	// In lane mode, the code for 16 primes at once (8 with AVX2) is used for the primes < factorMax, and the one for 8 primes at once (4 with AVX2) for the other ones,
	// including the ones < 2^32.
	const uint64_t vectorWidth(_useAvx512Presieve ? 16 : 8), vectorWidth64(_useAvx512Presieve64 ? 8 : 4);
	const bool vectorPresieve64(_useAvx512Presieve64 || _useAvx2Presieve64);
	const uint64_t vectorEnd(_useAvx512Presieve || _useAvx2Presieve ? std::min(std::min(lastPrimeIndex, _laneMode ? _lanePrimesStart : lastPrimeIndex), std::min(_nPrimes32, precompLimit)) : 0ULL);
	const uint64_t vectorStart64(_laneMode ? _lanePrimesStart : _nPrimes32);
	std::vector<double> kLimbs; // 32 bit limbs of primorialMultipleStart/primorial, most significant first
	if (vectorPresieve64 && lastPrimeIndex > vectorStart64) {
		mpz_class k;
		mpz_divexact(k.get_mpz_t(), _works[workIndex].primorialMultipleStart.get_mpz_t(), _primorial.get_mpz_t());
		std::vector<uint32_t> limbs((mpz_sizeinbase(k.get_mpz_t(), 2) + 31)/32, 0);
		size_t count(0);
		mpz_export(limbs.data(), &count, 1, 4, 0, 0, k.get_mpz_t());
		for (size_t l(0) ; l < count ; l++) kLimbs.push_back(limbs[l]);
	}
#endif
	uint64_t wideCount(0); // Lane mode: factors in buffers.wide that are not staged yet
	for (uint64_t i(firstPrimeIndex) ; i < lastPrimeIndex ; i++) {
#ifdef STELLA_X64
		if (vectorPresieve64 && i >= vectorStart64 && i + vectorWidth64 <= lastPrimeIndex && nextRemainderIndex >= avxWidth) {
			const uint64_t tableEnd(i < _nPrimes32 ? std::min(lastPrimeIndex, _nPrimes32) : lastPrimeIndex), end(i + ((tableEnd - i) & ~(vectorWidth64 - 1ULL)));
			if (end > i) {
				if (wideCount > 0) { // buffers.wide is also used by the code called below
					_stageLaneFactors(buffers, buffers.wide, wideCount);
					wideCount = 0;
				}
				if (!(_useAvx512Presieve64 ? _presieveBuckets64Avx512(workIndex, kLimbs.data(), kLimbs.size(), i, end, buffers) : _presieveBuckets64Avx2(workIndex, kLimbs.data(), kLimbs.size(), i, end, buffers))) {
					_fillOpenBucketChunks(buffers);
					return;
				}
				i = end - 1;
				continue;
			}
		}
		if (i >= _primesIndexThreshold && i + vectorWidth <= vectorEnd && nextRemainderIndex >= avxWidth) { // The generic code below handles what remains
			const uint64_t end(i + ((vectorEnd - i) & ~(vectorWidth - 1ULL)));
			if (!(_useAvx512Presieve ? _presieveBucketsAvx512(workIndex, firstCandidate, i, end, buffers) : _presieveBucketsAvx2(workIndex, firstCandidate, i, end, buffers))) {
				_fillOpenBucketChunks(buffers);
				return;
			}
			i = end - 1;
			continue;
		}
#endif
		const uint64_t p(_getPrime(i));
		uint64_t mi[4];
		mi[0] = _getModularInverse(i); // Modular inverse of the primorial: mi[0]*primorial ≡ 1 (mod p). The modularInverses were precomputed in init().
		mi[1] = (mi[0] << 1); // mi[i] = (2*i*mi[0]) % p for i > 0.
		if (mi[1] >= p) mi[1] -= p;
		mi[2] = mi[1] << 1;
		if (mi[2] >= p) mi[2] -= p;
		mi[3] = mi[1] + mi[2];
		if (mi[3] >= p) mi[3] -= p;
		// Compute the first eliminated primorial factor for p fp, using precomputation speed up if available.
		// fp is the solution of firstCandidate + primorial*f ≡ 0 (mod p) for 0 <= f < p: fp = (p - (firstCandidate % p))*mi[0] % p.
		// In the sieving phase, numbers of the form firstCandidate + (p*i + fp)*primorial for 0 <= i < factorMax are eliminated as they are divisible by p.
		// This is for the first number of the constellation. Later, the mi[1-3] will be used to adjust fp for the other elements of the constellation.
#ifdef __SSE2__
		uint64_t fp, cnt(0ULL), ps(0ULL);
		if (i < precompLimit) { // Assembly optimized computation of fp by Michael Bell
			bool haveRemainder(false);
			if (nextRemainderIndex < avxWidth) {
				fp = nextRemainder[nextRemainderIndex++];
				cnt = __builtin_clzll(p);
				ps = p << cnt;
				haveRemainder = true;
			}
			else if (i < avxLimit) {
				cnt = __builtin_clz(static_cast<uint32_t>(p));
				if (__builtin_clz(static_cast<uint32_t>(_primes32[i + avxWidth - 1])) == cnt) {
					uint32_t ps32[8];
					for (uint64_t j(0) ; j < avxWidth; j++) {
						ps32[j] = static_cast<uint32_t>(_primes32[i + j]) << cnt;
						nextRemainder[j] = _modularInverses32[i + j];
					}
#ifdef STELLA_X64
					if (useAvx2)
						rie_mod_1s_2p_8times(firstCandidate.get_mpz_t()->_mp_d, firstCandidate.get_mpz_t()->_mp_size, &ps32[0], cnt, &_modPrecompute[i], &nextRemainder[0]);
					else
#endif
						rie_mod_1s_2p_4times(firstCandidate.get_mpz_t()->_mp_d, firstCandidate.get_mpz_t()->_mp_size, &ps32[0], cnt, &_modPrecompute[i], &nextRemainder[0]);
					CLOBBER_XMM6_TO_15;
					haveRemainder = true;
					fp = nextRemainder[0];
					nextRemainderIndex = 1;
					cnt += 32ULL;
					ps = static_cast<uint64_t>(ps32[0]) << 32ULL;
				}
			}
			
			if (!haveRemainder) {
				cnt = __builtin_clzll(p);
				ps = p << cnt;
				const uint64_t remainder(rie_mod_1s_4p(firstCandidate.get_mpz_t()->_mp_d, firstCandidate.get_mpz_t()->_mp_size, ps, cnt, &_modPrecompute[i]));
				const uint64_t pa(ps - remainder);
				uint64_t r, n[2];
				umul_ppmm(n[1], n[0], pa, mi[0]);
				udiv_rnnd_preinv(r, n[1], n[0], ps, _modPrecompute[i]);
				fp = r >> cnt;
			}
		}
		else { // Basic computation of fp
			const uint64_t remainder(remainderU64(firstCandidate, p)), pa(p - remainder);
			uint64_t q, n[2];
			umul_ppmm(n[1], n[0], pa, mi[0]);
			udiv_qrnnd(q, fp, n[1], n[0], p);
		}
#else
		const uint64_t remainder(remainderU64(firstCandidate, p)), pa(p - remainder);
		uint64_t fp(mulMod(pa, mi[0], p)); // (pa*mi[0]) % p
#endif

		if (_laneMode && i >= _lanePrimesStart) { // p >= factorMax: the factors to eliminate are found for all the lanes at once, in [0, totalFactorMax[
			if (wideCount + tupleSize*(static_cast<uint64_t>(_sieveWorkers) + 1ULL) > _wideCapacity) { // At most one factor per lane for each pattern offset
				if (!_works[workIndex].current) {
					_fillOpenBucketChunks(buffers);
					return;
				}
				_stageLaneFactors(buffers, buffers.wide, wideCount);
				wideCount = 0;
			}
			for (std::vector<uint64_t>::size_type f(0) ; ; ) {
				for (uint64_t g(fp) ; g < _totalFactorMax ; g += p)
					buffers.wide[wideCount++] = g;
				if (++f == _halfPattern.size()) break;
				const uint64_t m(mi[_halfPattern[f]]);
				fp = fp - m + (p & -static_cast<uint64_t>(fp < m));
			}
			continue;
		}
		const uint64_t fpFirst(fp);
		// Lane mode: the first factor of a lane is the one of the previous lane minus factorMax, and fp is the factor for the last constellation offset when this is used.
#define laneFactorStep(r) {                                                                              \
			const uint64_t delta(fpFirst >= fp ? fpFirst - fp : fpFirst + p - fp), laneStep(_factorMax % p); \
			r = laneStep >= delta ? laneStep - delta : laneStep + p - delta;                                 \
		}
		// We use a macro here to ensure the compiler inlines the code, and also make it easier to early out of the function completely if the current height has changed.
#define addFactorsToEliminateForP(sieveWorkerIndex) {						                                                   \
			if (i < _primesIndexThreshold) {			                                                                       \
				_sieves[sieveWorkerIndex].factorsToEliminate[tupleSize*i] = fp;		                                           \
				for (std::vector<uint64_t>::size_type f(1) ; f < _halfPattern.size() ; f++) {		                           \
					if (fp < mi[_halfPattern[f]]) fp += p;	                                                                   \
					fp -= mi[_halfPattern[f]];	                                                                               \
					_sieves[sieveWorkerIndex].factorsToEliminate[tupleSize*i + f] = fp;	                                       \
				}		                                                                                                       \
			}			                                                                                                       \
			else {			                                                                                                   \
				uint32_t* const staged(buffers.staged + sieveWorkerIndex*buffers.stride);                                          \
				uint64_t stagedCount(buffers.stagedCounts[sieveWorkerIndex]);                                                      \
				if (stagedCount + _stagedNeedPerPrime > _stagedCapacity) {		                                                   \
					if (!_works[workIndex].current)	{                                                                              \
						_fillOpenBucketChunks(buffers);                                                                            \
						return;                                                                                                    \
					}                                                                                                              \
					buffers.stagedCounts[sieveWorkerIndex] = stagedCount;                                                          \
					_flushStagedFactors(buffers, sieveWorkerIndex, _stagedNeedPerPrime);                                           \
					stagedCount = buffers.stagedCounts[sieveWorkerIndex];	                                                       \
				}		                                                                                                           \
				for (std::vector<uint64_t>::size_type f(0) ; ; ) {		                                                           \
					if (p >= _factorMax) {		                                                                                   \
						staged[stagedCount] = static_cast<uint32_t>(fp);	                                                       \
						stagedCount += (fp < _factorMax);	                                                                       \
					}		                                                                                                       \
					else {		                                                                                                   \
						for (uint64_t g(fp) ; g < _factorMax ; g += p)	                                                           \
							staged[stagedCount++] = static_cast<uint32_t>(g);                                                      \
					}		                                                                                                       \
					if (++f == _halfPattern.size()) break;		                                                                   \
					const uint64_t m(mi[_halfPattern[f]]);		                                                                   \
					fp = fp - m + (p & -static_cast<uint64_t>(fp < m));		                                                       \
				}		                                                                                                           \
				buffers.stagedCounts[sieveWorkerIndex] = stagedCount;		                                                       \
			}		                                                                                                           \
		};
		addFactorsToEliminateForP(0);
		if (_sieveWorkers == 1) continue;
		
		// Recompute fp to adjust to the PrimorialOffsets of other Sieve Workers.
#ifdef __SSE2__
		uint64_t r;
#define recomputeFp(sieveWorkerIndex) {				                                      \
			if (i < precompLimit) { /* No division: (diff % p) << cnt, then times mi[0] modulo ps = p << cnt, both with the precomputed inverse of ps (cnt is never 0 as p < 2^37) */ \
				const uint64_t diff(_primorialOffsetDiff[sieveWorkerIndex - 1]);          \
				uint64_t n[2], os(diff << cnt);                                           \
				if (diff >= p)                                                            \
					udiv_rnnd_preinv(os, diff >> (64ULL - cnt), diff << cnt, ps, _modPrecompute[i]); \
				umul_ppmm(n[1], n[0], os, mi[0]);                                         \
				udiv_rnnd_preinv(r, n[1], n[0], ps, _modPrecompute[i]);                   \
				r >>= cnt;                                                                \
			}	                                                                          \
			else {	                                                                      \
				uint64_t q, n[2];                                                         \
				umul_ppmm(n[1], n[0], _primorialOffsetDiff[sieveWorkerIndex - 1], mi[0]); \
				udiv_qrnnd(q, r, n[1], n[0], p);                                          \
			}                                                                             \
		}
		if (_laneMode) laneFactorStep(r)
		else recomputeFp(1);
#else
		uint64_t r;
		if (_laneMode) laneFactorStep(r)
		else r = mulMod(_primorialOffsetDiff[0], mi[0], p);
#endif
		if (fp < r) fp += p;
		fp -= r;
		addFactorsToEliminateForP(1);
		
		for (int j(2) ; j < _sieveWorkers ; j++) {
			if (!_laneMode && _primorialOffsetDiff[j - 1] != _primorialOffsetDiff[j - 2])
#ifdef __SSE2__
				recomputeFp(j);
#else
				r = mulMod(_primorialOffsetDiff[j - 1], mi[0], p);
#endif
			if (fp < r) fp += p;
			fp -= r;
			addFactorsToEliminateForP(j);
		}
	}
	
	if (wideCount > 0)
		_stageLaneFactors(buffers, buffers.wide, wideCount);
	if (lastPrimeIndex > _primesIndexThreshold) {
		for (int j(0) ; j < _sieveWorkers ; j++) {
			_flushStagedFactors(buffers, j, 0xFFFFFFFFFFFFFFFFULL);
		}
		_fillOpenBucketChunks(buffers);
	}
}

void Instance::_processSieve(uint64_t *factorsTable, uint32_t* factorsToEliminate, const uint64_t firstPrimeIndex, const uint64_t lastPrimeIndex) {
	const uint64_t tupleSize(_pattern.size());
	std::array<uint32_t, sieveCacheSize> sieveCache{0};
	uint64_t sieveCachePos(0);
	for (uint64_t i(firstPrimeIndex) ; i < lastPrimeIndex ; i++) {
		const uint32_t p(_primes32[i]);
		for (uint64_t f(0) ; f < tupleSize; f++) {
			while (factorsToEliminate[i*tupleSize + f] < _sieveSize) { // Eliminate primorial factors of the form p*m + fp for every m*p in the current table.
				_addToSieveCache(factorsTable, sieveCache, sieveCachePos, factorsToEliminate[i*tupleSize + f]);
				factorsToEliminate[i*tupleSize + f] += p; // Increment the m
			}
			factorsToEliminate[i*tupleSize + f] -= _sieveSize; // Prepare for the next iteration
		}
	}
	_endSieveCache(factorsTable, sieveCache);
}

#ifdef __SSE2__
void Instance::_processSieve6(uint64_t *factorsTable, uint32_t* factorsToEliminate, uint64_t firstPrimeIndex, const uint64_t lastPrimeIndex) { // Assembly optimized sieving for 6-tuples by Michael Bell
	assert(_pattern.size() == 6);
	assert((lastPrimeIndex & 1) == 0);
	// Already eliminate for the first prime to sieve if it is odd to align for the optimizations
	if ((firstPrimeIndex & 1) != 0) {
		for (uint64_t f(0) ; f < 6 ; f++) {
			while (factorsToEliminate[firstPrimeIndex*6 + f] < _sieveSize) {
				factorsTable[factorsToEliminate[firstPrimeIndex*6 + f] >> 6U] |= (1ULL << ((factorsToEliminate[firstPrimeIndex*6 + f] & 63U)));
				factorsToEliminate[firstPrimeIndex*6 + f] += _primes32[firstPrimeIndex];
			}
			factorsToEliminate[firstPrimeIndex*6 + f] -= _sieveSize;
		}
		firstPrimeIndex++;
	}
	xmmreg_t offsetmax;
	offsetmax.m128 = _mm_set1_epi32(_sieveSize);
	for (uint64_t i(firstPrimeIndex) ; i < lastPrimeIndex ; i += 2) {
		xmmreg_t p1, p2, p3;
		xmmreg_t factor1, factor2, factor3, nextIncr1, nextIncr2, nextIncr3;
		xmmreg_t cmpres1, cmpres2, cmpres3;
		p1.m128 = _mm_set1_epi32(_primes32[i]);
		p3.m128 = _mm_set1_epi32(_primes32[i + 1]);
		p2.m128 = _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(p1.m128), _mm_castsi128_ps(p3.m128), _MM_SHUFFLE(0, 0, 0, 0)));
		factor1.m128 = _mm_load_si128(reinterpret_cast<__m128i const*>(&factorsToEliminate[i*6 + 0]));
		factor2.m128 = _mm_load_si128(reinterpret_cast<__m128i const*>(&factorsToEliminate[i*6 + 4]));
		factor3.m128 = _mm_load_si128(reinterpret_cast<__m128i const*>(&factorsToEliminate[i*6 + 8]));
		while (true) {
			cmpres1.m128 = _mm_cmpgt_epi32(offsetmax.m128, factor1.m128);
			cmpres2.m128 = _mm_cmpgt_epi32(offsetmax.m128, factor2.m128);
			cmpres3.m128 = _mm_cmpgt_epi32(offsetmax.m128, factor3.m128);
			const int mask1(_mm_movemask_epi8(cmpres1.m128));
			const int mask2(_mm_movemask_epi8(cmpres2.m128));
			const int mask3(_mm_movemask_epi8(cmpres3.m128));
			if ((mask1 == 0) && (mask2 == 0) && (mask3 == 0)) break;
			if (mask1 & 0x0008) factorsTable[factor1.v[0] >> 6] |= (1ULL << (factor1.v[0] & 63ULL));
			if (mask1 & 0x0080) factorsTable[factor1.v[1] >> 6] |= (1ULL << (factor1.v[1] & 63ULL));
			if (mask1 & 0x0800) factorsTable[factor1.v[2] >> 6] |= (1ULL << (factor1.v[2] & 63ULL));
			if (mask1 & 0x8000) factorsTable[factor1.v[3] >> 6] |= (1ULL << (factor1.v[3] & 63ULL));
			if (mask2 & 0x0008) factorsTable[factor2.v[0] >> 6] |= (1ULL << (factor2.v[0] & 63ULL));
			if (mask2 & 0x0080) factorsTable[factor2.v[1] >> 6] |= (1ULL << (factor2.v[1] & 63ULL));
			if (mask2 & 0x0800) factorsTable[factor2.v[2] >> 6] |= (1ULL << (factor2.v[2] & 63ULL));
			if (mask2 & 0x8000) factorsTable[factor2.v[3] >> 6] |= (1ULL << (factor2.v[3] & 63ULL));
			if (mask3 & 0x0008) factorsTable[factor3.v[0] >> 6] |= (1ULL << (factor3.v[0] & 63ULL));
			if (mask3 & 0x0080) factorsTable[factor3.v[1] >> 6] |= (1ULL << (factor3.v[1] & 63ULL));
			if (mask3 & 0x0800) factorsTable[factor3.v[2] >> 6] |= (1ULL << (factor3.v[2] & 63ULL));
			if (mask3 & 0x8000) factorsTable[factor3.v[3] >> 6] |= (1ULL << (factor3.v[3] & 63ULL));
			nextIncr1.m128 = _mm_and_si128(cmpres1.m128, p1.m128);
			nextIncr2.m128 = _mm_and_si128(cmpres2.m128, p2.m128);
			nextIncr3.m128 = _mm_and_si128(cmpres3.m128, p3.m128);
			factor1.m128 = _mm_add_epi32(factor1.m128, nextIncr1.m128);
			factor2.m128 = _mm_add_epi32(factor2.m128, nextIncr2.m128);
			factor3.m128 = _mm_add_epi32(factor3.m128, nextIncr3.m128);
		}
		factor1.m128 = _mm_sub_epi32(factor1.m128, offsetmax.m128);
		factor2.m128 = _mm_sub_epi32(factor2.m128, offsetmax.m128);
		factor3.m128 = _mm_sub_epi32(factor3.m128, offsetmax.m128);
		_mm_store_si128(reinterpret_cast<__m128i*>(&factorsToEliminate[i*6 + 0]), factor1.m128);
		_mm_store_si128(reinterpret_cast<__m128i*>(&factorsToEliminate[i*6 + 4]), factor2.m128);
		_mm_store_si128(reinterpret_cast<__m128i*>(&factorsToEliminate[i*6 + 8]), factor3.m128);
	}
}

void Instance::_processSieve7(uint64_t *factorsTable, uint32_t* factorsToEliminate, uint64_t firstPrimeIndex, const uint64_t lastPrimeIndex) { // Assembly optimized sieving for 7-tuples by Michael Bell
	assert(_pattern.size() == 7);
	std::array<uint32_t, sieveCacheSize> sieveCache{0};
	uint64_t sieveCachePos(0);
	xmmreg_t offsetmax;
	offsetmax.m128 = _mm_set1_epi32(_sieveSize);
	for (uint64_t i(firstPrimeIndex) ; i < lastPrimeIndex ; i += 1) {
		xmmreg_t p1;
		xmmreg_t factor1, factor2, nextIncr1, nextIncr2;
		xmmreg_t cmpres1, cmpres2;
		p1.m128 = _mm_set1_epi32(_primes32[i]);
		factor1.m128 = _mm_loadu_si128(reinterpret_cast<__m128i const*>(&factorsToEliminate[i*7 + 0]));
		factor2.m128 = _mm_loadu_si128(reinterpret_cast<__m128i const*>(&factorsToEliminate[i*7 + 3]));
		while (true) {
			cmpres1.m128 = _mm_cmpgt_epi32(offsetmax.m128, factor1.m128);
			cmpres2.m128 = _mm_cmpgt_epi32(offsetmax.m128, factor2.m128);
			const int mask1(_mm_movemask_epi8(cmpres1.m128));
			const int mask2(_mm_movemask_epi8(cmpres2.m128));
			if ((mask1 == 0) && (mask2 == 0)) break;
			if (mask1 & 0x0008) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor1.v[0]);
			if (mask1 & 0x0080) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor1.v[1]);
			if (mask1 & 0x0800) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor1.v[2]);
			if (mask1 & 0x8000) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor1.v[3]);
			if (mask2 & 0x0080) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor2.v[1]);
			if (mask2 & 0x0800) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor2.v[2]);
			if (mask2 & 0x8000) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor2.v[3]);
			nextIncr1.m128 = _mm_and_si128(cmpres1.m128, p1.m128);
			nextIncr2.m128 = _mm_and_si128(cmpres2.m128, p1.m128);
			factor1.m128 = _mm_add_epi32(factor1.m128, nextIncr1.m128);
			factor2.m128 = _mm_add_epi32(factor2.m128, nextIncr2.m128);
		}
		factor1.m128 = _mm_sub_epi32(factor1.m128, offsetmax.m128);
		factor2.m128 = _mm_sub_epi32(factor2.m128, offsetmax.m128);
		_mm_storeu_si128(reinterpret_cast<__m128i*>(&factorsToEliminate[i*7 + 0]), factor1.m128);
		_mm_storeu_si128(reinterpret_cast<__m128i*>(&factorsToEliminate[i*7 + 3]), factor2.m128);
	}
	_endSieveCache(factorsTable, sieveCache);
}

void Instance::_processSieve8(uint64_t *factorsTable, uint32_t* factorsToEliminate, uint64_t firstPrimeIndex, const uint64_t lastPrimeIndex) { // Assembly optimized sieving for 8-tuples by Michael Bell
	assert(_pattern.size() == 8);
	std::array<uint32_t, sieveCacheSize> sieveCache{0};
	uint64_t sieveCachePos(0);
	xmmreg_t offsetmax;
	offsetmax.m128 = _mm_set1_epi32(_sieveSize);
	for (uint64_t i(firstPrimeIndex) ; i < lastPrimeIndex ; i += 1) {
		xmmreg_t p1;
		xmmreg_t factor1, factor2, nextIncr1, nextIncr2;
		xmmreg_t cmpres1, cmpres2;
		p1.m128 = _mm_set1_epi32(_primes32[i]);
		factor1.m128 = _mm_load_si128(reinterpret_cast<__m128i const*>(&factorsToEliminate[i*8 + 0]));
		factor2.m128 = _mm_load_si128(reinterpret_cast<__m128i const*>(&factorsToEliminate[i*8 + 4]));
		while (true) {
			cmpres1.m128 = _mm_cmpgt_epi32(offsetmax.m128, factor1.m128);
			cmpres2.m128 = _mm_cmpgt_epi32(offsetmax.m128, factor2.m128);
			const int mask1(_mm_movemask_epi8(cmpres1.m128));
			const int mask2(_mm_movemask_epi8(cmpres2.m128));
			if ((mask1 == 0) && (mask2 == 0)) break;
			if (mask1 & 0x0008) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor1.v[0]);
			if (mask1 & 0x0080) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor1.v[1]);
			if (mask1 & 0x0800) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor1.v[2]);
			if (mask1 & 0x8000) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor1.v[3]);
			if (mask2 & 0x0008) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor2.v[0]);
			if (mask2 & 0x0080) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor2.v[1]);
			if (mask2 & 0x0800) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor2.v[2]);
			if (mask2 & 0x8000) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor2.v[3]);
			nextIncr1.m128 = _mm_and_si128(cmpres1.m128, p1.m128);
			nextIncr2.m128 = _mm_and_si128(cmpres2.m128, p1.m128);
			factor1.m128 = _mm_add_epi32(factor1.m128, nextIncr1.m128);
			factor2.m128 = _mm_add_epi32(factor2.m128, nextIncr2.m128);
		}
		factor1.m128 = _mm_sub_epi32(factor1.m128, offsetmax.m128);
		factor2.m128 = _mm_sub_epi32(factor2.m128, offsetmax.m128);
		_mm_store_si128(reinterpret_cast<__m128i*>(&factorsToEliminate[i*8 + 0]), factor1.m128);
		_mm_store_si128(reinterpret_cast<__m128i*>(&factorsToEliminate[i*8 + 4]), factor2.m128);
	}
	_endSieveCache(factorsTable, sieveCache);
}

#ifdef STELLA_X64
STELLA_TARGET_AVX2 void Instance::_processSieve7_avx2(uint64_t *factorsTable, uint32_t* factorsToEliminate, uint64_t firstPrimeIndex, const uint64_t lastPrimeIndex) { // Assembly optimized sieving for 7-tuples by Michael Bell
	assert(_pattern.size() == 7);
	std::array<uint32_t, sieveCacheSize> sieveCache{0};
	uint64_t sieveCachePos(0);
	assert((lastPrimeIndex & 1) == 0);
	// Already eliminate for the first prime to sieve if it is odd to align for the optimizations
	if ((firstPrimeIndex & 1) != 0) {
		for (uint64_t f(0) ; f < 7 ; f++) {
			while (factorsToEliminate[firstPrimeIndex*7 + f] < _sieveSize) {
				_addToSieveCache(factorsTable, sieveCache, sieveCachePos, factorsToEliminate[firstPrimeIndex*7 + f]);
				factorsToEliminate[firstPrimeIndex*7 + f] += _primes32[firstPrimeIndex];
			}
			factorsToEliminate[firstPrimeIndex*7 + f] -= _sieveSize;
		}
		firstPrimeIndex++;
	}
	
	ymmreg_t offsetmax;
	offsetmax.m256 = _mm256_set1_epi32(_sieveSize);
	ymmreg_t storemask;
	storemask.m256 = _mm256_set1_epi32(0xffffffff);
	storemask.v[0] = 0;
	for (uint64_t i(firstPrimeIndex) ; i < lastPrimeIndex ; i += 2) {
		ymmreg_t p1, p2;
		ymmreg_t factor1, factor2, nextIncr1, nextIncr2;
		ymmreg_t cmpres1, cmpres2;
		p1.m256 = _mm256_set1_epi32(_primes32[i]);
		p2.m256 = _mm256_set1_epi32(_primes32[i + 1]);
		factor1.m256 = _mm256_loadu_si256(reinterpret_cast<__m256i const*>(&factorsToEliminate[i*7 + 0]));
		factor2.m256 = _mm256_loadu_si256(reinterpret_cast<__m256i const*>(&factorsToEliminate[i*7 + 6]));
		while (true) {
			cmpres1.m256 = _mm256_cmpgt_epi32(offsetmax.m256, factor1.m256);
			cmpres2.m256 = _mm256_cmpgt_epi32(offsetmax.m256, factor2.m256);
			const int mask1(_mm256_movemask_epi8(cmpres1.m256));
			const int mask2(_mm256_movemask_epi8(cmpres2.m256));
			if ((mask1 == 0) && (mask2 == 0)) break;
			if (mask1 & 0x00000008) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor1.v[0]);
			if (mask1 & 0x00000080) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor1.v[1]);
			if (mask1 & 0x00000800) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor1.v[2]);
			if (mask1 & 0x00008000) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor1.v[3]);
			if (mask1 & 0x00080000) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor1.v[4]);
			if (mask1 & 0x00800000) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor1.v[5]);
			if (mask1 & 0x08000000) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor1.v[6]);
			if (mask2 & 0x00000080) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor2.v[1]);
			if (mask2 & 0x00000800) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor2.v[2]);
			if (mask2 & 0x00008000) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor2.v[3]);
			if (mask2 & 0x00080000) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor2.v[4]);
			if (mask2 & 0x00800000) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor2.v[5]);
			if (mask2 & 0x08000000) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor2.v[6]);
			if (mask2 & 0x80000000) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor2.v[7]);
			nextIncr1.m256 = _mm256_and_si256(cmpres1.m256, p1.m256);
			nextIncr2.m256 = _mm256_and_si256(cmpres2.m256, p2.m256);
			factor1.m256 = _mm256_add_epi32(factor1.m256, nextIncr1.m256);
			factor2.m256 = _mm256_add_epi32(factor2.m256, nextIncr2.m256);
		}
		factor1.m256 = _mm256_sub_epi32(factor1.m256, offsetmax.m256);
		factor2.m256 = _mm256_sub_epi32(factor2.m256, offsetmax.m256);
		_mm256_storeu_si256(reinterpret_cast<__m256i*>(&factorsToEliminate[i*7 + 0]), factor1.m256);
		_mm256_maskstore_epi32(reinterpret_cast<int*>(&factorsToEliminate[i*7 + 6]), storemask.m256, factor2.m256);
	}
	_endSieveCache(factorsTable, sieveCache);
}

STELLA_TARGET_AVX2 void Instance::_processSieve8_avx2(uint64_t *factorsTable, uint32_t* factorsToEliminate, uint64_t firstPrimeIndex, const uint64_t lastPrimeIndex) { // Assembly optimized sieving for 8-tuples by Michael Bell
	assert(_pattern.size() == 8);
	std::array<uint32_t, sieveCacheSize> sieveCache{0};
	uint64_t sieveCachePos(0);

	assert((lastPrimeIndex & 1) == 0);
	// Already eliminate for the first prime to sieve if it is odd to align for the optimizations
	if ((firstPrimeIndex & 1) != 0) {
		for (uint64_t f(0) ; f < 8 ; f++) {
			while (factorsToEliminate[firstPrimeIndex*8 + f] < _sieveSize) {
				_addToSieveCache(factorsTable, sieveCache, sieveCachePos, factorsToEliminate[firstPrimeIndex*8 + f]);
				factorsToEliminate[firstPrimeIndex*8 + f] += _primes32[firstPrimeIndex];
			}
			factorsToEliminate[firstPrimeIndex*8 + f] -= _sieveSize;
		}
		firstPrimeIndex++;
	}

	ymmreg_t offsetmax;
	offsetmax.m256 = _mm256_set1_epi32(_sieveSize);
	for (uint64_t i(firstPrimeIndex) ; i < lastPrimeIndex ; i += 2) {
		ymmreg_t p1, p2;
		ymmreg_t factor1, factor2, nextIncr1, nextIncr2;
		ymmreg_t cmpres1, cmpres2;
		p1.m256 = _mm256_set1_epi32(_primes32[i]);
		p2.m256 = _mm256_set1_epi32(_primes32[i + 1]);
		factor1.m256 = _mm256_load_si256(reinterpret_cast<__m256i const*>(&factorsToEliminate[i*8 + 0]));
		factor2.m256 = _mm256_load_si256(reinterpret_cast<__m256i const*>(&factorsToEliminate[i*8 + 8]));
		while (true) {
			cmpres1.m256 = _mm256_cmpgt_epi32(offsetmax.m256, factor1.m256);
			cmpres2.m256 = _mm256_cmpgt_epi32(offsetmax.m256, factor2.m256);
			const int mask1(_mm256_movemask_epi8(cmpres1.m256));
			const int mask2(_mm256_movemask_epi8(cmpres2.m256));
			if ((mask1 == 0) && (mask2 == 0)) break;
			if (mask1 & 0x00000008) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor1.v[0]);
			if (mask1 & 0x00000080) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor1.v[1]);
			if (mask1 & 0x00000800) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor1.v[2]);
			if (mask1 & 0x00008000) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor1.v[3]);
			if (mask1 & 0x00080000) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor1.v[4]);
			if (mask1 & 0x00800000) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor1.v[5]);
			if (mask1 & 0x08000000) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor1.v[6]);
			if (mask1 & 0x80000000) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor1.v[7]);
			if (mask2 & 0x00000008) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor2.v[0]);
			if (mask2 & 0x00000080) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor2.v[1]);
			if (mask2 & 0x00000800) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor2.v[2]);
			if (mask2 & 0x00008000) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor2.v[3]);
			if (mask2 & 0x00080000) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor2.v[4]);
			if (mask2 & 0x00800000) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor2.v[5]);
			if (mask2 & 0x08000000) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor2.v[6]);
			if (mask2 & 0x80000000) _addToSieveCache(factorsTable, sieveCache, sieveCachePos, factor2.v[7]);
			nextIncr1.m256 = _mm256_and_si256(cmpres1.m256, p1.m256);
			nextIncr2.m256 = _mm256_and_si256(cmpres2.m256, p2.m256);
			factor1.m256 = _mm256_add_epi32(factor1.m256, nextIncr1.m256);
			factor2.m256 = _mm256_add_epi32(factor2.m256, nextIncr2.m256);
		}
		factor1.m256 = _mm256_sub_epi32(factor1.m256, offsetmax.m256);
		factor2.m256 = _mm256_sub_epi32(factor2.m256, offsetmax.m256);
		_mm256_store_si256(reinterpret_cast<__m256i*>(&factorsToEliminate[i*8 + 0]), factor1.m256);
		_mm256_store_si256(reinterpret_cast<__m256i*>(&factorsToEliminate[i*8 + 8]), factor2.m256);
	}
	_endSieveCache(factorsTable, sieveCache);
}
#endif
#endif

// Sieving with the implementation suited to the pattern and the instruction sets.
void Instance::_processSieveUsual(uint64_t *factorsTable, uint32_t* factorsToEliminate, const uint64_t firstPrimeIndex, const uint64_t lastPrimeIndex) {
#ifdef __SSE2__
	if (_pattern.size() == 6)
		_processSieve6(factorsTable, factorsToEliminate, firstPrimeIndex, lastPrimeIndex);
#ifdef STELLA_X64
	else if (_pattern.size() == 7 && _useAvx2)
		_processSieve7_avx2(factorsTable, factorsToEliminate, firstPrimeIndex, lastPrimeIndex);
	else if (_pattern.size() == 8 && _useAvx2)
		_processSieve8_avx2(factorsTable, factorsToEliminate, firstPrimeIndex, lastPrimeIndex);
#endif
	else if (_pattern.size() == 7)
		_processSieve7(factorsTable, factorsToEliminate, firstPrimeIndex, lastPrimeIndex);
	else if (_pattern.size() == 8)
		_processSieve8(factorsTable, factorsToEliminate, firstPrimeIndex, lastPrimeIndex);
	else
		_processSieve(factorsTable, factorsToEliminate, firstPrimeIndex, lastPrimeIndex);
#else
	_processSieve(factorsTable, factorsToEliminate, firstPrimeIndex, lastPrimeIndex);
#endif
}

#ifdef STELLA_X64
// Blocked sieve for the primes much smaller than the Sieve Size.
// The usual code spends most of its time in the bookkeeping around each eliminated factor (comparison masks, conditional branches, prefetch ring) rather than in memory accesses.
// Here, the table is processed in blocks fitting in the L1 cache for the smallest primes and in the L2 cache for the next ones, so the factors can be eliminated directly, with one instruction each.
static uint64_t denseEnv(const char* name, const uint64_t defaultValue) {
	const char* value(getenv(name));
	return value == nullptr ? defaultValue : strtoull(value, nullptr, 10);
}
static std::atomic<uint64_t> denseTimers[5], denseTimerCalls;

void Instance::_initDenseSieve() {
	_useDense = false;
	_denseClassesKnown = false;
	_densePadWords = 0;
	_denseAdditionalPrefetch = 0;
	_denseStreams = 0;
	if (_sieveBits < 16 || _sieveBits > 30)
		return;
	if (_primesIndexThreshold < _primorialNumber + 4 || _primesIndexThreshold > _nPrimes32 || (_primesIndexThreshold & 1) != 0 || _primes32[_primorialNumber] < 3)
		return;
	const auto indexOf([&](const uint64_t limit) { // Index of the first prime >= limit, in [_primorialNumber, _primesIndexThreshold]
		const uint64_t index(std::lower_bound(_primes32.begin(), _primes32.begin() + _primesIndexThreshold, limit) - _primes32.begin());
		return std::max(index, _primorialNumber);
	});
	_denseBlockBits = std::max<uint64_t>(std::min<uint64_t>(denseEnv("RIEMINER_DENSE_BLOCKBITS", 22), _sieveBits), 6);
	_denseL1Bits = std::max<uint64_t>(std::min<uint64_t>(denseEnv("RIEMINER_DENSE_L1BITS", 17), _denseBlockBits), 6);
	const uint64_t blockSize(1ULL << _denseBlockBits), l1Size(1ULL << _denseL1Bits);
	const uint64_t blockLimit(std::min<uint64_t>(denseEnv("RIEMINER_DENSE_BLOCKLIMIT", blockSize/8), _sieveSize/16)), // The room after the table must not be larger than the table, see below.
	               l1Limit(std::min<uint64_t>(denseEnv("RIEMINER_DENSE_L1LIMIT", l1Size/16), blockLimit));
	_denseL1End = indexOf(l1Limit);
	_denseBlockEnd = std::max(_denseL1End, indexOf(blockLimit));
	_denseBlockEnd += _denseBlockEnd & 1;
	_denseSplit = std::max(_denseBlockEnd, indexOf(_sieveSize));
	_denseSplit += _denseSplit & 1; // The usual code needs even end indexes.
	if (_denseBlockEnd == _primorialNumber)
		return;
	_denseClassesKnown = true;
	if (denseEnv("RIEMINER_DENSE_OFF", 0) != 0) // The usual code is then used for all the primes < denseLimit
		return;
	_densePrefetch = std::min<uint64_t>(denseEnv("RIEMINER_DENSE_PREFETCH", 48), 1024);
	_denseAdditionalPrefetch = std::min<uint64_t>(denseEnv("RIEMINER_DENSE_ADDPREFETCH", 32), 1024);
	_denseStreams = _pattern.size()*(_denseBlockEnd - _primorialNumber);
	// The eliminations done after the end of a block need some room after the table for the last block: the last run of 8 eliminations starts less than p bytes after the block and spans less than p bytes.
	// What is written there are factors to eliminate of the start of the next table, so it is added to the next table at the next Sieve Iteration.
	_densePadWords = _primes32[_denseBlockEnd - 1]/4 + 16;
	_useDense = true;
}

// A prime p = 8h + m eliminates the factors x, x + p, ..., and the positions of 8 consecutive ones are, in bytes and bits from the byte containing x, with r = x mod 8: byte j*h + (r + j*m)/8, bit (r + j*m) mod 8.
// As 8p bits later the pattern is the same p bytes farther, the eliminations for given m and r (4*8 cases) are done with 8 instructions having constant offsets and masks.
// A stream is the sequence of eliminations of a prime for one offset; streams are grouped by case (which never changes for a stream as the blocks have a multiple of 8 bits) and are sorted by prime in a group.
// For each block, with n = floor(blockBytes/p) + 1, n runs of 8 eliminations are always done without any test: the last one may be entirely after the block, in which case it is done again for the next block.
struct DenseStream {uint32_t offset, p;}; // offset: byte position relative to the current block of the next run of 8 eliminations, always < p at the start of a block
template <unsigned M, unsigned R> static void denseStreams(uint8_t* block, DenseStream* streams, const uint64_t count, const uint64_t blockBytes) {
	if (count == 0) return;
	constexpr unsigned c1((R + M) >> 3), c2((R + 2*M) >> 3), c3((R + 3*M) >> 3), c4((R + 4*M) >> 3), c5((R + 5*M) >> 3), c6((R + 6*M) >> 3), c7((R + 7*M) >> 3);
	constexpr uint8_t m0(1U << R), m1(1U << ((R + M) & 7)), m2(1U << ((R + 2*M) & 7)), m3(1U << ((R + 3*M) & 7)), m4(1U << ((R + 4*M) & 7)), m5(1U << ((R + 5*M) & 7)), m6(1U << ((R + 6*M) & 7)), m7(1U << ((R + 7*M) & 7));
	uint64_t n(blockBytes/streams[0].p + 1);
	for (uint64_t i(0) ; i < count ; i++) {
		const uint64_t p(streams[i].p), h(p >> 3), h3(3*h), h5(5*h), h7(7*h), offset(streams[i].offset);
		while ((n - 1)*p > blockBytes) n--;
		uint8_t* q(block + offset);
		uint8_t* const end(q + n*p);
		do {
			q[0] |= m0;
			q[h + c1] |= m1;
			q[2*h + c2] |= m2;
			q[h3 + c3] |= m3;
			q[4*h + c4] |= m4;
			q[h5 + c5] |= m5;
			q[2*h3 + c6] |= m6;
			q[h7 + c7] |= m7;
			q += p;
		} while (q != end);
		const uint64_t next(offset + n*p - blockBytes); // In (0, 2p)
		streams[i].offset = next >= p ? next - p : next;
	}
}
typedef void (*DenseStreamsFunction)(uint8_t*, DenseStream*, const uint64_t, const uint64_t);
#define denseStreamsCases(M) denseStreams<M, 0>, denseStreams<M, 1>, denseStreams<M, 2>, denseStreams<M, 3>, denseStreams<M, 4>, denseStreams<M, 5>, denseStreams<M, 6>, denseStreams<M, 7>
static const DenseStreamsFunction denseStreamsFunctions[32] = {denseStreamsCases(1), denseStreamsCases(3), denseStreamsCases(5), denseStreamsCases(7)};

// Primes between the ones sieved by blocks and the Sieve Size (AVX2): with n = floor(sieveSize/p) + 1, each offset eliminates n - 1 or n factors of the table. The whole table does not fit in the L2 cache,
// so the factors are first written to a small buffer (without any test: the last one of each offset is replaced by a position in unused words after the table if it falls after the end),
// then eliminated with the table words prefetched a fixed number of factors ahead.
constexpr uint64_t denseBufferSize(4096);
static inline __attribute__((always_inline)) void denseEliminate(uint64_t* table, const uint32_t* factors, const uint64_t count, const uint64_t prefetch, const uint64_t available) { // available: number of entries that can be read for the prefetches
	const uint64_t prefetchedCount(std::min(count, available > prefetch ? available - prefetch : 0));
	uint64_t i(0);
	for ( ; i < prefetchedCount ; i++) {
		__builtin_prefetch(&table[factors[i + prefetch] >> 6U], 1);
		const uint32_t x(factors[i]);
		table[x >> 6U] |= 1ULL << (x & 63U);
	}
	for ( ; i < count ; i++) {
		const uint32_t x(factors[i]);
		table[x >> 6U] |= 1ULL << (x & 63U);
	}
}
template <unsigned T> STELLA_TARGET_AVX2 static void denseBuffered(uint64_t* table, uint32_t* factorsToEliminate, const uint32_t* primes, const uint64_t begin, const uint64_t end, const uint32_t sieveSize, const uint32_t unusedPosition, const uint64_t prefetch) { // unusedPosition: start of 8 unused words after the table
	if (begin >= end) return;
	uint64_t count(0), n(sieveSize/primes[begin] + 1);
	std::vector<uint32_t> buffer(denseBufferSize + prefetch + 8*(n + 1), 0);
	uint32_t* const factors(buffer.data());
	const __m256i limit(_mm256_set1_epi32(sieveSize)), pad(_mm256_add_epi32(_mm256_set1_epi32(unusedPosition), _mm256_setr_epi32(0, 64, 128, 192, 256, 320, 384, 448)));
	for (uint64_t i(begin) ; i < end ; i++) {
		const uint64_t p(primes[i]);
		while ((n - 1)*p > sieveSize) n--;
		uint32_t* entries(factorsToEliminate + i*T);
		const __m256i vp(_mm256_set1_epi32(static_cast<uint32_t>(p)));
		__m256i x(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(entries))); // Only the T first values are used: the next write to the buffer overwrites the other ones.
		for (uint64_t k(0) ; k + 1 < n ; k++) {
			_mm256_storeu_si256(reinterpret_cast<__m256i*>(factors + count), x);
			count += T;
			x = _mm256_add_epi32(x, vp);
		}
		_mm256_storeu_si256(reinterpret_cast<__m256i*>(factors + count), _mm256_blendv_epi8(pad, x, _mm256_cmpgt_epi32(limit, x)));
		count += T;
		__m256i next(_mm256_sub_epi32(x, limit)); // Negative if the last elimination was in the table, in which case p must be added.
		next = _mm256_min_epu32(next, _mm256_add_epi32(next, vp));
		// Only the T first values are stored: a full store would overlap with the next load from factorsToEliminate, and the processor would then have to wait for the store to be completed.
		if (T == 8)
			_mm256_storeu_si256(reinterpret_cast<__m256i*>(entries), next);
		else {
			const __m128i high(_mm256_extracti128_si256(next, 1));
			_mm_storeu_si128(reinterpret_cast<__m128i*>(entries), _mm256_castsi256_si128(next));
			_mm_storel_epi64(reinterpret_cast<__m128i*>(entries + 4), high);
			if (T == 7) entries[6] = static_cast<uint32_t>(_mm_extract_epi32(high, 2));
		}
		if (count >= denseBufferSize + prefetch) { // Keep the last ones so they also get prefetched.
			denseEliminate(table, factors, count - prefetch, prefetch, count);
			memmove(factors, factors + count - prefetch, prefetch*sizeof(uint32_t));
			count = prefetch;
		}
	}
	denseEliminate(table, factors, count, prefetch, count);
}

void Instance::_processSieveDense(Sieve& sieve, uint64_t* const table, const uint64_t iteration) { // table: the one of this Sieve Iteration
	uint32_t* const factorsToEliminate(sieve.factorsToEliminate);
	const uint32_t* const primes(_primes32.data());
	const uint64_t tupleSize(_pattern.size()), blockBytes(1ULL << (_denseBlockBits - 3)), nBlocks(_sieveSize >> _denseBlockBits), l1Bytes(1ULL << (_denseL1Bits - 3)), l1PerBlock(blockBytes/l1Bytes);
	DenseStream* const streams(reinterpret_cast<DenseStream*>(sieve.denseStreams));
	uint64_t t0(__builtin_ia32_rdtsc()), t1, timers[5] = {0, 0, 0, 0, 0};
	if (iteration == 0) { // New Job: build the streams from factorsToEliminate (which is then not used for these primes during the Job).
		for (int level(0) ; level < 2 ; level++) { // Level 0: primes sieved by blocks fitting in the L1 cache, level 1: in the L2 cache
			const uint64_t levelBegin(level == 0 ? _primorialNumber : _denseL1End), levelEnd(level == 0 ? _denseL1End : _denseBlockEnd);
			uint32_t counts[32] = {0};
			for (uint64_t i(levelBegin) ; i < levelEnd ; i++) {
				for (uint64_t f(0) ; f < tupleSize ; f++)
					counts[(primes[i] & 6U)*4U + (factorsToEliminate[i*tupleSize + f] & 7U)]++;
			}
			uint32_t positions[32];
			uint32_t position(level == 0 ? 0 : sieve.denseStreamGroups[0][32]);
			for (int g(0) ; g < 32 ; g++) {
				sieve.denseStreamGroups[level][g] = position;
				positions[g] = position;
				position += counts[g];
			}
			sieve.denseStreamGroups[level][32] = position;
			for (uint64_t i(levelBegin) ; i < levelEnd ; i++) {
				for (uint64_t f(0) ; f < tupleSize ; f++) {
					const uint32_t x(factorsToEliminate[i*tupleSize + f]);
					streams[positions[(primes[i] & 6U)*4U + (x & 7U)]++] = DenseStream{x >> 3U, primes[i]};
				}
			}
		}
	}
	else { // Add the eliminations done after the end of the table of the previous Sieve Iteration.
		const uint64_t* const previousPad(table - _tableStride + _sieveWords);
		for (uint64_t i(0), count(std::min(_densePadWords, _sieveWords)) ; i < count ; i++)
			table[i] |= previousPad[i];
	}
	memset(table + _sieveWords, 0, sizeof(uint64_t)*_densePadWords);
	t1 = __builtin_ia32_rdtsc(); timers[0] += t1 - t0; t0 = t1;
	for (uint64_t b(0) ; b < nBlocks ; b++) {
		uint8_t* const block(reinterpret_cast<uint8_t*>(table) + b*blockBytes);
		for (uint64_t c(0) ; c < l1PerBlock ; c++) {
			for (int g(0) ; g < 32 ; g++)
				denseStreamsFunctions[g](block + c*l1Bytes, streams + sieve.denseStreamGroups[0][g], sieve.denseStreamGroups[0][g + 1] - sieve.denseStreamGroups[0][g], l1Bytes);
		}
		t1 = __builtin_ia32_rdtsc(); timers[1] += t1 - t0; t0 = t1;
		for (int g(0) ; g < 32 ; g++)
			denseStreamsFunctions[g](block, streams + sieve.denseStreamGroups[1][g], sieve.denseStreamGroups[1][g + 1] - sieve.denseStreamGroups[1][g], blockBytes);
		t1 = __builtin_ia32_rdtsc(); timers[2] += t1 - t0; t0 = t1;
	}
	std::vector<uint64_t> dumpAccumulated;
	if (sieveDump) {
		dumpAccumulated.resize(_sieveWords, 0);
		sieveDumpClassDone(table, _sieveWords, dumpAccumulated, sieve.dumpClassHashes[3ULL*iteration]);
	}
	// Other primes smaller than the Sieve Size, then usual code for the larger ones.
	const uint64_t tableEnd(std::max<uint64_t>(_denseBlockEnd, _denseSplit - 2)); // The last primes are left to the usual code, as full vectors are read from factorsToEliminate.
	if (_useAvx2 && tupleSize == 6) denseBuffered<6>(table, factorsToEliminate, primes, _denseBlockEnd, tableEnd, _sieveSize, 64ULL*(_sieveWords + _densePadWords), _densePrefetch);
	else if (_useAvx2 && tupleSize == 7) denseBuffered<7>(table, factorsToEliminate, primes, _denseBlockEnd, tableEnd, _sieveSize, 64ULL*(_sieveWords + _densePadWords), _densePrefetch);
	else if (_useAvx2 && tupleSize == 8) denseBuffered<8>(table, factorsToEliminate, primes, _denseBlockEnd, tableEnd, _sieveSize, 64ULL*(_sieveWords + _densePadWords), _densePrefetch);
	else _processSieveUsual(table, factorsToEliminate, _denseBlockEnd, tableEnd);
	if (sieveDump) sieveDumpClassDone(table, _sieveWords, dumpAccumulated, sieve.dumpClassHashes[3ULL*iteration + 1ULL]);
	_processSieveUsual(table, factorsToEliminate, tableEnd, _denseSplit);
	t1 = __builtin_ia32_rdtsc(); timers[3] += t1 - t0; t0 = t1;
	if (_denseSplit < _primesIndexThreshold) // Primes >= Sieve Size that are not handled with the buckets (only if asked with RIEMINER_DENSE_BITS)
		_processSieveUsual(table, factorsToEliminate, _denseSplit, _primesIndexThreshold);
	if (sieveDump) sieveDumpClassesMerge(table, _sieveWords, dumpAccumulated);
	if (tupleSize != 6) // Except for 6-tuples, the usual code never eliminates the factor 0 of a table (0 is the empty value in its prefetch ring), so do the same.
		table[0] &= ~1ULL;
	t1 = __builtin_ia32_rdtsc(); timers[4] += t1 - t0;
	for (int i(0) ; i < 5 ; i++) denseTimers[i] += timers[i];
	const uint64_t calls(++denseTimerCalls);
	if ((calls & 255) == 0 && getenv("RIEMINER_DENSE_STATS") != nullptr)
		fprintf(stderr, "DENSE calls %llu Mtsc/call: setup %.2f l1 %.2f block %.2f mid %.2f rest %.2f\n", static_cast<unsigned long long>(calls), denseTimers[0]/1e6/calls, denseTimers[1]/1e6/calls, denseTimers[2]/1e6/calls, denseTimers[3]/1e6/calls, denseTimers[4]/1e6/calls);
}
#endif

// The sieving of a Sieve Iteration is done in two phases. Phase 0 eliminates the factors for the prime numbers < denseLimit (it must be done for the Sieve Iterations
// one after the other as the entries of factorsToEliminate are updated each time) and notes which groups of 64 factors still have a candidate (survivorGroups).
// Once this is done for all the Sieve Iterations, the Presieve Tasks for the larger prime numbers run, and only store the factors to eliminate in such groups (few do).
// Phase 1 then eliminates these factors and generates the Check Tasks.
void Instance::_doSieveTask(Task task) {
	Sieve& sieve(_sieves[task.sieve.id]);
	const uint64_t workIndex(task.workIndex), sieveIteration(task.sieve.iteration), firstPrimeIndex(_primorialNumber);
	uint64_t* const factorsTable(sieve.factorsTable + sieveIteration*_tableStride);
	const uint64_t t0(phaseClock());
	if (task.sieve.phase == 0) {
		if (_works[workIndex].current) { // Else abort if new block (but count as Task done)
			memset(factorsTable, 0, sizeof(uint64_t)*_sieveWords);
			// Eliminate the p*i + fp factors (p < denseLimit).
#ifdef STELLA_X64
			if (_useDense)
				_processSieveDense(sieve, factorsTable, sieveIteration);
			else if (sieveDump && _denseClassesKnown) { // Usual code, done separately for the classes of primes of the blocked sieve in order to compare their results
				const uint64_t tableEnd(std::max<uint64_t>(_denseBlockEnd, _denseSplit - 2));
				std::vector<uint64_t> dumpAccumulated(_sieveWords, 0);
				_processSieveUsual(factorsTable, sieve.factorsToEliminate, firstPrimeIndex, _denseBlockEnd);
				sieveDumpClassDone(factorsTable, _sieveWords, dumpAccumulated, sieve.dumpClassHashes[3ULL*sieveIteration]);
				if (_denseBlockEnd < tableEnd) _processSieveUsual(factorsTable, sieve.factorsToEliminate, _denseBlockEnd, tableEnd);
				sieveDumpClassDone(factorsTable, _sieveWords, dumpAccumulated, sieve.dumpClassHashes[3ULL*sieveIteration + 1ULL]);
				if (tableEnd < _primesIndexThreshold) _processSieveUsual(factorsTable, sieve.factorsToEliminate, tableEnd, _primesIndexThreshold);
				sieveDumpClassesMerge(factorsTable, _sieveWords, dumpAccumulated);
			}
			else
#endif
			_processSieveUsual(factorsTable, sieve.factorsToEliminate, firstPrimeIndex, _primesIndexThreshold);
			if (sieveDump) sieve.dumpClassHashes[3ULL*sieveIteration + 2ULL] = sieveDumpHash(factorsTable, _sieveWords);
			if (_useSurvivorFilter) {
				const uint64_t wordsPerGroup(1ULL << (_survivorGroupBits - 6ULL));
				uint32_t *survivorGroups(sieve.survivorGroups + ((sieveIteration*_sieveWords) >> (_survivorGroupBits - 1ULL)));
				for (uint64_t b(0) ; b < _sieveWords ; b += 32ULL*wordsPerGroup) {
					uint32_t groups(0);
					for (uint64_t k(0) ; k < 32 ; k++) {
						uint64_t allEliminated(0xFFFFFFFFFFFFFFFFULL);
						for (uint64_t l(0) ; l < wordsPerGroup ; l++)
							allEliminated &= factorsTable[b + k*wordsPerGroup + l];
						groups |= static_cast<uint32_t>(allEliminated != 0xFFFFFFFFFFFFFFFFULL) << k;
					}
					survivorGroups[b/(32ULL*wordsPerGroup)] = groups;
				}
			}
			phaseTimes[PhaseDenseSieve] += phaseClock() - t0;
			if (_works[workIndex].current && sieveIteration + 1 < _sieveIterations) {
				_tasks.push_front(Task::SieveTask(workIndex, sieve.id, sieveIteration + 1, 0), sieve.group);
				return; // Sieving still not finished
			}
		}
		_tasksDoneInfos.push_back(TaskDoneInfo{Task::Type::Sieve, {}});
		return;
	}
	
	Task checkTask{Task::Type::Check, workIndex, {}};
	if (!_works[workIndex].current)
		goto sieveEnd;
	
	// Eliminate the factors of the bucket of this Sieve Iteration. The factor 0 of a table is never eliminated here (0 is the empty value of the prefetch ring).
	{
		const uint64_t count(std::min(sieve.additionalFactorsToEliminateCounts[sieveIteration].load(), _additionalFactorsCapacity));
		const uint32_t* const factors(sieve.additionalFactorsToEliminate[sieveIteration]);
#ifdef STELLA_X64
		if (_useDense && _denseAdditionalPrefetch > 0) { // The table words are prefetched from the array itself
			const uint64_t factor0(factorsTable[0] & 1ULL);
			denseEliminate(factorsTable, factors, count, _denseAdditionalPrefetch, count);
			factorsTable[0] = (factorsTable[0] & ~1ULL) | factor0;
		}
		else
#endif
		{
			std::array<uint32_t, sieveCacheSize> sieveCache{0};
			uint64_t sieveCachePos(0);
			for (uint64_t i(0) ; i < count ; i++)
				_addToSieveCache(factorsTable, sieveCache, sieveCachePos, factors[i]);
			_endSieveCache(factorsTable, sieveCache);
		}
	}
	phaseTimes[PhaseBuckets] += phaseClock() - t0;
	
	if (!_works[workIndex].current)
		goto sieveEnd;
	if (sieveDump) sieveDumpWrite(_works[workIndex].sequence + 1ULL, mpz_getlimbn(_works[workIndex].primorialMultipleStart.get_mpz_t(), 0), sieve.id, sieveIteration, sieve.dumpClassHashes + 3ULL*sieveIteration, factorsTable, _sieveWords);
	
	checkTask.check.nCandidates = 0;
	checkTask.check.offsetId = sieve.id;
	checkTask.check.factorStart = sieveIteration*_sieveSize;
	// Extract candidates from the sieve and create verify tasks of up to maxCandidatesPerCheckTask candidates.
	for (uint32_t b(0) ; b < _sieveWords ; b++) {
		uint64_t sieveWord(~factorsTable[b]); // ~ is the Bitwise Not: ones then indicate the candidates and zeros the previously eliminated numbers.
		while (sieveWord != 0) {
			const uint32_t nEliminatedUntilNext(__builtin_ctzll(sieveWord)), candidateIndex((b*64) + nEliminatedUntilNext); // __builtin_ctzll returns the number of leading 0s.
			checkTask.check.factorOffsets[checkTask.check.nCandidates] = candidateIndex;
			checkTask.check.nCandidates++;
			if (checkTask.check.nCandidates == maxCandidatesPerCheckTask) {
				if (!_works[workIndex].current)
					goto sieveEnd;
				_tasks.push_back(checkTask, sieve.group);
				checkTask.check.nCandidates = 0;
				_works[workIndex].nRemainingCheckTasks++;
			}
			sieveWord &= sieveWord - 1; // Change the candidate's bit from 1 to 0.
		}
	}
	if (!_works[workIndex].current)
		goto sieveEnd;
	if (checkTask.check.nCandidates > 0) {
		_tasks.push_back(checkTask, sieve.group);
		_works[workIndex].nRemainingCheckTasks++;
	}
sieveEnd:
	_tasksDoneInfos.push_back(TaskDoneInfo{Task::Type::Sieve, {}});
}

// Riecoin uses GMP's mpz_probab_prime_p for the PoW, but the Fermat Test is significantly faster and more suitable for the miner.
// n is probably prime if a^(n - 1) ≡ 1 (mod n) for one 0 < a < p or more.
static const mpz_class mpz2(2); // Here, we test with one a = 2.
bool isPrimeFermat(const mpz_class& n) {
	mpz_class r, nm1(n - 1);
	mpz_powm(r.get_mpz_t(), mpz2.get_mpz_t(), nm1.get_mpz_t(), n.get_mpz_t()); // r = 2^(n - 1) % n
	return r == 1;
}

// CPU Assembly optimized Fermat Test by Michael Bell, and the tests using 28 and 52 bit limbs
#ifdef STELLA_X64
bool Instance::_testPrimesIspc(const std::array<uint32_t, maxCandidatesPerCheckTask> &factorOffsets, uint32_t primalityResults[maxCandidatesPerCheckTask], const mpz_class &candidateStart, mpz_class &candidate) {
	uint32_t M[maxCandidatesPerCheckTask*MAX_N_SIZE], bits(0), N_Size;
	uint32_t *mp(&M[0]);
	for (uint32_t i(0) ; i < maxCandidatesPerCheckTask ; i++) {
		candidate = candidateStart + _primorial*factorOffsets[i];
		if (bits == 0) {
			bits = mpz_sizeinbase(candidate.get_mpz_t(), 2);
			N_Size = (bits >> 5) + ((bits & 0x1f) > 0);
			if (N_Size > MAX_N_SIZE) return false;
		}
		else assert(bits == mpz_sizeinbase(candidate.get_mpz_t(), 2));
		memcpy(mp, candidate.get_mpz_t()->_mp_d, N_Size*4);
		mp += N_Size;
	}
	// With AVX-512 IFMA, the test using 52 bit limbs is the fastest one. Without AVX-512, the test using 28 bit limbs and delayed carries is about 1.6 times faster than the ISPC AVX2 code.
	const int kind(_fermatTest);
	if (kind == 52 && fermatTest52(N_Size, maxCandidatesPerCheckTask, M, primalityResults))
		return true;
	if (kind == 512 && fermatTest28Avx512(N_Size, maxCandidatesPerCheckTask, M, primalityResults))
		return true;
	if (kind == 28 && fermatTest28(N_Size, maxCandidatesPerCheckTask, M, primalityResults))
		return true;
	// ISPC code, as a fallback for the numbers that the tests above do not support (or if asked with RIEMINER_FERMAT). It needs AVX2 and BMI2, and at least 6 words.
	if (!_useAvx2 || !sysInfo.hasBMI2() || N_Size < 6)
		return false; // The caller then uses GMP
	fermatTest(N_Size, maxCandidatesPerCheckTask, M, primalityResults, sysInfo.hasAVX512());
	return true;
}

// Check Task done entirely with the batched Fermat Tests (fermat52, fermat28avx512 or fermat28), which are several times faster per number than GMP.
// The tests to do are kept in a queue: first the first member of the tuple for every candidate of the task, then, for the candidates that are still alive after a test,
// the next member. The queue is processed by full batches as long as possible, so the tests of different members are mixed and only the last batches of a task must be
// padded (by repeating a number); when just a few tests remain, GMP is cheaper than a padded batch. The same tests as with one candidate after the other are done and
// the same results are produced, only in another order.
// Returns false without doing anything if the numbers are too large for these tests.
bool Instance::_doCheckTaskBatched(const Task &task, const mpz_class &candidateStart, const uint64_t laneStart, std::vector<uint64_t> &tupleCounts) {
	const uint16_t workIndex(task.workIndex);
	const uint32_t nCandidates(task.check.nCandidates), patternSize(_pattern.size());
	const uint32_t lanes(_fermatTest == 28 ? fermatTest28BatchSize : (_fermatTest == 512 ? fermatTest28Avx512BatchSize : fermatTest52BatchSize));
	const uint32_t gmpTestsMax(_fermatTest == 512 ? 3 : 1); // A batch takes about as long as 1.4 (fermat52), 1.6 (fermat28) or 3.3 (fermat28avx512) tests with GMP
	if (nCandidates == 0 || patternSize == 0 || patternSize > 255)
		return nCandidates == 0;
	// All the numbers are given to the tests with the size of the largest one that can be met in this task.
	uint32_t factorOffsetMax(0);
	for (uint32_t i(0) ; i < nCandidates ; i++)
		factorOffsetMax = std::max(factorOffsetMax, task.check.factorOffsets[i]);
	mpz_class candidate(candidateStart + _primorial*factorOffsetMax + u64ToMpz(_patternCumulative.back()));
	const size_t limbs(mpz_size(candidate.get_mpz_t())), nWords(limbs*(sizeof(mp_limb_t)/4));
	if (sizeof(mp_limb_t) != 8 || nWords > MAX_N_SIZE || nWords > static_cast<size_t>(fermatTest52MaxWords) || nWords > static_cast<size_t>(fermatTest28MaxWords))
		return false;
	
	std::vector<uint8_t> members(nCandidates, 0), primeCounts(nCandidates, 0); // For each candidate, index in the pattern of the next member to test and number of primes found
	std::vector<uint32_t> queue(nCandidates), numbers, results;
	std::iota(queue.begin(), queue.end(), 0U);
	queue.reserve(nCandidates + nCandidates/4 + 64);
	numbers.reserve(static_cast<size_t>(nCandidates + lanes)*nWords);
	results.reserve(nCandidates + lanes);
	size_t head(0);
	while (head < queue.size()) {
		if (!_works[workIndex].current) break;
		// At most 64 tests at once (which is a multiple of the batch sizes), so that a task is abandoned quickly when its work is no longer current.
		const uint32_t pending(queue.size() - head), count(pending >= lanes ? std::min(pending - pending % lanes, 64U) : pending);
		bool tested(false);
		results.assign(count, 0);
		if (count > gmpTestsMax) {
			const uint32_t listSize((count + lanes - 1)/lanes*lanes);
			numbers.assign(static_cast<size_t>(listSize)*nWords, 0);
			results.assign(listSize, 0);
			for (uint32_t l(0) ; l < listSize ; l++) {
				const uint32_t c(queue[head + std::min(l, count - 1)]);
				candidate = candidateStart + _primorial*task.check.factorOffsets[c] + u64ToMpz(_patternCumulative[members[c]] - _patternCumulative[0]); // The first offset of the pattern is not added, as in _doCheckTask
				assert(mpz_sgn(candidate.get_mpz_t()) > 0 && mpz_size(candidate.get_mpz_t()) <= limbs);
				memcpy(&numbers[static_cast<size_t>(l)*nWords], candidate.get_mpz_t()->_mp_d, sizeof(mp_limb_t)*mpz_size(candidate.get_mpz_t()));
			}
			if (_fermatTest == 52) tested = fermatTest52(nWords, listSize, numbers.data(), results.data());
			else if (_fermatTest == 512) tested = fermatTest28Avx512(nWords, listSize, numbers.data(), results.data());
			else if (_fermatTest == 28) tested = fermatTest28(nWords, listSize, numbers.data(), results.data());
		}
		if (!tested) {
			for (uint32_t l(0) ; l < count ; l++) {
				const uint32_t c(queue[head + l]);
				candidate = candidateStart + _primorial*task.check.factorOffsets[c] + u64ToMpz(_patternCumulative[members[c]] - _patternCumulative[0]); // The first offset of the pattern is not added, as in _doCheckTask
				results[l] = isPrimeFermat(candidate) ? 1 : 0;
			}
		}
		for (uint32_t l(0) ; l < count ; l++) {
			const uint32_t c(queue[head + l]), i(members[c]);
			uint32_t primeCount(primeCounts[c]);
			bool alive(true);
			if (i == 0) {
				tupleCounts[0]++;
				if (!results[l]) continue; // Nothing to submit if the first member is not prime
				primeCount = 1;
				tupleCounts[1]++;
			}
			else if (results[l]) {
				primeCount++;
				tupleCounts[primeCount]++;
			}
			else if (!_patternMin[i]) {
				int candidatesRemaining(_primeCountTarget - 1 - i);
				if ((primeCount + candidatesRemaining) < _primeCountMin) alive = false; // No chance to met the requirement anymore.
			}
			else alive = false;
			primeCounts[c] = primeCount;
			if (alive && i + 1 < patternSize) { // Test the next member of the tuple later.
				members[c] = i + 1;
				queue.push_back(c);
				continue;
			}
			// Submit if requirements satisfied (and Job still valid).
			if (_works[_currentWorkIndex].current && primeCount >= _primeCountMin) {
				_addResult({
					.jobId = _works[workIndex].job.id,
					.threadId = threadId,
					.result = candidateStart + _primorial*task.check.factorOffsets[c],
					.primeCount = primeCount,
					.primorialNumber = static_cast<uint16_t>(_primorialNumber),
					.primorialFactor = laneStart + task.check.factorStart + task.check.factorOffsets[c],
					.primorialOffset = _primorialOffsetsU64[_laneMode ? 0 : task.check.offsetId]});
			}
		}
		head += count;
	}
	return true;
}
#endif

// OpenCL Fermat Test, Todo...

// Cuda Fermat Test
#ifdef RIEMINERCUDA
bool Instance::_testPrimesCuda(const std::array<uint32_t, maxCandidatesPerCheckTask> &factorOffsets, std::vector<uint32_t> &primalityResults, const mpz_class &candidateStart, mpz_class &candidate, const uint16_t device) {
	const auto bits(mpz_sizeinbase(candidateStart.get_mpz_t(), 2));
	if (bits >= 2048)
		return false;
	std::vector<mpz_class> candidates;
	for (uint32_t i(0) ; i < primalityResults.size() ; i++) {
		candidate = candidateStart + _primorial*factorOffsets[i];
		candidates.push_back(candidate);
	}
	if (bits < 768)
		fermatCudaTest<768>(candidates, primalityResults.data(), device);
	else if (bits < 1024)
		fermatCudaTest<1024>(candidates, primalityResults.data(), device);
	else if (bits < 1280)
		fermatCudaTest<1280>(candidates, primalityResults.data(), device);
	else if (bits < 1536)
		fermatCudaTest<1536>(candidates, primalityResults.data(), device);
	else if (bits < 1792)
		fermatCudaTest<1792>(candidates, primalityResults.data(), device);
	else
		fermatCudaTest<2048>(candidates, primalityResults.data(), device);
	return true;
}
#endif

void Instance::_doCheckTask(Task task) {
	const uint16_t workIndex(task.workIndex);
	if (!_works[workIndex].current) return;
	std::vector<uint64_t> tupleCounts(_pattern.size() + 1, 0);
	mpz_class candidateStart, candidate;
	mpz_mul_ui(candidateStart.get_mpz_t(), _primorial.get_mpz_t(), task.check.factorStart);
	candidateStart += _works[workIndex].primorialMultipleStart;
	uint64_t laneStart(0); // First primorial factor of the lane
	if (_laneMode) {
		laneStart = _factorMax*task.check.offsetId;
		candidateStart += _primorialOffsets[0] + _primorial*u64ToMpz(laneStart);
	}
	else
		candidateStart += _primorialOffsets[task.check.offsetId];
	
	bool firstTestDone(false); // by GPU or Assembly Optimized Implementation
	const auto nCandidates(task.check.nCandidates);
	std::vector<uint32_t> primalityResults;
#if defined(RIEMINERCUDA)
	if (_gpuFermatTest) { // Test candidates + 0 primality with Nvidia GPU if available.
		primalityResults = std::vector<uint32_t>(task.check.nCandidates, 0);
		firstTestDone = _testPrimesCuda(task.check.factorOffsets, primalityResults, candidateStart, candidate, _gpuFermatTestId);
	}
#endif
#ifdef STELLA_X64
	if (!firstTestDone && _batchedChecks && (_fermatTest == 52 || _fermatTest == 512 || _fermatTest == 28) && _doCheckTaskBatched(task, candidateStart, laneStart, tupleCounts))
		task.check.nCandidates = 0; // Everything was done
	else if (!firstTestDone && _fermatTest >= 0 && task.check.nCandidates == maxCandidatesPerCheckTask) { // Test candidates + 0 primality with assembly optimizations if possible.
		primalityResults = std::vector<uint32_t>(maxCandidatesPerCheckTask, 0);
		firstTestDone = _testPrimesIspc(task.check.factorOffsets, primalityResults.data(), candidateStart, candidate);
	}
#endif
	if (firstTestDone) {
		tupleCounts[0] += nCandidates;
		task.check.nCandidates = 0;
		for (uint32_t i(0) ; i < nCandidates ; i++) {
			if (primalityResults[i]) {
				task.check.factorOffsets[task.check.nCandidates++] = task.check.factorOffsets[i];
				tupleCounts[1]++;
			}
		}
	}
	
	for (uint32_t i(0) ; i < task.check.nCandidates ; i++) {
		if (!_works[workIndex].current) break;
		candidate = candidateStart + _primorial*task.check.factorOffsets[i];
		
		if (!firstTestDone) { // Test candidate + 0 primality without optimizations/GPU if not done before.
			tupleCounts[0]++;
			if (!isPrimeFermat(candidate)) continue;
			tupleCounts[1]++;
		}
		
		uint32_t primeCount(1), offsetSum(0);
		// Test primality of the other elements of the tuple if candidate + 0 is prime.
		for (std::vector<uint64_t>::size_type i(1) ; i < _pattern.size() ; i++) {
			offsetSum += _pattern[i];
			mpz_add_ui(candidate.get_mpz_t(), candidate.get_mpz_t(), _pattern[i]);
			if (isPrimeFermat(mpz_class(candidate))) {
				primeCount++;
				tupleCounts[primeCount]++;
			}
			else if (!_patternMin[i]) {
				int candidatesRemaining(_primeCountTarget - 1 - i);
				if ((primeCount + candidatesRemaining) < _primeCountMin) break; // No chance to met the requirement anymore.
			}
			else break;
		}
		// Submit if requirements satisfied (and Job still valid).
		if (_works[_currentWorkIndex].current && primeCount >= _primeCountMin) {
			std::string message;
			const mpz_class basePrime(candidate - offsetSum);
			_addResult({
				.jobId = _works[workIndex].job.id,
				.threadId = threadId,
				.result = basePrime,
				.primeCount = primeCount,
				.primorialNumber = static_cast<uint16_t>(_primorialNumber),
				.primorialFactor = laneStart + task.check.factorStart + task.check.factorOffsets[i],
				.primorialOffset = _primorialOffsetsU64[_laneMode ? 0 : task.check.offsetId]});
		}
	}
	std::lock_guard<std::mutex> lock(_countsLock);
	if (_tupleCounts.size() == tupleCounts.size()) // Do not update if Tuple Length changed meanwhile (in case of a Fork, or can be observed with the Test Server).
		std::transform(_tupleCounts.begin(), _tupleCounts.end(), tupleCounts.begin(), _tupleCounts.begin(), std::plus<uint64_t>());
}

void Instance::_doTasks(const uint16_t id) { // Worker Threads run here until the miner is stopped
	// Thread initialization.
	threadId = id;
	CpuInfo::applyThreadPlacement(id, _threads);
	threadGroup = _groups > 1 ? CpuInfo::placementGroupOfWorker(id, _threads) : 0;
	const uint32_t group(threadGroup);
	// When each thread is bound to its own logical processor, the first threads of a group, one per Sieve of the group, take the Sieve Tasks and the other ones only do so
	// when there is no Check Task left. The threads being ordered with one per core first (see CpuInfo), this pairs on a core a thread that sieves with one that tests
	// rather than two that test, which then compete for the same multiplier, when half of the threads sieve.
	uint32_t firstQueue(0);
	if (_laneMode) { // The threads that sieve first are chosen the same way, but their number does not depend on the number of Sieves
		if (_groups > 1) {
			uint32_t threadsOfGroup(0);
			for (uint32_t i(0) ; i < _threads ; i++) threadsOfGroup += CpuInfo::placementGroupOfWorker(i, _threads) == group ? 1 : 0;
			if (CpuInfo::placementRankOfWorker(id, _threads) >= (static_cast<uint32_t>(_sieveThreads)*threadsOfGroup + _threads - 1U)/_threads) firstQueue = 1;
		}
		else if ((CpuInfo::threadsBoundToProcessors(_threads) ? CpuInfo::placementRankOfWorker(id, _threads) : id) >= _sieveThreads) firstQueue = 1;
	}
	else if (CpuInfo::threadsBoundToProcessors(_threads)) {
		uint32_t sievesOfGroup(0);
		for (const auto &sieve : _sieves) sievesOfGroup += sieve.group == group ? 1 : 0;
		if (CpuInfo::placementRankOfWorker(id, _threads) >= sievesOfGroup) firstQueue = 1;
	}
	PresieveBuffers &buffers(presieveBuffers);
	buffers.stride = _stagedCapacity + 16ULL; // The AVX-512 code writes 16 entries at once (the AVX2 one 8)
	buffers.staged = new uint32_t[_sieveWorkers*buffers.stride];
	buffers.stagedCounts = new uint32_t[_sieveWorkers]();
	buffers.stagedFiltered = new uint32_t[_sieveWorkers]();
	buffers.cursors = new uint32_t*[_sieveWorkers*_sieveIterations]();
	buffers.cursorEnds = new uint32_t*[_sieveWorkers*_sieveIterations]();
	buffers.local = static_cast<uint32_t*>(largeAlloc(localBufferSize*sizeof(uint32_t)*_sieveWorkers*_sieveIterations, false));
	buffers.localPositions = new uint32_t*[_sieveWorkers*_sieveIterations];
	for (uint64_t i(0) ; i < static_cast<uint64_t>(_sieveWorkers)*_sieveIterations ; i++)
		buffers.localPositions[i] = &buffers.local[i*localBufferSize];
	buffers.spare = static_cast<uint32_t*>(largeAlloc(sizeof(uint32_t)*bucketChunkSize, false));
	buffers.wide = new uint64_t[_wideCapacity + 8ULL];
	// Threads are fetching tasks from the queues. The first part of the constellation search is sieving to generate candidates, which is done by the Presieve and Sieve tasks.
	// Once the candidates were generated, they are tested whether they are indeed base primes of constellations using the Fermat Test.
	while (_running) {
		Task task;
		// Presieve Tasks have priority, except in lane mode for the threads that check first as long as their group has Check Tasks.
		if (!(_laneMode && firstQueue == 1 && _tasks.try_pop_front_of(task, group, 1)) && !_presieveTasks.try_pop_front(task, group))
			task = _tasks.blocking_pop_front(group, firstQueue);
		
		const auto startTime(std::chrono::steady_clock::now());
		if (task.type == Task::Type::Presieve) {
			_doPresieveTask(task);
			_presieveTime += std::chrono::duration_cast<decltype(_presieveTime)>(std::chrono::steady_clock::now() - startTime);
			_tasksDoneInfos.push_back(TaskDoneInfo{Task::Type::Presieve, {task.presieve.start}});
		}
		if (task.type == Task::Type::Sieve) {
			_doSieveTask(task);
			_sieveTime += std::chrono::duration_cast<decltype(_sieveTime)>(std::chrono::steady_clock::now() - startTime);
			// The Sieve's Task Done Info is created in _doSieveTask
		}
		if (task.type == Task::Type::Check) {
			_doCheckTask(task);
			_verifyTime += std::chrono::duration_cast<decltype(_verifyTime)>(std::chrono::steady_clock::now() - startTime);
			_tasksDoneInfos.push_back(TaskDoneInfo{Task::Type::Check, {task.workIndex}});
		}
	}
	// Thread clean up.
	delete[] buffers.staged;
	delete[] buffers.stagedCounts;
	delete[] buffers.stagedFiltered;
	delete[] buffers.cursors;
	delete[] buffers.cursorEnds;
	delete[] buffers.localPositions;
	delete[] buffers.wide;
	largeFree(buffers.local, localBufferSize*sizeof(uint32_t)*_sieveWorkers*_sieveIterations);
	largeFree(buffers.spare, sizeof(uint32_t)*bucketChunkSize);
	buffers = PresieveBuffers();
}

void Instance::invalidateWork() {
	for (auto &work : _works)
		work.current = false;
}

void Instance::_manageTasks() {
	Stella::Job job;
	_currentWorkIndex = 0;
	while (_running) {
		// Pop next Job, wait if there is none.
		if (!_availableJobs.try_pop_front(job)) {
			std::this_thread::sleep_for(2ms);
			continue;
		}
		
		_works[_currentWorkIndex].job = job;
		_works[_currentWorkIndex].sequence = _jobCount++;
		if (job.clearPreviousJobs)
			invalidateWork();
		_works[_currentWorkIndex].current = true;
		_works[_currentWorkIndex].primorialMultipleStart = _works[_currentWorkIndex].job.target + _primorial - (_works[_currentWorkIndex].job.target % _primorial);
		
		// Reset Stats and Sieve State.
		_presieveTime = _presieveTime.zero();
		_sieveTime = _sieveTime.zero();
		_verifyTime = _verifyTime.zero();
		for (auto &sieve : _sieves) {
			for (uint64_t j(0) ; j < _sieveIterations ; j++)
				sieve.additionalFactorsToEliminateCounts[j] = 0;
		}
		if (sieveDump) {
			for (int j(0) ; j < _sieveWorkers ; j++) {
				sieveDumpCounts[j] = 0;
				sieveDumpSums[j] = 0;
			}
		}
		const uint32_t remainingTasks(_tasks.size());
		int32_t nRemainingPresieveTasks(0);
		uint64_t wallTimes[7] = {phaseClock(), 0, 0, 0, 0, 0, 0}; // Debugging (RIEMINER_JOBTIMES): start of the steps of the job
		// The Tasks for the primes < denseLimit are distributed over the placement groups. The other ones go to the group whose threads computed the data of these primes
		// in init (so most likely on its Numa node), which are in the same order as the threads.
		// The Tasks for the primes that go to the buckets are made of about the same amount of work, estimated from the number of primes and of factors to eliminate:
		// the latter is proportional to the sum of the inverses of the primes, so the smallest primes have much more work each than the largest ones.
		const auto createPresieveTasks([&](const uint64_t first, const uint64_t last, const uint64_t nPresieveTasks, const bool followInit) {
			if (first >= last) return;
			std::vector<uint64_t> starts;
			if (followInit) {
				const double costPerPrime(_laneMode ? 2. : 14. + 2.*_sieveWorkers), costPerFactor(3.*static_cast<double>(_pattern.size())*static_cast<double>(_factorMax)*static_cast<double>(_sieveWorkers)),
				             firstLogLog(std::log(std::log(static_cast<double>(_getPrime(first)))));
				const auto cost([&](const uint64_t i) {return costPerPrime*static_cast<double>(i - first) + costPerFactor*(std::log(std::log(static_cast<double>(_getPrime(std::min<uint64_t>(i, _nPrimes - 1ULL))))) - firstLogLog);});
				const double totalCost(cost(last));
				for (uint64_t k(0) ; k < nPresieveTasks ; k++) {
					uint64_t low(starts.empty() ? first : starts.back()), high(last);
					const double wanted(totalCost*static_cast<double>(k)/static_cast<double>(nPresieveTasks));
					while (low < high) { // First index whose cost reaches the wanted one
						const uint64_t middle((low + high)/2ULL);
						if (cost(middle) < wanted) low = middle + 1ULL;
						else high = middle;
					}
					if (low < last && (starts.empty() || low > starts.back())) starts.push_back(low);
				}
			}
			else {
				const uint64_t primesPerPresieveTask((last - first)/nPresieveTasks + 1ULL);
				for (uint64_t start(first) ; start < last ; start += primesPerPresieveTask) starts.push_back(start);
			}
			uint64_t presieveTaskIndex(0);
			for (uint64_t s(0) ; s < starts.size() ; s++) {
				const uint64_t start(starts[s]), end(s + 1 < starts.size() ? starts[s + 1] : last);
				const uint32_t group(_groups < 2 ? 0 : (followInit ? CpuInfo::placementGroupOfWorker(start < _nPrimes32 ? (start - _primorialNumber)*_threads/(_nPrimes32 - _primorialNumber) : (start - _nPrimes32)*_threads/(_nPrimes - _nPrimes32), _threads) : presieveTaskIndex % _groups));
				presieveTaskIndex++;
				_presieveTasks.push_back(Task::PresieveTask(_currentWorkIndex, start, end), group);
				_tasks.push_front(Task{Task::Type::Dummy, _currentWorkIndex, {}}, group); // Ensure a thread wakes up to grab the mod work.
				nRemainingPresieveTasks++;
			}
		});
		// Presieve Tasks for the prime numbers < denseLimit. The sieving cannot be started until they are finished.
		createPresieveTasks(_primorialNumber, _primesIndexThreshold, _threads, false);
		while (nRemainingPresieveTasks > 0) {
			const TaskDoneInfo taskDoneInfo(_tasksDoneInfos.blocking_pop_front());
			if (!_running) return; // Can happen if stopThreads is called while this Thread is stuck in this blocking_pop_front().
			if (taskDoneInfo.type == Task::Type::Presieve) nRemainingPresieveTasks--;
			else if (taskDoneInfo.type == Task::Type::Check) _works[taskDoneInfo.workIndex].nRemainingCheckTasks--;
			else assert(false); // Unexpected Sieve Task done during Presieving. Should never happen but useful for debugging if trying to improve the Job Management.
		}
		assert(_works[_currentWorkIndex].nRemainingCheckTasks == 0);
		wallTimes[1] = phaseClock();
		
		// Sieving for these prime numbers (phase 0 of the Sieve Tasks, see _doSieveTask).
		// Measure how low the number of pending Tasks have been and later adjust the Remaining Tasks Target in function of this.
		uint32_t nRemainingTasksMin(std::min(remainingTasks, _tasks.size()));
		int nRemainingSieves(_sieveWorkers);
		for (std::vector<Sieve>::size_type i(0) ; i < _sieves.size() ; i++)
			_tasks.push_front(Task::SieveTask(_currentWorkIndex, i, 0, 0), _sieves[i].group);
		while (nRemainingSieves > 0) {
			const TaskDoneInfo taskDoneInfo(_tasksDoneInfos.blocking_pop_front());
			if (!_running) return;
			if (taskDoneInfo.type == Task::Type::Sieve) nRemainingSieves--;
			else if (taskDoneInfo.type == Task::Type::Check) _works[taskDoneInfo.workIndex].nRemainingCheckTasks--;
			else assert(false);
			nRemainingTasksMin = std::min(nRemainingTasksMin, _tasks.size());
		}
		
		wallTimes[2] = phaseClock();
		// Presieve Tasks for the other prime numbers, which fill the buckets of the Sieve Iterations.
		createPresieveTasks(std::max(_primorialNumber, _primesIndexThreshold), _nPrimes, _threads*presieveTasksPerThread, true);
		while (nRemainingPresieveTasks > 0) {
			const TaskDoneInfo taskDoneInfo(_tasksDoneInfos.blocking_pop_front());
			if (!_running) return;
			if (taskDoneInfo.type == Task::Type::Presieve) nRemainingPresieveTasks--;
			else if (taskDoneInfo.type == Task::Type::Check) _works[taskDoneInfo.workIndex].nRemainingCheckTasks--;
			else assert(false);
			nRemainingTasksMin = std::min(nRemainingTasksMin, _tasks.size());
		}
		if (sieveDump && _works[_currentWorkIndex].current) {
			std::lock_guard<std::mutex> lock(sieveDumpMutex);
			for (int j(0) ; j < _sieveWorkers ; j++)
				std::cerr << "BUCKETDUMP " << std::hex << mpz_getlimbn(_works[_currentWorkIndex].primorialMultipleStart.get_mpz_t(), 0) << std::dec << " " << j << " " << sieveDumpCounts[j] << " " << std::hex << sieveDumpSums[j] << std::dec << std::endl;
		}
		
		wallTimes[3] = phaseClock();
		// End of the sieving and generation of the Check Tasks (phase 1 of the Sieve Tasks), independently for every Sieve Iteration.
		nRemainingTasksMin = std::min(nRemainingTasksMin, _tasks.size());
		nRemainingSieves = _sieveWorkers*_sieveIterations;
		for (uint64_t sieveIteration(_sieveIterations) ; sieveIteration-- > 0 ; ) {
			for (std::vector<Sieve>::size_type i(0) ; i < _sieves.size() ; i++)
				_tasks.push_front(Task::SieveTask(_currentWorkIndex, i, sieveIteration, 1), _sieves[i].group);
		}
		while (nRemainingSieves > 0) {
			const TaskDoneInfo taskDoneInfo(_tasksDoneInfos.blocking_pop_front());
			if (!_running) return;
			if (taskDoneInfo.type == Task::Type::Sieve) nRemainingSieves--;
			else if (taskDoneInfo.type == Task::Type::Check) _works[taskDoneInfo.workIndex].nRemainingCheckTasks--;
			else assert(false); // Unexpected Presieve Task done during Sieving. Should never happen but useful for debugging if trying to improve the Job Management.
		}
		
		wallTimes[4] = phaseClock();
		const uint32_t checkTasksAfterSieving(_works[_currentWorkIndex].nRemainingCheckTasks);
		// Adjust the Remaining Tasks Target.
		if (_works[_currentWorkIndex].current && !job.clearPreviousJobs) {
			// std::cout << "Min work outstanding during sieving: "s << nRemainingTasksMin << "\n"s;
			if (remainingTasks > _nRemainingCheckTasksTarget - _threads*2) {
				// If we are acheiving our work target, then adjust it towards the amount required to maintain a healthy minimum work queue length.
				if (nRemainingTasksMin == 0) // Need more, but don't know how much, try adding some.
					_nRemainingCheckTasksTarget += std::max<uint32_t>(4*_threads*_sieveWorkers, _laneMode ? _nRemainingCheckTasksTarget/3U : 0U);
				else { // Adjust towards target of min work = 4*threads.
					const uint32_t targetMaxWork((_nRemainingCheckTasksTarget - nRemainingTasksMin) + 8*_threads);
					_nRemainingCheckTasksTarget = (_nRemainingCheckTasksTarget + targetMaxWork)/2;
				}
			}
			else if (nRemainingTasksMin > 4u*_threads) { // Didn't make the target, but also didn't run out of work. Can still adjust target.
				const uint32_t targetMaxWork((remainingTasks - nRemainingTasksMin) + 10*_threads);
				_nRemainingCheckTasksTarget = (_nRemainingCheckTasksTarget + targetMaxWork)/2;
			}
			// Else not enough Check Tasks are produced and the CPU is possibly going to be underused. User can alleviate this by increasing the SieveWorkers, but no adjustment of the Target here would help. The Job management needs to be improved as a whole to fix the underlying issue for good.
			_nRemainingCheckTasksTarget = std::min(_nRemainingCheckTasksTarget, _tasksDoneInfos.size() - 9*_threads);
			// std::cout << "Work target before starting next block now: "s << _nRemainingCheckTasksTarget << "\n"s;
		}
		
		// Remove surplus Check Tasks in accordance with the Target.
		while (_works[_currentWorkIndex].nRemainingCheckTasks > _nRemainingCheckTasksTarget) {
			const TaskDoneInfo taskDoneInfo(_tasksDoneInfos.blocking_pop_front());
			if (!_running) return;
			if (taskDoneInfo.type == Task::Type::Check) _works[taskDoneInfo.workIndex].nRemainingCheckTasks--;
			else assert(false); // Only Check Tasks are expected here. Should never happen but useful for debugging if trying to improve the Job Management.
		}
		
		wallTimes[5] = phaseClock();
		// Before starting next Job, ensure that any Check Tasks left of its work slot are finished.
		_currentWorkIndex = (_currentWorkIndex + 1) % nWorks;
		while (_works[_currentWorkIndex].nRemainingCheckTasks > 0) {
			const TaskDoneInfo taskDoneInfo(_tasksDoneInfos.blocking_pop_front());
			if (!_running) return;
			if (taskDoneInfo.type == Task::Type::Check) _works[taskDoneInfo.workIndex].nRemainingCheckTasks--;
			else assert(false); // Only Check Tasks are expected here. Should never happen but useful for debugging if trying to improve the Job Management.
		}
		// std::cout << "Job Timing: "s << _presieveTime.count() << "/"s << _sieveTime.count() << "/"s << _verifyTime.count() << ", tasks: "s << _works[0].nRemainingCheckTasks << ", "s << _works[1].nRemainingCheckTasks << "\n"s;
		wallTimes[6] = phaseClock();
		if (jobTimes)
			std::cerr << "JOBWALL ms presieve1 " << (wallTimes[1] - wallTimes[0])/1000000 << " sieve0 " << (wallTimes[2] - wallTimes[1])/1000000 << " presieve2 " << (wallTimes[3] - wallTimes[2])/1000000
			          << " sieve1 " << (wallTimes[4] - wallTimes[3])/1000000 << " surplus " << (wallTimes[5] - wallTimes[4])/1000000 << " slot " << (wallTimes[6] - wallTimes[5])/1000000
			          << " tasks at start/min/after sieving " << remainingTasks << " " << nRemainingTasksMin << " " << checkTasksAfterSieving << std::endl;
		if (jobTimes)
			std::cerr << "JOBTIMES presieve/sieve/verify ms " << _presieveTime.count()/1000 << " " << _sieveTime.count()/1000 << " " << _verifyTime.count()/1000
			          << " first/other(with flush)/flush/dense/buckets ms " << phaseTimes[PhaseFirstFactors].exchange(0)/1000000 << " " << phaseTimes[PhaseOtherFactors].exchange(0)/1000000 << " " << phaseTimes[PhaseFlush].exchange(0)/1000000
			          << " " << phaseTimes[PhaseDenseSieve].exchange(0)/1000000 << " " << phaseTimes[PhaseBuckets].exchange(0)/1000000 << " target " << _nRemainingCheckTasksTarget
			          << " lanefilter/flushfilter(in flush) " << phaseTimes[PhaseLaneFilter].exchange(0)/1000000 << " " << phaseTimes[PhaseFlushFilter].exchange(0)/1000000 << std::endl;
		if (_bucketOverflow.exchange(false))
			std::cerr << "Warning: the buckets of the Sieve Iterations were too small, some factors were not eliminated" << std::endl;
	}
}

bool Instance::hasAcceptedPatterns(const std::vector<std::vector<uint64_t>> &acceptedPatterns) const {
	for (const auto &acceptedPattern : acceptedPatterns) {
		bool compatible(true);
		for (uint16_t i(0) ; i < acceptedPattern.size() ; i++) {
			if (i >= _pattern.size() ? true : acceptedPattern[i] != _pattern[i]) {
				compatible = false;
				break;
			}
		}
		if (compatible)
			return true;
	}
	return false;
}

std::string doubleToString(const double d, const uint16_t precision) {
	std::ostringstream oss;
	if (precision == 0)
		oss << d;
	else
		oss << FIXED(precision) << d;
	return oss.str();
}

std::string formattedCounts(const std::vector<uint64_t> &counts, const uint64_t m) {
	std::ostringstream oss;
	oss << "(";
	for (uint64_t i(m) ; i < counts.size() ; i++) {
		oss << counts[i];
		if (i != counts.size() - 1) oss << " ";
	}
	oss << ")";
	return oss.str();
}

std::string formattedTime(const double &time) {
	std::ostringstream oss;
	const uint32_t timeInt(time*1000.);
	oss << "[" << timeInt/86400000 << ":" << leading0s(2) << (timeInt/3600000) % 24 << ":" << leading0s(2) << (timeInt/60000) % 60 << ":" << leading0s(2) << (timeInt/1000) % 60 << "." << (timeInt/100) % 10 << "]";
	return oss.str();
}
std::string formattedClockTimeNow() {
	const auto now(std::chrono::system_clock::now());
	const auto seconds(std::chrono::time_point_cast<std::chrono::seconds>(now));
	const auto milliseconds(std::chrono::duration_cast<std::chrono::milliseconds>(now - seconds));
	const std::time_t timeT(std::chrono::system_clock::to_time_t(now));
	const std::tm *timeTm(std::gmtime(&timeT));
	std::ostringstream oss;
	oss << "[" << std::put_time(timeTm, "%b %d %H:%M:%S") << "." << static_cast<uint32_t>(std::floor(milliseconds.count()))/100 << "]";
	return oss.str();
}
std::string formattedDuration(const double &duration) {
	std::ostringstream oss;
	if (duration < 0.001) oss << std::round(1000000.*duration) << " us";
	else if (duration < 1.) oss << std::round(1000.*duration) << " ms";
	else if (duration < 60.) oss << FIXED(2 + (duration < 10.)) << duration << " s";
	else if (duration < 3600.) oss << FIXED(2 + (duration/60. < 10.)) << duration/60. << " min";
	else if (duration < 86400.) oss << FIXED(2 + (duration/3600. < 10.)) << duration/3600. << " h";
	else if (duration < 31556952.) oss << FIXED(3) << duration/86400. << " d";
	else oss << FIXED(3) << duration/31556952. << " y";
	return oss.str();
}

}
