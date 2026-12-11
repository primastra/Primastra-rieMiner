// (c) 2026 rieMiner contributors
// Run time detection of the processor (instruction sets, with the state that the operating system actually enabled), of its topology (cores, hybrid
// performance/efficiency cores, SMT, caches, processor groups, Numa nodes) and of the limits applied to the process (affinity mask, Cgroup Cpu quota
// and memory limit), so that the miner can configure itself on any x86-64 machine. The topology comes from the operating system only.
// This file must be built for the baseline architecture (no -mavx...), as it runs before anything is known about the processor.

#ifndef HEADER_CpuInfo_hpp
#define HEADER_CpuInfo_hpp

#include <cstdint>
#include <string>
#include <vector>

namespace CpuInfo {
// The instruction set flags are the effective ones: supported by the processor, state enabled by the operating system (XCR0), and not masked by RIEMINER_CPUMASK.
struct Features {
	std::string vendor{"Unknown"}, brand{"Unknown"};
	uint32_t family{0}, model{0}, stepping{0};
	bool x86{false}, osxsave{false}, osYmm{false}, osZmm{false}, hypervisor{false}, hybrid{false};
	bool avx{false}, avx2{false}, fma{false}, bmi2{false}, adx{false}, avx512f{false}, avx512cd{false}, avx512dq{false}, avx512bw{false}, avx512vl{false}, avx512ifma{false};
	bool cpuAvx{false}, cpuAvx2{false}, cpuAvx512f{false}; // As reported by CPUID alone, to tell when the operating system (or a mask) is what disables them.
	std::string masked; // Features removed with RIEMINER_CPUMASK, if any.
	std::string hypervisorVendor; // Leaf 0x40000000, for example "Microsoft Hv", "KVMKVMKVM", "VMwareVMware". A hypervisor does not imply a virtual machine (Windows with Hyper-V/VBS).
};

struct CacheSizes {uint32_t l1dKiB{0}, l2KiB{0}, l3KiB{0};}; // 0 = unknown

struct Topology {
	uint32_t logicalTotal{0}, // Logical processors of the machine
	         usable{0},       // Logical processors that the process is allowed to use (affinity mask, processor groups)
	         physicalCores{0}, pCores{0}, eCores{0}, // pCores and eCores are both 0 if the processor is not hybrid (or if this is unknown)
	         packages{0}, groups{1}, numaNodes{0};
	bool smt{false}, pCoresSmt{false}, eCoresSmt{false};
	bool affinityRestricted{false};
	double cpuQuota{0.}; // Cgroup Cpu quota in processors, 0 = none
	uint64_t ramBytes{0}, ramLimitBytes{0}; // Limit: Cgroup memory limit, 0 = none
	CacheSizes caches,      // Of the performance cores for hybrid processors
	           cachesECores; // Only for hybrid processors
	std::vector<uint16_t> groupSizes; // Active logical processors per Windows processor group
	bool spreadOverGroups{false}; // Windows with several processor groups and no restriction: the worker threads are distributed over the groups
	std::string usableSource; // Where 'usable' comes from
	// Windows with several processor groups. Before Windows 11/Server 2022, a process starts in one group and it cannot be known whether this was asked by its launcher
	// (start /node, start /affinity with all the bits of a group) or is just the default. The miner then uses every group, unless Affinity = Off, which keeps it in its group.
	uint32_t usableOwnGroup{0}; // Logical processors of the group of the process when the case above applies, 0 otherwise
	bool osSpreadsThreads{false}; // Windows 11/Server 2022 or later: the threads of a process use every group by default, a process in a single group was restricted on purpose
	bool topologyQueryFailed{false}; // The operating system did not describe the processors, only their number per group is known
	std::string note; // Remark for the report, if any
	// Linux: usable logical processors grouped by shared L3 cache (or by NUMA node if the caches are unknown), ordered by NUMA node. Empty if unknown.
	// Inside a group, the first logical processor of every core comes first, then the second ones...
	std::vector<std::vector<uint32_t>> cacheGroups;
	std::vector<uint32_t> cacheGroupNodes; // NUMA node of each group above
	bool usableSmtPairs{false}; // Linux: every core with usable logical processors has exactly two of them
};

const Features& features();
const Topology& topology();
std::string report(); // Multi line description of the above for the start up log
uint64_t effectiveRam(); // Physical memory, or the Cgroup limit if smaller. 0 if unknown.
uint32_t defaultThreads(); // effectiveThreads(usable, cpuQuota), where usable is usableOwnGroup if it applies and the thread placement is disabled
std::string defaultThreadsSource(); // "auto", or what limited the count (affinity, cgroup, primary processor group)

// Thread placement. Does something only on Windows machines with several processor groups (more than 64 logical processors), where a thread
// must explicitly be given a group to run outside of the group of its process (always before Windows 11/Server 2022, and when it was inherited).
void setThreadPlacement(const bool enabled); // Affinity = Auto (default)/Off
bool threadPlacementEnabled();
void applyThreadPlacement(const uint32_t workerIndex, const uint32_t workerCount);
// Placement groups: sets of logical processors sharing a L3 cache (Linux, when the usable processors span several of them). The worker threads are bound to
// their group (not to a single processor) by applyThreadPlacement, and the miner keeps the data of a sieve in the group that processes it. 1 if the threads are not bound.
uint32_t placementGroups();
uint32_t placementGroupOfWorker(const uint32_t workerIndex, const uint32_t workerCount); // The same distribution as applyThreadPlacement
// Linux, when every usable core has two usable logical processors (SMT), the processor is not hybrid and there is one worker per logical processor: each worker is bound
// to one logical processor of its group instead of the whole group, the first workers of a group taking one logical processor of each core before the second ones are used,
// which lets the miner choose what the two threads of a core do (see Stella::Instance::_doTasks). RIEMINER_PINCPU=0 disables this, RIEMINER_PINCPU=1 forces it whatever
// the cores and the worker count (for benchmarking). The rank of a worker is its index among the workers of its group.
bool threadsBoundToProcessors(const uint32_t workerCount);
uint32_t placementRankOfWorker(const uint32_t workerIndex, const uint32_t workerCount);
void bindThreadToPlacementGroup(const uint32_t group); // For helper threads that must run where a group runs (first touch of its memory). Does nothing if there is 1 group.
std::string threadPlacementDescription(); // "Auto (not bound)", "Auto (threads distributed over N processor groups)", "Auto (N L3 cache groups)", "Off" or "Off (threads kept in the processor group of the process)"

// Pure functions (independent of the operating system, tested by tests/cputest.cpp).
std::vector<uint32_t> parseCpuListIds(const std::string&); // "0-3,8" -> {0, 1, 2, 3, 8}
uint32_t parseCpuList(const std::string&);                  // "0-3,8" -> 5
double parseCgroupV2CpuMax(const std::string&);             // "max 100000" -> 0 (no limit), "150000 100000" -> 1.5
double parseCgroupV1Quota(const int64_t quota, const int64_t period); // -1, x -> 0 (no limit)
uint64_t parseMemLimit(const std::string&);                 // "max" or absurdly large values -> 0 (no limit)
uint32_t parseCacheSizeKiB(const std::string&);             // "48K" -> 48, "2M" -> 2048
uint32_t effectiveThreads(const uint32_t usable, const double quota); // min(usable, ceil(quota)), at least 1, at most 65535
// Which logical processors a process may use on a Windows machine with several processor groups. processGroups: from GetProcessGroupAffinity (empty if unknown),
// processMaskCount: number of bits of the process affinity mask (0 if unknown or if the process spans several groups), osSpreadsThreads: see Topology.
struct GroupPolicy {uint32_t usable{0}, usableOwnGroup{0}; bool restricted{false}, spread{false}; std::string source, note;};
GroupPolicy processorGroupPolicy(const std::vector<uint16_t> &groupSizes, const std::vector<uint16_t> &processGroups, const uint32_t processMaskCount, const bool osSpreadsThreads);
uint32_t groupForWorker(const uint32_t workerIndex, const uint32_t workerCount, const std::vector<uint16_t> &groupSizes); // Fills the groups proportionally to their sizes
// Reads the Cgroup limits of a process given the Cgroup file system root ("/sys/fs/cgroup") and the content of its /proc/self/cgroup. Unreadable files mean no limit.
struct CgroupLimits {double cpuQuota{0.}; uint64_t memoryLimit{0};};
CgroupLimits readCgroupLimits(const std::string &cgroupRoot, const std::string &procSelfCgroup);
}

#endif
