// (c) 2026 primastra - developer fee of Primastra-rieMiner, released under the GPLv3 like the rest of rieMiner

#ifndef HEADER_DevFee_hpp
#define HEADER_DevFee_hpp

#include <cstdint>

// Primastra-rieMiner mines for the developer 5% of the time: 5 minutes after every 95 minutes of mining for the user.
// Pool mode: during these 5 minutes, the miner works on riepool.org for the developer address, then goes back to the user's pool.
// Solo mode: during these 5 minutes, the blocks found pay the developer address instead of the user's payout address.
// Benchmark and Search modes have no fee.
namespace DevFee {
	constexpr const char* address("ric1ppqsvv0kzxtwwqnm3ael3u3um3d72gz2q6ze47earzr3m8lfhun7svruyqe");
	constexpr const char* poolHost("eu.riepool.org");
	constexpr uint16_t poolPort(10443U);
	constexpr double percent(5.);
	constexpr double userSeconds(5700.), feeSeconds(300.); // 95 min for the user, then 5 min for the fee
	constexpr uint32_t firstPoolJobId(0x80000000U); // Job Ids of the fee pool connection, kept apart from the ones of the user's pool
	constexpr double poolGraceSeconds(30.); // The fee pool connection stays open a bit after the fee period to submit the last shares
}

#endif
