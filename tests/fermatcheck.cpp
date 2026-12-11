// (c) 2026 rieMiner contributors
// Cross-check of the batched Fermat Tests (fermat52, fermat28avx512, fermat28) against GMP (mpz_powm with base 2).
// Build from the source directory (the three objects come from make):
//   g++ -std=c++17 -O2 -no-pie -I . -o fermatcheck tests/fermatcheck.cpp fermat52.o fermat28.o fermat28avx512.o -pthread -lgmpxx -lgmp
// Usage: ./fermatcheck <kind: 52|512|28> <optimized code: 0|1> <bitsFrom> <bitsTo> <step> <numbers per size> <threads> [seed]
// For every size, the list holds random odd numbers, primes (one in eight), even numbers and numbers smaller than the other ones of their batch,
// and the numbers are given with more words than needed for one size in three. The exit code is 0 if every result matches.
#include <gmp.h>
#include <gmpxx.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include "fermat52.hpp"
#include "fermat28.hpp"

int main(int argc, char** argv) {
	if (argc < 8) {printf("usage: fermatcheck kind optimized bitsFrom bitsTo step count threads [seed]\n"); return 2;}
	const std::string kind(argv[1]);
	const bool optimized(atoi(argv[2]) != 0);
	const int bitsFrom(atoi(argv[3])), bitsTo(atoi(argv[4])), step(atoi(argv[5])), count(atoi(argv[6])), threads(atoi(argv[7]));
	const unsigned long seed(argc > 8 ? strtoul(argv[8], nullptr, 10) : 1);
	fermatTest52UseUnrolledCode(optimized);
	fermatTest28UseFusedCode(optimized);
	fermatTest28Avx512UseFusedCode(optimized);
	const int lanes(kind == "28" ? fermatTest28BatchSize : 8);
	std::atomic<int> nextBits(bitsFrom);
	std::atomic<uint64_t> tested(0), passes(0), primesIn(0), mismatches(0), failures(0);
	std::mutex printMutex;
	std::vector<std::thread> workers;
	for (int w(0) ; w < threads ; w++) workers.emplace_back([&]() {
		for (;;) {
			const int bits(nextBits.fetch_add(step));
			if (bits > bitsTo) return;
			gmp_randclass rng(gmp_randinit_default);
			rng.seed(seed*1000003UL + bits);
			const int list((count + lanes - 1)/lanes*lanes);
			const int nWords((bits + 31)/32 + (bits % 3 == 0 ? 3 : 0));
			if (nWords > 64) continue;
			std::vector<uint32_t> M(static_cast<size_t>(list)*nWords, 0), results(list, 7);
			std::vector<mpz_class> ns(list);
			uint64_t primes(0);
			for (int i(0) ; i < list ; i++) {
				int b(bits);
				if (i % 16 == 5) b = bits - 1 - (i % 60); // Other size in the batch
				if (b < 8) b = 8;
				mpz_class n(rng.get_z_bits(b - 1));
				mpz_setbit(n.get_mpz_t(), b - 1);
				mpz_setbit(n.get_mpz_t(), 0);
				if (i % 8 == 0) {
					mpz_nextprime(n.get_mpz_t(), n.get_mpz_t());
					if (static_cast<int>(mpz_sizeinbase(n.get_mpz_t(), 2)) > bits) mpz_prevprime(n.get_mpz_t(), n.get_mpz_t());
					primes++;
				}
				if (i % 32 == 3) mpz_clrbit(n.get_mpz_t(), 0); // Even
				ns[i] = n;
				memcpy(&M[static_cast<size_t>(i)*nWords], n.get_mpz_t()->_mp_d, sizeof(mp_limb_t)*mpz_size(n.get_mpz_t()));
			}
			bool ok(false);
			if (kind == "52") ok = fermatTest52(nWords, list, M.data(), results.data());
			else if (kind == "512") ok = fermatTest28Avx512(nWords, list, M.data(), results.data());
			else if (kind == "28") ok = fermatTest28(nWords, list, M.data(), results.data());
			uint64_t bad(0), pass(0);
			mpz_class r, e;
			const mpz_class two(2);
			for (int i(0) ; i < list ; i++) {
				e = ns[i] - 1;
				mpz_powm(r.get_mpz_t(), two.get_mpz_t(), e.get_mpz_t(), ns[i].get_mpz_t());
				const bool expected(r == 1);
				if (results[i] > 1 || expected != (results[i] == 1)) bad++;
				if (expected) pass++;
			}
			tested += list; passes += pass; primesIn += primes; mismatches += bad;
			if (!ok) failures++;
			if (bad != 0 || !ok) {
				std::lock_guard<std::mutex> lock(printMutex);
				printf("FAIL bits %d nWords %d: ok %d, %llu mismatches\n", bits, nWords, ok ? 1 : 0, static_cast<unsigned long long>(bad));
			}
		}
	});
	for (auto &worker : workers) worker.join();
	printf("kind %s, optimized code %d, bits %d-%d step %d: %llu numbers, %llu primes generated, %llu passes (GMP), %llu mismatches, %llu refused calls\n", kind.c_str(), optimized ? 1 : 0, bitsFrom, bitsTo, step,
		static_cast<unsigned long long>(tested.load()), static_cast<unsigned long long>(primesIn.load()), static_cast<unsigned long long>(passes.load()), static_cast<unsigned long long>(mismatches.load()), static_cast<unsigned long long>(failures.load()));
	return (mismatches != 0 || failures != 0) ? 1 : 0;
}
