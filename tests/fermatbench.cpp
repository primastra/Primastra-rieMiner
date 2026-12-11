// (c) 2026 rieMiner contributors
// Throughput of the batched Fermat Tests (fermat52, fermat28avx512, fermat28) and of GMP, after a check of the results against GMP.
// Build from the source directory (the three objects come from make):
//   g++ -std=c++17 -O3 -no-pie -I . -o fermatbench tests/fermatbench.cpp fermat52.o fermat28.o fermat28avx512.o -pthread -lgmpxx -lgmp
// Usage: ./fermatbench <bits> <seconds> <threads> [kind: 52|512|28|gmp] [generic]
// Each thread tests its own random odd numbers. "generic" disables the optimized code of the tests (see fermat52.hpp and fermat28.hpp). Use taskset to choose the processors.
#include <gmp.h>
#include <gmpxx.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
#include <string>
#include <x86intrin.h>
#include "fermat52.hpp"
#include "fermat28.hpp"
static double now() {return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
int main(int argc, char** argv) {
	const int bits(argc > 1 ? atoi(argv[1]) : 1152); const double secs(argc > 2 ? atof(argv[2]) : 10.); const int threads(argc > 3 ? atoi(argv[3]) : 1);
	const std::string kind(argc > 4 ? argv[4] : "52");
	const int nWords((bits + 31)/32), list(512);
	if (argc > 5 && std::string(argv[5]) == "generic") {fermatTest52UseUnrolledCode(false); fermatTest28UseFusedCode(false); fermatTest28Avx512UseFusedCode(false);}
	// frequency calibration: dependent chain of 1-cycle adds
	{
		const double t0(now()); const uint64_t c0(__rdtsc()); uint64_t a(1);
		for (uint64_t i(0) ; i < 400000000ULL ; i++) {a = (a << 1) | (a >> 63) ; __asm__ volatile("" : "+r"(a));}
		const double t1(now()); const uint64_t c1(__rdtsc());
		printf("tsc %.1f MHz, core clock (1-cycle rol chain) ~%.1f MHz\n", (c1 - c0)/(t1 - t0)/1e6, 400./(t1 - t0));
	}
	// correctness
	{
		gmp_randclass rng(gmp_randinit_default); rng.seed(12345);
		std::vector<uint32_t> M(list*nWords, 0), res(list, 0); std::vector<mpz_class> ns(list);
		for (int i(0) ; i < list ; i++) {
			mpz_class n(rng.get_z_bits(bits - 1)); mpz_setbit(n.get_mpz_t(), bits - 1); mpz_setbit(n.get_mpz_t(), 0);
			if (i % 4 == 0) mpz_nextprime(n.get_mpz_t(), n.get_mpz_t());
			ns[i] = n; memcpy(&M[i*nWords], n.get_mpz_t()->_mp_d, 4*nWords);
		}
		bool ok(kind == "52" ? fermatTest52(nWords, list, M.data(), res.data()) : kind == "512" ? fermatTest28Avx512(nWords, list, M.data(), res.data()) : kind == "28" ? fermatTest28(nWords, list, M.data(), res.data()) : true);
		int bad(0), primes(0);
		if (kind != "gmp") for (int i(0) ; i < list ; i++) {
			mpz_class r, e(ns[i] - 1), two(2); mpz_powm(r.get_mpz_t(), two.get_mpz_t(), e.get_mpz_t(), ns[i].get_mpz_t());
			if ((r == 1) != (res[i] != 0)) bad++;
			primes += res[i];
		}
		printf("correctness: ok=%d mismatches=%d passes=%d/%d\n", ok, bad, primes, list);
	}
	std::atomic<uint64_t> total(0); std::atomic<uint64_t> cyc(0);
	std::vector<std::thread> ts;
	const double start(now());
	for (int t(0) ; t < threads ; t++) ts.emplace_back([&, t]() {
		gmp_randclass rng(gmp_randinit_default); rng.seed(1000 + t);
		std::vector<uint32_t> M(list*nWords, 0), res(list, 0); std::vector<mpz_class> ns(list);
		for (int i(0) ; i < list ; i++) {
			mpz_class n(rng.get_z_bits(bits - 1)); mpz_setbit(n.get_mpz_t(), bits - 1); mpz_setbit(n.get_mpz_t(), 0);
			ns[i] = n; memcpy(&M[i*nWords], n.get_mpz_t()->_mp_d, 4*nWords);
		}
		uint64_t done(0), c(0);
		mpz_class r, e, two(2);
		while (now() - start < secs) {
			const uint64_t c0(__rdtsc());
			if (kind == "52") fermatTest52(nWords, list, M.data(), res.data());
			else if (kind == "512") fermatTest28Avx512(nWords, list, M.data(), res.data());
			else if (kind == "28") fermatTest28(nWords, list, M.data(), res.data());
			else for (int i(0) ; i < list ; i++) {e = ns[i] - 1; mpz_powm(r.get_mpz_t(), two.get_mpz_t(), e.get_mpz_t(), ns[i].get_mpz_t());}
			c += __rdtsc() - c0;
			done += list;
		}
		total += done; cyc += c;
	});
	for (auto &t : ts) t.join();
	const double el(now() - start);
	printf("kind %s bits %d threads %d: %.0f tests/s total, %.0f tests/s per thread, %.0f tsc cycles/test, %.1f us/test\n", kind.c_str(), bits, threads, total/el, total/el/threads, double(cyc)/total, 1e6*el*threads/total);
	return 0;
}
