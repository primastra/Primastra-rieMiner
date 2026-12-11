// Independent check of a deeper sieve: A = candidates surviving the reference sieve (primes up to about lo), B = candidates surviving the deeper one (primes up to about hi),
// for the same job. With M = the set of candidates n = base + primorial*f for which n + o is divisible by a prime in (lo, hi] for some offset o of the pattern (computed here
// with GMP and plain 128 bit arithmetic), B must be exactly A \ M. Usage: deepcheck <dump A> <dump B> <lo> <hi> ; build with g++ -O2 -fopenmp deepcheck.cpp -lgmp
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <map>
#include <string>
#include <vector>
#include <algorithm>
#include <gmp.h>
#include <omp.h>
struct Dump {std::map<unsigned, std::string> bases; std::string primorial; std::vector<std::pair<unsigned, uint64_t>> candidates;};
static std::map<std::string, Dump> readDump(const char *path) {
	std::map<std::string, Dump> jobs;
	FILE *file(fopen(path, "r"));
	if (!file) {perror(path); exit(2);}
	static char line[8192], key[64], base[4096], primorial[4096];
	unsigned id; unsigned long long f;
	while (fgets(line, sizeof(line), file)) {
		if (line[0] == 'B' && sscanf(line, "B %63s %u %4095s %4095s", key, &id, base, primorial) == 4) {jobs[key].bases[id] = base; jobs[key].primorial = primorial;}
		else if (line[0] == 'C' && sscanf(line, "C %63s %u %llu", key, &id, &f) == 3) jobs[key].candidates.push_back({id, f});
	}
	fclose(file);
	return jobs;
}
int main(int argc, char **argv) {
	if (argc < 5) return 2;
	auto jobsA(readDump(argv[1])), jobsB(readDump(argv[2]));
	const uint64_t lo(strtoull(argv[3], nullptr, 10)), hi(strtoull(argv[4], nullptr, 10));
	const uint64_t pattern[7] = {0, 2, 6, 8, 12, 18, 20};
	std::string key;
	for (const auto &job : jobsA) if (jobsB.count(job.first) && (argc < 7 || job.first == argv[6])) {key = job.first; break;}
	if (key.empty()) {printf("no common job\n"); return 2;}
	Dump &a(jobsA[key]), &b(jobsB[key]);
	if (a.primorial != b.primorial) {printf("different primorials\n"); return 2;}
	mpz_t primorial, base, x, q; mpz_inits(primorial, base, x, q, nullptr);
	mpz_set_str(primorial, a.primorial.c_str(), 10);
	// Everything is expressed as F = (n - base)/primorial with the base of the Sieve 0 of A; the positions must be whole numbers
	mpz_set_str(base, a.bases.at(0).c_str(), 10);
	const auto positions([&](Dump &dump, const char *name) {
		std::vector<uint64_t> out;
		std::map<unsigned, uint64_t> shifts; uint64_t top(0);
		for (const auto &entry : dump.bases) {
			mpz_set_str(x, entry.second.c_str(), 10);
			mpz_sub(x, x, base);
			if (mpz_sgn(x) < 0 || !mpz_divisible_p(x, primorial)) {printf("%s: Sieve %u is not aligned with the reference\n", name, entry.first); exit(2);}
			mpz_divexact(q, x, primorial);
			shifts[entry.first] = mpz_get_ui(q);
		}
		for (const auto &c : dump.candidates) {out.push_back(shifts.at(c.first) + c.second); top = std::max(top, out.back());}
		std::sort(out.begin(), out.end());
		for (size_t i(1) ; i < out.size() ; i++) if (out[i] == out[i - 1]) {printf("%s: duplicate\n", name); exit(2);}
		printf("%s: job %s, %zu Sieves, %zu candidates, largest position %llu\n", name, key.c_str(), dump.bases.size(), out.size(), (unsigned long long) top);
		return out;
	});
	std::vector<uint64_t> pa(positions(a, "A")), pb(positions(b, "B"));
	const uint64_t range(std::min(pa.back(), pb.back()) + 1); // Both dumps may have been cut at different places: only the common, complete part is compared
	uint64_t limitA(0), limitB(0);
	{ // complete part: up to the smallest of the ends of the two dumps, rounded down to what both declare
		limitA = argc > 5 ? strtoull(argv[5], nullptr, 10) : range;
		limitB = limitA;
	}
	const uint64_t T(limitA);
	pa.erase(std::lower_bound(pa.begin(), pa.end(), T), pa.end());
	pb.erase(std::lower_bound(pb.begin(), pb.end(), limitB), pb.end());
	printf("compared positions: [0, %llu): %zu candidates in A, %zu in B\n", (unsigned long long) T, pa.size(), pb.size());
	std::vector<uint8_t> inA((T + 7)/8, 0), marked((T + 7)/8, 0);
	for (uint64_t f : pa) inA[f >> 3] |= 1 << (f & 7);
	// Primes in (lo, hi] by segments; for each, the positions F < T with base + o + primorial*F = 0 mod p
	const uint64_t root(static_cast<uint64_t>(std::sqrt(static_cast<double>(hi))) + 2);
	std::vector<uint32_t> small;
	{std::vector<uint8_t> composite(root + 1, 0);
	for (uint64_t i(2) ; i <= root ; i++) {if (!composite[i]) {small.push_back(i); for (uint64_t j(i*i) ; j <= root ; j += i) composite[j] = 1;}}}
	const uint64_t segment(1ULL << 24), first(lo + 1), nSegments((hi - first)/segment + 1);
	uint64_t nPrimes(0), nMarks(0), pMin(~0ULL), pMax(0);
	#pragma omp parallel reduction(+:nPrimes, nMarks) reduction(min:pMin) reduction(max:pMax)
	{
		mpz_t tb, tp, tm, ti; mpz_inits(tb, tp, tm, ti, nullptr);
		std::vector<uint8_t> composite(segment);
		#pragma omp for schedule(dynamic, 4)
		for (uint64_t s = 0 ; s < nSegments ; s++) {
			const uint64_t start(first + s*segment), end(std::min(hi + 1, start + segment));
			std::fill(composite.begin(), composite.end(), 0);
			for (uint32_t sp : small) {
				if (static_cast<uint64_t>(sp)*sp >= end) break;
				for (uint64_t j(std::max<uint64_t>(static_cast<uint64_t>(sp)*sp, ((start + sp - 1)/sp)*sp)) ; j < end ; j += sp) composite[j - start] = 1;
			}
			for (uint64_t p(start) ; p < end ; p++) {
				if (composite[p - start]) continue;
				nPrimes++; pMin = std::min(pMin, p); pMax = std::max(pMax, p);
				const uint64_t baseMod(mpz_fdiv_ui(base, p)), primorialMod(mpz_fdiv_ui(primorial, p));
				mpz_set_ui(tp, p); mpz_set_ui(tm, primorialMod);
				if (!mpz_invert(ti, tm, tp)) {printf("no inverse for %llu\n", (unsigned long long) p); exit(2);}
				const uint64_t inverse(mpz_get_ui(ti));
				for (const uint64_t o : pattern) {
					const uint64_t residue((baseMod + o) % p);
					uint64_t F(static_cast<uint64_t>((static_cast<unsigned __int128>(residue == 0 ? 0 : p - residue)*inverse) % p));
					for ( ; F < T ; F += p) {
						if (inA[F >> 3] & (1 << (F & 7))) {
							#pragma omp atomic
							marked[F >> 3] |= 1 << (F & 7);
							nMarks++;
						}
					}
				}
			}
		}
		mpz_clears(tb, tp, tm, ti, nullptr);
	}
	printf("%llu primes from %llu to %llu, %llu factors found among the candidates of A\n", (unsigned long long) nPrimes, (unsigned long long) pMin, (unsigned long long) pMax, (unsigned long long) nMarks);
	// B must be A without the marked ones
	std::vector<uint8_t> inB((T + 7)/8, 0);
	uint64_t notInA(0), wronglyRemoved(0), wronglyKept(0), removed(0), kept(0);
	for (uint64_t f : pb) {inB[f >> 3] |= 1 << (f & 7); if (!(inA[f >> 3] & (1 << (f & 7)))) notInA++;}
	for (uint64_t f : pa) {
		const bool m(marked[f >> 3] & (1 << (f & 7))), inb(inB[f >> 3] & (1 << (f & 7)));
		if (m && inb) {wronglyKept++; if (wronglyKept < 64) printf("kept although it has a factor: position %llu\n", (unsigned long long) f);}
		if (!m && !inb) {wronglyRemoved++; if (wronglyRemoved < 5) printf("removed without a factor: position %llu\n", (unsigned long long) f);}
		if (m) removed++; else kept++;
	}
	printf("A: %zu candidates = %llu with a factor in the added range + %llu without; B: %zu candidates\n", pa.size(), (unsigned long long) removed, (unsigned long long) kept, pb.size());
	printf("candidates of B that are not in A: %llu ; removed without such a factor: %llu ; kept despite such a factor: %llu\n", (unsigned long long) notInA, (unsigned long long) wronglyRemoved, (unsigned long long) wronglyKept);
	const bool ok(notInA == 0 && wronglyRemoved == 0 && wronglyKept == 0);
	printf(ok ? "PASS\n" : "FAIL\n");
	return ok ? 0 : 1;
}
