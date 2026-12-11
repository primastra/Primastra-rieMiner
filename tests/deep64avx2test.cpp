// Randomised check of the arithmetic used by the AVX2 presieve for the primes handled in 64 bit lanes (Stella.cpp: u52ToDouble4, doubleToU52x4, constMod4, mulMod4,
// limbsMod4, addMod4, subMod4, compressStore4, the computation of the first factor in _presieveBuckets64Avx2 and the extended Euclidean algorithm of
// _modularInverses64Avx2) against GMP and 128 bit integers. The functions below are copies of the ones in Stella.cpp and must be kept identical.
// Build: g++ -O2 -mavx2 -mfma -mpopcnt tests/deep64avx2test.cpp -o deep64avx2test -lgmp ; run: ./deep64avx2test [millions of rounds]
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <gmp.h>
#include <immintrin.h>

static inline __m256d reduceOnce4(__m256d r, const __m256d p) {
	r = _mm256_add_pd(r, _mm256_and_pd(_mm256_cmp_pd(r, _mm256_setzero_pd(), _CMP_LT_OQ), p));
	return _mm256_sub_pd(r, _mm256_and_pd(_mm256_cmp_pd(r, p, _CMP_GE_OQ), p));
}
static inline __m256d u52ToDouble4(const __m256i x) {
	const __m256i magic(_mm256_set1_epi64x(0x4330000000000000LL));
	return _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(x, magic)), _mm256_castsi256_pd(magic));
}
static inline __m256i doubleToU52x4(const __m256d x) {
	const __m256i magic(_mm256_set1_epi64x(0x4330000000000000LL));
	return _mm256_xor_si256(_mm256_castpd_si256(_mm256_add_pd(x, _mm256_castsi256_pd(magic))), magic);
}
static inline __m256d truncate4(const __m256d x) {return _mm256_round_pd(x, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);}
static inline __m256d constMod4(const __m256d c, const __m256d p, const __m256d pInv) {
	return reduceOnce4(_mm256_fnmadd_pd(truncate4(_mm256_mul_pd(c, pInv)), p, c), p);
}
static inline __m256d mulMod4(const __m256d a, const __m256d b, const __m256d p, const __m256d pInv) {
	const __m256d h(_mm256_mul_pd(a, b)), l(_mm256_fmsub_pd(a, b, h));
	return reduceOnce4(_mm256_add_pd(_mm256_fnmadd_pd(truncate4(_mm256_mul_pd(h, pInv)), p, h), l), p);
}
static inline __m256d limbsMod4(const double *limbs, const uint64_t nLimbs, const __m256d p, const __m256d pInv) {
	const __m256d two32(_mm256_set1_pd(4294967296.));
	__m256d s(nLimbs > 0 ? _mm256_set1_pd(limbs[0]) : _mm256_setzero_pd());
	for (uint64_t l(1) ; l < nLimbs ; l++) {
		const __m256d h(_mm256_mul_pd(s, two32));
		s = _mm256_add_pd(_mm256_fnmadd_pd(truncate4(_mm256_mul_pd(h, pInv)), p, h), _mm256_set1_pd(limbs[l]));
	}
	return reduceOnce4(_mm256_fnmadd_pd(truncate4(_mm256_mul_pd(s, pInv)), p, s), p);
}
static inline __m256i addMod4(const __m256i x, const __m256i y, const __m256i p) {
	const __m256i s(_mm256_add_epi64(x, y));
	return _mm256_sub_epi64(s, _mm256_andnot_si256(_mm256_cmpgt_epi64(p, s), p));
}
static inline __m256i subMod4(const __m256i x, const __m256i y, const __m256i p) {
	return _mm256_add_epi64(_mm256_sub_epi64(x, y), _mm256_and_si256(_mm256_cmpgt_epi64(y, x), p));
}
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
static inline uint32_t mask8(const __m256i x) {return static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(x)));}
static inline uint64_t compressStore4(uint64_t *dst, const __m256i x, const uint32_t mask) {
	_mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), _mm256_permutevar8x32_epi32(x, _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(compressTable8.indexes[mask])))));
	return static_cast<uint64_t>(_mm_popcnt_u32(mask)) >> 1;
}
// As in _presieveBuckets64Avx2: fp = -(k + offset*inverse) mod p
static inline __m256i firstFactor4(const double *kLimbs, const uint64_t nLimbs, const __m256d firstOffset, const __m256i p, const __m256i inverse) {
	const __m256d one(_mm256_set1_pd(1.)), zero(_mm256_setzero_pd());
	const __m256d pd(u52ToDouble4(p)), pInv(_mm256_div_pd(one, pd));
	__m256d s(_mm256_add_pd(limbsMod4(kLimbs, nLimbs, pd, pInv), mulMod4(constMod4(firstOffset, pd, pInv), u52ToDouble4(inverse), pd, pInv)));
	s = _mm256_sub_pd(s, _mm256_and_pd(_mm256_cmp_pd(s, pd, _CMP_GE_OQ), pd));
	return doubleToU52x4(_mm256_and_pd(_mm256_cmp_pd(s, zero, _CMP_NEQ_OQ), _mm256_sub_pd(pd, s)));
}
// As in _modularInverses64Avx2 (one group of 4)
static inline __m256i inverse4(const double *limbs, const uint64_t nLimbs, const __m256i pi) {
	const __m256d one(_mm256_set1_pd(1.)), zero(_mm256_setzero_pd());
	const __m256d p(u52ToDouble4(pi));
	__m256d r0(p), r1(limbsMod4(limbs, nLimbs, p, _mm256_div_pd(one, p))), t0(zero), t1(one);
	for (;;) {
		const __m256d active(_mm256_cmp_pd(r1, zero, _CMP_NEQ_OQ));
		if (_mm256_movemask_pd(active) == 0) break;
		const __m256d q(truncate4(_mm256_and_pd(active, _mm256_div_pd(r0, _mm256_blendv_pd(one, r1, active)))));
		const __m256d r2(_mm256_fnmadd_pd(q, r1, r0)), t2(_mm256_fnmadd_pd(q, t1, t0));
		r0 = _mm256_blendv_pd(r0, r1, active);
		r1 = _mm256_blendv_pd(r1, r2, active);
		t0 = _mm256_blendv_pd(t0, t1, active);
		t1 = _mm256_blendv_pd(t1, t2, active);
	}
	return doubleToU52x4(_mm256_add_pd(t0, _mm256_and_pd(_mm256_cmp_pd(t0, zero, _CMP_LT_OQ), p)));
}

static std::mt19937_64 rng(20261211);
static uint64_t randomBelow(const uint64_t n) {return rng() % n;}
static uint64_t randomModulus(const int minBits, const int maxBits) { // odd, uniform in the number of bits, with edge cases
	const int bits(minBits + static_cast<int>(randomBelow(maxBits - minBits + 1)));
	const uint64_t low(1ULL << (bits - 1)), high(1ULL << bits);
	const uint64_t kind(randomBelow(16));
	uint64_t p(low + randomBelow(high - low));
	if (kind == 0) p = high - 1 - 2*randomBelow(64);
	if (kind == 1) p = low + 1 + 2*randomBelow(64);
	return p | 1ULL;
}
#define LOAD4(x) _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x))
#define STORE4(x, v) _mm256_storeu_si256(reinterpret_cast<__m256i*>(x), v)
typedef unsigned long long ull;
int main(int argc, char **argv) {
	const uint64_t rounds((argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 20ULL)*1000000ULL/4ULL);
	uint64_t errors(0), tests(0);
	mpz_t n, m, r, primorial; mpz_inits(n, m, r, primorial, nullptr);
	// 1. constMod4, mulMod4, addMod4, subMod4, conversions, compressStore4: moduli from 2^24 to 2^40 (any odd number)
	for (uint64_t round(0) ; round < rounds ; round++) {
		uint64_t p[4], a[4], b[4], c[4], out1[4], out2[4], out3[4], out4[4], out5[4], limit[4];
		for (int l(0) ; l < 4 ; l++) {
			p[l] = randomModulus(25, 40);
			const uint64_t kind(randomBelow(32));
			a[l] = kind == 0 ? p[l] - 1 : (kind == 1 ? 0 : randomBelow(p[l]));
			b[l] = kind == 2 ? p[l] - 1 : (kind == 3 ? 0 : (kind == 0 ? p[l] - 1 : randomBelow(p[l])));
			c[l] = kind == 4 ? (1ULL << 52) - 1 : (kind == 5 ? p[l]*randomBelow((1ULL << 52)/p[l]) : (kind == 6 ? p[l]*(1 + randomBelow((1ULL << 52)/p[l] - 1)) - 1 : (rng() >> 12)));
			limit[l] = kind == 7 ? a[l] : (kind == 8 ? a[l] + 1 : randomBelow(p[l]));
		}
		const __m256i pi(LOAD4(p)), aInt(LOAD4(a)), bInt(LOAD4(b));
		const __m256d pd(u52ToDouble4(pi)), pInv(_mm256_div_pd(_mm256_set1_pd(1.), pd));
		STORE4(out1, doubleToU52x4(constMod4(u52ToDouble4(LOAD4(c)), pd, pInv)));
		STORE4(out2, doubleToU52x4(mulMod4(u52ToDouble4(aInt), u52ToDouble4(bInt), pd, pInv)));
		STORE4(out3, addMod4(aInt, bInt, pi));
		STORE4(out4, subMod4(aInt, bInt, pi));
		const uint64_t selected(compressStore4(out5, aInt, mask8(_mm256_cmpgt_epi64(LOAD4(limit), aInt)))); // a < limit, as the selection of the factors below the limit
		uint64_t expectedSelected(0);
		for (int l(0) ; l < 4 ; l++) {
			tests += 5;
			if (out1[l] != c[l] % p[l]) {errors++; if (errors < 10) printf("constMod4 error: %llu %% %llu = %llu, got %llu\n", (ull) c[l], (ull) p[l], (ull) (c[l] % p[l]), (ull) out1[l]);}
			const uint64_t product((static_cast<unsigned __int128>(a[l])*b[l]) % p[l]);
			if (out2[l] != product) {errors++; if (errors < 10) printf("mulMod4 error: %llu*%llu %% %llu\n", (ull) a[l], (ull) b[l], (ull) p[l]);}
			if (out3[l] != (a[l] + b[l]) % p[l]) {errors++; if (errors < 10) printf("addMod4 error\n");}
			if (out4[l] != (a[l] + p[l] - b[l]) % p[l]) {errors++; if (errors < 10) printf("subMod4 error\n");}
			if (a[l] < limit[l]) {
				if (out5[expectedSelected] != a[l]) {errors++; if (errors < 10) printf("compressStore4 error\n");}
				expectedSelected++;
			}
		}
		if (selected != expectedSelected) {errors++; if (errors < 10) printf("compressStore4 count error\n");}
	}
	printf("constMod4/mulMod4/addMod4/subMod4/compressStore4: %llu values, %llu errors\n", (ull) tests, (ull) errors);
	// 2. limbsMod4 and the first factor against GMP: random numbers of 1 to 40 limbs
	uint64_t tests2(0), errors2(0);
	for (uint64_t round(0) ; round < rounds/8 ; round++) {
		const uint64_t nLimbs(randomBelow(41)), kind(randomBelow(8));
		std::vector<uint32_t> limbs(nLimbs + 1, 0);
		std::vector<double> limbsDouble(nLimbs + 1, 0.);
		for (uint64_t l(0) ; l < nLimbs ; l++) {
			limbs[l] = kind == 0 ? 0xFFFFFFFFU : (kind == 1 ? 0U : static_cast<uint32_t>(rng()));
			if (l == 0 && limbs[l] == 0 && kind != 1) limbs[l] = 1;
			limbsDouble[l] = limbs[l];
		}
		mpz_import(n, nLimbs, 1, 4, 0, 0, limbs.data());
		uint64_t p[4], inverse[4], out[4], fp[4];
		const uint64_t offset(kind == 2 ? (1ULL << 52) - 1 : (rng() >> (12 + randomBelow(30))));
		for (int l(0) ; l < 4 ; l++) {
			p[l] = randomModulus(25, 40);
			inverse[l] = kind == 3 ? p[l] - 1 : randomBelow(p[l]);
		}
		const __m256i pi(LOAD4(p));
		const __m256d pd(u52ToDouble4(pi)), pInv(_mm256_div_pd(_mm256_set1_pd(1.), pd));
		STORE4(out, doubleToU52x4(limbsMod4(limbsDouble.data(), nLimbs, pd, pInv)));
		STORE4(fp, firstFactor4(limbsDouble.data(), nLimbs, _mm256_set1_pd(static_cast<double>(offset)), pi, LOAD4(inverse)));
		for (int l(0) ; l < 4 ; l++) {
			tests2 += 2;
			mpz_set_ui(m, p[l]);
			mpz_fdiv_r(r, n, m);
			const uint64_t expected(mpz_get_ui(r));
			if (out[l] != expected) {errors2++; if (errors2 < 10) printf("limbsMod4 error: %llu limbs, p = %llu, expected %llu, got %llu\n", (ull) nLimbs, (ull) p[l], (ull) expected, (ull) out[l]);}
			const uint64_t sum((expected + static_cast<uint64_t>((static_cast<unsigned __int128>(offset % p[l])*inverse[l]) % p[l])) % p[l]), expectedFp(sum == 0 ? 0 : p[l] - sum);
			if (fp[l] != expectedFp) {errors2++; if (errors2 < 10) printf("first factor error: p = %llu\n", (ull) p[l]);}
		}
	}
	printf("limbsMod4/first factor: %llu values, %llu errors\n", (ull) tests2, (ull) errors2);
	// 3. Modular inverses of a primorial for actual primes from 2^32 to 2^40, and the whole first factor: firstCandidate + primorial*fp must be divisible by p
	uint64_t tests3(0), errors3(0);
	mpz_set_ui(primorial, 1);
	for (uint64_t q(2), count(0) ; count < 133 ; q++) {
		mpz_set_ui(m, q);
		if (mpz_probab_prime_p(m, 20)) {mpz_mul_ui(primorial, primorial, q); count++;}
	}
	std::vector<uint32_t> primorialLimbs32((mpz_sizeinbase(primorial, 2) + 31)/32);
	size_t primorialCount(0);
	mpz_export(primorialLimbs32.data(), &primorialCount, 1, 4, 0, 0, primorial);
	std::vector<double> primorialLimbs(primorialLimbs32.begin(), primorialLimbs32.begin() + primorialCount);
	for (uint64_t round(0) ; round < std::min<uint64_t>(rounds/32, 800000) ; round++) {
		uint64_t p[4], inverse[4], fp[4];
		for (int l(0) ; l < 4 ; l++) {
			mpz_set_ui(m, randomModulus(33, 40));
			mpz_nextprime(m, m);
			p[l] = mpz_get_ui(m);
			if (p[l] >= (1ULL << 40)) {l--; continue;}
		}
		const __m256i pi(LOAD4(p));
		const __m256i inverses(inverse4(primorialLimbs.data(), primorialLimbs.size(), pi));
		STORE4(inverse, inverses);
		// k of 4 limbs and an offset as in the miner
		uint32_t kLimbs32[4] = {static_cast<uint32_t>(rng() >> 46), static_cast<uint32_t>(rng()), static_cast<uint32_t>(rng()), static_cast<uint32_t>(rng())};
		double kLimbs[4] = {static_cast<double>(kLimbs32[0]), static_cast<double>(kLimbs32[1]), static_cast<double>(kLimbs32[2]), static_cast<double>(kLimbs32[3])};
		const uint64_t offset(114023297140211ULL + 2*randomBelow(1ULL << 40));
		STORE4(fp, firstFactor4(kLimbs, 4, _mm256_set1_pd(static_cast<double>(offset)), pi, inverses));
		mpz_import(n, 4, 1, 4, 0, 0, kLimbs32);
		mpz_mul(n, n, primorial);
		mpz_add_ui(n, n, offset); // firstCandidate
		for (int l(0) ; l < 4 ; l++) {
			tests3 += 2;
			mpz_set_ui(m, p[l]);
			mpz_invert(r, primorial, m);
			if (mpz_get_ui(r) != inverse[l]) {errors3++; if (errors3 < 10) printf("inverse error: p = %llu, expected %lu, got %llu\n", (ull) p[l], mpz_get_ui(r), (ull) inverse[l]);}
			mpz_mul_ui(r, primorial, fp[l]);
			mpz_add(r, r, n);
			if (fp[l] >= p[l] || mpz_fdiv_ui(r, p[l]) != 0) {errors3++; if (errors3 < 10) printf("first factor error: p = %llu\n", (ull) p[l]);}
		}
	}
	printf("inverses/first factors with primes: %llu values, %llu errors\n", (ull) tests3, (ull) errors3);
	return errors + errors2 + errors3 == 0 ? 0 : 1;
}
