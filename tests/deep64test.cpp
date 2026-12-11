// Randomised check of the arithmetic used by the AVX-512 presieve for the primes handled in 64 bit lanes (Stella.cpp: u52ToDouble, doubleToU52, constMod8, mulMod8,
// limbsMod8, addMod8, subMod8, the computation of the first factor in _presieveBuckets64Avx512 and the extended Euclidean algorithm of _modularInverses64Avx512)
// against GMP and 128 bit integers. The functions below are copies of the ones in Stella.cpp and must be kept identical.
// Build: g++ -O2 -mavx512f -mfma tests/deep64test.cpp -o deep64test -lgmp ; run: ./deep64test [millions of rounds]
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include <gmp.h>
#include <immintrin.h>

static inline __m512d reduceOnce8(__m512d r, const __m512d p) {
	r = _mm512_mask_add_pd(r, _mm512_cmp_pd_mask(r, _mm512_setzero_pd(), _CMP_LT_OQ), r, p);
	return _mm512_mask_sub_pd(r, _mm512_cmp_pd_mask(r, p, _CMP_GE_OQ), r, p);
}
static inline __m512d u52ToDouble(const __m512i x) {
	const __m512i magic(_mm512_set1_epi64(0x4330000000000000LL));
	return _mm512_sub_pd(_mm512_castsi512_pd(_mm512_or_si512(x, magic)), _mm512_castsi512_pd(magic));
}
static inline __m512i doubleToU52(const __m512d x) {
	const __m512i magic(_mm512_set1_epi64(0x4330000000000000LL));
	return _mm512_xor_si512(_mm512_castpd_si512(_mm512_add_pd(x, _mm512_castsi512_pd(magic))), magic);
}
static inline __m512d truncate8(const __m512d x) {return _mm512_roundscale_pd(x, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);}
static inline __m512d constMod8(const __m512d c, const __m512d p, const __m512d pInv) {
	return reduceOnce8(_mm512_fnmadd_pd(truncate8(_mm512_mul_pd(c, pInv)), p, c), p);
}
static inline __m512d mulMod8(const __m512d a, const __m512d b, const __m512d p, const __m512d pInv) {
	const __m512d h(_mm512_mul_pd(a, b)), l(_mm512_fmsub_pd(a, b, h));
	return reduceOnce8(_mm512_add_pd(_mm512_fnmadd_pd(truncate8(_mm512_mul_pd(h, pInv)), p, h), l), p);
}
static inline __m512d limbsMod8(const double *limbs, const uint64_t nLimbs, const __m512d p, const __m512d pInv) {
	const __m512d two32(_mm512_set1_pd(4294967296.));
	__m512d s(nLimbs > 0 ? _mm512_set1_pd(limbs[0]) : _mm512_setzero_pd());
	for (uint64_t l(1) ; l < nLimbs ; l++) {
		const __m512d h(_mm512_mul_pd(s, two32));
		s = _mm512_add_pd(_mm512_fnmadd_pd(truncate8(_mm512_mul_pd(h, pInv)), p, h), _mm512_set1_pd(limbs[l]));
	}
	return reduceOnce8(_mm512_fnmadd_pd(truncate8(_mm512_mul_pd(s, pInv)), p, s), p);
}
static inline __m512i addMod8(const __m512i x, const __m512i y, const __m512i p) {
	const __m512i s(_mm512_add_epi64(x, y));
	return _mm512_mask_sub_epi64(s, _mm512_cmpge_epu64_mask(s, p), s, p);
}
static inline __m512i subMod8(const __m512i x, const __m512i y, const __m512i p) {
	const __m512i d(_mm512_sub_epi64(x, y));
	return _mm512_mask_add_epi64(d, _mm512_cmplt_epu64_mask(x, y), d, p);
}
// As in _presieveBuckets64Avx512: fp = -(k + offset*inverse) mod p
static inline __m512i firstFactor8(const double *kLimbs, const uint64_t nLimbs, const __m512d firstOffset, const __m512i p, const __m512i inverse) {
	const __m512d one(_mm512_set1_pd(1.)), zero(_mm512_setzero_pd());
	const __m512d pd(u52ToDouble(p)), pInv(_mm512_div_pd(one, pd));
	__m512d s(_mm512_add_pd(limbsMod8(kLimbs, nLimbs, pd, pInv), mulMod8(constMod8(firstOffset, pd, pInv), u52ToDouble(inverse), pd, pInv)));
	s = _mm512_mask_sub_pd(s, _mm512_cmp_pd_mask(s, pd, _CMP_GE_OQ), s, pd);
	return doubleToU52(_mm512_mask_sub_pd(s, _mm512_cmp_pd_mask(s, zero, _CMP_NEQ_OQ), pd, s));
}
// As in _modularInverses64Avx512 (one group of 8)
static inline __m512i inverse8(const double *limbs, const uint64_t nLimbs, const __m512i pi) {
	const __m512d one(_mm512_set1_pd(1.)), zero(_mm512_setzero_pd());
	const __m512d p(u52ToDouble(pi));
	__m512d r0(p), r1(limbsMod8(limbs, nLimbs, p, _mm512_div_pd(one, p))), t0(zero), t1(one);
	for (;;) {
		const __mmask8 active(_mm512_cmp_pd_mask(r1, zero, _CMP_NEQ_OQ));
		if (active == 0) break;
		const __m512d q(truncate8(_mm512_maskz_div_pd(active, r0, r1)));
		const __m512d r2(_mm512_fnmadd_pd(q, r1, r0)), t2(_mm512_fnmadd_pd(q, t1, t0));
		r0 = _mm512_mask_mov_pd(r0, active, r1);
		r1 = _mm512_mask_mov_pd(r1, active, r2);
		t0 = _mm512_mask_mov_pd(t0, active, t1);
		t1 = _mm512_mask_mov_pd(t1, active, t2);
	}
	return doubleToU52(_mm512_mask_add_pd(t0, _mm512_cmp_pd_mask(t0, zero, _CMP_LT_OQ), t0, p));
}

static std::mt19937_64 rng(20261210);
static uint64_t randomBelow(const uint64_t n) {return rng() % n;}
static uint64_t randomModulus(const int minBits, const int maxBits) { // odd, uniform in the number of bits, with edge cases
	const int bits(minBits + static_cast<int>(randomBelow(maxBits - minBits + 1)));
	const uint64_t low(bits == minBits ? (1ULL << (minBits - 1)) : (1ULL << (bits - 1))), high(1ULL << bits);
	const uint64_t kind(randomBelow(16));
	uint64_t p(low + randomBelow(high - low));
	if (kind == 0) p = high - 1 - 2*randomBelow(64);
	if (kind == 1) p = low + 1 + 2*randomBelow(64);
	return p | 1ULL;
}
int main(int argc, char **argv) {
	const uint64_t rounds((argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 20ULL)*1000000ULL/8ULL);
	uint64_t errors(0), tests(0);
	mpz_t n, m, r, primorial; mpz_inits(n, m, r, primorial, nullptr);
	// 1. constMod8, mulMod8, addMod8, subMod8, conversions: moduli from 2^24 to 2^40 (any odd number)
	for (uint64_t round(0) ; round < rounds ; round++) {
		uint64_t p[8], a[8], b[8], c[8], out1[8], out2[8], out3[8], out4[8];
		for (int l(0) ; l < 8 ; l++) {
			p[l] = randomModulus(25, 40);
			const uint64_t kind(randomBelow(32));
			a[l] = kind == 0 ? p[l] - 1 : (kind == 1 ? 0 : randomBelow(p[l]));
			b[l] = kind == 2 ? p[l] - 1 : (kind == 3 ? 0 : (kind == 0 ? p[l] - 1 : randomBelow(p[l])));
			c[l] = kind == 4 ? (1ULL << 52) - 1 : (kind == 5 ? p[l]*randomBelow((1ULL << 52)/p[l]) : (kind == 6 ? p[l]*(1 + randomBelow((1ULL << 52)/p[l] - 1)) - 1 : (rng() >> 12)));
		}
		const __m512i pi(_mm512_loadu_si512(p)), aInt(_mm512_loadu_si512(a)), bInt(_mm512_loadu_si512(b));
		const __m512d pd(u52ToDouble(pi)), pInv(_mm512_div_pd(_mm512_set1_pd(1.), pd));
		_mm512_storeu_si512(out1, doubleToU52(constMod8(u52ToDouble(_mm512_loadu_si512(c)), pd, pInv)));
		_mm512_storeu_si512(out2, doubleToU52(mulMod8(u52ToDouble(aInt), u52ToDouble(bInt), pd, pInv)));
		_mm512_storeu_si512(out3, addMod8(aInt, bInt, pi));
		_mm512_storeu_si512(out4, subMod8(aInt, bInt, pi));
		for (int l(0) ; l < 8 ; l++) {
			tests += 4;
			if (out1[l] != c[l] % p[l]) {errors++; if (errors < 10) printf("constMod8 error: %llu %% %llu = %llu, got %llu\n", (unsigned long long) c[l], (unsigned long long) p[l], (unsigned long long) (c[l] % p[l]), (unsigned long long) out1[l]);}
			const uint64_t product((static_cast<unsigned __int128>(a[l])*b[l]) % p[l]);
			if (out2[l] != product) {errors++; if (errors < 10) printf("mulMod8 error: %llu*%llu %% %llu\n", (unsigned long long) a[l], (unsigned long long) b[l], (unsigned long long) p[l]);}
			if (out3[l] != (a[l] + b[l]) % p[l]) {errors++; if (errors < 10) printf("addMod8 error\n");}
			if (out4[l] != (a[l] + p[l] - b[l]) % p[l]) {errors++; if (errors < 10) printf("subMod8 error\n");}
		}
	}
	printf("constMod8/mulMod8/addMod8/subMod8: %llu values, %llu errors\n", (unsigned long long) tests, (unsigned long long) errors);
	// 2. limbsMod8 and the first factor against GMP: random numbers of 1 to 40 limbs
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
		uint64_t p[8], inverse[8], out[8], fp[8];
		const uint64_t offset(kind == 2 ? (1ULL << 52) - 1 : (rng() >> (12 + randomBelow(30))));
		for (int l(0) ; l < 8 ; l++) {
			p[l] = randomModulus(25, 40);
			inverse[l] = kind == 3 ? p[l] - 1 : randomBelow(p[l]);
		}
		const __m512i pi(_mm512_loadu_si512(p));
		const __m512d pd(u52ToDouble(pi)), pInv(_mm512_div_pd(_mm512_set1_pd(1.), pd));
		_mm512_storeu_si512(out, doubleToU52(limbsMod8(limbsDouble.data(), nLimbs, pd, pInv)));
		_mm512_storeu_si512(fp, firstFactor8(limbsDouble.data(), nLimbs, _mm512_set1_pd(static_cast<double>(offset)), pi, _mm512_loadu_si512(inverse)));
		for (int l(0) ; l < 8 ; l++) {
			tests2 += 2;
			const uint64_t expected(mpz_fdiv_ui(n, p[l]));
			if (out[l] != expected) {errors2++; if (errors2 < 10) printf("limbsMod8 error: %llu limbs, p = %llu, expected %llu, got %llu\n", (unsigned long long) nLimbs, (unsigned long long) p[l], (unsigned long long) expected, (unsigned long long) out[l]);}
			const uint64_t sum((expected + static_cast<uint64_t>((static_cast<unsigned __int128>(offset % p[l])*inverse[l]) % p[l])) % p[l]), expectedFp(sum == 0 ? 0 : p[l] - sum);
			if (fp[l] != expectedFp) {errors2++; if (errors2 < 10) printf("first factor error: p = %llu\n", (unsigned long long) p[l]);}
		}
	}
	printf("limbsMod8/first factor: %llu values, %llu errors\n", (unsigned long long) tests2, (unsigned long long) errors2);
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
	for (uint64_t round(0) ; round < std::min<uint64_t>(rounds/64, 400000) ; round++) {
		uint64_t p[8], inverse[8], fp[8];
		for (int l(0) ; l < 8 ; l++) {
			mpz_set_ui(m, randomModulus(33, 40));
			mpz_nextprime(m, m);
			p[l] = mpz_get_ui(m);
			if (p[l] >= (1ULL << 40)) {l--; continue;}
		}
		const __m512i pi(_mm512_loadu_si512(p));
		const __m512i inverses(inverse8(primorialLimbs.data(), primorialLimbs.size(), pi));
		_mm512_storeu_si512(inverse, inverses);
		// k of 4 limbs and an offset as in the miner
		uint32_t kLimbs32[4] = {static_cast<uint32_t>(rng() >> 46), static_cast<uint32_t>(rng()), static_cast<uint32_t>(rng()), static_cast<uint32_t>(rng())};
		double kLimbs[4] = {static_cast<double>(kLimbs32[0]), static_cast<double>(kLimbs32[1]), static_cast<double>(kLimbs32[2]), static_cast<double>(kLimbs32[3])};
		const uint64_t offset(114023297140211ULL + 2*randomBelow(1ULL << 40));
		_mm512_storeu_si512(fp, firstFactor8(kLimbs, 4, _mm512_set1_pd(static_cast<double>(offset)), pi, inverses));
		mpz_import(n, 4, 1, 4, 0, 0, kLimbs32);
		mpz_mul(n, n, primorial);
		mpz_add_ui(n, n, offset); // firstCandidate
		for (int l(0) ; l < 8 ; l++) {
			tests3 += 2;
			mpz_set_ui(m, p[l]);
			mpz_invert(r, primorial, m);
			if (mpz_get_ui(r) != inverse[l]) {errors3++; if (errors3 < 10) printf("inverse error: p = %llu, expected %lu, got %llu\n", (unsigned long long) p[l], mpz_get_ui(r), (unsigned long long) inverse[l]);}
			mpz_mul_ui(r, primorial, fp[l]);
			mpz_add(r, r, n);
			if (fp[l] >= p[l] || mpz_fdiv_ui(r, p[l]) != 0) {errors3++; if (errors3 < 10) printf("first factor error: p = %llu\n", (unsigned long long) p[l]);}
		}
	}
	printf("inverses/first factors with primes: %llu values, %llu errors\n", (unsigned long long) tests3, (unsigned long long) errors3);
	return errors + errors2 + errors3 == 0 ? 0 : 1;
}
