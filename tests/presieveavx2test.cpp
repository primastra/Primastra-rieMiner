// Randomised check of the arithmetic used by the AVX2 presieve (Stella.cpp: subMod8, reduceOnce4, u32ToDouble4, mulConstMod4, compressStore8) and by the generic presieve
// (adjustment for the Primorial Offsets without division, mulMod) against 128 bit integers and GMP.
// The functions below are copies of the ones in Stella.cpp and must be kept identical.
// Build (after the miner, for mod_1_4.o): g++ -O2 -mavx2 -mfma -mpopcnt tests/presieveavx2test.cpp mod_1_4.o -o presieveavx2test -lgmp ; run: ./presieveavx2test [millions of rounds] [seed]
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <gmp.h>
#include <immintrin.h>
#include "../external/gmp_util.h"
extern "C" void rie_mod_1s_4p_cps(uint64_t *cps, uint64_t p);

static inline __m256i subMod8(const __m256i x, const __m256i y, const __m256i p) {
	const __m256i d(_mm256_sub_epi32(x, y)), noBorrow(_mm256_cmpeq_epi32(_mm256_max_epu32(x, y), x));
	return _mm256_add_epi32(d, _mm256_andnot_si256(noBorrow, p));
}
static inline __m256d reduceOnce4(__m256d r, const __m256d p) {
	r = _mm256_add_pd(r, _mm256_and_pd(_mm256_cmp_pd(r, _mm256_setzero_pd(), _CMP_LT_OQ), p));
	return _mm256_sub_pd(r, _mm256_and_pd(_mm256_cmp_pd(r, p, _CMP_GE_OQ), p));
}
static inline __m256d u32ToDouble4(const __m128i x) {
	return _mm256_add_pd(_mm256_cvtepi32_pd(_mm_xor_si128(x, _mm_set1_epi32(static_cast<int>(0x80000000U)))), _mm256_set1_pd(2147483648.));
}
static inline __m128i mulConstMod4(const __m256d c, const __m256d a, const __m256d p, const __m256d pInv) {
	const __m256d cr(reduceOnce4(_mm256_fnmadd_pd(_mm256_round_pd(_mm256_mul_pd(c, pInv), _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC), p, c), p));
	const __m256d h(_mm256_mul_pd(a, cr)), l(_mm256_fmsub_pd(a, cr, h));
	const __m256d q(_mm256_round_pd(_mm256_mul_pd(h, pInv), _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC));
	const __m256d r(reduceOnce4(_mm256_add_pd(_mm256_fnmadd_pd(q, p, h), l), p));
	return _mm_xor_si128(_mm256_cvttpd_epi32(_mm256_sub_pd(r, _mm256_set1_pd(2147483648.))), _mm_set1_epi32(static_cast<int>(0x80000000U)));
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
static inline uint32_t* compressStore8(uint32_t *dst, const __m256i x, const uint32_t mask) {
	_mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), _mm256_permutevar8x32_epi32(x, _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(compressTable8.indexes[mask])))));
	return dst + _mm_popcnt_u32(mask);
}
static inline __m256i notAbove8(const __m256i x, const __m256i limit) {return _mm256_cmpeq_epi32(_mm256_min_epu32(x, limit), x);}
static inline uint32_t mask8(const __m256i x) {return static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(x)));}
static uint64_t mulMod(uint64_t a, uint64_t b, const uint64_t c) {
	if (c <= 0xFFFFFFFFULL) {
		if (a >= c) a %= c;
		if (b >= c) b %= c;
		return (a*b) % c;
	}
	return (static_cast<__uint128_t>(a)*b) % c;
}
// As in the macro recomputeFp of _doPresieveTask
static uint64_t offsetAdjustment(const uint64_t diff, const uint64_t inverse, const uint64_t p, const uint64_t pre) {
	const uint64_t cnt(__builtin_clzll(p)), ps(p << cnt);
	uint64_t r, n[2], os(diff << cnt);
	if (diff >= p)
		udiv_rnnd_preinv(os, diff >> (64ULL - cnt), diff << cnt, ps, pre);
	umul_ppmm(n[1], n[0], os, inverse);
	udiv_rnnd_preinv(r, n[1], n[0], ps, pre);
	r >>= cnt;
	return r;
}

// unsigned long has 32 bits on Windows
static void setU64(mpz_t z, const uint64_t value) {
	mpz_set_ui(z, static_cast<unsigned long>(value >> 32));
	mpz_mul_2exp(z, z, 32);
	mpz_add_ui(z, z, static_cast<unsigned long>(value & 0xFFFFFFFFULL));
}
static uint64_t getU64(const mpz_t z) {
	mpz_t high;
	mpz_init(high);
	mpz_fdiv_q_2exp(high, z, 32);
	const uint64_t value((static_cast<uint64_t>(mpz_get_ui(high)) << 32) | (mpz_get_ui(z) & 0xFFFFFFFFULL));
	mpz_clear(high);
	return value;
}

int main(int argc, char **argv) {
	const uint64_t rounds((argc > 1 ? std::atoll(argv[1]) : 20)*1000000ULL);
	std::mt19937_64 rng(argc > 2 ? std::atoll(argv[2]) : 12345);
	mpz_t zc, za, zp, zr;
	mpz_inits(zc, za, zp, zr, NULL);
	uint64_t errors(0), checked(0), gmpChecked(0), compressChecked(0), scalarChecked(0);
	for (uint64_t round(0) ; round < rounds ; round++) {
		uint32_t p[8], a[8], x[8], y[8], r[8], d[8];
		// Moduli: odd numbers from 2^16 to 2^32 - 1 (the code does not need them to be prime), with many close to the powers of 2; a few rounds use the extreme values
		const uint32_t bits(17 + rng() % 16), kind(rng() % 8);
		uint64_t c(rng() >> (12 + rng() % 40)); // Up to 2^52 - 1
		if (kind == 0) c = (1ULL << 52) - 1 - (rng() % 4);
		if (kind == 1) c = rng() % 3;
		for (int i(0) ; i < 8 ; i++) {
			uint64_t pp;
			const uint32_t pk(rng() % 8);
			if (pk == 0) pp = (1ULL << bits) - 1 - 2*(rng() % 64);
			else if (pk == 1) pp = (1ULL << (bits - 1)) + 1 + 2*(rng() % 64);
			else if (pk == 2) pp = 4294967295ULL - 2*(rng() % 1024);
			else pp = ((1ULL << (bits - 1)) + rng() % (1ULL << (bits - 1))) | 1ULL;
			p[i] = static_cast<uint32_t>(pp);
			a[i] = rng() % p[i];
			x[i] = rng() % p[i];
			y[i] = rng() % p[i];
			const uint32_t ek(rng() % 16);
			if (ek == 0) a[i] = p[i] - 1;
			if (ek == 1) a[i] = 1;
			if (ek == 2) {x[i] = 0; y[i] = p[i] - 1;}
			if (ek == 3) {x[i] = p[i] - 1; y[i] = 0;}
			if (ek == 4) y[i] = x[i];
			if (ek == 5) c -= c % p[i]; // Multiple of p
		}
		const __m256i vp(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))), va(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a)));
		const __m256d one(_mm256_set1_pd(1.)), vc(_mm256_set1_pd(static_cast<double>(c)));
		const __m256d pLow(u32ToDouble4(_mm256_castsi256_si128(vp))), pHigh(u32ToDouble4(_mm256_extracti128_si256(vp, 1))),
		              pInvLow(_mm256_div_pd(one, pLow)), pInvHigh(_mm256_div_pd(one, pHigh)),
		              aLow(u32ToDouble4(_mm256_castsi256_si128(va))), aHigh(u32ToDouble4(_mm256_extracti128_si256(va, 1)));
		const __m256i vr(_mm256_inserti128_si256(_mm256_castsi128_si256(mulConstMod4(vc, aLow, pLow, pInvLow)), mulConstMod4(vc, aHigh, pHigh, pInvHigh), 1));
		_mm256_storeu_si256(reinterpret_cast<__m256i*>(r), vr);
		const __m256i vx(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x))), vy(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(y)));
		_mm256_storeu_si256(reinterpret_cast<__m256i*>(d), subMod8(vx, vy, vp));
		for (int i(0) ; i < 8 ; i++) {
			const uint64_t expectedR(static_cast<uint64_t>((static_cast<__uint128_t>(c)*a[i]) % p[i]));
			const uint32_t expectedD(x[i] >= y[i] ? x[i] - y[i] : x[i] + (p[i] - y[i]));
			if (r[i] != expectedR) {if (errors++ < 10) printf("mulConstMod4 error: c %llu a %u p %u: %u, expected %llu\n", (unsigned long long) c, a[i], p[i], r[i], (unsigned long long) expectedR);}
			if (d[i] != expectedD) {if (errors++ < 10) printf("subMod8 error: x %u y %u p %u: %u, expected %u\n", x[i], y[i], p[i], d[i], expectedD);}
			checked++;
		}
		if (round % 64 == 0) { // Also against GMP, and the scalar code
			for (int i(0) ; i < 8 ; i++) {
				setU64(zc, c); setU64(za, a[i]); setU64(zp, p[i]);
				mpz_mul(zr, zc, za); mpz_mod(zr, zr, zp);
				if (getU64(zr) != r[i]) {if (errors++ < 10) printf("mulConstMod4 error (GMP): c %llu a %u p %u\n", (unsigned long long) c, a[i], p[i]);}
				gmpChecked++;
				// Generic code: differences up to 2^64 - 1 and 64 bit primes up to 2^37
				uint64_t diff(rng() >> (rng() % 48)), p64(p[i]);
				if (rng() % 4 == 0) p64 = ((rng() % (1ULL << 37)) | (1ULL << (17 + rng() % 20)) | 1ULL) & ((1ULL << 37) - 1ULL);
				if (rng() % 16 == 0) diff = 0xFFFFFFFFFFFFFFFFULL - rng() % 4;
				if (rng() % 16 == 0) diff = p64*(rng() % 1000);
				const uint64_t inverse(rng() % p64);
				uint64_t pre[8];
				rie_mod_1s_4p_cps(pre, p64);
				const uint64_t expected(static_cast<uint64_t>((static_cast<__uint128_t>(diff)*inverse) % p64));
				setU64(zc, diff); setU64(za, inverse); setU64(zp, p64);
				mpz_mul(zr, zc, za); mpz_mod(zr, zr, zp);
				if (offsetAdjustment(diff, inverse, p64, pre[0]) != expected || getU64(zr) != expected) {if (errors++ < 10) printf("offsetAdjustment error: diff %llu inverse %llu p %llu\n", (unsigned long long) diff, (unsigned long long) inverse, (unsigned long long) p64);}
				if (mulMod(diff, inverse, p64) != expected || mulMod(diff, rng(), p[i]) >= p[i]) {if (errors++ < 10) printf("mulMod error: diff %llu inverse %llu p %llu\n", (unsigned long long) diff, (unsigned long long) inverse, (unsigned long long) p64);}
				const uint64_t b(rng());
				if (mulMod(diff, b, p[i]) != static_cast<uint64_t>((static_cast<__uint128_t>(diff)*b) % p[i])) {if (errors++ < 10) printf("mulMod error: %llu %llu %u\n", (unsigned long long) diff, (unsigned long long) b, p[i]);}
				scalarChecked++;
			}
		}
		// Selection of the values <= limit and their compression, as done for the factors < factorMax
		const uint32_t limit(kind < 4 ? (1U << (20 + rng() % 12)) - 1U : static_cast<uint32_t>(rng()));
		uint32_t out[16], expectedOut[8], n(0);
		for (int i(0) ; i < 8 ; i++) {
			if (x[i] <= limit) expectedOut[n++] = x[i];
		}
		const uint32_t k(mask8(notAbove8(vx, _mm256_set1_epi32(static_cast<int>(limit)))));
		const uint32_t* const end(compressStore8(out, vx, k));
		if (end - out != n || memcmp(out, expectedOut, n*sizeof(uint32_t)) != 0) {if (errors++ < 10) printf("compressStore8 error: mask %u limit %u\n", k, limit);}
		compressChecked++;
	}
	printf("%llu values checked (%llu also with GMP, %llu scalar adjustments, %llu compressions), %llu errors\n", (unsigned long long) checked, (unsigned long long) gmpChecked, (unsigned long long) scalarChecked, (unsigned long long) compressChecked, (unsigned long long) errors);
	return errors == 0 ? 0 : 1;
}
