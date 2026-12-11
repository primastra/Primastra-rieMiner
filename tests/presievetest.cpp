// Randomised check of the arithmetic used by the AVX-512 presieve (Stella.cpp: subMod16, reduceOnce8, mulConstMod8) against GMP and 128 bit integers.
// The three functions below are copies of the ones in Stella.cpp and must be kept identical.
// Build: g++ -O2 -mavx512f -mfma tests/presievetest.cpp -o presievetest -lgmp ; run: ./presievetest [millions of rounds]
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <gmp.h>
#include <immintrin.h>

static inline __m512i subMod16(const __m512i x, const __m512i y, const __m512i p) {
	const __m512i d(_mm512_sub_epi32(x, y));
	return _mm512_mask_add_epi32(d, _mm512_cmplt_epu32_mask(x, y), d, p);
}
static inline __m512d reduceOnce8(__m512d r, const __m512d p) {
	r = _mm512_mask_add_pd(r, _mm512_cmp_pd_mask(r, _mm512_setzero_pd(), _CMP_LT_OQ), r, p);
	return _mm512_mask_sub_pd(r, _mm512_cmp_pd_mask(r, p, _CMP_GE_OQ), r, p);
}
static inline __m256i mulConstMod8(const __m512d c, const __m512d a, const __m512d p, const __m512d pInv) {
	const __m512d cr(reduceOnce8(_mm512_fnmadd_pd(_mm512_roundscale_pd(_mm512_mul_pd(c, pInv), _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC), p, c), p));
	const __m512d h(_mm512_mul_pd(a, cr)), l(_mm512_fmsub_pd(a, cr, h));
	const __m512d q(_mm512_roundscale_pd(_mm512_mul_pd(h, pInv), _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC));
	return _mm512_cvttpd_epu32(reduceOnce8(_mm512_add_pd(_mm512_fnmadd_pd(q, p, h), l), p));
}

int main(int argc, char **argv) {
	const uint64_t rounds((argc > 1 ? std::atoll(argv[1]) : 20)*1000000ULL);
	std::mt19937_64 rng(argc > 2 ? std::atoll(argv[2]) : 12345);
	mpz_t zc, za, zp, zr;
	mpz_inits(zc, za, zp, zr, NULL);
	uint64_t errors(0), checked(0), gmpChecked(0);
	for (uint64_t round(0) ; round < rounds ; round++) {
		uint32_t p[16], a[16], x[16], y[16], r[16], d[16];
		// Moduli: odd numbers from 2^16 to 2^32 - 1 (the code does not need them to be prime), with many close to the powers of 2; a few rounds use the extreme values
		const uint32_t bits(17 + rng() % 16), kind(rng() % 8);
		uint64_t c(rng() >> (12 + rng() % 40)); // Up to 2^52 - 1
		if (kind == 0) c = (1ULL << 52) - 1 - (rng() % 4);
		if (kind == 1) c = rng() % 3;
		for (int i(0) ; i < 16 ; i++) {
			uint64_t pp;
			if (kind == 2) pp = 4294967295ULL - 2*(rng() % 64);
			else if (kind == 3) pp = (1ULL << bits) - 1 - 2*(rng() % 64);
			else if (kind == 4) pp = (1ULL << (bits - 1)) + 1 + 2*(rng() % 64);
			else pp = ((rng() % (1ULL << (bits - 1))) + (1ULL << (bits - 1))) | 1ULL;
			p[i] = pp;
			a[i] = (kind == 5 ? pp - 1 - (rng() % 2) : rng() % pp);
			x[i] = (kind == 6 ? pp - 1 : rng() % pp);
			y[i] = (kind == 7 ? pp - 1 - (rng() % 2) : rng() % pp);
		}
		const __m512i vp(_mm512_loadu_si512(p)), va(_mm512_loadu_si512(a));
		const __m512d pLow(_mm512_cvtepu32_pd(_mm512_castsi512_si256(vp))), pHigh(_mm512_cvtepu32_pd(_mm512_extracti64x4_epi64(vp, 1))),
		              pInvLow(_mm512_div_pd(_mm512_set1_pd(1.), pLow)), pInvHigh(_mm512_div_pd(_mm512_set1_pd(1.), pHigh)),
		              aLow(_mm512_cvtepu32_pd(_mm512_castsi512_si256(va))), aHigh(_mm512_cvtepu32_pd(_mm512_extracti64x4_epi64(va, 1)));
		const __m512d vc(_mm512_set1_pd(static_cast<double>(c)));
		_mm256_storeu_si256(reinterpret_cast<__m256i*>(&r[0]), mulConstMod8(vc, aLow, pLow, pInvLow));
		_mm256_storeu_si256(reinterpret_cast<__m256i*>(&r[8]), mulConstMod8(vc, aHigh, pHigh, pInvHigh));
		_mm512_storeu_si512(d, subMod16(_mm512_loadu_si512(x), _mm512_loadu_si512(y), vp));
		for (int i(0) ; i < 16 ; i++) {
			const uint64_t expectedMul(static_cast<uint64_t>((static_cast<unsigned __int128>(c % p[i])*a[i]) % p[i]));
			const uint64_t expectedSub((static_cast<uint64_t>(x[i]) + p[i] - y[i]) % p[i]);
			checked++;
			if (r[i] != expectedMul || d[i] != expectedSub) {
				if (errors++ < 10) printf("ERROR c %lu a %u p %u: %u, expected %lu; x %u y %u: %u, expected %lu\n", c, a[i], p[i], r[i], expectedMul, x[i], y[i], d[i], expectedSub);
			}
			if ((round & 63) == 0) { // GMP as an independent reference
				mpz_set_ui(zc, c); mpz_set_ui(za, a[i]); mpz_set_ui(zp, p[i]);
				mpz_mul(zr, zc, za); mpz_mod(zr, zr, zp);
				gmpChecked++;
				if (mpz_get_ui(zr) != r[i]) {
					if (errors++ < 10) printf("ERROR (GMP) c %lu a %u p %u: %u, expected %lu\n", c, a[i], p[i], r[i], mpz_get_ui(zr));
				}
			}
		}
	}
	printf("%lu values checked (%lu also with GMP), %lu errors\n", checked, gmpChecked, errors);
	return errors != 0;
}
