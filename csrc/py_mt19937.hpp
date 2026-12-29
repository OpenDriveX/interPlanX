// Bit-exact CPython 3 random.Random (SHA-512 string seed + MT19937 + randrange/gauss/sample).
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <vector>

namespace interplan_fast {

namespace detail {

// Standard FIPS 180-4 SHA-512 (exact match to CPython's _sha256/_sha512 used in random.seed(str)).
inline std::array<uint8_t, 64> sha512(const uint8_t* data, size_t len) noexcept {
    static constexpr uint64_t K[80] = {
        0x428a2f98d728ae22ULL, 0x7137449123ef65cdULL, 0xb5c0fbcfec4d3b2fULL, 0xe9b5dba58189dbbcULL,
        0x3956c25bf348b538ULL, 0x59f111f1b605d019ULL, 0x923f82a4af194f9bULL, 0xab1c5ed5da6d8118ULL,
        0xd807aa98a3030242ULL, 0x12835b0145706fbeULL, 0x243185be4ee4b28cULL, 0x550c7dc3d5ffb4e2ULL,
        0x72be5d74f27b896fULL, 0x80deb1fe3b1696b1ULL, 0x9bdc06a725c71235ULL, 0xc19bf174cf692694ULL,
        0xe49b69c19ef14ad2ULL, 0xefbe4786384f25e3ULL, 0x0fc19dc68b8cd5b5ULL, 0x240ca1cc77ac9c65ULL,
        0x2de92c6f592b0275ULL, 0x4a7484aa6ea6e483ULL, 0x5cb0a9dcbd41fbd4ULL, 0x76f988da831153b5ULL,
        0x983e5152ee66dfabULL, 0xa831c66d2db43210ULL, 0xb00327c898fb213fULL, 0xbf597fc7beef0ee4ULL,
        0xc6e00bf33da88fc2ULL, 0xd5a79147930aa725ULL, 0x06ca6351e003826fULL, 0x142929670a0e6e70ULL,
        0x27b70a8546d22ffcULL, 0x2e1b21385c26c926ULL, 0x4d2c6dfc5ac42aedULL, 0x53380d139d95b3dfULL,
        0x650a73548baf63deULL, 0x766a0abb3c77b2a8ULL, 0x81c2c92e47edaee6ULL, 0x92722c851482353bULL,
        0xa2bfe8a14cf10364ULL, 0xa81a664bbc423001ULL, 0xc24b8b70d0f89791ULL, 0xc76c51a30654be30ULL,
        0xd192e819d6ef5218ULL, 0xd69906245565a910ULL, 0xf40e35855771202aULL, 0x106aa07032bbd1b8ULL,
        0x19a4c116b8d2d0c8ULL, 0x1e376c085141ab53ULL, 0x2748774cdf8eeb99ULL, 0x34b0bcb5e19b48a8ULL,
        0x391c0cb3c5c95a63ULL, 0x4ed8aa4ae3418acbULL, 0x5b9cca4f7763e373ULL, 0x682e6ff3d6b2b8a3ULL,
        0x748f82ee5defb2fcULL, 0x78a5636f43172f60ULL, 0x84c87814a1f0ab72ULL, 0x8cc702081a6439ecULL,
        0x90befffa23631e28ULL, 0xa4506cebde82bde9ULL, 0xbef9a3f7b2c67915ULL, 0xc67178f2e372532bULL,
        0xca273eceea26619cULL, 0xd186b8c721c0c207ULL, 0xeada7dd6cde0eb1eULL, 0xf57d4f7fee6ed178ULL,
        0x06f067aa72176fbaULL, 0x0a637dc5a2c898a6ULL, 0x113f9804bef90daeULL, 0x1b710b35131c471bULL,
        0x28db77f523047d84ULL, 0x32caab7b40c72493ULL, 0x3c9ebe0a15c9bebcULL, 0x431d67c49c100d4cULL,
        0x4cc5d4becb3e42b6ULL, 0x597f299cfc657e2aULL, 0x5fcb6fab3ad6faecULL, 0x6c44198c4a475817ULL,
    };
    uint64_t H[8] = {
        0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
        0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL, 0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL,
    };
    auto rotr = [](uint64_t x, unsigned n) noexcept -> uint64_t {
        return (x >> n) | (x << (64 - n));
    };
    auto compress = [&](const uint8_t block[128]) noexcept {
        uint64_t W[80];
        for (int i = 0; i < 16; ++i) {
            W[i] = (static_cast<uint64_t>(block[8 * i + 0]) << 56) |
                   (static_cast<uint64_t>(block[8 * i + 1]) << 48) |
                   (static_cast<uint64_t>(block[8 * i + 2]) << 40) |
                   (static_cast<uint64_t>(block[8 * i + 3]) << 32) |
                   (static_cast<uint64_t>(block[8 * i + 4]) << 24) |
                   (static_cast<uint64_t>(block[8 * i + 5]) << 16) |
                   (static_cast<uint64_t>(block[8 * i + 6]) << 8) |
                   (static_cast<uint64_t>(block[8 * i + 7]));
        }
        for (int i = 16; i < 80; ++i) {
            uint64_t s0 = rotr(W[i - 15], 1) ^ rotr(W[i - 15], 8) ^ (W[i - 15] >> 7);
            uint64_t s1 = rotr(W[i - 2], 19) ^ rotr(W[i - 2], 61) ^ (W[i - 2] >> 6);
            W[i] = W[i - 16] + s0 + W[i - 7] + s1;
        }
        uint64_t a = H[0], b = H[1], c = H[2], d = H[3], e = H[4], f = H[5], g = H[6], h = H[7];
        for (int i = 0; i < 80; ++i) {
            uint64_t S1 = rotr(e, 14) ^ rotr(e, 18) ^ rotr(e, 41);
            uint64_t ch = (e & f) ^ ((~e) & g);
            uint64_t t1 = h + S1 + ch + K[i] + W[i];
            uint64_t S0 = rotr(a, 28) ^ rotr(a, 34) ^ rotr(a, 39);
            uint64_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint64_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        H[0] += a; H[1] += b; H[2] += c; H[3] += d;
        H[4] += e; H[5] += f; H[6] += g; H[7] += h;
    };

    size_t offset = 0;
    while (offset + 128 <= len) {
        compress(data + offset);
        offset += 128;
    }
    uint8_t tail[256];
    std::memset(tail, 0, sizeof(tail));
    const size_t rem = len - offset;
    if (rem > 0) std::memcpy(tail, data + offset, rem);
    tail[rem] = 0x80;
    const size_t total_blocks = (rem + 1 + 16 <= 128) ? 1 : 2;
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8ULL;
    const size_t len_pos = total_blocks * 128 - 8;
    for (int i = 0; i < 8; ++i) {
        tail[len_pos + i] = static_cast<uint8_t>((bit_len >> (56 - 8 * i)) & 0xffULL);
    }
    compress(tail);
    if (total_blocks == 2) compress(tail + 128);

    std::array<uint8_t, 64> out{};
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            out[8 * i + j] = static_cast<uint8_t>((H[i] >> (56 - 8 * j)) & 0xffULL);
        }
    }
    return out;
}

}  // namespace detail

class PyRandom {
public:
    static constexpr int N = 624;
    static constexpr int M = 397;
    static constexpr uint32_t MATRIX_A = 0x9908b0dfU;
    static constexpr uint32_t UPPER_MASK = 0x80000000U;
    static constexpr uint32_t LOWER_MASK = 0x7fffffffU;

    uint32_t mt[N]{};
    int index{N};
    bool has_gauss_next{false};
    double gauss_next{0.0};

    void init_genrand(uint32_t s) noexcept {
        mt[0] = s;
        for (int i = 1; i < N; ++i) {
            mt[i] = 1812433253U * (mt[i - 1] ^ (mt[i - 1] >> 30)) + static_cast<uint32_t>(i);
        }
        index = N;
        has_gauss_next = false;
        gauss_next = 0.0;
    }

    void init_by_array(const uint32_t* init_key, size_t key_length) noexcept {
        init_genrand(19650218U);
        int i = 1;
        size_t j = 0;
        size_t k = (static_cast<size_t>(N) > key_length) ? static_cast<size_t>(N) : key_length;
        for (; k; --k) {
            mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1664525U)) + init_key[j] + static_cast<uint32_t>(j);
            ++i;
            ++j;
            if (i >= N) {
                mt[0] = mt[N - 1];
                i = 1;
            }
            if (j >= key_length) j = 0;
        }
        for (k = static_cast<size_t>(N - 1); k; --k) {
            mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1566083941U)) - static_cast<uint32_t>(i);
            ++i;
            if (i >= N) {
                mt[0] = mt[N - 1];
                i = 1;
            }
        }
        mt[0] = 0x80000000U;
        index = N;
        has_gauss_next = false;
        gauss_next = 0.0;
    }

    // Exact CPython 3.2+ random.seed(a: str, version=2):
    // a = a.encode('utf-8'); a += sha512(a).digest(); a = int.from_bytes(a, 'big')
    // Then split big integer into little-endian uint32 words and call init_by_array.
    void seed_str(std::string_view s) {
        const auto digest = detail::sha512(reinterpret_cast<const uint8_t*>(s.data()), s.size());
        std::vector<uint8_t> combined;
        combined.reserve(s.size() + 64);
        combined.insert(combined.end(), s.begin(), s.end());
        combined.insert(combined.end(), digest.begin(), digest.end());

        // Strip leading zero bytes (big-endian int.from_bytes)
        size_t start = 0;
        while (start < combined.size() && combined[start] == 0) ++start;
        if (start == combined.size()) {
            uint32_t zero = 0;
            init_by_array(&zero, 1);
            return;
        }
        const size_t nbytes = combined.size() - start;
        const size_t nwords = (nbytes + 3) / 4;
        std::vector<uint32_t> words(nwords, 0U);
        // Convert big-endian bytes to little-endian 32-bit words
        for (size_t i = 0; i < nbytes; ++i) {
            const uint8_t b = combined[combined.size() - 1 - i];
            words[i / 4] |= static_cast<uint32_t>(b) << ((i % 4) * 8);
        }
        init_by_array(words.data(), words.size());
    }

    uint32_t genrand_uint32() noexcept {
        uint32_t y;
        static constexpr uint32_t mag01[2] = {0x0U, MATRIX_A};
        if (index >= N) {
            int kk;
            for (kk = 0; kk < N - M; ++kk) {
                y = (mt[kk] & UPPER_MASK) | (mt[kk + 1] & LOWER_MASK);
                mt[kk] = mt[kk + M] ^ (y >> 1) ^ mag01[y & 0x1U];
            }
            for (; kk < N - 1; ++kk) {
                y = (mt[kk] & UPPER_MASK) | (mt[kk + 1] & LOWER_MASK);
                mt[kk] = mt[kk + (M - N)] ^ (y >> 1) ^ mag01[y & 0x1U];
            }
            y = (mt[N - 1] & UPPER_MASK) | (mt[0] & LOWER_MASK);
            mt[N - 1] = mt[M - 1] ^ (y >> 1) ^ mag01[y & 0x1U];
            index = 0;
        }
        y = mt[index++];
        y ^= (y >> 11);
        y ^= (y << 7) & 0x9d2c5680U;
        y ^= (y << 15) & 0xefc60000U;
        y ^= (y >> 18);
        return y;
    }

    double random() noexcept {
        const uint32_t a = genrand_uint32() >> 5;
        const uint32_t b = genrand_uint32() >> 6;
        return (static_cast<double>(a) * 67108864.0 + static_cast<double>(b)) * (1.0 / 9007199254740992.0);
    }

    uint64_t getrandbits(int k) noexcept {
        if (k <= 0) return 0;
        if (k <= 32) {
            return static_cast<uint64_t>(genrand_uint32() >> (32 - k));
        }
        // CPython _randommodule.c: little-endian 32-bit chunks, last chunk shifted right
        const uint64_t lo = static_cast<uint64_t>(genrand_uint32());
        const int rem = k - 32;
        const uint64_t hi = static_cast<uint64_t>(genrand_uint32() >> (32 - rem));
        return lo | (hi << 32);
    }

    static inline int bit_length_u64(uint64_t n) noexcept {
        int k = 0;
        while (n > 0) {
            n >>= 1;
            ++k;
        }
        return k;
    }

    // Exact CPython Random._randbelow_with_getrandbits(n)
    // NOTE: CPython calls getrandbits(1) even for n == 1 ("don't use (n-1) here because n can be 1")!
    uint64_t randbelow(uint64_t n) noexcept {
        if (n == 0) return 0;
        const int k = bit_length_u64(n);
        uint64_t r = getrandbits(k);
        while (r >= n) {
            r = getrandbits(k);
        }
        return r;
    }

    // Exact CPython random.randrange(start, stop) (step=1)
    int64_t randrange(int64_t start, int64_t stop) noexcept {
        const uint64_t width = static_cast<uint64_t>(stop - start);
        return start + static_cast<int64_t>(randbelow(width));
    }

    // Exact CPython random.randrange(16**16) -> 64-bit random uint64 (bit_length(2^64)=65 -> Wait: 16^16 = 2^64!)
    // IMPORTANT: (16**16).bit_length() == 65 in CPython! Let's replicate exact 65-bit loop!
    uint64_t randrange_hex64() noexcept {
        // n = 2^64 -> k = 65 -> 3 chunks of 32 bits: lo(32), mid(32), top(1 bit from uint32 >> 31).
        // r < 2^64 iff top == 0!
        while (true) {
            const uint32_t w0 = genrand_uint32();
            const uint32_t w1 = genrand_uint32();
            const uint32_t w2 = genrand_uint32() >> 31;
            if (w2 == 0) {
                return static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1) << 32);
            }
        }
    }

    int64_t randint(int64_t a, int64_t b) noexcept {
        return randrange(a, b + 1);
    }

    // Exact CPython random.gauss(mu, sigma) (Box-Muller with cached gauss_next)
    double gauss(double mu = 0.0, double sigma = 1.0) noexcept {
        static constexpr double kTwoPi = 6.283185307179586476925286766559;
        double z = 0.0;
        if (has_gauss_next) {
            z = gauss_next;
            has_gauss_next = false;
            gauss_next = 0.0;
        } else {
            const double x2pi = random() * kTwoPi;
            const double g2rad = std::sqrt(-2.0 * std::log(1.0 - random()));
            z = std::cos(x2pi) * g2rad;
            gauss_next = std::sin(x2pi) * g2rad;
            has_gauss_next = true;
        }
        return mu + z * sigma;
    }

    // Exact CPython random.sample(range(n), k) indices
    std::vector<size_t> sample_indices(size_t n, size_t k) {
        std::vector<size_t> result(k);
        size_t setsize = 21;
        if (k > 5) {
            // setsize += 4 ** ceil(log(k * 3, 4))
            double lg = std::ceil(std::log(static_cast<double>(k * 3)) / std::log(4.0));
            size_t p4 = 1;
            for (int i = 0; i < static_cast<int>(lg); ++i) p4 *= 4;
            setsize += p4;
        }
        if (n <= setsize) {
            std::vector<size_t> pool(n);
            for (size_t i = 0; i < n; ++i) pool[i] = i;
            for (size_t i = 0; i < k; ++i) {
                const size_t j = static_cast<size_t>(randbelow(n - i));
                result[i] = pool[j];
                pool[j] = pool[n - i - 1];
            }
        } else {
            std::vector<uint8_t> selected(n, 0);
            for (size_t i = 0; i < k; ++i) {
                size_t j = static_cast<size_t>(randbelow(n));
                while (selected[j]) {
                    j = static_cast<size_t>(randbelow(n));
                }
                selected[j] = 1;
                result[i] = j;
            }
        }
        return result;
    }
};

}  // namespace interplan_fast
