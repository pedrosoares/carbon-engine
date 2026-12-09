// Copyright 2026 Carbonis Fundatus
// SPDX-License-Identifier: Apache-2.0
//
// AMD code objects as text, so they travel where the CUDA crates expect a PTX string.
#pragma once
#include <cstring>
#include <string>
#include <vector>

namespace carbon_co {
static const char MAGIC[] = "//CARBON-HIP-CODE-OBJECT\n";
static const char ABC[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

inline std::string encode(const std::vector<char>& in) {
    std::string out = MAGIC;
    out.reserve(out.size() + in.size() * 4 / 3 + 4);
    for (size_t i = 0; i < in.size(); i += 3) {
        unsigned v = 0;
        int n = 0;
        for (; n < 3 && i + n < in.size(); ++n) v |= (unsigned)(unsigned char)in[i + n] << (16 - 8 * n);
        for (int j = 0; j < 4; ++j) out += j <= n ? ABC[(v >> (18 - 6 * j)) & 63] : '=';
    }
    return out;
}

inline bool decode(const char* s, std::vector<char>& out) {
    if (strncmp(s, MAGIC, sizeof(MAGIC) - 1) != 0) return false;
    s += sizeof(MAGIC) - 1;
    signed char rev[256];
    memset(rev, -1, sizeof rev);
    for (int i = 0; i < 64; ++i) rev[(unsigned char)ABC[i]] = (signed char)i;
    unsigned v = 0;
    int bits = 0;
    for (; *s; ++s) {
        int d = rev[(unsigned char)*s];
        if (d < 0) continue;  // newlines, padding
        v = (v << 6) | (unsigned)d;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back((char)(v >> bits));
            v &= (1u << bits) - 1;
        }
    }
    return !out.empty();
}
}  // namespace carbon_co
