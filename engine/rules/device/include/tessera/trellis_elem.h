// Portable scalar trellis decode of one matrix element.

#ifndef TESSERA_CAP_TRELLIS
#error "import <tessera/1/trellis>"
#endif

#ifndef TESSERA_TRELLIS_ELEM_H
#define TESSERA_TRELLIS_ELEM_H

namespace tessera {
namespace trellis {

// Portable scalar decode of element `(row, col)` in matrix `m`.
TESSERA_FN float scalar_elem(const u8* base, u32 in_dim, u32 out_dim, u32 k, u32 book, u64 m,
                             u32 row, u32 col) {
    bool input_side = (*reinterpret_cast<const u32*>(base + 8u) & SIDE_MASK) == INPUT_SIDE;
    u32 ti = row >> 4u, to = col >> 4u;
    u64 local = input_side
                    ? u64(ti >> 3u) * (out_dim >> 1u) + u64(to >> 3u) * 64u + (ti & 7u) * 8u +
                          (to & 7u)
                    : u64(to >> 3u) * (in_dim >> 1u) + u64(ti) * 8u + (to & 7u);
    u64 first = m * (u64(in_dim >> 4u) * (out_dim >> 4u));
    const u32* words = reinterpret_cast<const u32*>(base + HEAD + (first + local) * (32u * k));
    u32 r = row & 15u, c = col & 15u;
    u32 j = 8u * (4u * (c & 7u) + ((r & 7u) >> 1u)) + 4u * (c >= 8u) + 2u * (r >= 8u) + (r & 1u);
    u32 ring = 256u * k, wcount = 8u * k;
    bool pair_book = (book == BOOK_PMCGX || book == BOOK_PMUL1X_F16);
    u32 start = pair_book ? (2u * k * ((j >> 1u) + 1u) + ring - 20u) % ring
                          : (k * (j + 1u) + ring - 16u) % ring;
    u32 q = start >> 5u, sh = start & 31u;
    u32 w0 = words[q], w1 = words[(q + 1u) % wcount];
    u32 win = sh == 0u ? w0 : (w0 << sh) | (w1 >> (32u - sh));
    if (book == BOOK_PMUL1X_F16) {
        u32 st = win >> 12u;
        u32 x1 = st * PMUL1X_1, x2 = st * PMUL1X_2;
        u32 s = (j & 1u) ? (((x1 >> 16u) & 255u) + (x1 >> 24u) + (x2 & 255u) + ((x2 >> 8u) & 255u))
                         : ((x1 & 255u) + ((x1 >> 8u) & 255u) + ((x2 >> 16u) & 255u) + (x2 >> 24u));
        return float(int(s) - 510) * MUL1_SCALE;
    }
    if (book == BOOK_PMCGX) {
        u32 st = win >> 12u;
        u32 x = ((st * MCG) & 0x8FFF8FFFu) ^ 0x3B603B60u;
        u32 y = ((st * PMCG2) & 0x8FFF8FFFu) ^ 0x3B603B60u;
        float raw = (j & 1u) ? (half_to_f32(x >> 16u) + half_to_f32(y & 0xFFFFu))
                             : (half_to_f32(x & 0xFFFFu) + half_to_f32(y >> 16u));
        return narrow_f32(raw);
    }
    u32 st = win >> 16u;
    if (book == BOOK_MUL1) {
        u32 z = st * MUL1;
        u32 sum = (z & 255u) + ((z >> 8u) & 255u) + ((z >> 16u) & 255u) + (z >> 24u);
        return narrow_f32(float(1024u + sum) * MUL1_SCALE + MUL1_OFFSET);
    }
    u32 x = ((st * MCG) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    return narrow_f32(half_to_f32(x & 0xFFFFu) + half_to_f32(x >> 16u));
}

}  // namespace trellis
}  // namespace tessera

#endif  // TESSERA_TRELLIS_ELEM_H
