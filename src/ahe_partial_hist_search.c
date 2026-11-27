/*
 * partial-histogram AHE kernel (log B * log G variant).
 *
 * segment tree over M columns; each node holds a sparse radix value-tree
 * (fan-out F = 2^PS, depth ~ log_F G) for its column band over the current
 * row band [i-R, i+R].  per pixel: decompose [j-R,j+R] into O(log B)
 * canonical nodes, evaluate each at v in O(log G), sum -> rank.
 *
 * nodes live in one flat arena (32-bit index links, no scattered malloc).
 * stride = sizeof(PhHdr) + F*4 so F=16 nodes are ~80 B instead of 256 B.
 * rank queries run in batches of PH_QBATCH to overlap independent descents
 * and hide the pointer-chase latency.
 *
 * compile-time params: KB_N, KB_M, KB_R, KB_G, KB_PIXEL (shared with
 * klevel_bench.c). entry points: ahe_partial_hist_search (F=16) and
 * ahe_partial_hist_search_opt (F=64, shallower tree).
 */
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#ifndef KB_N
#error "KB_N required"
#endif
typedef KB_PIXEL pixel_t;
enum { N = KB_N, M = KB_M, R = KB_R };
static const uint64_t G = (uint64_t)KB_G;

#define PH_HBITS 17                 /* hash buckets = 131072 */
#define PH_HSIZE (1u << PH_HBITS)
#define PH_QBATCH 8                 /* query descents overlapped at once */

/* radix node header; the child-count array (uint32_t[PF]) follows in the arena,
 * so node stride = sizeof(PhHdr) + PF*4 and each variant pays only for its F. */
typedef struct { uint64_t key; uint32_t total; uint32_t next; } PhHdr;

static int g_P;                     /* segment-tree leaf base: pow2 >= M */
static int PS;                      /* fan-out log2 (per variant) */
static int PF;                      /* fan-out = 1 << PS */
static int g_depth;                 /* value-tree depth for current G */

/* node arena, addressed by index; link/free-list use index+1 (0 = null). */
static uint8_t *g_arena;
static uint32_t g_stride;           /* bytes per node */
static uint32_t g_cap, g_nused;     /* arena capacity / high-water (in nodes) */
static uint32_t g_free;             /* free-list head (index+1) */
static uint32_t *g_bkt;             /* hash buckets, each an index+1 chain head */
static size_t g_live, g_peak;

#define ND(i)  ((PhHdr *)(g_arena + (size_t)(i) * g_stride))
#define CNT(i) ((uint32_t *)((uint8_t *)ND(i) + sizeof(PhHdr)))

static inline size_t ph_hash(uint64_t key) {
    return (size_t)((key * 0x9E3779B97F4A7C15ull) >> (64 - PH_HBITS));
}

/* key = tree(10) | level(4) | idx.  tree < 2*P <= 1024, level < 16, idx < G. */
static inline uint64_t ph_key(int tree, int level, uint64_t idx) {
    return ((uint64_t)tree << 54) | ((uint64_t)level << 50) | idx;
}

static void ph_grow(void) {
    g_cap *= 2;
    g_arena = (uint8_t *)realloc(g_arena, (size_t)g_cap * g_stride);
    if (!g_arena) abort();
}

/* returns index+1, or 0 if absent. */
static inline uint32_t ph_get(uint64_t key) {
    uint32_t i = g_bkt[ph_hash(key)];
    while (i) {
        PhHdr *n = ND(i - 1);
        if (n->key == key) return i;
        i = n->next;
    }
    return 0;
}

/* returns index+1, creating the node (zeroed) if absent. */
static inline uint32_t ph_goc(uint64_t key) {
    size_t h = ph_hash(key);
    uint32_t i = g_bkt[h];
    while (i) {
        PhHdr *n = ND(i - 1);
        if (n->key == key) return i;
        i = n->next;
    }
    uint32_t ni;
    if (g_free) { ni = g_free - 1; g_free = ND(ni)->next; }
    else { if (g_nused == g_cap) ph_grow(); ni = g_nused++; }
    PhHdr *n = ND(ni);
    n->key = key;
    n->total = 0;
    memset(CNT(ni), 0, (size_t)PF * sizeof(uint32_t));
    n->next = g_bkt[h];
    g_bkt[h] = ni + 1;
    if (++g_live > g_peak) g_peak = g_live;
    return ni + 1;
}

static inline void ph_release(uint64_t key) {
    size_t h = ph_hash(key);
    uint32_t *pp = &g_bkt[h];
    while (*pp) {
        uint32_t idx = *pp - 1;
        PhHdr *n = ND(idx);
        if (n->key == key) { *pp = n->next; n->next = g_free; g_free = idx + 1; g_live--; return; }
        pp = &n->next;
    }
}

static void ph_tree_insert(int tree, uint64_t v) {
    for (int L = 0; L < g_depth; L++) {
        uint64_t idx = v >> (PS * (L + 1));
        int child = (int)((v >> (PS * L)) & (PF - 1));
        uint32_t id = ph_goc(ph_key(tree, L, idx));
        CNT(id - 1)[child]++;
        ND(id - 1)->total++;
    }
}

static void ph_tree_remove(int tree, uint64_t v) {
    for (int L = 0; L < g_depth; L++) {
        uint64_t idx = v >> (PS * (L + 1));
        int child = (int)((v >> (PS * L)) & (PF - 1));
        uint64_t key = ph_key(tree, L, idx);
        uint32_t id = ph_get(key);          /* must exist: v is present */
        CNT(id - 1)[child]--;
        if (--ND(id - 1)->total == 0) ph_release(key);
    }
}

/* element (col, v) lives in every segment node from leaf(col) up to the root. */
static inline void ph_insert(int col, uint64_t v) {
    for (int node = g_P + col; node >= 1; node >>= 1) ph_tree_insert(node, v);
}
static inline void ph_remove(int col, uint64_t v) {
    for (int node = g_P + col; node >= 1; node >>= 1) ph_tree_remove(node, v);
}

/* canonical O(log B) segment nodes covering leaf range [lo, hi]; returns count. */
static inline int ph_cover(int lo, int hi, int *out) {
    int n = 0, l = lo + g_P, r = hi + g_P + 1;
    while (l < r) {
        if (l & 1) out[n++] = l++;
        if (r & 1) out[n++] = --r;
        l >>= 1; r >>= 1;
    }
    return n;
}

static inline int clamp_lo(int x) { return x < 0 ? 0 : x; }

/* batched rank2: descend the value-trees of up to PH_QBATCH (segnode,value)
 * pairs level-synchronously so independent loads from different descents are in
 * flight together, hiding the chase latency. results land in r2[0..n). */
static void ph_rank2_batch(const int *tree, const uint64_t *v, int n, uint64_t *r2) {
    uint64_t below[PH_QBATCH], eq[PH_QBATCH];
    for (int b = 0; b < n; b++) { below[b] = 0; eq[b] = 0; }
    for (int L = 0; L < g_depth; L++) {
        for (int b = 0; b < n; b++) {
            uint64_t idx = v[b] >> (PS * (L + 1));
            int child = (int)((v[b] >> (PS * L)) & (PF - 1));
            uint32_t id = ph_get(ph_key(tree[b], L, idx));
            if (!id) continue;
            const uint32_t *c = CNT(id - 1);
            uint64_t s = 0;
            for (int k = 0; k < child; k++) s += c[k];
            below[b] += s;
            if (L == 0) eq[b] = c[child];
        }
    }
    for (int b = 0; b < n; b++) r2[b] = 2 * below[b] + eq[b];
}

static void ph_run(const pixel_t *restrict X, pixel_t *restrict Y) {
    g_depth = 0;
    for (uint64_t cov = 1; cov < G; cov <<= PS) g_depth++;
    if (g_depth == 0) g_depth = 1;

    g_P = 1;
    while (g_P < M) g_P <<= 1;

    g_stride = (uint32_t)(sizeof(PhHdr) + (size_t)PF * sizeof(uint32_t));
    g_cap = 1u << 16;
    g_nused = 0;
    g_free = 0;
    g_arena = (uint8_t *)malloc((size_t)g_cap * g_stride);
    g_bkt = (uint32_t *)calloc(PH_HSIZE, sizeof(uint32_t));
    if (!g_arena || !g_bkt) abort();
    g_live = 0;
    g_peak = 0;

    int *widths = (int *)malloc((size_t)M * sizeof(int));
    if (!widths) abort();
    for (int j = 0; j < M; j++) {
        int lo = clamp_lo(j - R), hi = j + R > M - 1 ? M - 1 : j + R;
        widths[j] = hi - lo + 1;
    }

    /* scratch for the batched query path: each pixel covers <= 2*log2(2P)
     * segment nodes; flatten all pixels in a batch into one node list. */
    enum { QSLOTS = PH_QBATCH * 32 };
    int qtree[QSLOTS], qoff[PH_QBATCH + 1];
    uint64_t qval[QSLOTS], qr2[QSLOTS];

    for (int i = 0; i < N; i++) {
        /* advance row band to [i-R, i+R]: add row i+R, drop row i-1-R. */
        if (i == 0) {
            int rhi = R > N - 1 ? N - 1 : R;
            for (int r = 0; r <= rhi; r++) {
                const pixel_t *row = X + (size_t)r * M;
                for (int c = 0; c < M; c++) ph_insert(c, row[c]);
            }
        } else {
            int add_row = i + R, rm_row = i - 1 - R;
            if (add_row < N) {
                const pixel_t *row = X + (size_t)add_row * M;
                for (int c = 0; c < M; c++) ph_insert(c, row[c]);
            }
            if (rm_row >= 0) {
                const pixel_t *row = X + (size_t)rm_row * M;
                for (int c = 0; c < M; c++) ph_remove(c, row[c]);
            }
        }

        int height = (i + R > N - 1 ? N - 1 : i + R) - clamp_lo(i - R) + 1;
        const pixel_t *xr = X + (size_t)i * M;
        pixel_t *yr = Y + (size_t)i * M;

        for (int j0 = 0; j0 < M; j0 += PH_QBATCH) {
            int nb = M - j0 < PH_QBATCH ? M - j0 : PH_QBATCH;
            /* gather each pixel's covering segment nodes into one flat list,
             * tagging every covering slot with that pixel's value. */
            int flat = 0;
            for (int b = 0; b < nb; b++) {
                int j = j0 + b;
                int clo = clamp_lo(j - R), chi = j + R > M - 1 ? M - 1 : j + R;
                qoff[b] = flat;
                int nc = ph_cover(clo, chi, qtree + flat);
                uint64_t v = xr[j];
                for (int t = 0; t < nc; t++) qval[flat + t] = v;
                flat += nc;
            }
            qoff[nb] = flat;
            /* evaluate all covering nodes, overlapping PH_QBATCH descents. */
            for (int s = 0; s < flat; s += PH_QBATCH) {
                int cn = flat - s < PH_QBATCH ? flat - s : PH_QBATCH;
                ph_rank2_batch(qtree + s, qval + s, cn, qr2 + s);
            }
            for (int b = 0; b < nb; b++) {
                uint64_t r2 = 0;
                for (int t = qoff[b]; t < qoff[b + 1]; t++) r2 += qr2[t];
                int j = j0 + b;
                uint64_t area = (uint64_t)height * (uint64_t)widths[j];
                yr[j] = (pixel_t)((r2 * (G - 1)) / (2 * area));
            }
        }
    }

    free(g_arena); free(g_bkt); free(widths);
    g_arena = NULL; g_bkt = NULL;

    fprintf(stderr, "[partial] F=%d depth=%d peak_live_nodes=%zu (~%zu KB) for G=%llu\n",
            PF, g_depth, g_peak, (g_peak * (size_t)g_stride) >> 10,
            (unsigned long long)G);
}

void ahe_partial_hist_search(const pixel_t *restrict X, pixel_t *restrict Y) {
    PS = 4; PF = 1 << PS;       /* fan-out 16 */
    ph_run(X, Y);
}

void ahe_partial_hist_search_opt(const pixel_t *restrict X, pixel_t *restrict Y) {
    PS = 6; PF = 1 << PS;       /* fan-out 64, shallower tree */
    ph_run(X, Y);
}
