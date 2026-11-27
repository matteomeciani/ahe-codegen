/*
 * sparse multi-level radix-tree AHE kernel (the "B log G" variant).
 *
 * the window histogram is a radix tree of fan-out F = 2^ST_S over [0, G), depth
 * d = ceil(log_F G). each node holds F child-subtree counts.  only populated
 * nodes are stored (chained hash + free list + GC when a node empties), so the
 * footprint is O(window values * d) ~ O(B^2 * log G), independent of G; the
 * dense O(G) window histogram would be 8 GB at G = 2^31, this is a few KB.
 *
 * per output pixel: a sliding-window update of O(B) inserts/removes (each O(d))
 * plus one rank query of O(d * F), so O(N*M*B*log G) overall.  output matches
 * the dense kernels exactly (same integer scaling).
 *
 * compile-time params (shared with klevel_bench.c): KB_N, KB_M, KB_R, KB_G,
 * KB_PIXEL. entry point is ahe_sparse_tree(X, Y).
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

#define ST_S 4                 /* fan-out log2 */
#define ST_F (1 << ST_S)       /* fan-out = 16 */
#define ST_HBITS 15            /* hash buckets = 32768 */
#define ST_HSIZE (1u << ST_HBITS)

typedef struct StNode {
    uint64_t key;              /* (level << 56) | node_index */
    uint32_t total;            /* sum of cnt[] (for GC) */
    uint32_t cnt[ST_F];        /* child subtree counts */
    struct StNode *next;       /* hash chain */
} StNode;

/* Reported so the harness/driver can show memory stays bounded vs G. */
size_t ahe_sparse_peak_nodes = 0;

static StNode **g_buckets;
static StNode *g_freelist;
static size_t g_live_nodes;
static int g_depth;

static inline size_t st_hash(uint64_t key) {
    return (size_t)((key * 0x9E3779B97F4A7C15ull) >> (64 - ST_HBITS));
}

static StNode *st_get(uint64_t key) {
    for (StNode *p = g_buckets[st_hash(key)]; p; p = p->next)
        if (p->key == key) return p;
    return NULL;
}

static StNode *st_get_or_create(uint64_t key) {
    size_t h = st_hash(key);
    for (StNode *p = g_buckets[h]; p; p = p->next)
        if (p->key == key) return p;
    StNode *nd = g_freelist;
    if (nd) g_freelist = nd->next;
    else nd = (StNode *)malloc(sizeof(StNode));
    if (!nd) abort();
    nd->key = key;
    nd->total = 0;
    memset(nd->cnt, 0, sizeof(nd->cnt));
    nd->next = g_buckets[h];
    g_buckets[h] = nd;
    if (++g_live_nodes > ahe_sparse_peak_nodes) ahe_sparse_peak_nodes = g_live_nodes;
    return nd;
}

static void st_free(uint64_t key) {
    size_t h = st_hash(key);
    StNode **pp = &g_buckets[h];
    while (*pp && (*pp)->key != key) pp = &(*pp)->next;
    StNode *nd = *pp;
    if (!nd) return;
    *pp = nd->next;
    nd->next = g_freelist;
    g_freelist = nd;
    g_live_nodes--;
}

static inline uint64_t st_key(int level, uint64_t idx) {
    return ((uint64_t)level << 56) | idx;
}

static void st_insert(uint64_t v) {
    for (int L = 0; L < g_depth; L++) {
        uint64_t idx = v >> (ST_S * (L + 1));
        int child = (int)((v >> (ST_S * L)) & (ST_F - 1));
        StNode *nd = st_get_or_create(st_key(L, idx));
        nd->cnt[child]++;
        nd->total++;
    }
}

static void st_remove(uint64_t v) {
    for (int L = 0; L < g_depth; L++) {
        uint64_t idx = v >> (ST_S * (L + 1));
        int child = (int)((v >> (ST_S * L)) & (ST_F - 1));
        uint64_t key = st_key(L, idx);
        StNode *nd = st_get(key);
        /* node must exist (v is in the window) */
        nd->cnt[child]--;
        if (--nd->total == 0) st_free(key);
    }
}

/* r2 = 2 * #{window < v} + #{window == v}, matching the dense kernels. */
static uint64_t st_rank2(uint64_t v) {
    uint64_t below = 0, eq = 0;
    for (int L = 0; L < g_depth; L++) {
        uint64_t idx = v >> (ST_S * (L + 1));
        int child = (int)((v >> (ST_S * L)) & (ST_F - 1));
        StNode *nd = st_get(st_key(L, idx));
        if (!nd) continue;
        for (int c = 0; c < child; c++) below += nd->cnt[c];
        if (L == 0) eq = nd->cnt[child];
    }
    return 2 * below + eq;
}

static inline int clamp_lo(int x) { return x < 0 ? 0 : x; }

void ahe_sparse_tree(const pixel_t *restrict X, pixel_t *restrict Y) {
    g_depth = 0;
    for (uint64_t cov = 1; cov < G; cov <<= ST_S) g_depth++;
    if (g_depth == 0) g_depth = 1;
    g_buckets = (StNode **)calloc(ST_HSIZE, sizeof(StNode *));
    g_freelist = NULL;
    g_live_nodes = 0;
    ahe_sparse_peak_nodes = 0;

    int *heights = (int *)malloc((size_t)N * sizeof(int));
    int *widths = (int *)malloc((size_t)M * sizeof(int));
    if (!g_buckets || !heights || !widths) abort();
    for (int i = 0; i < N; i++) {
        int lo = clamp_lo(i - R), hi = i + R > N - 1 ? N - 1 : i + R;
        heights[i] = hi - lo + 1;
    }
    for (int j = 0; j < M; j++) {
        int lo = clamp_lo(j - R), hi = j + R > M - 1 ? M - 1 : j + R;
        widths[j] = hi - lo + 1;
    }

    /* Window for pixel (0,0): rows [0..R], cols [0..R] (clamped). */
    {
        int rhi = R > N - 1 ? N - 1 : R, chi = R > M - 1 ? M - 1 : R;
        for (int r = 0; r <= rhi; r++)
            for (int c = 0; c <= chi; c++) st_insert(X[(size_t)r * M + c]);
    }

    int j = 0, dir = 1;
    for (int i = 0; i < N; i++) {
        /* emit (i, j) */
        {
            uint64_t area = (uint64_t)heights[i] * (uint64_t)widths[j];
            uint64_t r2 = st_rank2(X[(size_t)i * M + j]);
            Y[(size_t)i * M + j] = (pixel_t)((r2 * (G - 1)) / (2 * area));
        }
        for (int step = 1; step < M; step++) {
            int add_col = (dir > 0) ? (j + R + 1) : (j - R - 1);
            int rm_col = (dir > 0) ? (j - R) : (j + R);
            int rlo = clamp_lo(i - R), rhi = i + R > N - 1 ? N - 1 : i + R;
            if (add_col >= 0 && add_col < M)
                for (int r = rlo; r <= rhi; r++) st_insert(X[(size_t)r * M + add_col]);
            if (rm_col >= 0 && rm_col < M)
                for (int r = rlo; r <= rhi; r++) st_remove(X[(size_t)r * M + rm_col]);
            j += dir;
            uint64_t area = (uint64_t)heights[i] * (uint64_t)widths[j];
            uint64_t r2 = st_rank2(X[(size_t)i * M + j]);
            Y[(size_t)i * M + j] = (pixel_t)((r2 * (G - 1)) / (2 * area));
        }
        /* vertical advance: swap row (i-R) for (i+R+1) over cols [j-R..j+R] */
        if (i + 1 < N) {
            int add_row = i + R + 1, rm_row = i - R;
            int clo = clamp_lo(j - R), chi = j + R > M - 1 ? M - 1 : j + R;
            if (add_row < N)
                for (int c = clo; c <= chi; c++) st_insert(X[(size_t)add_row * M + c]);
            if (rm_row >= 0)
                for (int c = clo; c <= chi; c++) st_remove(X[(size_t)rm_row * M + c]);
            dir = -dir;
        }
    }

    /* free all live nodes */
    for (size_t b = 0; b < ST_HSIZE; b++) {
        StNode *p = g_buckets[b];
        while (p) { StNode *nx = p->next; free(p); p = nx; }
    }
    for (StNode *p = g_freelist; p;) { StNode *nx = p->next; free(p); p = nx; }
    free(g_buckets); free(heights); free(widths);
    g_buckets = NULL; g_freelist = NULL;

    fprintf(stderr, "[sparse] depth=%d peak_live_nodes=%zu (~%zu KB) for G=%llu\n",
            g_depth, ahe_sparse_peak_nodes,
            (ahe_sparse_peak_nodes * sizeof(StNode)) >> 10,
            (unsigned long long)G);
}
