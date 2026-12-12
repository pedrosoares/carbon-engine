// batch_unpack: expand one packed upload into a static decode batch's tables.
//   stage  [nseg lengths][each table's words at its offset]
//   segs   per table 4 u64: destination, gather table, offset | kind << 32, width
//   kinds  0 copy u32; 1 repeat each word `width` times; 2/3 gather `width`-wide rows of a
//          2-/4-byte table at the uploaded indices.
// grid (x, nseg), any block size.
extern "C" __global__ void batch_unpack(const unsigned* stage, const unsigned long long* segs, int nseg) {
    const int s = blockIdx.y;
    if (s >= nseg) return;
    const unsigned long long dst = segs[4 * s], table = segs[4 * s + 1], ok = segs[4 * s + 2];
    const long w = (long)segs[4 * s + 3];
    const unsigned kind = (unsigned)(ok >> 32);
    const unsigned* src = stage + (unsigned)ok;
    const long len = stage[s];
    const long total = kind == 0 ? len : len * w;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long)gridDim.x * blockDim.x) {
        if (kind == 0) {
            ((unsigned*)dst)[i] = src[i];
        } else if (kind == 1) {
            ((unsigned*)dst)[i] = src[i / w];
        } else if (kind == 2) {
            ((unsigned short*)dst)[i] = ((const unsigned short*)table)[(long)src[i / w] * w + i % w];
        } else {
            ((unsigned*)dst)[i] = ((const unsigned*)table)[(long)src[i / w] * w + i % w];
        }
    }
}
