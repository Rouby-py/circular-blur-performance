__kernel void circularBlur(__global const uchar* input, __global uchar* output,
                           __constant const int* halfWidths, int width, int height, int radius) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) {
        return;
    }

    uint3 sum = (uint3)(0);
    uint count = 0;
    for (int row = max(0, y - radius); row <= min(height - 1, y + radius); ++row) {
        const int halfWidth = halfWidths[abs(row - y)];
        const int left = max(0, x - halfWidth);
        const int right = min(width - 1, x + halfWidth);
        const int rowStart = row * width;
        for (int column = left; column <= right; ++column) {
            sum += convert_uint3(vload3(rowStart + column, input));
        }
        count += right - left + 1;
    }
    vstore3(convert_uchar3(sum / count), y * width + x, output);
}
