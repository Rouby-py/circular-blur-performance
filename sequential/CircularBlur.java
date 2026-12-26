import java.awt.image.BufferedImage;
import java.io.File;
import java.io.IOException;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Locale;
import javax.imageio.ImageIO;

public class CircularBlur {
    static final int[] BENCHMARK_RADII = {7, 11, 15};
    static final String BENCHMARK_COLUMNS =
            "Radius | Trial 1 (ms) | Trial 2 (ms) | Trial 3 (ms) | Median (ms) | Min-max (ms)";

    public static void main(String[] args) throws IOException {
        if (args.length == 1) {
            benchmark(args[0]);
            return;
        }
        if (args.length != 3) {
            printUsage();
            return;
        }

        int radius;
        try {
            radius = Integer.parseInt(args[1]);
        } catch (NumberFormatException exception) {
            printUsage();
            return;
        }
        if (radius < 0) {
            printUsage();
            return;
        }

        int[][] pixels = readPixels(args[0]);

        blur(pixels, radius);
        long start = System.nanoTime();
        int[][] blurred = blur(pixels, radius);
        long elapsed = System.nanoTime() - start;

        savePng(blurred, args[2]);
        System.out.printf(Locale.ROOT, "Runtime: %.3f ms%n", elapsed / 1_000_000.0);
    }

    private static void printUsage() {
        System.err.println("Benchmark: java CircularBlur.java <input image>");
        System.err.println("Usage: java CircularBlur.java <input image> <radius in pixels> <output.png>");
    }

    private static void benchmark(String inputPath) throws IOException {
        int[][] pixels = readPixels(inputPath);
        System.out.printf(Locale.ROOT, "Image: %d x %d pixels%n", pixels[0].length, pixels.length);
        System.out.println(BENCHMARK_COLUMNS);

        for (int radius : BENCHMARK_RADII) {
            int[][] reference = blur(pixels, radius);
            double[] times = new double[3];
            for (int trial = 0; trial < times.length; trial++) {
                long start = System.nanoTime();
                int[][] result = blur(pixels, radius);
                times[trial] = (System.nanoTime() - start) / 1_000_000.0;
                if (!Arrays.deepEquals(reference, result)) {
                    throw new IllegalStateException("Blur result changed between runs at radius " + radius);
                }
            }
            printTrials(radius, times);
            savePng(reference, benchmarkOutputPath(inputPath, "-blur-r" + radius + ".png"));
        }
    }

    static String benchmarkOutputPath(String inputPath, String suffix) {
        Path input = Path.of(inputPath);
        String name = input.getFileName().toString();
        int extension = name.lastIndexOf('.');
        String baseName = extension > 0 ? name.substring(0, extension) : name;
        return input.resolveSibling(baseName + suffix).toString();
    }

    static void savePng(int[][] pixels, String path) throws IOException {
        int width = pixels[0].length;
        BufferedImage image = new BufferedImage(width, pixels.length, BufferedImage.TYPE_INT_RGB);
        for (int y = 0; y < pixels.length; y++) {
            image.setRGB(0, y, width, 1, pixels[y], 0, width);
        }
        ImageIO.write(image, "png", new File(path));
    }

    static void printTrials(int radius, double[] times) {
        double[] sorted = times.clone();
        Arrays.sort(sorted);
        System.out.printf(Locale.ROOT, "%6d | %12.3f | %12.3f | %12.3f | %11.3f | %.3f-%.3f%n",
                          radius, times[0], times[1], times[2], sorted[1], sorted[0], sorted[2]);
    }

    static int[][] readPixels(String path) throws IOException {
        BufferedImage input = ImageIO.read(new File(path));
        if (input == null) {
            throw new IOException("Unsupported image: " + path);
        }

        int width = input.getWidth();
        int height = input.getHeight();
        int[][] pixels = new int[height][width];
        for (int y = 0; y < height; y++) {
            input.getRGB(0, y, width, 1, pixels[y], 0, width);
        }
        return pixels;
    }

    static int[][] blur(int[][] pixels, int radius) {
        int[][] result = new int[pixels.length][pixels[0].length];
        int[] halfWidths = diskHalfWidths(radius, pixels.length);
        blurRows(pixels, result, radius, halfWidths, 0, pixels.length);
        return result;
    }

    static int[] diskHalfWidths(int radius, int height) {
        int maxRowOffset = Math.min(radius, height - 1);
        int[] halfWidths = new int[maxRowOffset + 1];
        long radiusSquared = (long) radius * radius;
        for (int offset = 0; offset <= maxRowOffset; offset++) {
            long remaining = radiusSquared - (long) offset * offset;
            int halfWidth = (int) Math.sqrt(remaining);
            if ((long) halfWidth * halfWidth > remaining) {
                halfWidth--;
            }
            halfWidths[offset] = halfWidth;
        }
        return halfWidths;
    }

    static void blurRows(int[][] pixels, int[][] result, int radius, int[] halfWidths,
                         int firstRow, int endRow) {
        int height = pixels.length;
        int width = pixels[0].length;
        for (int y = firstRow; y < endRow; y++) {
            int top = Math.max(0, y - radius);
            int bottom = y + Math.min(radius, height - 1 - y);
            for (int x = 0; x < width; x++) {
                long redSum = 0;
                long greenSum = 0;
                long blueSum = 0;
                long count = 0;
                for (int row = top; row <= bottom; row++) {
                    int halfWidth = halfWidths[Math.abs(row - y)];
                    int left = Math.max(0, x - halfWidth);
                    int right = x + Math.min(halfWidth, width - 1 - x);
                    for (int column = left; column <= right; column++) {
                        int rgb = pixels[row][column];
                        redSum += (rgb >>> 16) & 255;
                        greenSum += (rgb >>> 8) & 255;
                        blueSum += rgb & 255;
                    }
                    count += right - left + 1;
                }
                int red = (int) (redSum / count);
                int green = (int) (greenSum / count);
                int blue = (int) (blueSum / count);
                result[y][x] = 0xff000000 | (red << 16) | (green << 8) | blue;
            }
        }
    }
}
