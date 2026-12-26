import java.io.IOException;
import java.util.Arrays;
import java.util.Locale;

public class CircularBlurThreaded {
    public static void main(String[] args) throws IOException, InterruptedException {
        if (args.length != 1) {
            System.err.println("Usage: java CircularBlurThreaded <input image>");
            return;
        }

        int[][] pixels = CircularBlur.readPixels(args[0]);
        int[] threadCounts = {1, 2, 4, 8};
        System.out.printf(Locale.ROOT, "Image: %d x %d pixels%n", pixels[0].length, pixels.length);
        System.out.println("Threads | " + CircularBlur.BENCHMARK_COLUMNS);

        for (int radius : CircularBlur.BENCHMARK_RADII) {
            int[][] reference = CircularBlur.blur(pixels, radius);
            int[][] result = reference;
            for (int threads : threadCounts) {
                result = benchmarkRadius(pixels, radius, threads, reference);
            }
            String outputPath = CircularBlur.benchmarkOutputPath(args[0], "-threaded-blur-r" + radius + ".png");
            CircularBlur.savePng(result, outputPath);
        }
    }

    private static int[][] benchmarkRadius(int[][] pixels, int radius, int threads, int[][] reference)
            throws InterruptedException {
        int[][] result = blurThreaded(pixels, radius, threads);
        double[] times = new double[3];
        for (int trial = 0; trial < times.length; trial++) {
            long start = System.nanoTime();
            result = blurThreaded(pixels, radius, threads);
            times[trial] = (System.nanoTime() - start) / 1_000_000.0;
            if (!Arrays.deepEquals(reference, result)) {
                throw new IllegalStateException("Blur differs from the sequential result at radius " + radius);
            }
        }

        System.out.printf(Locale.ROOT, "%7d | ", threads);
        CircularBlur.printTrials(radius, times);
        return result;
    }

    private static int[][] blurThreaded(int[][] pixels, int radius, int threadCount)
            throws InterruptedException {
        int height = pixels.length;
        int[][] result = new int[height][pixels[0].length];
        int[] halfWidths = CircularBlur.diskHalfWidths(radius, height);
        Thread[] workers = new Thread[threadCount];

        for (int worker = 0; worker < threadCount; worker++) {
            int firstRow = (int) ((long) height * worker / threadCount);
            int endRow = (int) ((long) height * (worker + 1) / threadCount);
            workers[worker] = new Thread(() ->
                    CircularBlur.blurRows(pixels, result, radius, halfWidths, firstRow, endRow));
            workers[worker].start();
        }
        for (Thread worker : workers) {
            worker.join();
        }
        return result;
    }
}
