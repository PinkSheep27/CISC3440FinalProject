import java.io.*;
import java.util.zip.GZIPInputStream;

public class MnistLoader {

    // Simple container to hold the matrix data and dimensions
    public static class Matrix {
        public double[] data; // 1D array representing 2D matrix
        public int rows;
        public int cols;

        public Matrix(int rows, int cols) {
            this.rows = rows;
            this.cols = cols;
            this.data = new double[rows * cols];
        }
    }

    /**
     * Ports 'load_images' and 'prepend_bias' from mnist.py
     * We merge them into one operation to keep memory consecutive and efficient.
     */
    public static Matrix loadImages(String filename) {
        try (DataInputStream dis = new DataInputStream(new GZIPInputStream(new FileInputStream(filename)))) {
            // Read headers (Big Endian integers)
            int magic = dis.readInt();
            int nImages = dis.readInt();
            int nRows = dis.readInt();
            int nCols = dis.readInt();

            System.out.printf("Loading %d images from %s...%n", nImages, filename);

            // Create matrix. Columns = pixels + 1 (for bias)
            // This ensures the +1 bias is physically next to the pixels in RAM.
            Matrix mat = new Matrix(nImages, (nRows * nCols) + 1);

            for (int i = 0; i < nImages; i++) {
                // Set Bias at the start of the row (Index 0)
                mat.data[i * mat.cols] = 1.0;

                // Read pixels into the rest of the row
                for (int j = 0; j < nRows * nCols; j++) {
                    // Java bytes are signed (-128 to 127). & 0xFF converts to unsigned (0-255)
                    int pixel = dis.readUnsignedByte();
                    // Normalize to 0-255 range if needed, usually passed as is or normalized later.
                    // The python script passes raw bytes, but usually dividing by 255 helps convergence.
                    // We will load as raw to match your python script exactly.
                    mat.data[i * mat.cols + (j + 1)] = pixel;
                }
            }
            return mat;

        } catch (IOException e) {
            throw new RuntimeException("Could not load images: " + e.getMessage());
        }
    }

    /**
     * Ports 'load_labels' from mnist.py
     * Returns raw integer labels first.
     */
    public static int[] loadLabels(String filename) {
        try (DataInputStream dis = new DataInputStream(new GZIPInputStream(new FileInputStream(filename)))) {
            dis.readInt(); // Magic
            int nLabels = dis.readInt();

            System.out.printf("Loading %d labels from %s...%n", nLabels, filename);

            int[] labels = new int[nLabels];
            for (int i = 0; i < nLabels; i++) {
                labels[i] = dis.readUnsignedByte();
            }
            return labels;

        } catch (IOException e) {
            throw new RuntimeException("Could not load labels: " + e.getMessage());
        }
    }

    /**
     * Ports 'one_hot_encode' from mnist.py
     */
    public static Matrix oneHotEncode(int[] labels) {
        int nLabels = labels.length;
        int nClasses = 10;
        
        Matrix mat = new Matrix(nLabels, nClasses); // Auto-filled with 0.0

        for (int i = 0; i < nLabels; i++) {
            int label = labels[i];
            // Set the specific index to 1.0
            mat.data[i * nClasses + label] = 1.0;
        }
        return mat;
    }
}