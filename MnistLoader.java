import java.io.*;
import java.util.zip.GZIPInputStream;

public class MnistLoader {
    public static class Matrix {
        public double[] data;
        public int rows;
        public int cols;

        public Matrix(int rows, int cols) {
            this.rows = rows;
            this.cols = cols;
            this.data = new double[rows * cols];
        }
    }

    public static Matrix loadImages(String filename) {
        try (DataInputStream dis = new DataInputStream(new GZIPInputStream(new FileInputStream(filename)))) {
            int magic = dis.readInt();
            int nImages = dis.readInt();
            int nRows = dis.readInt();
            int nCols = dis.readInt();

            System.out.printf("Loading %d images from %s...%n", nImages, filename);

            Matrix mat = new Matrix(nImages, (nRows * nCols) + 1);

            for (int i = 0; i < nImages; i++) {
                mat.data[i * mat.cols] = 1.0;

                for (int j = 0; j < nRows * nCols; j++) {
                    int pixel = dis.readUnsignedByte();
                    mat.data[i * mat.cols + (j + 1)] = pixel;
                }
            }
            return mat;

        } catch (IOException e) {
            throw new RuntimeException("Could not load images: " + e.getMessage());
        }
    }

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

    public static Matrix oneHotEncode(int[] labels) {
        int nLabels = labels.length;
        int nClasses = 10;
        
        Matrix mat = new Matrix(nLabels, nClasses);

        for (int i = 0; i < nLabels; i++) {
            int label = labels[i];
            mat.data[i * nClasses + label] = 1.0;
        }
        return mat;
    }
}