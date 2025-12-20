import java.io.BufferedReader;
import java.io.FileReader;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;

public class Utils {

    public static class Dataset {
        public double[][] X;
        public double[] Y;
    }

    public static Dataset load_data(String filename, boolean bias) {
        List<double[]> xList = new ArrayList<>();
        List<Double> yList = new ArrayList<>();

        try (BufferedReader br = new BufferedReader(new FileReader(filename))) {
            String line = br.readLine(); // Skip header

            while ((line = br.readLine()) != null) {
                // Split by whitespace
                String[] parts = line.trim().split("\\s+");
                
                // Logic from friend's code: determine columns based on filename
                int columns = 0;
                if (filename.equals("pizza_3_vars.txt") || filename.equals("police.txt")) {
                    columns = 3;
                }

                double[] row = new double[bias ? columns + 1 : columns];
                int colIndex = 0;

                if (bias) {
                    row[colIndex++] = 1.0;
                }

                for (int i = 0; i < columns; i++) {
                    row[colIndex++] = Double.parseDouble(parts[i]);
                }
                xList.add(row);
                
                // The last element is Y
                yList.add(Double.parseDouble(parts[columns]));
            }
        } catch (IOException e) {
            System.err.println("Error reading file: " + e.getMessage());
        }

        Dataset data = new Dataset();
        data.X = xList.toArray(new double[0][]);
        data.Y = yList.stream().mapToDouble(d -> d).toArray();
        return data;
    }

    public static void print_vector(double[] vec) {
        for (double val : vec) {
            System.out.print(val + " ");
        }
        System.out.println();
    }

    public static double sigmoid(double z) {
        return 1.0 / (1.0 + Math.exp(-z));
    }
}