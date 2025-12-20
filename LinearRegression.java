public class LinearRegression {

    public static double predict_mr(double[] x, double[] w) {
        double prediction = 0.0;
        for (int i = 0; i < x.length; ++i) {
            prediction += x[i] * w[i];
        }
        return prediction;
    }

    public static double loss_mr(double[][] X, double[] Y, double[] w) {
        double total_loss = 0.0;
        for (int i = 0; i < X.length; ++i) {
            double p = predict_mr(X[i], w);
            total_loss += (p - Y[i]) * (p - Y[i]);
        }
        return total_loss / X.length;
    }

    public static double[] gradient_mr(double[][] X, double[] Y, double[] w) {
        double[] grad = new double[w.length];
        for (int j = 0; j < w.length; ++j) {
            double error = 0.0;
            for (int i = 0; i < X.length; ++i) {
                error += (predict_mr(X[i], w) - Y[i]) * X[i][j];
            }
            grad[j] = 2 * error / X.length;
        }
        return grad;
    }

    public static double[] train_mr(double[][] X, double[] Y, int iterations, double lr) {
        double[] w = new double[X[0].length]; // Initialize to 0.0
        
        for (int i = 0; i < iterations; ++i) {
            if (i % 1000 == 0) {
                System.out.printf("Iteration %d => Loss: %.6f%n", i, loss_mr(X, Y, w));
            }
            double[] grad = gradient_mr(X, Y, w);
            for (int j = 0; j < w.length; ++j) {
                w[j] -= grad[j] * lr;
            }
        }
        return w;
    }

    // This replicates the main() found in multiple_regression.cpp
    public static void run() {
        System.out.println("--- Running Multiple Regression ---");
        Utils.Dataset data = Utils.load_data("pizza_3_vars.txt", true);

        double[] w = train_mr(data.X, data.Y, 100000, 0.001);

        System.out.print("\nWeights: ");
        Utils.print_vector(w);

        System.out.println("\nA few predictions:");
        for (int i = 0; i < 5 && i < data.X.length; ++i) {
            System.out.printf("X[%d] -> %.6f (label: %.2f)%n", 
                i, predict_mr(data.X[i], w), data.Y[i]);
        }
    }
}