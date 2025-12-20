public class LogisticRegression {

    public static double forward_lr(double[] x, double[] w) {
        double weighted_sum = 0.0;
        for (int i = 0; i < x.length; ++i) {
            weighted_sum += x[i] * w[i];
        }
        return Utils.sigmoid(weighted_sum);
    }

    public static double[] classify_lr(double[][] X, double[] w) {
        double[] classifications = new double[X.length];
        for (int i = 0; i < X.length; i++) {
            classifications[i] = Math.round(forward_lr(X[i], w));
        }
        return classifications;
    }

    public static double loss_lr(double[][] X, double[] Y, double[] w) {
        double total_loss = 0.0;
        for (int i = 0; i < X.length; ++i) {
            double y_hat = forward_lr(X[i], w);
            // Protect against log(0)
            y_hat = Math.max(1e-15, Math.min(1 - 1e-15, y_hat));
            total_loss += Y[i] * Math.log(y_hat) + (1 - Y[i]) * Math.log(1 - y_hat);
        }
        return -total_loss / X.length;
    }

    public static double[] gradient_lr(double[][] X, double[] Y, double[] w) {
        double[] grad = new double[w.length];
        for (int j = 0; j < w.length; ++j) {
            double error = 0.0;
            for (int i = 0; i < X.length; ++i) {
                error += (forward_lr(X[i], w) - Y[i]) * X[i][j];
            }
            grad[j] = error / X.length;
        }
        return grad;
    }

    public static double[] train_lr(double[][] X, double[] Y, int iterations, double lr) {
        double[] w = new double[X[0].length]; // Init to 0.0
        
        for (int i = 0; i < iterations; ++i) {
            if (i % 1000 == 0) {
                System.out.printf("Iteration %d => Loss: %.6f%n", i, loss_lr(X, Y, w));
            }
            double[] grad = gradient_lr(X, Y, w);
            for (int j = 0; j < w.length; ++j) {
                w[j] -= grad[j] * lr;
            }
        }
        return w;
    }

    public static void test_lr(double[][] X, double[] Y, double[] w) {
        double correct_results = 0;
        double[] classifications = classify_lr(X, w);
        for (int i = 0; i < Y.length; ++i) {
            if (classifications[i] == Y[i]) {
                correct_results++;
            }
        }
        double success_percent = correct_results * 100 / X.length;
        System.out.printf("\nSuccess: %.0f/%d (%.6f%%)%n", correct_results, X.length, success_percent);
    }

    // This replicates the main() found in logistic_regression.cpp
    public static void run() {
        System.out.println("\n--- Running Logistic Regression ---");
        Utils.Dataset data = Utils.load_data("police.txt", true);

        double[] w = train_lr(data.X, data.Y, 10000, 0.001);

        test_lr(data.X, data.Y, w);
    }
}