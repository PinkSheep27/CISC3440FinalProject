import java.io.File;

public class MnistClassifier {

    // --- Math Functions (Manual Array Implementation) ---

    // Ports 'sigmoid'
    public static void sigmoid(double[] z) {
        for (int i = 0; i < z.length; i++) {
            z[i] = 1.0 / (1.0 + Math.exp(-z[i]));
        }
    }

    // Ports 'forward'
    // Returns the result matrix data array
    public static double[] forward(MnistLoader.Matrix X, double[] w, int wCols) {
        // MatMul: X (N x D) * w (D x K) -> Result (N x K)
        int nSamples = X.rows;
        int nFeatures = X.cols;
        int nClasses = wCols;

        double[] result = new double[nSamples * nClasses];

        // Cache-friendly loop order (i, k, j) roughly
        for (int i = 0; i < nSamples; i++) {
            for (int k = 0; k < nFeatures; k++) {
                double xVal = X.data[i * nFeatures + k];
                
                // Sparse optimization: if pixel is 0, skip
                if (xVal == 0) continue; 

                for (int j = 0; j < nClasses; j++) {
                    result[i * nClasses + j] += xVal * w[k * nClasses + j];
                }
            }
        }
        
        // Apply Sigmoid in-place
        sigmoid(result);
        return result;
    }

    // Ports 'classify'
    public static int[] classify(MnistLoader.Matrix X, double[] w, int wCols) {
        double[] y_hat = forward(X, w, wCols);
        int[] predictions = new int[X.rows];
        int nClasses = wCols;

        for (int i = 0; i < X.rows; i++) {
            int maxIdx = 0;
            double maxVal = y_hat[i * nClasses + 0];
            for (int j = 1; j < nClasses; j++) {
                double val = y_hat[i * nClasses + j];
                if (val > maxVal) {
                    maxVal = val;
                    maxIdx = j;
                }
            }
            predictions[i] = maxIdx;
        }
        return predictions;
    }

    // Ports 'loss'
    public static double loss(MnistLoader.Matrix X, MnistLoader.Matrix Y, double[] w) {
        double[] y_hat = forward(X, w, Y.cols);
        double totalLoss = 0.0;
        
        for (int i = 0; i < y_hat.length; i++) {
            double p = y_hat[i];
            // Clamp to avoid log(0)
            p = Math.max(1e-15, Math.min(1 - 1e-15, p));
            double y = Y.data[i];
            
            totalLoss += y * Math.log(p) + (1 - y) * Math.log(1 - p);
        }
        return -totalLoss / X.rows;
    }

    // Ports 'gradient'
    public static double[] gradient(MnistLoader.Matrix X, MnistLoader.Matrix Y, double[] w) {
        double[] y_hat = forward(X, w, Y.cols);
        int nSamples = X.rows;
        int nFeatures = X.cols;
        int nClasses = Y.cols;

        // Calculate (y_hat - Y)
        for (int i = 0; i < y_hat.length; i++) {
            y_hat[i] -= Y.data[i];
        }
        double[] error = y_hat; // alias

        // Gradient = X.T * error / N
        double[] grad = new double[nFeatures * nClasses];

        for (int i = 0; i < nSamples; i++) {
            for (int j = 0; j < nFeatures; j++) {
                double xVal = X.data[i * nFeatures + j];
                if (xVal == 0) continue;

                for (int k = 0; k < nClasses; k++) {
                    grad[j * nClasses + k] += xVal * error[i * nClasses + k];
                }
            }
        }

        // Divide by N
        for (int i = 0; i < grad.length; i++) {
            grad[i] /= nSamples;
        }
        return grad;
    }

    // Ports 'report'
    public static void report(int iteration, MnistLoader.Matrix X_train, MnistLoader.Matrix Y_train,
                              MnistLoader.Matrix X_test, int[] Y_test_labels, double[] w) {
        
        int[] predictions = classify(X_test, w, 10);
        int matches = 0;
        for(int i=0; i<predictions.length; i++) {
            if(predictions[i] == Y_test_labels[i]) matches++;
        }
        
        double accuracy = (double) matches * 100.0 / Y_test_labels.length;
        double currentLoss = loss(X_train, Y_train, w);
        
        System.out.printf("%d - Loss: %.20f, %.2f%%%n", iteration, currentLoss, accuracy);
    }

    // Ports 'train'
    public static double[] train(MnistLoader.Matrix X_train, MnistLoader.Matrix Y_train, 
                                 MnistLoader.Matrix X_test, int[] Y_test_labels, 
                                 int iterations, double lr) {
        int nFeatures = X_train.cols;
        int nClasses = Y_train.cols;
        
        // Initialize weights to 0
        double[] w = new double[nFeatures * nClasses];

        for (int i = 0; i < iterations; i++) {
            report(i, X_train, Y_train, X_test, Y_test_labels, w);
            double[] grad = gradient(X_train, Y_train, w);
            
            // Update w -= grad * lr
            for (int j = 0; j < w.length; j++) {
                w[j] -= grad[j] * lr;
            }
        }
        report(iterations, X_train, Y_train, X_test, Y_test_labels, w);
        return w;
    }

    public static void run() {
        System.out.println("--- Running Multiple Regression ---");
        // Hardcoded paths mimicking the structure in mnist.py
        String trainImgsPath = "data/train-images-idx3-ubyte.gz";
        String trainLblsPath = "data/train-labels-idx1-ubyte.gz";
        String testImgsPath  = "data/t10k-images-idx3-ubyte.gz";
        String testLblsPath  = "data/t10k-labels-idx1-ubyte.gz";

        // Validate paths
        if(!new File(trainImgsPath).exists()) {
            System.err.println("Error: Could not find MNIST files at: " + trainImgsPath);
            System.err.println("Please adjust the paths in MnistClassifier.java main()");
            return;
        }

        // 1. Load Data
        MnistLoader.Matrix X_train = MnistLoader.loadImages(trainImgsPath);
        int[] Y_train_labels = MnistLoader.loadLabels(trainLblsPath);
        MnistLoader.Matrix Y_train = MnistLoader.oneHotEncode(Y_train_labels);

        MnistLoader.Matrix X_test = MnistLoader.loadImages(testImgsPath);
        int[] Y_test_labels = MnistLoader.loadLabels(testLblsPath);
        // We don't need One-Hot for Y_test in the report function (it uses raw labels)

        // 2. Train
        // Parameters from python script: 200 iterations, 1e-5 learning rate
        System.out.println("Starting training...");
        train(X_train, Y_train, X_test, Y_test_labels, 200, 1e-5);
    }
}