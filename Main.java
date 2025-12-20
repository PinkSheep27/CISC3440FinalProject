public class Main {
    public static void main(String[] args) {
        // Run Multiple Regression (pizza_3_vars.txt)
        LinearRegression.run();

        // Run Logistic Regression (police.txt)
        LogisticRegression.run();
        System.out.println();

        // Run Mnist Image Recognition (data folder)
        MnistClassifier.run();
    }
}