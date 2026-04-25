package com.wineml;

import org.apache.spark.ml.PipelineModel;
import org.apache.spark.ml.evaluation.MulticlassClassificationEvaluator;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.SparkSession;
import org.apache.spark.sql.types.DataTypes;
import org.apache.spark.sql.types.StructField;
import org.apache.spark.sql.types.StructType;

public class WinePredictor {

    private static StructType buildSchema() {
        return DataTypes.createStructType(new StructField[]{
            DataTypes.createStructField("fixed_acidity",        DataTypes.DoubleType, false),
            DataTypes.createStructField("volatile_acidity",     DataTypes.DoubleType, false),
            DataTypes.createStructField("citric_acid",          DataTypes.DoubleType, false),
            DataTypes.createStructField("residual_sugar",       DataTypes.DoubleType, false),
            DataTypes.createStructField("chlorides",            DataTypes.DoubleType, false),
            DataTypes.createStructField("free_sulfur_dioxide",  DataTypes.DoubleType, false),
            DataTypes.createStructField("total_sulfur_dioxide", DataTypes.DoubleType, false),
            DataTypes.createStructField("density",              DataTypes.DoubleType, false),
            DataTypes.createStructField("pH",                   DataTypes.DoubleType, false),
            DataTypes.createStructField("sulphates",            DataTypes.DoubleType, false),
            DataTypes.createStructField("alcohol",              DataTypes.DoubleType, false),
            DataTypes.createStructField("label",                DataTypes.DoubleType, false)
        });
    }

    public static void main(String[] args) throws Exception {

        if (args.length < 2) {
            System.err.println("Usage: WinePredictor <testCsvPath> <modelPath>");
            System.exit(1);
        }
        String testPath  = args[0];
        String modelPath = args[1];

        SparkSession spark = SparkSession.builder()
            .appName("WineQualityPredictor")
            .master("local[*]")   // single-node; overridden by spark-submit --master on cluster
            .getOrCreate();

        spark.sparkContext().setLogLevel("WARN");

        // ── Load test data ────────────────────────────────────────────────────
        Dataset<Row> testData = spark.read()
            .format("csv")
            .option("header", "true")
            .option("sep", ";")
            .option("quote", "\"")
            .option("mode", "DROPMALFORMED")
            .schema(buildSchema())
            .load(testPath);

        // ── Load saved model ──────────────────────────────────────────────────
        PipelineModel model = PipelineModel.load(modelPath);

        // ── Predict ───────────────────────────────────────────────────────────
        Dataset<Row> predictions = model.transform(testData);

        // ── Evaluate ──────────────────────────────────────────────────────────
        MulticlassClassificationEvaluator evaluator = new MulticlassClassificationEvaluator()
            .setLabelCol("label")
            .setPredictionCol("prediction")
            .setMetricName("f1");

        double f1 = evaluator.evaluate(predictions);

        System.out.println("=======================================================");
        System.out.printf ("F1 Score: %.4f%n", f1);
        System.out.println("=======================================================");

        spark.stop();
    }
}
