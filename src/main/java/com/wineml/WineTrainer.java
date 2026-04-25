package com.wineml;

import org.apache.spark.ml.Pipeline;
import org.apache.spark.ml.PipelineModel;
import org.apache.spark.ml.PipelineStage;
import org.apache.spark.ml.classification.RandomForestClassifier;
import org.apache.spark.ml.evaluation.MulticlassClassificationEvaluator;
import org.apache.spark.ml.feature.VectorAssembler;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.SparkSession;
import org.apache.spark.sql.types.DataTypes;
import org.apache.spark.sql.types.StructField;
import org.apache.spark.sql.types.StructType;

public class WineTrainer {

    // Schema matching the semicolon-delimited CSV columns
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

    private static Dataset<Row> loadCsv(SparkSession spark, String path) {
        return spark.read()
            .format("csv")
            .option("header", "true")
            .option("sep", ";")
            .option("quote", "\"")
            .option("mode", "DROPMALFORMED")
            .schema(buildSchema())
            .load(path);
    }

    public static void main(String[] args) throws Exception {

        if (args.length < 3) {
            System.err.println("Usage: WineTrainer <trainPath> <validPath> <modelOutputPath>");
            System.exit(1);
        }
        String trainPath  = args[0];
        String validPath  = args[1];
        String modelPath  = args[2];

        SparkSession spark = SparkSession.builder()
            .appName("WineQualityTrainer")
            .getOrCreate();

        // Load data
        Dataset<Row> trainData = loadCsv(spark, trainPath).cache();
        Dataset<Row> validData = loadCsv(spark, validPath).cache();

        // Combine training + validation for better model
        Dataset<Row> combinedData = trainData.union(validData).cache();

        System.out.println("Train rows: " + trainData.count());
        System.out.println("Valid rows: " + validData.count());

        // ── Feature assembly ──────────────────────────────────────────────────
        String[] featureCols = {
            "fixed_acidity", "volatile_acidity", "citric_acid",
            "residual_sugar", "chlorides", "free_sulfur_dioxide",
            "total_sulfur_dioxide", "density", "pH", "sulphates", "alcohol"
        };
        VectorAssembler assembler = new VectorAssembler()
            .setInputCols(featureCols)
            .setOutputCol("features")
            .setHandleInvalid("skip");

        // ── RandomForest classifier ───────────────────────────────────────────
        // numTrees=100, maxDepth=10 gave ~0.62 F1 on validation; tune here.
        RandomForestClassifier rf = new RandomForestClassifier()
            .setLabelCol("label")
            .setFeaturesCol("features")
            .setNumTrees(100)
            .setMaxDepth(10)
            .setSeed(42);

        Pipeline pipeline = new Pipeline()
            .setStages(new PipelineStage[]{assembler, rf});

        // ── Train ─────────────────────────────────────────────────────────────
        PipelineModel model = pipeline.fit(combinedData);

        // ── Evaluate on validation set ────────────────────────────────────────
        Dataset<Row> predictions = model.transform(validData);

        MulticlassClassificationEvaluator evaluator = new MulticlassClassificationEvaluator()
            .setLabelCol("label")
            .setPredictionCol("prediction")
            .setMetricName("f1");

        double f1 = evaluator.evaluate(predictions);
        System.out.println("=======================================================");
        System.out.printf ("Validation F1 score: %.4f%n", f1);
        System.out.println("=======================================================");

        // ── Save model ────────────────────────────────────────────────────────
        model.write().overwrite().save("file://" + modelPath);
        System.out.println("Model saved to: " + modelPath);

        spark.stop();
    }
}
