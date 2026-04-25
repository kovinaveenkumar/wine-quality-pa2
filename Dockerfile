# ── Base image: Ubuntu + Java 11 + Spark 3.3.2 ────────────────────────────────
FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV SPARK_VERSION=3.3.2
ENV HADOOP_VERSION=3
ENV JAVA_HOME=/usr/lib/jvm/java-11-openjdk-amd64
ENV SPARK_HOME=/opt/spark
ENV PATH=$PATH:$SPARK_HOME/bin:$SPARK_HOME/sbin

# ── Install Java + wget + Python (Spark dependency) ───────────────────────────
RUN apt-get update && apt-get install -y \
    openjdk-11-jdk \
    wget \
    python3 \
    && rm -rf /var/lib/apt/lists/*

# ── Download and install Spark ─────────────────────────────────────────────────
RUN wget -q https://archive.apache.org/dist/spark/spark-${SPARK_VERSION}/spark-${SPARK_VERSION}-bin-hadoop${HADOOP_VERSION}.tgz \
    && tar -xzf spark-${SPARK_VERSION}-bin-hadoop${HADOOP_VERSION}.tgz -C /opt \
    && mv /opt/spark-${SPARK_VERSION}-bin-hadoop${HADOOP_VERSION} ${SPARK_HOME} \
    && rm spark-${SPARK_VERSION}-bin-hadoop${HADOOP_VERSION}.tgz

# ── Copy the fat JAR built by Maven ───────────────────────────────────────────
WORKDIR /app
COPY target/wine-quality-1.0.jar /app/wine-quality.jar

# ── Copy the pre-trained model directory ──────────────────────────────────────
COPY WineModel /app/WineModel

# ── Default: run prediction against ValidationDataset.csv ─────────────────────
#    Override with:  docker run ... <testCsv> <modelPath>
COPY ValidationDataset.csv /app/ValidationDataset.csv

ENTRYPOINT ["spark-submit", \
  "--class", "com.wineml.WinePredictor", \
  "--master", "local[*]", \
  "/app/wine-quality.jar"]

# Default args (can be overridden at docker run time)
CMD ["/app/ValidationDataset.csv", "/app/WineModel"]
